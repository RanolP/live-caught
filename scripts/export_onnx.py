"""Exports CQT-ResNet-P weights to the release's quantized ONNX encoders (input `cqt` [N,1,144,200] -> `embedding` [N,128]).

  .venv/bin/python scripts/export_onnx.py artifacts/cycle3/neg.pt artifacts/release/cqt_resnet_p_db_only_8s_v0.6.0

writes `<stem>_int8.onnx` (signed QInt8 weights, the v0.5.0 asset's recipe) and `<stem>_uint8.onnx` (QUInt8 weights, for
runtimes whose ConvInteger takes only uint8) from an FP32 export at opset 18 through onnxruntime dynamic quantization,
and `<stem>_fp16.onnx` (float16 weights and compute, float32 input and outputs) from the same export.
The batch axis N is dynamic. The parity gate runs 32 random probes as one batch.
Prints PT-vs-quantized cosine on random CQT input and 1-thread CPU latency for each. Build the input with
`live_caught.frontend.encoder_windows`.

With a third argument, a singing-head checkpoint, it also writes `<stem>_singing_uint8.onnx`: the same encoder plus
the head, outputs `embedding` [N,128] and `singing` [N] (P(singing)) from one forward pass, and its float16 twin
`<stem>_singing_fp16.onnx`. `<stem>_singing_uint8_batch.onnx` is the uint8 file for WebGPU batches: row i of a batch
gives what the uint8 file gives for window i alone (see onnx_per_row.py), where the other files' rows can differ.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from onnxruntime.transformers.float16 import convert_float_to_float16

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught.models import CQTResNetCover, load_encoder  # noqa: E402
from live_caught.singing import SingingHead  # noqa: E402
from onnx_per_row import per_row  # noqa: E402

FP16 = None  # weight type marker: float16 conversion instead of quantization
PER_ROW = "per_row"  # weight type marker: the QUInt8 file, rewritten to quantize each batch row on its own
BATCH_TOLERANCE = 1e-5  # largest output difference between a batch row and the uint8 file alone; measured 0 on this CPU
ENCODER_EXPORTS = (("int8", QuantType.QInt8), ("uint8", QuantType.QUInt8), ("fp16", FP16))
SINGING_EXPORTS = (("singing_uint8", QuantType.QUInt8), ("singing_fp16", FP16), ("singing_uint8_batch", PER_ROW))
# CQTResNetCover layers that stay float32 in the int8 files. Fully quantized, one of 230 real stream windows falls to
# cosine 0.917 (outliers in the stem's output); with these in float32 the worst is 0.999, at the same speed.
COVER_FLOAT_LAYERS = ("/stem/", "/stages.0/", "/stages.1/", "/stages.2/", "/neck/", "/time_pool/", "/head/")
RELEASE_SUFFIXES = tuple(suffix for suffix, _ in (*ENCODER_EXPORTS, *SINGING_EXPORTS))


class EncoderWithSinging(torch.nn.Module):
    """The encoder's forward, also returning the singing head's P(singing) on the pre-head feature."""

    def __init__(self, enc: torch.nn.Module, head: torch.nn.Module):
        super().__init__()
        self.enc, self.sing = enc, head

    def forward(self, x):
        h = self.enc.forward_features(x)
        return F.normalize(self.enc.head(h), p=2, dim=-1), torch.sigmoid(self.sing(h)).squeeze(-1)


def export_onnx(
    weights: Path, stem: Path, singing_head: Path | None = None, *,
    gate: bool = False, benchmark: bool = False, scratch: Path | None = None,
) -> None:
    model = load_encoder(weights).eval()
    rng = torch.Generator().manual_seed(0)
    probes = [torch.randn(1, 1, 144, 200, generator=rng) for _ in range(32)]
    x = probes[0]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    with tempfile.TemporaryDirectory(dir=scratch) as td, torch.no_grad():
        variants = [(model, ["embedding"], ENCODER_EXPORTS)]
        if singing_head is not None:
            both = EncoderWithSinging(model, SingingHead(singing_head).net).eval()
            variants.append((both, ["embedding", "singing"], SINGING_EXPORTS))

        failures = []
        for module, outputs, exports in variants:
            fp32 = Path(td) / f"{outputs[-1]}.onnx"
            outs = [stem.with_name(f"{stem.name}_{suffix}.onnx") for suffix, _ in exports]
            torch.onnx.export(module, x, fp32, input_names=["cqt"], output_names=outputs, opset_version=18,
                              dynamo=False, dynamic_axes={name: {0: "batch"} for name in ["cqt", *outputs]})
            refs = [module(xi) for xi in probes]
            stacked = torch.cat(probes).numpy()
            for (suffix, weight_type), out in zip(exports, outs):
                if weight_type is FP16:
                    onnx.save(convert_float_to_float16(onnx.load(fp32), keep_io_types=True), out)
                elif weight_type is PER_ROW:
                    onnx.save(per_row(onnx.load(stem.with_name(f"{stem.name}_singing_uint8.onnx"))), out)
                else:
                    keep = [n.name for n in onnx.load(fp32).graph.node if n.op_type in ("Conv", "MatMul", "Gemm")
                            and any(layer in n.name for layer in COVER_FLOAT_LAYERS)] if isinstance(model, CQTResNetCover) else []
                    quantize_dynamic(fp32, out, weight_type=weight_type, nodes_to_exclude=keep)
                sess = ort.InferenceSession(str(out), options, providers=["CPUExecutionProvider"])
                # All probes run as one batch; row i must match probe i alone in PyTorch.
                rows = sess.run(None, {"cqt": stacked})
                cos, dp = [], []
                for i, ref in enumerate(refs):
                    got = [o[i:i + 1] for o in rows]
                    ref_e = (ref[0] if isinstance(ref, tuple) else ref).numpy()[0]
                    got_e = got[0][0]
                    cos.append(float(ref_e @ got_e / (np.linalg.norm(ref_e) * np.linalg.norm(got_e))))
                    if isinstance(ref, tuple):
                        dp.append(abs(float(ref[1][0]) - float(got[1][0])))

                if weight_type is PER_ROW:
                    alone = ort.InferenceSession(str(stem.with_name(f"{stem.name}_singing_uint8.onnx")), options, providers=["CPUExecutionProvider"])
                    singles = [np.concatenate(o) for o in zip(*(alone.run(None, {"cqt": p.numpy()}) for p in probes))]
                    apart = max(float(np.abs(a - b).max()) for a, b in zip(rows, singles))
                    print(f"{out.name} batch-vs-uint8-alone max |d| {apart:.1e}", flush=True)
                    if not apart <= BATCH_TOLERANCE:
                        failures.append(f"{out.name}: batch row differs from the uint8 file alone by {apart:.1e} (allowed {BATCH_TOLERANCE:.0e})")

                minimum = float(np.min(cos))
                detail = f"PT-vs-{suffix} cos mean {np.mean(cos):.5f} min {minimum:.5f}"
                if not minimum >= 0.999:
                    failures.append(f"{out.name}: cosine min {minimum:.6f} (required >= 0.999)")
                if dp:
                    maximum = float(np.max(dp))
                    detail += f" | max |dP(singing)| {maximum:.4f}"
                    if not maximum <= 0.1:
                        failures.append(f"{out.name}: max |dP(singing)| {maximum:.6f} (required <= 0.1)")
                elif benchmark:
                    feed = {"cqt": x.numpy()}
                    for _ in range(10):
                        sess.run(None, feed)
                    start = time.perf_counter()
                    for _ in range(200):
                        sess.run(None, feed)
                    ms = (time.perf_counter() - start) / 200 * 1000
                    detail += f" | {ms:.2f} ms 1-thread CPU"
                print(f"{out.name} {out.stat().st_size / 1e6:.2f} MB | {detail}", flush=True)
        if gate and failures:
            raise SystemExit("ONNX parity gate failed:\n" + "\n".join(failures))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("stem", type=Path, help="output path without the _int8.onnx / _uint8.onnx / _fp16.onnx suffix")
    ap.add_argument("singing_head", type=Path, nargs="?", help="also write <stem>_singing_uint8.onnx and _singing_fp16.onnx with this head")
    a = ap.parse_args()
    export_onnx(a.weights, a.stem, a.singing_head, benchmark=True)

if __name__ == "__main__":
    main()
