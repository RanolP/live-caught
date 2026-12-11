"""Exports CQT-ResNet-P weights to the release's quantized ONNX encoders (input `cqt` [1,1,144,200] -> `embedding` [1,128]).

  .venv/bin/python scripts/export_onnx.py artifacts/cycle3/neg.pt artifacts/release/cqt_resnet_p_db_only_8s_v0.6.0

writes `<stem>_int8.onnx` (signed QInt8 weights, the v0.5.0 asset's recipe) and `<stem>_uint8.onnx` (QUInt8 weights, for
runtimes whose ConvInteger takes only uint8). Both are an FP32 export at opset 18, then onnxruntime dynamic quantization.
Prints PT-vs-quantized cosine on random CQT input and 1-thread CPU latency for each. Build the input with
`live_caught.frontend.encoder_windows`.

With a third argument, a singing-head checkpoint, it also writes `<stem>_singing_uint8.onnx`: the same encoder plus
the head, outputs `embedding` [1,128] and `singing` [1] (P(singing)) from one forward pass.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught.models import CQTResNetPrecision  # noqa: E402
from live_caught.singing import SingingHead  # noqa: E402


class EncoderWithSinging(torch.nn.Module):
    """CQTResNetPrecision.forward, also returning the singing head's P(singing) on the pre-head feature."""

    def __init__(self, enc: CQTResNetPrecision, head: torch.nn.Module):
        super().__init__()
        self.enc, self.sing = enc, head

    def forward(self, x):
        h = self.enc.time_pool(self.enc.freq_pool(self.enc.stages(self.enc.stem(x))))
        return F.normalize(self.enc.head(h), p=2, dim=-1), torch.sigmoid(self.sing(h)).squeeze(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("stem", type=Path, help="output path without the _int8.onnx / _uint8.onnx suffix")
    ap.add_argument("singing_head", type=Path, nargs="?", help="also write <stem>_singing_uint8.onnx with this head")
    a = ap.parse_args()
    sd = torch.load(a.weights, map_location="cpu", weights_only=True)
    model = CQTResNetPrecision(base_c=sd["stem.0.weight"].shape[0]).eval()
    model.load_state_dict(sd)
    x = torch.randn(1, 1, 144, 200)
    probes = [torch.randn(1, 1, 144, 200) for _ in range(32)]
    with torch.no_grad():
        refs = [model(xi).numpy()[0] for xi in probes]
    with tempfile.TemporaryDirectory() as td:
        fp32 = Path(td) / "fp32.onnx"
        torch.onnx.export(model, x, fp32, input_names=["cqt"], output_names=["embedding"], opset_version=18, dynamo=False)
        for suffix, wtype in (("int8", QuantType.QInt8), ("uint8", QuantType.QUInt8)):
            out = a.stem.with_name(f"{a.stem.name}_{suffix}.onnx")
            quantize_dynamic(fp32, out, weight_type=wtype)
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(out), so, providers=["CPUExecutionProvider"])
            cos = []
            for xi, ref in zip(probes, refs):
                got = sess.run(None, {"cqt": xi.numpy()})[0][0]
                cos.append(float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got))))
            xn = x.numpy()
            for _ in range(10):
                sess.run(None, {"cqt": xn})
            t = time.perf_counter()
            for _ in range(200):
                sess.run(None, {"cqt": xn})
            ms = (time.perf_counter() - t) / 200 * 1000
            print(f"{out} {out.stat().st_size / 1e6:.2f} MB | PT-vs-{suffix} cos mean {np.mean(cos):.5f} min {np.min(cos):.5f} | {ms:.2f} ms 1-thread CPU")
        if a.singing_head:
            both = EncoderWithSinging(model, SingingHead(a.singing_head).net).eval()
            fp32s = Path(td) / "fp32_singing.onnx"
            torch.onnx.export(both, x, fp32s, input_names=["cqt"], output_names=["embedding", "singing"],
                              opset_version=18, dynamo=False)
            out = a.stem.with_name(f"{a.stem.name}_singing_uint8.onnx")
            quantize_dynamic(fp32s, out, weight_type=QuantType.QUInt8)
            sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
            cos, dp = [], []
            for xi in probes:
                with torch.no_grad():
                    ref_e, ref_p = (t.numpy()[0] for t in both(xi))
                got_e, got_p = (o[0] for o in sess.run(None, {"cqt": xi.numpy()}))
                cos.append(float(ref_e @ got_e / (np.linalg.norm(ref_e) * np.linalg.norm(got_e))))
                dp.append(abs(float(ref_p) - float(got_p)))
            print(f"{out} {out.stat().st_size / 1e6:.2f} MB | PT-vs-uint8 cos mean {np.mean(cos):.5f} | max |dP(singing)| {np.max(dp):.4f}")

if __name__ == "__main__":
    main()
