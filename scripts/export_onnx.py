"""Exports CQT-ResNet-P weights to the release's INT8 ONNX encoder (input `cqt` [1,1,144,200] -> `embedding` [1,128]).

  .venv/bin/python scripts/export_onnx.py artifacts/cycle3/neg.pt artifacts/release/cqt_resnet_p_db_only_8s_v0.6.0_int8.onnx

FP32 export at opset 18, then onnxruntime dynamic INT8 quantization (ConvInteger), the recipe of the v0.5.0 asset.
Prints PT-vs-INT8 cosine on random CQT input and 1-thread CPU latency, the two numbers the release notes quote.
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
from onnxruntime.quantization import QuantType, quantize_dynamic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught.models import CQTResNetPrecision  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("weights", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    sd = torch.load(a.weights, map_location="cpu", weights_only=True)
    model = CQTResNetPrecision(base_c=sd["stem.0.weight"].shape[0]).eval()
    model.load_state_dict(sd)
    x = torch.randn(1, 1, 144, 200)
    with tempfile.TemporaryDirectory() as td:
        fp32 = Path(td) / "fp32.onnx"
        torch.onnx.export(model, x, fp32, input_names=["cqt"], output_names=["embedding"], opset_version=18, dynamo=False)
        quantize_dynamic(fp32, a.out, weight_type=QuantType.QInt8)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(a.out), so, providers=["CPUExecutionProvider"])
    cos = []
    for _ in range(32):
        xi = torch.randn(1, 1, 144, 200)
        with torch.no_grad():
            ref = model(xi).numpy()[0]
        got = sess.run(None, {"cqt": xi.numpy()})[0][0]
        cos.append(float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got))))
    xn = x.numpy()
    for _ in range(10):
        sess.run(None, {"cqt": xn})
    t = time.perf_counter()
    for _ in range(200):
        sess.run(None, {"cqt": xn})
    ms = (time.perf_counter() - t) / 200 * 1000
    print(f"{a.out} {a.out.stat().st_size / 1e6:.2f} MB | PT-vs-INT8 cos mean {np.mean(cos):.5f} min {np.min(cos):.5f} | {ms:.2f} ms 1-thread CPU")


if __name__ == "__main__":
    main()
