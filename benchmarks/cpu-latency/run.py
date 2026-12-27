"""M1 Benchmark: Single-threaded CPU ONNX (FP32 & INT8) latency and size profiling."""

from __future__ import annotations

import os
import tempfile
import time
import warnings

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch

from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import (
    CQTBCResNet,
    CQTMobileNet,
    CQTResNetPrecision,
    count_params,
)

warnings.filterwarnings("ignore")


def export_pair(model: torch.nn.Module, x_torch: torch.Tensor, tmp: str) -> tuple[str, str]:
    fp32_path = os.path.join(tmp, "model_fp32.onnx")
    int8_path = os.path.join(tmp, "model_int8.onnx")

    torch.onnx.export(
        model,
        (x_torch,),
        fp32_path,
        input_names=["cqt"],
        output_names=["embedding"],
        opset_version=18,
        dynamo=False,
    )
    quantize_dynamic(
        fp32_path,
        int8_path,
        weight_type=QuantType.QUInt8,
    )
    return fp32_path, int8_path


def cpu_session(onnx_path: str) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])


def time_onnx(sess: ort.InferenceSession, x_np: np.ndarray, warmup: int, runs: int) -> list[float]:
    in_name = sess.get_inputs()[0].name
    for _ in range(warmup):
        sess.run(None, {in_name: x_np})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        sess.run(None, {in_name: x_np})
        times.append((time.perf_counter() - t0) * 1000.0)
    return times


def bench_onnx(onnx_path: str, x_np: np.ndarray, warmup: int = 10, runs: int = 50) -> tuple[float, float]:
    """Return (median_ms, p95_ms) on 1 CPU thread."""
    arr = np.array(time_onnx(cpu_session(onnx_path), x_np, warmup, runs))
    return float(np.median(arr)), float(np.percentile(arr, 95))


def bench_frontend_and_retrieval() -> None:
    print("=== Frontend (STFT -> Log-CQT) & Retrieval (300 songs) Latency (1 thread) ===")
    rng = np.random.default_rng(0)
    audio_6s = rng.normal(0, 0.2, size=16_000 * 6).astype(np.float32)
    audio_1s = rng.normal(0, 0.2, size=16_000 * 1).astype(np.float32)

    for bpo in (12, 24):
        fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=bpo))
        for label, aud in [("6s full", audio_6s), ("1s hop ", audio_1s)]:
            for _ in range(10):
                fe.log_cqt(aud)
            ts = []
            for _ in range(100):
                t0 = time.perf_counter()
                fe.log_cqt(aud)
                ts.append((time.perf_counter() - t0) * 1000.0)
            print(f"  Frontend bpo={bpo:2d} ({fe.cfg.n_bins:3d} bins) | {label}: median {np.median(ts):.2f} ms")

    # Retrieval: 300 songs * 240s / 1s hop = 72,000 shingles x 128-d
    db_fp32 = rng.normal(0, 1, size=(72_000, 128)).astype(np.float32)
    db_fp32 /= np.linalg.norm(db_fp32, axis=1, keepdims=True)
    q = rng.normal(0, 1, size=(1, 128)).astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for _ in range(10):
        _ = q @ db_fp32.T
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = q @ db_fp32.T
        ts.append((time.perf_counter() - t0) * 1000.0)
    print(f"  Brute-force matmul (72,000 x 128 FP32, ~300 songs): median {np.median(ts):.2f} ms (DB INT8 = 9.2 MB)\n")


def main() -> None:
    torch.set_num_threads(1)
    bench_frontend_and_retrieval()

    candidates = [
        ("CQT-BCResNet-S (c=32)", CQTBCResNet(base_c=32)),
        ("CQT-BCResNet-M (c=64)", CQTBCResNet(base_c=64)),
        ("CQT-MobileNet-S (w=0.5)", CQTMobileNet(width=0.5)),
        ("CQT-MobileNet-M (w=1.0)", CQTMobileNet(width=1.0)),
        ("CQT-ResNet-P (c=32)", CQTResNetPrecision(base_c=32)),
        ("CQT-ResNet-P-L (c=48)", CQTResNetPrecision(base_c=48)),
    ]

    for n_bins, label in [(72, "72 bins (1 bin/st, 6s=150f)"), (144, "144 bins (2 bins/st, 6s=150f)")]:
        print(f"=== Single-Threaded CPU ONNX Latency: {label} ===")
        print(
            f"{'Model':<26s} | {'Params':>7s} | {'FP32 MB':>7s} | {'INT8 MB':>7s} | "
            f"{'FP32 ms':>8s} | {'INT8 ms':>8s} | {'CPU% @1Hz':>9s}"
        )
        print("-" * 92)

        x_torch = torch.randn(1, 1, n_bins, 150)
        x_np = x_torch.numpy()

        with tempfile.TemporaryDirectory() as tmp:
            for name, model in candidates:
                model.eval()
                n_params = count_params(model)
                fp32_path, int8_path = export_pair(model, x_torch, tmp)
                fp32_mb = os.path.getsize(fp32_path) / (1024 * 1024)
                int8_mb = os.path.getsize(int8_path) / (1024 * 1024)
                fp32_ms, _ = bench_onnx(fp32_path, x_np)
                int8_ms, _ = bench_onnx(int8_path, x_np)
                best_ms = min(fp32_ms, int8_ms)
                # At 1 shingle/sec (1 Hz), CPU% on 1 core = best_ms / 1000 * 100
                cpu_pct = best_ms / 10.0
                print(
                    f"{name:<26s} | {n_params/1e6:6.2f}M | {fp32_mb:7.2f} | {int8_mb:7.2f} | "
                    f"{fp32_ms:8.2f} | {int8_ms:8.2f} | {cpu_pct:8.2f}%"
                )
        print()


if __name__ == "__main__":
    main()
