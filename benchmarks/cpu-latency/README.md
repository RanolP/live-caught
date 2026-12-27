# cpu-latency

Single-thread CPU latency and size of the Stage-1 encoder candidates, as ONNX FP32 and dynamic INT8. It answers whether a 1.33M-parameter 2D CQT-ResNet fits a real-time budget on one core.

Headline (AMD Ryzen 9 7900X3D, `intra_op=1`, `inter_op=1`): `CQT-ResNet-P` takes 7.16 ms per 6 s window and 9.51 ms per 8 s window (the v0.1.0 release shape) in INT8, at 1.31 MB. The frontend takes 1.40 ms per 6 s and 0.14 ms per 1 s hop, and brute-force retrieval over 72k x 128-d takes 0.42 ms. The full table is in `docs/experiments.md` section 1.

```bash
uv run python benchmarks/cpu-latency/run.py
```

It needs no data and no GPU, and prints one row per model. Nothing is written; the printed numbers are the result. Timings depend on the machine, so expect different milliseconds on other CPUs.

## Gate 0 cover encoders

Run from the repository root on the shared Ryzen 9 7900X3D host. The command writes [results/cover.txt](results/cover.txt).

```bash
nice -n 19 taskset -c 23 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" uv run python benchmarks/cpu-latency/cover.py
```

Each ONNX model uses random weights and one CPU thread for an 8 s window (`[1,1,144,200]`). Timings cover inference only, with 50 calls per format across five alternating rounds. Minimum cosine compares PyTorch with dynamic QUInt8 on 64 z-scored noise windows. The shared host's 1/5/15-minute load averages were 1.00/1.24/1.74 at the start and 1.00/1.23/1.73 at the end of timing.

| Model | Params | FP32 MiB | QUInt8 MiB | FP32 median/p95 ms | QUInt8 median/p95 ms | Min cosine |
|---|---:|---:|---:|---:|---:|---:|
| CQTResNetPrecision(32) | 1,329,825 | 5.07 | 1.31 | 9.66/10.02 | 8.94/9.50 | 0.9999925 |
| CQTResNetCover(32, blocks=(1,2,2,1)) | 1,504,040 | 5.74 | 1.49 | 10.08/10.44 | 9.32/9.85 | 0.9999578 |
| CQTResNetCover(48) | 4,813,080 | 18.35 | 4.65 | 26.64/27.41 | 23.28/24.12 | 0.9999635 |
| CQTResNetCover(48, blocks=(1,2,2,1)) | 3,318,936 | 12.65 | 3.22 | 22.21/22.94 | 19.25/21.39 | 0.9999502 |
