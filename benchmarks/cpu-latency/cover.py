"""Gate 0: single-window latency and quantization error with seeded random weights."""

import os
from pathlib import Path
import resource
import subprocess
import tempfile

import numpy as np
import onnxruntime as ort
import torch

from live_caught.frontend import zscore_windows
from live_caught.models import CQTResNetCover, CQTResNetPrecision, count_params
from run import cpu_session, export_pair, time_onnx


@torch.no_grad()
def main() -> None:
    torch.set_num_threads(1)
    torch.manual_seed(0)
    noise = np.random.default_rng(0).standard_normal((64, 144, 200), dtype=np.float32)
    windows = zscore_windows(noise)[:, None]
    sample = windows[:1]
    models = {
        "CQTResNetPrecision(32)": CQTResNetPrecision(32),
        "CQTResNetCover(32, blocks=(1,2,2,1))": CQTResNetCover(32, blocks=(1, 2, 2, 1)),
        "CQTResNetCover(48)": CQTResNetCover(48),
        "CQTResNetCover(48, blocks=(1,2,2,1))": CQTResNetCover(48, blocks=(1, 2, 2, 1)),
    }
    lines = [
        f"torch {torch.__version__}, onnxruntime {ort.__version__}, CPUs {sorted(os.sched_getaffinity(0))}",
        "CPUExecutionProvider intra=1 inter=1, [1,1,144,200], seed 0, random weights",
        "5 alternating rounds of 2 warmups + 10 timed calls per format. Min cosine over 64 z-scored windows.",
        "Start: " + subprocess.check_output(["uptime"], text=True).strip(),
    ]
    sessions = {}
    sizes = {}
    for name, model in models.items():
        model.eval()
        with tempfile.TemporaryDirectory() as tmp:
            paths = export_pair(model, torch.from_numpy(sample), tmp)
            sizes[name] = [os.path.getsize(path) / 2**20 for path in paths]
            sessions[name] = [cpu_session(path) for path in paths]

    times = {name: [[], []] for name in models}
    for i in range(5):
        for name in (reversed(models) if i % 2 else models):
            for k in ((1, 0) if i % 2 else (0, 1)):
                times[name][k].append(time_onnx(sessions[name][k], sample, warmup=2, runs=10))

    lines.extend([
        "End of timing: " + subprocess.check_output(["uptime"], text=True).strip(),
        "",
        "| Model | Params | FP32 MiB | QUInt8 MiB | FP32 median/p95 ms | QUInt8 median/p95 ms | Min cosine |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    ranges = []
    for name, model in models.items():
        fp32, quant = sessions[name]
        torch.testing.assert_close(
            torch.from_numpy(fp32.run(None, {"cqt": sample})[0]), model(torch.from_numpy(sample))
        )
        cosines = []
        for x in np.split(windows, len(windows)):
            ref = model(torch.from_numpy(x))
            out = torch.from_numpy(quant.run(None, {"cqt": x})[0])
            torch.testing.assert_close(out.norm(dim=1), torch.ones(1))
            cosines.append(torch.cosine_similarity(ref, out).item())
        fp_mb, q_mb = sizes[name]
        row = f"| {name} | {count_params(model):,} | {fp_mb:.2f} | {q_mb:.2f} |"
        spread = []
        for samples in times[name]:
            median, p95 = np.percentile(samples, (50, 95))
            row += f" {median:.2f}/{p95:.2f} |"
            per_round = np.median(samples, axis=1)
            spread.append(f"{per_round.min():.2f}-{per_round.max():.2f}")
        lines.append(f"{row} {min(cosines):.7f} |")
        ranges.append(f"{name}: {spread[0]} / {spread[1]}")
    lines.extend(["", "Round median ranges in ms (FP32 / QUInt8)", *ranges])
    lines.append(f"Peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f} MiB")
    result = Path(__file__).with_name("results") / "cover.txt"
    result.parent.mkdir(exist_ok=True)
    result.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(result.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
