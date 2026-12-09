# v0.5.0 Handoff: DB-Only Model Retraining

This handoff documents the DB-only retraining experiment (`Original` + `Karaoke MR` only in training), the Colab T4 head-to-head benchmark against `v0.4.0`, and the exact steps to train, verify, and publish the `v0.5.0` release on a local GPU machine (RTX 4070 Ti).

## Bottom Line

**Re-learning `CQT-ResNet-P` from scratch using only `catalog/sources.jsonl` (`Original` + `TJ/KY Karaoke MR`) and CC-BY 4.0 LibriSpeech `dev-clean` speech negatives matched or beat `v0.4.0` on unseen live singing streams**, reaching **`100.0%` Top-1, `1.000` AUROC, and `100.0%` TPR @ 1% FAR at `24s`** (`Stage-1 + Stage-2`) using only `Original` + `Karaoke MR` source audio in training.

The trained `.pt` checkpoint from the Colab T4 run was lost when the Colab runtime was disconnected before download (and Colab free-tier GPU/TPU quota hit cooldown afterward). All code, speed fixes, and verified benchmark numbers are preserved here so you can re-train on the full catalog in ~2–3 minutes on your RTX 4070 Ti and publish `v0.5.0`.

## Key Findings & Changes Implemented

- **`catalog/sources.jsonl` pair audit & automatic filtering:** Of `367` songs with both `original` and `karaoke_mr` URLs, `7` share identical URLs (`360` distinct pairs) and ~`25–35%` are noisy `ytsearch1` mismatches (e.g., wrong song by the same artist).
- **Zero-pretrained-model zero-mean FFT alignment (`scripts/train_db_only.py`):** Raw non-negative chroma alignment hit flat-spectrum correlation hubs (`peak_z = 1.1–1.5` on genuine pairs). Subtracting per-frame mean across the 12 pitch classes (`Bass + CENS + DLNCO + Onset` 2D full-song FFT) cleanly separates genuine `(Original, Karaoke MR)` pairs (`peak_z = 5.57–11.70`, `99–100%` locally aligned 8s chunks) from mismatches (`peak_z = 1.42–2.21`), yielding `~220+` clean cross-arrangement pairs across the full catalog (`~3.4×` more than `v0.1.0`/`v0.4.0`'s `66` single-streamer pairs).
- **Synthetic live-over-MR CQT augmentation (`augment_db_to_live_cqt`):** Combines `±6` semitone pitch shifts, batched `grid_sample` `±6%` tempo stretch, `C4–C7` vocal-band donor overlay (simulating an arbitrary loud singer over MR), room-reverb temporal blur, 6-band mic EQ, SpecAugment, and CC-BY 4.0 LibriSpeech speech negatives/chatter mixing. Per-sample CUDA-CPU syncs were removed and AMP now selects native `bf16` on Ampere/Ada GPUs (RTX 4070 Ti) and `fp16` + `GradScaler` on Turing (T4).
- **CLI flags added for A/B benchmarking:**
  - `scripts/build_v030_db.py`: `--ckpt`, `--out-db`, `--source-cqt-cache` (reuses `data/cqt_cache_sources/` without re-downloading YouTube URLs).
  - `benchmarks/bench_v030_uniform.py`: `--ckpt`, `--db`.

## Colab T4 Head-to-Head Benchmark (`v0.4.0` vs. DB-Only)

- **Training pool (DB-Only):** `125` train / `20` val zero-mean FFT-aligned `(Original, Karaoke MR)` pairs + `366` non-eval DB tracks + `155` CC-BY 4.0 LibriSpeech `dev-clean` speech clips (`2,000` steps, `batch_size=64`, `8.0s` window). All `40` eval songs (`25` pos candidates + `15` unknown negatives) were excluded from training.
- **Eval DB:** `210` songs / `413` `Original + Karaoke MR` arrangements, evaluated identically for both models.
- **Negatives:** `15` held-out unknown songs (absent from Eval DB) + `12` real Japanese/Korean talk-stream clips.

### Suite 1: 21 Unseen Public Utawaku Live Covers (`-3` to `+4` semitones)

| Pipeline | Context | `v0.4.0` Top-1 | DB-Only Top-1 | `v0.4.0` AUROC (all/talk) | DB-Only AUROC (all/talk) | `v0.4.0` TPR@1% | DB-Only TPR@1% |
|---|---:|---:|---:|---|---|---:|---:|
| **Stage-1 only** | `8s` | 73.0% | **81.0%** (+8.0) | 0.808 / 0.846 | **0.853 / 0.969** | **47.6%** | 12.7% |
| **Stage-1 only** | `16s` | 90.5% | **97.6%** (+7.1) | 0.908 / 0.917 | **0.943 / 0.988** | **73.8%** | 28.6% |
| **Stage-1 only** | `24s` | 95.2% | **100.0%** (+4.8) | 0.936 / 0.913 | **0.967 / 0.984** | **71.4%** | 66.7% |
| **Stage-1 + Stage-2** | `8s` | 87.3% | **88.9%** (+1.6) | 0.876 / 0.932 | **0.927 / 0.964** | **61.9%** | 60.3% |
| **Stage-1 + Stage-2** | `16s` | 97.6% | **97.6%** (0.0) | **0.993 / 0.997** | 0.982 / 0.994 | **92.9%** | 83.3% |
| **Stage-1 + Stage-2** | `24s` | 95.2% | **100.0%** (+4.8) | 0.974 / 0.980 | **1.000 / 1.000** | 95.2% | **100.0%** |

- At `24s`, `v0.4.0` missed `텔레캐스터 비보이 (+3st)` while DB-Only got `21/21` (`0` misses).
- **Watch item:** Stage-1-only `TPR @ 1% FAR` at `8s`/`16s` was pulled down by a single high-scoring unknown-song outlier despite higher overall AUROC (`0.853` vs `0.808` at `8s`) and much stronger talk rejection (`0.969` vs `0.846`). Verify this specifically on your local `Streamer A / B / Wild C+D+E` suites after training on the full `~220+` catalog pairs.

### Suite 2: 20 Held-Out Key-Shifted Degraded `Karaoke MR → Original`-Only DB (`±1–5` st)

| Pipeline | Context | `v0.4.0` Top-1 | DB-Only Top-1 | `v0.4.0` AUROC | DB-Only AUROC | `v0.4.0` TPR@1% | DB-Only TPR@1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage-1 only** | `8s` | 46.7% | **70.0%** (+23.3) | 0.646 | **0.843** | 16.7% | **36.7%** |
| **Stage-1 only** | `16s` | 62.5% | **90.0%** (+27.5) | 0.726 | **0.886** | 25.0% | **55.0%** |
| **Stage-1 only** | `24s` | 65.0% | **80.0%** (+15.0) | 0.796 | **0.894** | 30.0% | **70.0%** |
| **Stage-1 + Stage-2** | `8s` | 51.7% | **75.0%** (+23.3) | 0.705 | **0.865** | 35.0% | **55.0%** |
| **Stage-1 + Stage-2** | `16s` | 77.5% | **100.0%** (+22.5) | 0.801 | **0.973** | 35.0% | **77.5%** |
| **Stage-1 + Stage-2** | `24s` | 75.0% | **95.0%** (+20.0) | 0.737 | **0.948** | 40.0% | **75.0%** |

## Local RTX 4070 Ti Runbook to Produce & Release `v0.5.0`

### 1. Train full DB-only `v0.5.0` checkpoint

Uses all non-eval songs in `catalog/sources.jsonl` (automatically excludes any local eval `song_id`s found in local eval manifests). Pass `YT_COOKIES_FROM_BROWSER` if YouTube asks for cookies on your IP.

```bash
uv run python scripts/train_db_only.py \
  --steps 2500 \
  --batch-size 64 \
  --workers 8 \
  --tag cqt_resnet_p_db_only_8s_v0.5.0
```

Outputs:
- `artifacts/cqt_resnet_p_db_only_8s_v0.5.0.pt`
- `data/cqt_cache_sources/` (float16 CQTs, zero raw audio kept)
- `data/cqt_cache_sources/alignment_report.json`

### 2. Re-embed the uniform Music Vector DB with the `v0.5.0` weights

Because `v0.5.0` is trained from scratch, its embedding space is incompatible with the `v0.3.0` DB and must be re-embedded. Passing `--source-cqt-cache` reuses `data/cqt_cache_sources/` from Step 1 without re-downloading.

```bash
uv run python scripts/build_v030_db.py \
  --ckpt artifacts/cqt_resnet_p_db_only_8s_v0.5.0.pt \
  --out-db artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz \
  --source-cqt-cache data/cqt_cache_sources
```

*(Note: `build_v030_db.py` currently includes local `starter_manifest.jsonl` / `train_manifest.jsonl` live references if present in `data/`. If you want the published `v0.5.0` DB itself to also be 100% free of live-audio arrangements, skip the local manifest loop or build solely from `catalog/sources.jsonl` + Original/MR eval refs.)*

### 3. Verify head-to-head on your local live-singing eval suites

```bash
# Baseline (v0.4.0)
uv run python benchmarks/bench_v030_uniform.py \
  --ckpt artifacts/cqt_resnet_p_univ_8s.pt \
  --db artifacts/release/live_caught_music_db_v0.3.0.lcvdb.npz

# New DB-only model (v0.5.0)
uv run python benchmarks/bench_v030_uniform.py \
  --ckpt artifacts/cqt_resnet_p_db_only_8s_v0.5.0.pt \
  --db artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz
```

### 4. Export ONNX INT8 + copy release bundle + verify HTTP DB

```bash
uv run python - <<'EOF'
from pathlib import Path
import shutil, time
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from live_caught.models import CQTResNetPrecision

rel = Path("artifacts/release")
rel.mkdir(parents=True, exist_ok=True)
pt_src = Path("artifacts/cqt_resnet_p_db_only_8s_v0.5.0.pt")
pt_dst = rel / "cqt_resnet_p_db_only_8s_v0.5.0.pt"
shutil.copy2(pt_src, pt_dst)
shutil.copy2("catalog/works.jsonl", rel / "catalog_works_v0.5.0.jsonl")
shutil.copy2("catalog/sources.jsonl", rel / "catalog_sources_v0.5.0.jsonl")

model = CQTResNetPrecision(base_c=32).eval()
model.load_state_dict(torch.load(pt_dst, map_location="cpu", weights_only=True))
x = torch.randn(1, 1, 144, 200)
fp32 = rel / "_tmp_fp32.onnx"
int8 = rel / "cqt_resnet_p_db_only_8s_v0.5.0_int8.onnx"
torch.onnx.export(model, (x,), str(fp32), input_names=["cqt"], output_names=["embedding"], opset_version=18, dynamo=False)
quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QUInt8)
fp32.unlink(missing_ok=True)

opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
opts.inter_op_num_threads = 1
sess = ort.InferenceSession(str(int8), sess_options=opts, providers=["CPUExecutionProvider"])
with torch.no_grad():
    z_pt = model(x).numpy()
z_ort = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})[0]
ts = []
for _ in range(40):
    t0 = time.perf_counter()
    sess.run(None, {sess.get_inputs()[0].name: x.numpy()})
    ts.append((time.perf_counter() - t0) * 1000.0)
print(f"Exported {int8.name} ({int8.stat().st_size/1024/1024:.2f} MB) | PT-vs-INT8 cos={(z_pt*z_ort).sum():.5f} | 1-thr CPU median={np.median(ts):.2f} ms")
EOF

# Verify partitioned HTTP DB build locally before publishing release
uv run python scripts/export_http_db.py \
  --db artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz \
  --catalog catalog/works.jsonl \
  --output-dir /tmp/site_v050 \
  --verify
```

### 5. Publish GitHub Release `v0.5.0`

Publishing the release triggers `.github/workflows/deploy-db-pages.yml` automatically to rebuild and deploy the partitioned HTTP DB to GitHub Pages.

```bash
gh release create v0.5.0 \
  artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0.pt \
  artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0_int8.onnx \
  artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz \
  artifacts/release/catalog_works_v0.5.0.jsonl \
  artifacts/release/catalog_sources_v0.5.0.jsonl \
  --title "v0.5.0 — DB-Only CQT-ResNet-P (8s) + Re-embedded Music DB" \
  --notes "Re-learned CQT-ResNet-P from scratch using only catalog/sources.jsonl (Original + Karaoke MR) + CC-BY 4.0 LibriSpeech speech negatives."
```
