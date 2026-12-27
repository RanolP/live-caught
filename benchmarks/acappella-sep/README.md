# Unaccompanied singing (DeFormer vocals stem)

This benchmark scores the live-caught v0.7.2 stream pipeline on singing without accompaniment. The DeFormer source separator splits the two LiveSingRangeEval dev VODs into stems, and only the `vocals` stem is kept. The pipeline runs on that stem and is scored against the same hand labels and rows as the site's eval column. The `mix` column is the normal run on the original audio and reproduces the site numbers.

## Separator

| Item | Value |
|---|---|
| Code | `facebookresearch/DeFormer` commit `479901744958475bca09d0c1e52ae088752fb056`, cloned to `artifacts/benchmarks/acappella-sep/deformer-repo/` and left unmodified |
| Weights | DeFormer-S `deformer_s.pt`, sha256 `b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718`, CC BY-NC 4.0 |
| Stems | 12; only `vocals` is used |
| Inference | `Separator(overlap=0.5, batch_size=1)`, 4 s windows at a 2 s hop, bf16 autocast on the GPU as in `deformer/model/deformer.py:287-289` |

The weights and every stem stay under `artifacts/` (gitignored) and are used for local evaluation only.

### Chunked attention

Unchunked DeFormer-S does not fit in the 6.5 GiB GPU cap. `chunk_attention` in `run.py` splits each attention and MLP call along an axis whose rows are computed independently, and applies `torch.compile` to each chunk call. It patches the loaded modules at runtime; the DeFormer files are not edited. The independence argument for each module, with `file:line` in `deformer/model/{layers,blocks}.py`, is in the `chunk_attention` docstring. Every chunked axis is a batch-like row axis: normalisation, projections and the MLP act on the last (channel) axis, RoPE ids are shared by every row, and the softmax runs within one row.

| Check | Inputs | Result |
|---|---|---|
| `parity` (CPU fp32, chunked vs unchunked, chunk 7) | 0.5 s native window (latent 186 × 24), all 12 stems | seed-0 noise: SNR 101.4 dB, min stem 91.2 dB, max abs 6.6e-7. A1 at 1767.5 s: SNR 108.3 dB, min stem 90.0 dB, max abs 8.0e-7 |
| `parity-gpu` (GPU bf16 chunk 128 compiled vs CPU fp32 chunk 4) | one 4 s window of A1 at 1767.5 s | vocals SNR 49.0 dB; GPU eager (chunk 32) vs CPU fp32: 49.0 dB |
| `check-blocks` (GPU, 20 s blocks vs one call) | 60 s of A1 from 1767.5 s | max abs diff 0.0 on all stems |

The CPU parity uses a 0.5 s window because unchunked fp32 at 4 s needs more than the 8 GiB RSS cap. `check-blocks` is exact because blocks start on the 2 s hop grid and carry one 4 s window of context on each side, so every kept sample sees the same windows as in one call.

### Cost

RTX 4070 Ti, chunk 128, compiled, batch 1, 120 s excerpt of A1 from 1767.5 s: 46.8 s wall per audio minute, `torch.cuda.max_memory_allocated` 4903 MiB, reserved 6464 MiB, nvidia-smi 6715 MiB above idle. A chunk of 192 runs out of memory under the cap.

## Results

These numbers come from `run.py score`. Trust is the mean of the five rows above it and Boundaries the mean of the two above it, each row clamped to [-1, 1]. Overall = Trust/2 + Boundaries/2.

| Row | mix mean | vocals mean | mix A1 | vocals A1 | mix A2 | vocals A2 |
|---|---:|---:|---:|---:|---:|---:|
| right | 96.1 | | 97.3 | | 94.8 | |
| db_found | 94.4 | | 100.0 | | 88.9 | |
| unk_marked | 92.9 | | 85.7 | | 100.0 | |
| no_misid | 100.0 | | 100.0 | | 100.0 | |
| no_false | 100.0 | | 100.0 | | 100.0 | |
| Trust | 96.7 | | 96.6 | | 96.7 | |
| bscore | 34.9 | | 37.4 | | 32.4 | |
| one_piece | 93.7 | | 93.3 | | 94.1 | |
| Boundaries | 64.3 | | 65.4 | | 63.2 | |
| Overall | 80.5 | | 81.0 | | 80.0 | |

Separation quality over hand-labelled time, from 1 s energy frames:

| VOD | DB-song s | vocals > 20 dB under mix | singing s | non-vocal stems vs vocals | accompaniment sum vs vocals |
|---|---:|---:|---:|---:|---:|
| A1 `3TCowdo4WN4` | | | | | |
| A2 `8Xlc9NOKjMY` | | | | | |

## One-block check (A1 1700–2000 s)

`separate --block 1700` separated one 300 s block of A1 holding DB song `d840f831` at 1737.5–1991.1 s (block time 37.5–291.1 s). Timelines from the v0.6.0 encoder (shipped in v0.7.2), same tracker settings for both inputs; Stage-1 ranks over the 123 steps at 40–285 s:

| Input | Segments | True song top-1 | True song in top-5 | Mean singing p in song |
|---|---|---:|---:|---:|
| mix | `d840f831` at 36.4–288.0 s | 100/123 | 116/123 | 0.977 |
| DeFormer vocals | none; Unknown Song at 65–147.3 s and 175.4–260.8 s | 0/123 | 0/123 | 0.601 |

The encoder never ranks the true song in its top 5 on the vocals stem, so the failure is in the encoder, not in the Stage-2 tracker.

## Commands, in order

Run from the repo root. Heavy steps ran under `nice -n 19 taskset -c 12-23` with `OMP_NUM_THREADS=4`.

```sh
R="uv run python benchmarks/acappella-sep/run.py"
$R fetch                    # DeFormer repo at the pinned commit + deformer_s.pt, sha256-checked
$R parity --seconds 0.5     # -> parity_cpu.json
$R parity-gpu               # -> parity_gpu.json
$R separate --excerpt       # -> excerpt_{mix,vocals}.wav and the cost line
$R check-blocks             # -> check_blocks.json
$R separate                 # A1 + A2 -> stems/<vid>.vocals.wav, stems/<vid>.energy.npz
$R timelines                # -> timelines/{mix,vocals}/<vid>.json
$R score                    # prints both tables
```

Outputs go to `artifacts/benchmarks/acappella-sep/`. `separate` and `timelines` wait before each VOD while the 1-minute load average is above 12.
