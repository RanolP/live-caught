# Covers80

This benchmark scores live-caught's encoder, five public version-matching models and two setlist and live-song identification baselines (Re-MOVE and hashprint) on Covers80, all under one protocol. live-caught was built for live VTuber singing streams. Covers80 is studio cover songs, which is a different task. We report the numbers as they came out and tuned nothing for this set.

## Models

| Label | Checkpoint |
|---|---|
| live-caught v0.7.2 | `artifacts/release/cqt_resnet_p_db_only_8s_v0.6.0.pt`, sha256 `b3ee69c169a85ebc478b9d39f7babbb8c9a4bed3d7ba9cbcb7f8d6d73de7d850` |
| live-caught v0.8.0-pre.2 | `artifacts/release/cqt_resnet_p_db_only_8s_v0.8.0-pre.2.pt`. The run read `artifacts/gate1/B3_step15000.pt`, sha256 `15c8a5c170bdbc2a9986a2b5a10a10726fbf67976daae69593e20a4ac8e24509`, whose weights are identical. Results are in `results/B3.json`. |
| CLEWS, CQTNet, DVINet+, CoverHunterC, ByteCover2x | Sony's Zenodo bundle 15045900 (CLEWS repo commit `517de186`). These are the same weights-only state dicts as `benchmarks/same-db-baselines`. |
| Re-MOVE (setlist_id) | `furkanyesiler/setlist_id` weights (Re-MOVE h5 at setlist_id commit 9304dd8 and the crema 0.1.0 chord model from its PyPI sdist), fetched to `artifacts/benchmarks/remove/` by `remove.py fetch` and sha256-checked. `benchmarks/remove/remove.py` builds both networks in code and reads the h5 weights with h5py, with no `load_model`, `model_from_config` or unpickling. It runs on tensorflow-cpu 2.2 in the python 3.8 uv project `benchmarks/remove/`. |
| hashprint (Tsai 2017) | No released model: `benchmarks/hashprint/hashprint.py` implements the paper (Tsai, Prätzlich and Müller, IEEE TMM 2017, `artifacts/benchmarks/hashprint/paper/LiveSongID_TMM17.pdf`) and learns its 64 filters on each protocol's reference set. |

v0.7.2 ships the v0.6.0 encoder weights unchanged. The top-level README's "Release Assets (`v0.7.2`)" section says the ONNX encoders are exported from the `v0.6.0` weights. That is why the `.pt` file above keeps its v0.6.0 name.

The five baselines are DiscogsVI-trained checkpoints (`dvi-*`). They are not the SHS100K-trained models that the published numbers below come from.

## Dataset

- URL: http://labrosa.ee.columbia.edu/projects/coversongs/covers80/covers80.tgz
- sha256: `95963c5b8f3c2d81c3f6d6535de72b95d9efe355802a821933b4f7fe02d0b8c4`
- Size: 163,630,117 bytes (Last-Modified 2007-08-08)

The set is 80 songs with two versions each. The two versions are line *i* of `coversongs/covers32k/list1.list` and line *i* of `list2.list`. Track ids 0–79 are list1 and 80–159 are list2, so the cover of track q is (q+80) mod 160. `fetch` checks the sha256 and extracts the archive with `tarfile` `filter="data"`. Every command runs with `python -I` because the audio is untrusted.

## Protocol

Every model produces one 160 × 160 track score matrix. Two protocols read it:

- **p160**: every track queries the other 159, and each query has exactly one relevant item. This is the "all pairs" protocol used by ByteCover and CoverHunter.
- **p80**: the 80 list1 tracks query the 80 list2 tracks, again with one relevant item each.

The metrics are:

- **MAP**: mean of 1/rank of the cover.
- **MR1**: mean rank of the cover.
- **P@1**: share of queries whose cover ranks first.

A tie with the cover counts against it: rank = 1 + #better + #tied.

## Aggregation rules

Each rule gives the score of query q against reference r.

| Rule | Definition |
|---|---|
| `native` | The model's own distance over its own shingles, as in CLEWS `test.py`: L-second shingles at a 5 s hop, max length 600 s, query embeddings rounded to float16, and `model.distances` with its default reduction. CLEWS uses `nsqeuc` with `bpwr-5`; the other four use `cos` with `min`, which makes `native` the same ranking as `maxcos`. L is 20 s for CLEWS and CoverHunterC and 150 s for CQTNet, DVINet+ and ByteCover2x, with at least one shingle per track. |
| `maxcos` | Common rule: max cosine over all window pairs. Ours uses its 8 s windows at a 2 s hop; the baselines use their native shingles, and Re-MOVE uses 120 s windows at a 5 s hop (max length 600 s). |
| `meanpool` | Common rule: cosine between the L2-normalised means of the L2-normalised window embeddings. |
| `native`, Re-MOVE | Whole-track embedding cosine, as setlist_id's `pairwise_cosine_distance`: one 256-d embedding per track from the crema-PCP of the whole track (first 600 s). |
| `native`, hashprint | 10 evenly spaced 6 s clips of the query. Each clip scores max bit agreement over every reference offset and 9 pitch shifts (+-4 quarter tones), searched exactly at B=1. The track score is the mean of the 10 per-clip maxima. hashprint has no `meanpool` or `maxcos` (N/A): it produces bit sequences, not embeddings. |
| `s1_m{1,5,9}` | Ours only: the v0.7.2 pipeline's Stage 1, described below. M = 1, 5 and 9 matches a CTX of 8, 16 and 24 s. |

For `s1_m{1,5,9}`, Stage 1 is `gpu_batch.Stage1Index` with hubness correction. It runs every query step against an index of the reference tracks and proposes the top 6 songs per step. A reference's score is the best Stage-1 score it reaches in any step's top 6. References that no step proposes rank after the proposed ones, ordered by maxcos.

For the indices, p160 builds 160 of them, each leaving out the query, and p80 builds one over list2. Stage-2 alignment and locking are not part of this rule.

Ours is embedded through `gpu_batch.encode_gpu` (bf16, per-shingle CMVN). Those embeddings match the `dbbuild.encode_cqt` path to within a max abs difference of 0.0021, with a minimum row cosine of 0.99998.

## Results

These numbers come from `run.py score`, which reads `results/*.json` only. "Embed s" is wall time for embedding plus building the score matrices. "Peak MiB" is `torch.cuda.max_memory_allocated`. The GPU was an RTX 4070 Ti, capped at 6 GiB per process, and each model ran in one chunk.

| Model | Rule | p160 MAP | MR1 | P@1 | p80 MAP | MR1 | P@1 | Embed s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| live-caught v0.7.2 | maxcos | 0.242 | 36.88 | 0.175 | 0.277 | 19.60 | 0.188 | 41 | 158 |
| live-caught v0.7.2 | meanpool | 0.330 | 32.88 | 0.256 | 0.383 | 16.82 | 0.275 | 41 | 158 |
| live-caught v0.7.2 | s1_m1 | 0.245 | 36.31 | 0.175 | 0.278 | 19.56 | 0.188 | 41 | 158 |
| live-caught v0.7.2 | s1_m5 | 0.210 | 35.19 | 0.119 | 0.264 | 20.20 | 0.163 | 41 | 158 |
| live-caught v0.7.2 | s1_m9 | 0.194 | 35.36 | 0.106 | 0.253 | 19.88 | 0.150 | 41 | 158 |
| live-caught v0.8.0-pre.2 | maxcos | 0.452 | 16.25 | 0.362 | 0.514 | 8.78 | 0.412 | 33 | 154 |
| live-caught v0.8.0-pre.2 | meanpool | 0.478 | 19.39 | 0.419 | 0.546 | 10.97 | 0.475 | 33 | 154 |
| live-caught v0.8.0-pre.2 | s1_m1 | 0.458 | 12.92 | 0.362 | 0.516 | 7.81 | 0.412 | 33 | 154 |
| live-caught v0.8.0-pre.2 | s1_m5 | 0.433 | 11.59 | 0.319 | 0.516 | 7.36 | 0.412 | 33 | 154 |
| live-caught v0.8.0-pre.2 | s1_m9 | 0.416 | 11.99 | 0.325 | 0.492 | 7.99 | 0.388 | 33 | 154 |
| CLEWS | native | **0.953** | **2.13** | **0.944** | **0.965** | 1.57 | **0.963** | 72 | 957 |
| CLEWS | maxcos | 0.943 | 2.22 | 0.925 | 0.952 | 1.62 | 0.938 | 72 | 957 |
| CLEWS | meanpool | 0.891 | 2.92 | 0.869 | 0.916 | 1.70 | 0.887 | 72 | 957 |
| CQTNet | native = maxcos | 0.855 | 6.42 | 0.819 | 0.877 | 3.51 | 0.850 | 80 | 454 |
| CQTNet | meanpool | 0.857 | 5.59 | 0.825 | 0.880 | 3.20 | 0.850 | 80 | 454 |
| DVINet+ | native = maxcos | 0.892 | 2.91 | 0.863 | 0.922 | 1.96 | 0.900 | 81 | 269 |
| DVINet+ | meanpool | 0.902 | 3.24 | 0.875 | 0.922 | 2.09 | 0.900 | 81 | 269 |
| CoverHunterC | native = maxcos | 0.449 | 19.73 | 0.362 | 0.505 | 11.46 | 0.412 | 52 | 361 |
| CoverHunterC | meanpool | 0.490 | 18.98 | 0.400 | 0.545 | 10.76 | 0.450 | 52 | 361 |
| ByteCover2x | native | 0.915 | 2.94 | 0.894 | 0.927 | 1.74 | 0.900 | 92 | 1227 |
| ByteCover2x | maxcos | 0.915 | 2.95 | 0.894 | 0.927 | 1.74 | 0.900 | 92 | 1227 |
| ByteCover2x | meanpool | 0.900 | 2.44 | 0.875 | 0.927 | **1.50** | 0.887 | 92 | 1227 |
| Re-MOVE (setlist_id) | native | 0.868 | 3.49 | 0.838 | 0.889 | 2.38 | 0.863 | 361* | CPU |
| Re-MOVE (setlist_id) | maxcos | 0.852 | 3.87 | 0.812 | 0.880 | 2.41 | 0.850 | 361* | CPU |
| Re-MOVE (setlist_id) | meanpool | 0.851 | 4.77 | 0.819 | 0.888 | 2.89 | 0.863 | 361* | CPU |
| hashprint (Tsai 2017) | native | 0.408 | 30.35 | 0.356 | 0.443 | 15.93 | 0.375 | 159 | 3156 |

\* Re-MOVE's 361 s is for 127 of the 160 tracks, on tensorflow-cpu. The other 33 were embedded in an earlier session whose time was not recorded, so the full-set embed time is unknown. `run.py score` prints Re-MOVE's peak MiB as 0 because it never used the GPU. hashprint's time covers the CQT, filter learning for both protocols and the exact search; its GPU was capped at 4 GiB.

Our scoring phase (`rank --model ours`, which includes the 160 Stage-1 indices) peaked at 175 MiB and took 8 s.

Environments:

- Ours ran in the repo env (torch 2.15.0+cu132).
- The baselines ran in `benchmarks/same-db-baselines` (torch 2.3.1+cu121), in fp32 with `float32_matmul_precision("medium")`.
- Re-MOVE ran in `benchmarks/remove` (python 3.8, tensorflow-cpu 2.2.0). hashprint ran in the repo env (torch 2.15.0+cu132, fp32 matching).

### Encoder check

A low cover score could come from a broken pipeline rather than a weak model. To rule that out, `selfcheck` matches the first half of each track against the second halves of all 160 tracks. It leaves a gap of ceil(window/hop) windows between the two halves and scores with maxcos. A working encoder should find the track's own other half.

| Model | P@1 | MR |
|---|---:|---:|
| live-caught v0.7.2 | 0.938 | 1.58 |
| CLEWS | 0.906 | 1.58 |
| CoverHunterC | 0.975 | 1.31 |
| Re-MOVE (setlist_id) | 0.786 | 2.57 |
| hashprint (Tsai 2017) | 1.000 | 1.00 |

Re-MOVE's check is a variant of the half-vs-half test. Each track's first 120 s window queries the windows starting at 120 s or later of every track, so no audio is shared; 84 tracks are long enough. hashprint's check takes each track's middle 6 s, re-decodes it alone, attenuates it by 12 dB and adds white noise at 10 dB SNR. That clip is searched against the 160 clean tracks with the p160 filters. The median agreement is 0.889 with the track's own recording and 0.575 with the best other recording.

Four of the five encoders find the same recording reliably, so the low cover scores of ours and CoverHunterC are a model result, not a decoding or windowing fault. Re-MOVE finds it less often (P@1 0.786), but its cover MAP of 0.868 already rules out a broken pipeline.

## Published Covers80 numbers

These are each paper's own model and training data. They are not the checkpoints above, so they are not like-for-like with our table.

| Model | MAP | MR1 | Protocol | Source |
|---|---:|---:|---|---|
| CQTNet | 0.840 | 3.85 | 160 recordings, all pairs | ByteCover3 (arXiv 2303.11692) Table 1, "Covers80 (full)"; also CoverHunter (arXiv 2306.09025) Table I |
| ByteCover | 0.906 | 3.54 | 160, all pairs | ByteCover3 Table 1; CoverHunter Table I |
| ByteCover2-1536 | 0.928 | 3.23 | 160, all pairs | ByteCover3 Table 1; CoverHunter Table I |
| ByteCover3 | 0.927 | 3.32 | 160, all pairs, "query-retrieval mode" | ByteCover3 Table 1 |
| CoverHunter-128 | 0.926 | 3.78 | 160 recordings, MIREX mAP/MR1 (hit rate 0.901) | CoverHunter (arXiv 2306.09025) Table I |
| Hakala et al. 2024 | 0.641 | 9.6 | One relevant item per query; 160×159 vs 80×80 not stated (P@10 0.075) | Hakala et al., "Automatic Live Music Song Identification Using Multi-level Deep Sequence Similarity Learning", EUSIPCO 2024, Table II (Covers80, Basic) |

"All pairs" follows ByteCover (arXiv 2010.14022), which "computed the similarity of any pair of recordings". That is our p160.

## Commands, in order

Run from the repo root:

```sh
B="uv run --project benchmarks/same-db-baselines python -I"
uv run python -I benchmarks/covers80/run.py --help
uv run python -I benchmarks/covers80/run.py fetch          # -> artifacts/benchmarks/covers80/{download,audio}
uv run python -I benchmarks/covers80/run.py embed-ours     # -> artifacts/benchmarks/covers80/emb/ours
uv run python -I benchmarks/covers80/run.py rank --model ours
uv run --project benchmarks/remove python -I benchmarks/remove/remove.py fetch      # two h5 files, sha256-checked
uv run --project benchmarks/remove python -I benchmarks/remove/remove.py covers80   # tensorflow-cpu, resumable -> emb/remove
uv run python -I benchmarks/covers80/run.py rank --model remove
uv run python -I benchmarks/hashprint/hashprint.py covers80                           # GPU, at most 4 GiB -> emb/hashprint
uv run python -I benchmarks/covers80/run.py rank --model hashprint
uv run python -I benchmarks/covers80/run.py selfcheck --model remove
uv run python -I benchmarks/covers80/run.py selfcheck --model hashprint
for M in clews cqtnet dvinetp coverhunterc bytecover2x; do
  $B benchmarks/covers80/run.py embed --model $M
  $B benchmarks/covers80/run.py rank --model $M
done
uv run python -I benchmarks/covers80/run.py selfcheck --model ours
$B benchmarks/covers80/run.py selfcheck --model clews
$B benchmarks/covers80/run.py selfcheck --model coverhunterc
uv run python -I benchmarks/covers80/run.py score          # reprints the table from results/ alone
```

`embed` and `embed-ours` cap GPU memory at `--max-gib` (default 6) and stop after `--max-min` (default 9.5) minutes. They save one `.npy` per track, so rerunning the same command resumes where it stopped. The baseline env needs the converted state dicts at `artifacts/benchmarks/same-db-baselines/models/<model>/model_sd.pt` and the CLEWS repo at `artifacts/benchmarks/same-db-baselines/clews-repo`. Both are set up by `benchmarks/same-db-baselines`.

## Caveats

- The baseline checkpoints are DiscogsVI-trained. Our CQTNet and ByteCover2x numbers are therefore not reproductions of the SHS100K-trained published models.
- `s1_m*` is Stage 1 only. The live pipeline's Stage-2 alignment and lock are not run here, because Covers80 has no stream to lock onto.
- Our encoder was trained for 8 s windows of live singing streams and was not tuned for Covers80. Mean-pooling scores best for it here (p160 MAP 0.330 for v0.7.2, 0.478 for v0.8.0-pre.2). The pipeline's own Stage-1 rule scores lower as CTX grows.
- CoverHunterC is far below the other baselines (p160 MAP 0.449), but its encoder check passes (P@1 0.975). We report it as measured.
- hashprint is built for matching live versions of one artist's songs against that artist's studio recordings. Covers80 covers are by different artists, often in another key, tempo and arrangement, so its low score (p160 MAP 0.408) is expected for the method. Its self-check passes.
- hashprint deviates from the paper in these ways:
  - A direct (Brown-style) CQT at sr 22050 and hop 272 (12.3 ms), so the 80-frame delta spans 0.99 s.
  - 129 CQT bins, so that pitch shifts are real shifts of the 121 bins the filters see.
  - Query clips are sliced from whole-track hashprints rather than computed from each clip's own audio.
  - The track score is the mean over 10 clips.
  - Filters are learned on each protocol's reference set rather than per artist: all 160 tracks for p160, list2 for p80. For p160, each query's own audio is in the filter training set.
  - The paper's code at github `evhub/live-song-id` (no license) was read as a reference only.
- Re-MOVE deviates from setlist_id in these ways:
  - Audio is decoded with ffmpeg rather than librosa/resampy.
  - `maxcos` and `meanpool` use 120 s windows at a 5 s hop.
- The first 33 Re-MOVE tracks were embedded in an earlier, interrupted session. Their embed time is missing from "Embed s". All 160 embedding files load (checked after ranking).
