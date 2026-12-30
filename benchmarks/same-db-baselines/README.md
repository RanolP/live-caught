# same-db-baselines

Seven public baselines run against live-caught v0.7.2 under one reference DB and one scorer: five version-matching models (CLEWS, CQTNet, DVINet+, CoverHunterC, ByteCover2x) and two setlist and live-song identification methods, Re-MOVE (Yesiler et al., `furkanyesiler/setlist_id`) and hashprint (Tsai, Prätzlich and Müller, IEEE TMM 2017). CLEWS is the strongest public setlist-identification model on the ASID benchmark (Nowon 2026 eval: DAP 0.903 / DLP 0.689). ASID itself is unavailable (`docs/prior-work.md` A4), so the models are run under our own conditions instead.

Result: alone, every public baseline scores 44.4 or lower Overall against 80.5 for v0.7.2 (CLEWS 44.4, hashprint 35.5, Re-MOVE 19.3). Placed inside our pipeline, the five version-matching models score 78.6 to 82.0, and CLEWS and CoverHunterC (both 82.0) beat v0.7.2 by one song; Re-MOVE and hashprint are scored alone only. Every threshold was picked on the two VODs that are scored, so all numbers are dev numbers.

Label correction, 2026-12-27: 5688.6-5950.5 s of `8Xlc9NOKjMY` was labelled Unknown Song and is 야화 (`7d5c6bc3-df3a-46af-97c3-384c08fa3c88`), a DB song. v0.7.2 misses it. Every score here uses the corrected label; it took v0.7.2 from 82.4 to 80.5 and CLEWS in the pipeline from 73.5 to 82.0. Predictions and thresholds are the ones picked before the correction.

## Conditions

- **DB**: `live_caught_music_db_v0.6.0` (912 songs, 1,376 arrangements). The v0.8.0-pre.2 column searches its own release DB instead (910 songs, 1,327 arrangements), so it differs from the other columns in DB as well as model. Reference audio is decoded from the same `data/opus` ranges for every model.
- **VODs**: dev recordings A1 `3TCowdo4WN4` and A2 `8Xlc9NOKjMY`.
- **Scorer**: the LiveSingRangeEval scorer, `scripts/score_site_eval.py`. The v0.8.0-pre.2 column is `web/public/timelines` run through it, and v0.7.2's ranges are frozen in `results/ours/v0.7.2/`. The pipeline columns use v0.7.2's pipeline, so v0.7.2 is their reference.
- **Models**: the `dvi-*` checkpoints of Zenodo record [15045900](https://zenodo.org/records/15045900), with their sha256 and sizes in `models.json`. The CLEWS code is `sony/clews` at commit `517de18676e08799b51c6597a0f2af61f7a70799`. It is cloned by `fetch` rather than declared as a dependency, because it is a script collection with no package metadata.

## Method

Each model is run in three ways.

- **Alone (native)**: the model's embeddings over VOD windows, matched to the DB, with no part of our pipeline. Windows follow each model's own config. CLEWS and CoverHunterC use 20 s shingles at a 5 s hop, grouped into 120 s windows at a 30 s hop (a second set, 20 s windows at a 5 s hop, is also scored). CQTNet, DVINet+ and ByteCover2x use one 150 s shingle at a 30 s hop (a cost choice; the configs say hop = length and `inference.py` defaults to 5 s). Three decision rules are scored:
  - (b) two thresholds, the ASID protocol: bpwr-10 distance, song if below t1, Unknown if below t2, else Not Singing. This is the "alone" column of the table below.
  - (a) one threshold: song if below t, else Not Singing.
  - (c) one threshold, with Unknown versus Not Singing decided by our smoothed singing state. This borrows our singing head.
- **In our pipeline**: only the Stage-1 embeddings are swapped. They are windows of the model's own shingle length (20 s for CLEWS and CoverHunterC, 150 s for CQTNet, DVINet+ and ByteCover2x), centred on our 8 s steps, affinely mapped onto our s1 scale. Stage-2, tracker, singing head and refine are v0.7.2's. A `no-fast` variant drops the 5 s fast-lock window, which is repeat- or zero-padded for these models.
- **Distance and padding**: nsqeuc for CLEWS, cosine for the other four. Pad modes follow each model's own code.

Re-MOVE and hashprint are run alone only, with the same (b)/(a)/(c) rules. They have no in-pipeline column: hashprint has no embedding to put in Stage-1, and Re-MOVE's receptive field (320 crema-PCP frames, about 29.7 s) is longer than our 8 s steps.

- **Re-MOVE** (`benchmarks/remove/remove.py lsre`): crema-PCP of the whole VOD, then the Re-MOVE head per 120 s window at a 30 s hop (180 s, the code default, is in the footer). Each reference arrangement is one whole-recording 256-d embedding. Distance 1 - cosine (setlist_id's scoring), min over a song's arrangements. Weights are rebuilt in code from the h5 files with h5py (no `load_model`, no unpickling); tensorflow-cpu 2.2 in the python 3.8 uv project `benchmarks/remove/`.
- **hashprint** (`benchmarks/hashprint/hashprint.py lsre`): 64 PCA filters over 121 CQT bins x 20 frames, delta over 80 frames, 64 bits per frame; filters learned on all 1,354 reference recordings. Each 6 s window at a 3 s hop (20 s at 5 s in the footer) is matched against every reference at every offset and at 9 pitch shifts (+-4 quarter tones); distance 1 - max bit agreement, min over a song's arrangements.

Thresholds of every variant are picked on A1+A2 by "Time labelled correctly", as v0.7.2's were.

## Results

Rows are the 8 LiveSingRangeEval rows, in percent. "Alone" is rule (b). `results/score.txt` holds every column, including (a), (c) and the no-fast pipeline variant.

| Row | v0.7.2 | v0.8.0-pre.2 | CLEWS alone | CLEWS in pipeline | CQTNet alone | CQTNet in pipeline | CoverHunterC alone | CoverHunterC in pipeline | DVINet+ alone | DVINet+ in pipeline | ByteCover2x alone | ByteCover2x in pipeline | Re-MOVE alone | hashprint alone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 80.5 | 83.0 | 44.4 | 82.0 | 20.7 | 80.1 | -0.5 | 82.0 | 20.1 | 78.6 | 17.1 | 78.6 | 19.3 | 35.5 |
| Time labelled correctly | 96.1 | 97.6 | 67.5 | 98.0 | 61.9 | 97.7 | 54.7 | 98.0 | 62.4 | 95.7 | 57.9 | 95.7 | 63.5 | 72.5 |
| Database songs found | 94.4 | 100.0 | 93.8 | 100.0 | 81.9 | 93.8 | 52.1 | 100.0 | 93.8 | 88.2 | 70.1 | 88.2 | 81.9 | 70.8 |
| Songs outside the database flagged | 92.9 | 92.9 | 93.8 | 92.9 | 0.0 | 92.9 | 0.0 | 92.9 | 0.0 | 92.9 | 0.0 | 92.9 | 26.8 | 79.5 |
| No misidentification | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 40.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 36.5 |
| No false alarm | 100.0 | 100.0 | 100.0 | 100.0 | 86.0 | 100.0 | 29.1 | 100.0 | 37.1 | 100.0 | 100.0 | 100.0 | -21.9 | 55.2 |
| Boundary score | 34.9 | 39.2 | -98.1 | 34.9 | -92.5 | 33.2 | -100.0 | 34.9 | -86.6 | 33.1 | -100.0 | 33.1 | -82.1 | -15.5 |
| Songs found in one piece | 93.7 | 96.7 | 93.7 | 96.7 | 43.5 | 93.3 | 27.6 | 96.7 | 49.8 | 90.4 | 37.3 | 90.4 | 59.0 | 31.8 |
| Trust (mean of the Trust rows; the site compares the alone columns on this, since those models do not detect song boundaries) | 96.7 | 98.1 | 91.0 | 98.2 | 66.0 | 96.9 | 35.2 | 98.2 | 58.6 | 95.4 | 65.6 | 95.4 | 50.1 | 62.9 |

Cost per window (torch fp32, median of 5 alternating runs; params exclude CQT kernels and training-only loss heads). v0.7.2 is 1.33M params, 128-d, 9.19 ms per 8 s window on one CPU thread (ONNX QUInt8).

v0.8.0-pre.2 has 2.67M params: encoder 1.50M, song-start net 1.14M, singing head 0.02M. An 8 s window takes 13.6 ms (encoder 12.9, frontend 0.7) in torch fp32 on one CPU thread; v0.7.2's encoder took 12.4 ms in the same session and 12.6 ms in the original one. The song-start net is not in the per-window time: it takes about 59 ms for each 60 s input. `results/ours/cost_ours_v0.8.0-pre.2.json` leaves out GPU times, because the GPU was busy with other work.

| Model | Params | Dim | Window | GPU ms at batch 16 | CPU 1-thread ms | Per-row DB (164,277 rows, fp16) |
|---|---|---|---|---|---|---|
| CLEWS | 196.79M | 1024 | 20 s | 3.55 | 687 | 336 MB |
| CQTNet | 5.08M | 300 | 150 s | 5.79 | 478 | 99 MB |
| DVINet+ | 11.47M | 512 | 150 s | 7.41 | 747 | 168 MB |
| CoverHunterC | 2.23M | 128 | 20 s | 0.83 | 43 | 42 MB |
| ByteCover2x | 202.28M | 1536 | 150 s | 11.03 | 1058 | 505 MB |

Re-MOVE and hashprint do not fit this table's columns, so their cost is given here (CPU one thread, median of 5 alternating runs, audio in RAM to embedding or hashprints; `results/{remove,hashprint}/cost.json`):

| Model | Params | Dim | Window | CPU 1-thread ms | Search | Reference DB |
|---|---|---|---|---|---|---|
| Re-MOVE | 2.26M (+0.43M crema chord model) | 256 | 120 s | 1265 (1263-1306): crema-PCP 1125, Re-MOVE 149 | one 256-d dot product per arrangement | 1,376 x 256 fp32, 1.4 MB |
| hashprint | 154,880 filter coefficients (+1.67M CQT kernel elements) | 64 bits per 12.3 ms frame | 6 s | 14.1 (14.0-15.9): CQT 12.6, hashing 1.6 | GPU: about 50 ms per window (B=3 pre-search) + about 50 ms rescoring of the top 20, one run | 26.8M hashprints x 9 shifts x 8 bytes, 1.93 GB |

Reference DB each alone column searches, for the 1,376 arrangements (site's "Reference data read, first 30 min" row; each is loaded whole, so one read): CLEWS 131.5 MB (64,204 x 1024), CQTNet 3.9 MB (6,487 x 300), DVINet+ 6.6 MB (6,487 x 512), CoverHunterC 16.4 MB (64,204 x 128), ByteCover2x 19.9 MB (6,487 x 1536), all fp16 `ref_native.npy`; Re-MOVE 1.4 MB; hashprint 1,933.0 MB. live-caught reads parts of its DB, so its two figures come from [`db-access`](../db-access/README.md).

Re-MOVE recomputing every 120 s window costs about 152 s of CPU per hour of stream. Re-MOVE runs on tensorflow-cpu 2.2.0, hashprint on torch.

CLEWS inside our pipeline costs about 2,474 s of CPU per hour of stream (0.69x real time). Peak GPU memory when embedding: DVINet+ 4.86 GiB at batch 4 and 5.68 GiB at batch 16; ByteCover2x 1.4 GiB at batch 4.

## What the results show

- **Re-MOVE and hashprint fail in opposite ways.** Re-MOVE's 120 s windows smear boundaries like the other long-window models (Boundary score -82.1) and it flags only 26.8 of songs outside the DB. hashprint's 6 s windows place boundaries better than any other alone column (-15.5) and flag 79.5 of songs outside the DB, but it misidentifies (36.5) and breaks songs into pieces (31.8 found in one piece). CLEWS has the highest Trust of the alone columns (91.0); hashprint's is 62.9.
- **Alone, no public model places songs in time.** A 120 s or 150 s window smears each song into the talk around it, so Boundary score is negative (-86.6 to -100.0) and Time labelled correctly stays at 54.7 to 67.5. CLEWS is the only one that also flags songs outside the database (93.8); the other four flag none. Other CLEWS rules, Overall: (a) 23.9 at 120 s and 31.7 at 20 s; (c) 54.1 at 120 s and 57.2 at 20 s; (b) with 20 s windows 45.2 (against 44.4 at 120 s).
- **In the pipeline the columns barely separate the models.** Refine, Stage-2 and the singing head dominate the final ranges, so the native columns are the discriminative comparison. Against the shipped v0.7.2 ranges (rounded to 0.1 s):
  - CLEWS and CoverHunterC are identical to v0.7.2 on `3TCowdo4WN4` and differ in one range on `8Xlc9NOKjMY`: 5688.8-5950.2 Unknown Song then 5950.2-6139.8 Not Singing become 5688.8-5953.6 song `7d5c6bc3-df3a-46af-97c3-384c08fa3c88` then 5953.6-6139.8 Not Singing. Their final ranges are identical on both VODs although their segments differ.
  - CQTNet has the same `8Xlc9NOKjMY` difference. On `3TCowdo4WN4`, 5443.4-5551.4 Not Singing, 5551.4-5585.8 song `65f924a3-f2fd-4c4a-bf39-58d755ecec28`, 5585.8-5632.0 Not Singing become 5443.4-5550.6 Not Singing, 5550.6-5589.6 Unknown Song, 5589.6-5632.0 Not Singing.
  - DVINet+ and ByteCover2x have that same `3TCowdo4WN4` difference and are identical to v0.7.2 on `8Xlc9NOKjMY`.
  - That one `8Xlc9NOKjMY` range is 야화, which v0.7.2 misses, and is the whole 80.5 to 82.0 gap (Database songs found 94.4 to 100.0). DVINet+ and ByteCover2x miss it too and also lose the `3TCowdo4WN4` song that became Unknown Song: 78.6, Database songs found 88.2.

## Caveats

- No held-out set: thresholds were picked on the scored VODs.
- hashprint deviates from the paper (`artifacts/benchmarks/hashprint/paper/LiveSongID_TMM17.pdf`) in these ways:
  - A direct (Brown-style) CQT at sr 22050 and hop 272 (12.3 ms), so the 80-frame delta spans 0.99 s.
  - 129 CQT bins, so that pitch shifts are real shifts of the 121 bins the filters see.
  - Filters learned on the whole reference set (1,354 recordings) rather than per artist.
  - 6 s/3 s and 20 s/5 s windows rather than the paper's query clips.
  - Search in two stages, by my choice:
    - a B=3 pre-search in fp16, which keeps only offsets where the query lies fully inside the reference;
    - an exact fp32 rescoring of the top L=20 candidates per window at B=1.
    - L=20 was not tuned. A window whose true song is outside the top 20 of the pre-search keeps its B=3 fp16 distance.
  - Distance = 1 - agreement.
  - The paper's code at github `evhub/live-song-id` (no license) was read as a reference only; no code was copied.
- Re-MOVE deviations from setlist_id:
  - ffmpeg decode instead of librosa/resampy.
  - 120 s/30 s windows (the README example) as the main column. The code default is 180 s/30 s, reported in the footer.
  - crema-PCP is computed once per VOD and the head per window.
  - References are whole opus recordings.
- The hashprint GPU search times come from the LSRE run logs: one run, on a GPU shared with other work. They are not a measured benchmark.
- Not matched to the CLEWS reference setup: bpwr-10 (from the CLEWS README test command; the checkpoint config says bpwr-5), no 300 s maxlen on refs, cosine instead of nsqeuc in the in-pipeline variant, fast-lock 5 s windows repeat-padded to 20 s.
- A zero- or repeat-padded 5 s fast-lock window is a handicap for every model here.
- The CoverHunterC in-pipeline column equals the CLEWS one in every row (identical ranges on A1). This is plausible, because the tracker, singing head and refine are v0.7.2's and the tracker grid picked "v0.7.2 as is" for both, but it was not investigated further.
- Checkpoints were read with a restricted unpickler (allowed globals only, omegaconf classes and `typing.Any` stubbed, every `find_class` logged) and saved as weights-only state dicts (strict round trip checked).

## Reproduce

Score only, from the committed results (no GPU, no downloads):

```bash
uv run python benchmarks/same-db-baselines/run.py score
```

This prints the table in `results/score.txt`. The output of a run on an empty artifacts directory matches it.

Re-MOVE and hashprint (after `refs`; caches in `artifacts/benchmarks/same-db-baselines/models/{remove,hashprint}/`):

```bash
uv run --project benchmarks/remove python -I benchmarks/remove/remove.py fetch    # two h5 files, sha256-checked
uv run --project benchmarks/remove python -I benchmarks/remove/remove.py lsre     # tensorflow-cpu, resumable
uv run --project benchmarks/remove python -I benchmarks/remove/remove.py cost
uv run python -I benchmarks/hashprint/hashprint.py lsre                           # CUDA GPU, at most 4 GiB, resumable
uv run python -I benchmarks/hashprint/hashprint.py cost
uv run python benchmarks/same-db-baselines/run.py --model remove native
uv run python benchmarks/same-db-baselines/run.py --model hashprint native
```

Full rerun, for each model `M` in `clews cqtnet dvinetp coverhunterc bytecover2x`. It needs a CUDA GPU, the v0.6.0 release files in `artifacts/release/` and the dev VOD audio in `data/demo_vods/`.

```bash
C="uv run --project benchmarks/same-db-baselines python -I"
R=benchmarks/same-db-baselines/run.py
uv run python $R --model M fetch       # clews repo at its pinned commit and the checkpoint, sha256-checked
uv run python $R refs                  # DB arrangement -> opus file, by exact content hash
$C $R --model M convert                # checkpoint -> weights-only state dict
$C $R --model M embed                  # embeddings of refs, DB rows and VODs
uv run python $R --model M native      # the model alone, variants (a)/(b)/(c)
uv run python $R --model M pipeline    # the model's embeddings inside the v0.7.2 pipeline
$C $R --model M measure                # cost table row
uv run python $R freeze                # sizes.json, embed_stats.json, inputs.json into results/
```

Two environments: `convert`, `embed` and `measure` run in the uv project of this directory (python 3.11, torch 2.3.1+cu121, pinned by `uv.lock`; check with `uv lock --check --project benchmarks/same-db-baselines`). The other steps run in the repo env. Caches (checkpoints, embeddings) go to `artifacts/benchmarks/same-db-baselines/`, which is gitignored; override with `--artifacts` or `$LC_BENCH_ARTIFACTS`.

## Files

- `run.py`: all subcommands.
- `models.json`: Zenodo files, sha256, pinned clews commit, per-model geometry.
- `inputs.json`: input hashes and package versions of the run that produced `results/`.
- `results/`: 2.6 MB, committed. Per model: predicted ranges per VOD for every variant, picked thresholds, cost, sizes. `results/score.txt` is the scored table.
