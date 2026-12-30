# same-db-baselines

Seven public baselines run against live-caught v0.7.2 under one reference DB and one scorer: five version-matching models (CLEWS, CQTNet, DVINet+, CoverHunterC, ByteCover2x) and two setlist and live-song identification methods, Re-MOVE (Yesiler et al., `furkanyesiler/setlist_id`) and hashprint (Tsai, Prätzlich and Müller, IEEE TMM 2017). CLEWS is the strongest public setlist-identification model on the ASID benchmark (Nowon 2026 eval: DAP 0.903 / DLP 0.689). ASID itself is unavailable (`docs/prior-work.md` A4), so the models are run under our own conditions instead.

Result, mean over the three recordings of LiveSingRangeEval 1.0.1: alone under the ASID two-threshold rule, no public baseline scores above 24.0 Overall (CLEWS), against 63.3 for v0.7.2 and 66.3 for v0.8.0-pre.2. Placed inside v0.7.2's pipeline, CLEWS, CQTNet, DVINet+ and ByteCover2x score 64.9 to 66.5, all above v0.7.2, and CoverHunterC scores 39.2. Re-MOVE and hashprint are scored alone only.

Every column was scored again on 2026-12-30, when LiveSingRangeEval 1.0.1 added the test recording `y6AVt4Q3aCg`. The thresholds of every baseline were picked again on the 1.0.1 labels of the two dev recordings.

## Conditions

- **DB**: `live_caught_music_db_v0.6.0` (912 songs, 1,376 arrangements). The v0.8.0-pre.2 column searches its own release DB instead (910 songs, 1,327 arrangements), so it differs from the other columns in DB as well as model. Reference audio is decoded from the same `data/opus` ranges for every model.
- **VODs**: the three recordings of LiveSingRangeEval 1.0.1: dev recordings A1 `3TCowdo4WN4` and A2 `8Xlc9NOKjMY`, and test recording `y6AVt4Q3aCg`. Every number is the mean over the three.
- **Scorer**: the LiveSingRangeEval scorer, `scripts/score_site_eval.py`. The ranges of our two columns are the released ones, `eval/releases/v0.7.0.json` (v0.7.0 to v0.7.2 give the same ranges) and `eval/releases/v0.8.0-pre.2.json`. The pipeline columns use v0.7.2's pipeline, so v0.7.2 is their reference.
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

Thresholds of every variant are picked on A1+A2 by "Time labelled correctly", as v0.7.2's were. `y6AVt4Q3aCg` is only scored.

## Results

Rows are the 8 LiveSingRangeEval rows, in percent. "Alone" is rule (b). `results/score.txt` holds every column, including (a), (c) and the no-fast pipeline variant.

| Row | v0.7.2 | v0.8.0-pre.2 | CLEWS alone | CLEWS in pipeline | CQTNet alone | CQTNet in pipeline | CoverHunterC alone | CoverHunterC in pipeline | DVINet+ alone | DVINet+ in pipeline | ByteCover2x alone | ByteCover2x in pipeline | Re-MOVE alone | hashprint alone |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Overall | 63.3 | 66.3 | 24.0 | 64.9 | 4.0 | 65.9 | -28.3 | 39.2 | 12.0 | 66.5 | 13.1 | 65.4 | 14.1 | 9.1 |
| Time labelled correctly | 88.1 | 88.0 | 64.9 | 90.3 | 61.0 | 91.0 | 47.7 | 85.1 | 64.2 | 91.7 | 62.4 | 91.5 | 68.3 | 68.7 |
| Database songs found | 78.1 | 80.8 | 87.8 | 82.8 | 72.8 | 76.6 | 46.8 | 71.0 | 80.7 | 81.8 | 80.0 | 77.7 | 73.5 | 65.4 |
| Songs outside the database flagged | 82.7 | 95.2 | 87.5 | 82.7 | 0.0 | 82.7 | 0.0 | 82.7 | 0.0 | 82.7 | 0.0 | 82.7 | 17.9 | 69.6 |
| No misidentification | 100.0 | 100.0 | -24.3 | 100.0 | 78.0 | 100.0 | -659.3 | -729.0 | 86.7 | 100.0 | 52.0 | 100.0 | 56.3 | -202.0 |
| No false alarm | 42.6 | 33.9 | 45.8 | 44.3 | -58.1 | 67.2 | -236.2 | 38.0 | -7.4 | 59.9 | 54.8 | 61.9 | -2.7 | -46.8 |
| Boundary score | 17.2 | 20.3 | -98.1 | 16.2 | -90.8 | 17.5 | -100.0 | 13.0 | -90.5 | 17.4 | -95.7 | 16.2 | -85.6 | -16.3 |
| Songs found in one piece | 79.6 | 85.6 | 89.3 | 83.1 | 45.3 | 79.3 | 29.0 | 73.1 | 48.6 | 82.3 | 48.3 | 80.1 | 56.8 | 30.1 |
| Trust (mean of the Trust rows; the site compares the alone columns on this, since those models do not detect song boundaries) | 78.3 | 79.6 | 52.3 | 80.0 | 30.7 | 83.5 | -21.1 | 35.4 | 44.8 | 83.2 | 49.9 | 82.8 | 42.6 | 11.4 |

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

- **Alone, long windows do not place songs in time.** A 120 s or 150 s window smears each song into the talk around it: Boundary score is -85.6 to -100.0 for the five version-matching models and Re-MOVE, and Time labelled correctly is 47.7 to 68.3. CLEWS flags 87.5 of the songs outside the database and Re-MOVE 17.9; the other four flag none.
- **hashprint fails the other way.** Its 6 s windows place boundaries better than any other alone column (-16.3) and flag 69.6 of the songs outside the database, but it names wrong songs (No misidentification -202.0) and breaks songs into pieces (30.1 found in one piece).
- **Trust of the alone columns**: CLEWS 52.3, ByteCover2x 49.9, DVINet+ 44.8, Re-MOVE 42.6, CQTNet 30.7, hashprint 11.4, CoverHunterC -21.1, against 79.6 for v0.8.0-pre.2. On the test recording alone Re-MOVE is higher than v0.8.0-pre.2, 47.7 against 42.5.
- **Other rules can score higher Overall than (b).** Rule (c), which borrows our singing head, takes CLEWS to 41.2 and hashprint with 20 s windows to 41.7. CoverHunterC with 20 s windows shows 50.0 because it names almost nothing (1.0 of the database songs found), which leaves its Boundary score undefined.
- **In the pipeline, the dev recordings barely separate the models.** Against v0.7.2's ranges:
  - CLEWS and DVINet+ are identical on `3TCowdo4WN4`. CQTNet and ByteCover2x turn the song at 5551.4-5585.8 s (`65f924a3-f2fd-4c4a-bf39-58d755ecec28`) into Unknown Song.
  - All five name 야화 (`7d5c6bc3-df3a-46af-97c3-384c08fa3c88`) at 5688.8-5953.6 s of `8Xlc9NOKjMY`, which v0.7.2 leaves as Unknown Song. For CLEWS, CQTNet, DVINet+ and ByteCover2x that is the only difference on this recording.
  - CoverHunterC also names a song at 3544.4-3574.2 s of `3TCowdo4WN4`, where none is sung, and loses the song at 4172.0-4409.8 s of `8Xlc9NOKjMY`.
- **The test recording is hard for every column.** In the pipeline the five models find 24.2 to 48.5 of its database songs, v0.7.2 45.5 and v0.8.0-pre.2 42.4. Songs are named over long stretches labelled Not Singing (878 s for v0.8.0-pre.2, 743 s of it in the first 25 minutes); the two near the end, 135 s, are recordings of the streamer's own covers. No false alarm is -72.1 for v0.7.2, -98.3 for v0.8.0-pre.2 and -69.7 to 1.5 for the five models. CoverHunterC's No misidentification is -2387.0 on it, which is what takes its mean to 39.2.

## Caveats

- Two of the three recordings are the ones the thresholds were picked on. Only `y6AVt4Q3aCg` is held out.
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

Full rerun, for each model `M` in `clews cqtnet dvinetp coverhunterc bytecover2x`. It needs a CUDA GPU, the v0.6.0 release files in `artifacts/release/` and the audio of the three recordings in `data/demo_vods/`.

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
- `results/`: committed. Per model: predicted ranges per VOD for every variant, picked thresholds, cost, sizes. `results/score.txt` is the scored table.
