# Next encoder: training plan

Source: training guide written by Gemini 4 Neon (T3 provider `antigravity`, `thought_level` xhigh) on 2026-12-21, at the user's request ("Gemini Neon한테 pre-training 가이드도 받고 Neon이 너를 감시하며 작업하는 게 나을 수도"). Main checked the repo claims listed under "Verification"; claims not listed there are Neon's and unverified. Every latency, VRAM and score target below is Neon's estimate until a gate measures it.

Goal: raise Covers80 MAP (cross-arrangement cover ID, eval-only) from 0.330 and raise recall on unaccompanied singing, keeping CPU real-time inside the 2 s hop and no LiveSingRangeEval regression (Trust 96.7, Overall 80.5 on dev A1/A2).

## Why v0.6.0 is weak on covers and a cappella

1. Training pairs are Original↔karaoke MR, so the vocal melody never carries the positive signal. On top of that a wrong-song donor is overlaid in the vocal band at p=0.4 (`artifacts/cycle3/train.py:91`, `scripts/train_db_only.py:501-510`), which teaches the encoder to ignore vocals.
2. The stem is `Conv2d(1, 32, (7,5))` on 24 bins/octave, 3.5 semitones wide (`src/live_caught/models.py:272`), and `AttentiveStatsPool` is order-invariant over the 25 output frames.
3. `ShingleContrastiveLoss` (`src/live_caught/train.py:10-44`) needs time-aligned pairs, so unaligned covers cannot be used.

## Architecture: `CQTResNetCover(48)`

- Frontend and contract stay fixed: log-CQT `[N,1,144,200]`, 8 s window, 2 s hop, 128-d L2 embedding (DB size, PQ16 in `httpdb.py` and `vectordb.py` unchanged).
- Stem `Conv2d(1, 48, (25,5), s=2)`: one octave at layer 1, as CLEWS and CQTNet do.
- Backbone: 7 `BasicBlock2D` `[1,2,2,2]`, channels `[48,96,192,288]`, pure BatchNorm (IBN collapsed talk AUROC 0.97→0.53, `docs/experiments.md:36`), `conv2` time dilation `(1,2)` in stages 2-4.
- Per-channel `FreqGeMPool(288)`, then a 1-D temporal neck: 2 bottleneck dilated Conv1d blocks on `(B,288,25)`.
- `AttentiveStatsPool(288,72)` → BN1d(576) → `Linear(576,128,bias=False)` → L2. Expose `forward_features()` (576-d) for the singing head.
- Size: 4.81M params, 2,042M MACs (2.75× v0.6.0). Neon estimates 23-26 ms QUInt8 single-thread per window. Fallback `CQTResNetCover-M` `[1,2,2,1]`: 3.32M params.
- Wiring: `scripts/export_onnx.py`, `src/live_caught/dbbuild.py`, `scripts/build_demo_timelines_fast.py` dispatch on arch and `base_c`; `scripts/train_singing_head.py:197` hardcodes `in_dim=384`.

## Data

- Covers (`data/covers/`, collected by `scripts/collect_covers.py`): align each cover to its Original with `align_song_pair_zeromean` (`scripts/train_db_only.py:116-205`). `peak_z ≥ 4.5` (sung over the same MR) feeds the aligned branch. `peak_z < 4.5` (band, instrumental, key or tempo changed) feeds the unaligned branch at 2× weight.
- Unaccompanied views. Decision 2026-12-22: the user accepts a non-commercial release, so DeFormer (CC-BY-NC 4.0) vocals of non-eval Originals and covers may be training data; a model trained on them ships under a non-commercial license. The DSP views below become the supplement:
  1. Aligned Original−MR soft Wiener mask in CQT power domain (invert `log1p(100·P)`), per-bin gain match on bins 0..48, randomized α∈[1.0,1.8], β∈[1,2], γ∈[0.5,1.2], band ramp over bins 24..34, HPSS transient suppression. Quality gate: skip first/last 30 s; keep an anchor only if residual power ratio in bins 36..96 ≥ 0.25 and ≥ 40% of frames are tonal.
  2. Stereo mid-side center extraction on Originals and sung covers, plus bass dropout and harmonic peak sparsification.
  3. Fill attenuated bass bins with `neg_noise` at −30..−12 dB, never exact zeros. Augment with ±6 st pitch, ±25 cent detune, ±15% tempo, mic bandpass, light reverb.
  4. Donor overlay: p 0.40→0.20 on MR pairs, 0 on unaccompanied and cover views.
- Open-set negatives (48 per step): `neg_ko`, `neg_speech`, LibriSpeech dev-clean, `neg_bgm`, speech+bgm, `neg_noise`, plus reverberated speech.

## Losses and stages

- Unaligned positive: CLEWS segment-level best-pair `bpwr-3` (6 interior shingles per version, 3 best pairs matched without replacement). Cross-work negatives reduce with `min`. Same-work pairs are masked out of negatives: treating same-song offsets as negatives crashed Top-1 93.3%→66.7% (`docs/experiments.md:31`). Clique-level mean-pool is a control only, since it destroys offset specificity that Stage-1 diagonal voting needs.
- Stage 0 (only once SHS100K-TRAIN subset exists): segment InfoNCE, τ=0.07, 6-8k steps.
- Stage 1 warmup, 2,500 steps: symmetric InfoNCE over 192 pairs + 48 negatives. Mix: 35% Original↔MR and aligned covers, 30% unaccompanied view↔Original, 15% official live↔Original (`pairs_live.json`), 20% self-supervised single tracks.
- Stage 2 joint, 4,000 steps: `L = L_seg-unaligned + 0.5·L_aligned + 0.5·L_unacc`. 32 cliques × 2 versions × 6 shingles, 64 aligned pairs (20% at 5 s windows for `--fast-lock`), 64 unaccompanied pairs. AdamW wd 1e-2, cosine 3e-4→1e-5, bf16. No distillation from `dvi-clews` (its training set was not checked for Covers80 compositions).
- Stage 3: retrain `SingingHead` on the frozen backbone. Positives add sung covers and unaccompanied views. Negatives add `instrumental` covers as hard negatives.
- Memory: uint8 CQT banks as `np.memmap` on disk (v0.6.0 training reserved 8.4 GB VRAM by loading banks onto the GPU, `artifacts/cycle3/neg.log:3`), GradCache with micro-batch 128, VRAM cap ≈3.7 GiB, 4 loader workers under `nice -n 19 taskset -c 12-23`.

## Leakage rules

One frozen `eval_exclusions.json`, asserted at startup by every training script:

- Seed: every label in `ranges` and `setlist` of `eval/live_sing_range/*.json`, `artifacts/cycle2/gt2/*.json`, `artifacts/cycle3/gt3/*.json`, plus `discover_eval_song_ids` (`scripts/train_db_only.py:213`).
- Closure: undirected transitive closure over `catalog/merges.jsonl`, `catalog/relations.jsonl`, `catalog/dupe_candidates.jsonl` and shared source keys.
- Covers: drop videos from eval streamers' channels. Never read `data/demo_vods/`, `artifacts/benchmarks/covers80/` or DeFormer stems of eval VODs.
- Checkpoints are picked on a work-disjoint internal validation set, never Covers80. Thresholds are tuned on dev only. The test VODs (`y6AVt4Q3aCg`, `qeb-JSvRrsU`) are scored once, after freeze.
- SHS100K: TRAIN split only. Drop whole cliques whose title matches a Covers80 or excluded LSRE song (`token_set_ratio ≥ 85`, manual check of borderline matches).

## Gates, in order

| Gate | Test | Pass |
|---|---|---|
| 0 | leakage audit, ONNX latency, 20-step VRAM dry run, v0.6.0 on the DeFormer vocals-only dev slice (`B_unacc`), Wiener anchor yield | 0 leaks; QUInt8 ≤ 35 ms; PT-vs-QUInt8 min cos ≥ 0.999; VRAM ≤ 3.8 GiB; RSS < 6 GiB; ≥ 10,000 anchors over ≥ 250 works |
| 1 | `CQTResNetCover(48)` vs v0.6.0 arch, Stage 1 recipe, 1,500 steps | 17-VOD 24 s top-5 ≥ 0.750, AUROC vs not-singing ≥ 0.920; vocals-only top-5 ≥ max(0.25, B_unacc+0.15). Kill if vocals-only gains < 15 pp: debug masking first |
| 2 | unaligned loss: `bpwr-3` InfoNCE vs CLEWS decoupled vs mean-pool control, 2,000 steps each | Covers80 meanpool MAP ≥ 0.50, maxcos ≥ 0.40; 17-VOD top-5 ≥ 0.750; coarse-offset hit drop ≤ 2 pp. Kill if no arm reaches 0.45: audit cover labels |
| 3 | optional: Conformer-lite neck, ByteCover3 sub-centers, 3.32M vs 4.81M, late IBN | keep each only on its stated MAP gain without AUROC loss |
| 4 | full Stage 1→2→3, DB rebuild, ONNX, dev eval | LSRE Overall ≥ 80.5, Trust ≥ 96.0, DB songs found ≥ 94.4 (82.4 / 97.5 / 100 before the 야화 label correction), no misid 100, no false alarm ≥ 98; vocals-only top-5 ≥ max(0.45, B_unacc+0.25); Covers80 meanpool ≥ 0.58 |
| 5 | with SHS100K: Stage 0→2→3, then the one-shot test VODs | Gate 4 plus Covers80 meanpool ≥ 0.75 |

## Risks to watch

1. Stage 2 and `refine.py` weight vocal-free bass at 0.45 (`src/live_caught/signals.py`, `src/live_caught/refine.py`). On a cappella, Stage 1 may rank the right song first while Stage 2 `peak_z` stays low, so ranges fall back to Unknown Song. Sign: vocals-only Stage-1 top-5 ≥ 0.45 but DB songs found < 25%. The fix lives in Stage 2, not the encoder.
2. Unaligned cover loss can flatten within-song offsets and raise false locks. One false lock on `8Xlc9NOKjMY` cost CLEWS No false alarm 100→29.7. Sign: same-track shingles > 30 s apart reach mean cosine > 0.60, or AUROC vs not-singing < 0.91.
3. Synthetic Original−MR vocals may teach masking artifacts. Sign: synthetic val top-1 > 0.75 while DeFormer vocals-only top-5 < 0.25.

## Verification (main, 2026-12-21)

- Confirmed: donor overlay p=0.4 at `artifacts/cycle3/train.py:91` and `scripts/train_db_only.py:502`; stem `(7,5)` at `src/live_caught/models.py:272`; `base_c=48` val top-1 0.894 (`artifacts/cycle3/wide.log`) vs 0.856 (`neg.log`); 8.4 GB reserved (`neg.log:3`); `data/cqt_bank/pairs.json` lists 393 works.
- Refuted: "collect_covers.py misses `setlist` entries". Every setlist label in `eval/live_sing_range/*.json` also appears in `ranges` (0 setlist-only labels).
- Confirmed leak: `scripts/collect_covers.py:95-119` reads only `eval/live_sing_range`. `gt2`/`gt3` add 5 labels, and the catalog-link closure adds 20 more works. 10 rows of `data/covers/accepted.jsonl` (840 rows at check time) belong to 2 closure works, `1011a074-b00c-4642-adab-edeb110b9410` (Villain) and `1d7a8ace-576f-4ed8-9ec6-61adf3cfb08d`. They must be dropped before training.
- Unverified: stereo channel count of cover audio (none downloaded at check time), all latency and VRAM estimates, the 42,831-anchor count.

## Status and resume (2026-12-27 15:50 KST)

Nothing below is committed; the whole working tree (benchmark reorganisation, `CQTResNetCover`, `scripts/collect_covers.py`, `scripts/eval_exclusions.py`, `eval/training_exclusions.json`, this doc) is uncommitted on `main`.

- Covers search: done. `data/covers/accepted.jsonl` has 3,529 rows; 0 of their `work_id`s are in `eval/training_exclusions.json`.
- Covers download: done. 3,527 of 3,529 files over 755 works in `data/covers/audio/`, matching `data/covers/manifest.jsonl`; `assert_clean` passed. The other 2 (`vQTx0i6iNVc`, `L4rJPHUCu_4`) are age-restricted and need a YouTube login.
- A cappella covers: done. Search 766/766 works; 2,515 of 2,516 files in `data/covers_acappella/audio/`, equal to `manifest.jsonl`. `Xuujrwr919A` is age-restricted. Verified against the songs on 2026-12-27; see "A cappella verification" below.
- DeFormer training vocals: done. 713/713 clips of 60 s in `data/vocals_deformer/`, equal to `manifest.jsonl`, 0 failed (`scripts/separate_training_vocals.py`).
- No job is running. Progress page, if wanted again: `systemd-run --user --unit=lc-progress "--setenv=PATH=$PATH" "--working-directory=$PWD" python3 "$PWD/artifacts/covers-logs/progress.py"`, then http://localhost:8790. `artifacts/covers-logs/stop_clean.py` stops the units and removes half-written files.
- Gate 1 banks and trainer exist (`scripts/gate1_bank.py`, `scripts/gate1_train.py`); runs and scores are in "Gate 1 runs". Machine limits: at most 12 threads (`taskset -c 12-23`), nice 19, under 8 GiB RSS, because the machine also runs a Minecraft server.
- DeFormer a cappella slice: one block (A1 1700–2000 s) validated; results in `benchmarks/acappella-sep/README.md`. The full A1+A2 run (203 min of audio at about 49 s per audio minute, about 2.8 h of GPU) waits for the user's go; when given, run `run.py separate` then `timelines --kind vocals` then `score` as systemd unit `lc-deformer-acappella`.
- Gate 0, 20-step GradCache VRAM dry run: **passed** (2026-12-27, `scripts/cover_vram_dry_run.py`). Stage 2 batch of 688 shingles: micro-batch 128 peaks at 1.53 GiB allocated / 2.70 GiB reserved, 0.84 s/step; micro-batch 64 at 0.81 / 1.36 GiB, 0.73 s/step. The input was random, so data loading and augmentation time are not included. Still open: `B_unacc` on the full A1+A2 vocals slice. The one-block result shows v0.6.0 Stage-1 top-5 = 0/123 on vocals, so Risk 1 is not the cause there.
- Gate 1+ training is a heavy GPU job: raise it with its cost before starting. Neon review of the plan and the results, and the SHS100K subset, come later.
- Wiener anchor yield (`scripts/unaccompanied_yield.py`, measured 2026-12-22 on `data/cqt_bank/pairs.json`; it uses Original+MR pairs and needs no covers): **not passed**. 233 non-eval Original+MR pairs in 221 works give 19,969 of 20,055 anchors past the planned gate, but 221 works < 250. The gate also does not discriminate: 20,046 anchors pass with the MR deliberately shifted by 3.7 s. Median share of the original's bass power (bins 0..35) left after masking, at the midpoint mask settings: 0.11 for `karaoke` sources (15 works), 0.35 for TJ and 0.36 for KY, against about 0.65 when shifted. So TJ/KY backing is only partly removed. Adding a bass-left ≤ 0.3 condition (a provisional threshold) keeps 7,449 anchors in 207 works.
- DeFormer vs Original−MR pilot (2026-12-22, `artifacts/benchmarks/acappella-sep/pilot_compare.py`, log `logs/pilot.log` beside it): same 40 s of 12 non-eval songs, 4 per MR kind. Median share of the original's bass power left: 0.235 by subtraction, 0.016 by DeFormer. Vocal-band power kept: 0.66 vs 0.57, which does not separate lost vocals from removed backing. Whether training on these vocals improves recognition is untested.
- New bias to handle: with DeFormer in both training and the A1/A2 vocals slice, a gain there can come from learning DeFormer's artifacts. Confirm any gain on real unaccompanied recordings or on a slice made by a different separator before claiming it.
- Every training loader must drop the works of `frozen_exclusions()` (VOD evaluation works plus the a cappella test works, 269 in total). After that `data/covers` keeps 3,278 of 3,527 files over 704 works, `data/vocals_deformer` 663 of 713 clips. `assert_clean` fails on the unfiltered manifests by design.

## A cappella verification (2026-12-27)

`scripts/verify_acappella.py` (`features`, `match`, `verdict`) gives each of the 2,515 files a row in `data/covers_acappella/verdicts.jsonl`. The encoder cannot do this check, since it does not recognise vocals.

- **Song match:** 24-bin melody chroma at 5 fps, Qmax alignment against the work's DeFormer vocals and its Original, scored as a z against 100 random other works. A file passes at z ≥ 4.5 with no other work above it. A deliberately wrong song reached 4.5 in 0 of 2,342 tries (3.5 in 9, 3.0 in 24).
- **Result:** 1,538 files over 509 works kept. Dropped: 794 song not confirmed, 169 without a reference, 8 from eval streamers, 6 instrumental. "Not confirmed" includes real covers that are short or off pitch.
- **Training split:** solo 357 files / 223 works, arranged 797 / 346, the Original's own extracted vocal 165 / 114. Channels that appear in the test set are left out. Works held out for evaluation are marked `drop`. Solo against arranged is decided by one-pitch energy share ≥ 0.7 and 30-75 Hz share < 0.01; the cuts are provisional and no one has listened to the files.
- **Test set:** `eval/acappella_test.json`, 84 solo recordings of 50 works, drawn by hash before any encoder was scored on it. Nine files were removed by title first (choirs, overdubs, possible separated vocals). It leans toward singers who hold the melody, because the matcher chose the candidates.
- **Baseline:** v0.6.0 encoder, Stage-1 top-5 on 24 s windows: 2.7% (95% interval 0.1 to 5.9) on this set against 83.7% on accompanied covers of the same works ([benchmarks/acappella-real](../benchmarks/acappella-real/README.md)).

## Gate 1 after the review (2026-12-27)

Neon reviewed the plan against the data: [gate1-review.md](gate1-review.md). Its "Revised Gate 1 Specification" replaces the Gate 1 row above. Main checked these findings and they hold:

- `scripts/cover_vram_dry_run.py` splits the batch in order, so one micro-batch holds only negatives, and BatchNorm statistics also update in the pass without gradients. The trainer must give every micro-batch the same mix and freeze those statistics in the first pass. The measured memory stays valid.
- `data/covers` holds wrong songs from title search: 비 by 폴킴 with 비(悲) by 김정민, 마음 with 마음짓기, two songs named Villain, two named 虹. The plan gave such files double weight. Gate 1 does not use `data/covers`; Gate 2 needs the melody check on it first.
- `data/vocals_deformer`: 13 of 663 usable clips have `vocal_share` < 0.10 and are left out.
- The test set shared 17 channels with training, and six files rejected as not solo were still labelled solo for training. Fixed in `scripts/verify_acappella.py`; the test set did not change.
- The earlier 48-channel encoder scored higher on synthetic validation but no better on the 17 VODs (top-5 0.7557 against 0.7563), so the small encoder runs first as the control.

Dropped from the plan: Wiener anchors, stereo centre extraction, 5 s windows in Stage 2, late IBN, learning rate 3e-4 from scratch, and `B_unacc` as a Gate 1 condition. The full A1+A2 vocal separation moves to Gate 4.

Order and cost, estimated from measured step times: arm A `CQTResNetPrecision(32)`, 800 steps and evaluation, about 6 GPU minutes. If it passes the step-800 check, arm B `CQTResNetCover(48)`, about 12 more. Both to 1,500 steps: about 28 GPU minutes in total. GPU memory at most 3.8 GiB.

## Gate 1 runs (2026-12-27)

The first version of the bank and the trainer was corrected before any run. Each fault below would have trained on wrong pairs or stopped the run:

- Anchors of solo and arranged covers had the Original time multiplied by 5 twice, and anchors of extracted vocals had the lag with the wrong sign.
- The two sides of a pair drew their anchors separately, so they came from different parts of the song.
- 217 of 713 separated clips used another upload of the song as reference; `start_s` is only valid in the upload the clip came from.
- Real unaccompanied covers skipped the tempo and low-band augmentation, and LibriSpeech windows were transposed.
- The pass without gradients normalised with running statistics and the second pass with batch statistics, so the cached gradients did not fit.

Check of the pairs: best-transposition chroma similarity of the 8 s windows, mean over up to 3 anchors per file. At the anchors it is 0.63 for extracted vocals, 0.40 to 0.44 for solo and arranged, 0.72 for separated clips; at random positions of the same song 0.13 to 0.14. Before the correction the anchors scored 0.13, the same as random.

Not done from the specification: the 10% internal validation works are trained on, since no checkpoint is picked by them.

Results, one seed each, `CQTResNetPrecision(32)` from scratch, 1,500 steps unless noted. "Unaccompanied" and "accompanied" are top-5 on 24 s windows over the same held-out works, in percent with 95% intervals. The 17-VOD columns come from `artifacts/cycle3/recall.py` (24 s). Covers80 is MAP over 160 queries with meanpool.

| Run | Unaccompanied | Accompanied | 17-VOD top-5 | AUROC singing vs not | Covers80 |
|---|---|---|---|---|---|
| v0.6.0 encoder (`neg.pt`) | 2.7 (0.1-5.9) | 83.7 (76.1-90.4) | 0.757 | 0.932 | 0.330 |
| A, step 800 | 39.3 (31.1-47.7) | 81.3 (74.4-87.4) | 0.683 | 0.750 | 0.225 |
| A, step 1,500 | 50.0 (41.3-58.8) | 85.7 (79.0-91.4) | 0.739 | 0.833 | 0.236 |
| Control without vocal pairs (`--vocals none`) | 0.9 (0.1-2.0) | 83.5 (75.6-90.4) | 0.743 | 0.902 | 0.286 |
| A with 80 negatives instead of 48 | 48.3 (39.7-57.1) | 86.1 (79.6-91.7) | 0.740 | 0.798 | 0.215 |
| A with half the vocal pairs (`--vocals half`) | 16.4 (10.1-23.4) | 84.0 (76.7-90.6) | 0.734 | 0.853 | 0.265 |
| Pass at step 1,500 | 20, low end over 10 | 70 | 0.720 | 0.910 | 0.360 |

- **Verdict: arm A does not pass.** It passes unaccompanied, accompanied, 17-VOD top-5 and the real/DeFormer ratio (0.466 against 0.35). It fails AUROC and Covers80. At step 800 it was already under both kill numbers; it ran on to 1,500 steps as a diagnosis, inside the stated GPU budget. Arm B was not started.
- **The vocal pairs cause the gain** in unaccompanied singing: 50.0 with them, 0.9 without. They also cost about 0.07 AUROC and 0.05 Covers80 MAP.
- **The control fails the same two numbers**, so 1,500 steps from scratch may not reach them with any mix. The v0.6.0 encoder trained longer.
- **More negatives did not restore the AUROC** (0.798 against 0.833).
- **Halving the vocal pairs is a poor trade:** unaccompanied falls from 50.0 to 16.4 while AUROC only rises from 0.833 to 0.853.
- `recall.py` needs `gpu_stage1.py`, removed from `src/` in b7fdd9f; a copy from the commit before sits beside the script. It gives `neg.pt` 0.7565 / 0.932, as logged before.

## Accompanied cover verification (2026-12-27)

`scripts/verify_covers.py` applies the melody check to the 3,278 non-evaluation files of `data/covers`. With z at least 4.5 against the vocals or the Original and no other work above it, 2,712 files over 648 works pass. 208 files have no reference. A deliberately wrong song reached 4.5 in 3 of 3,070 tries against the Original and 0 of 3,060 against the vocals. No one has listened to the files. Rejected files include real covers, so the pass list is for precision.

## Can a network recognise covers whatever the instruments are (2026-12-27)

Probe with the public cover model CLEWS (`dvi-clews`, trained on DiscogsVI) on our own covers. 150 melody-verified covers of 150 random works (seed 0), 81 files of the unaccompanied test set and the five covers of 変わらないもの, against the songs of the release DB. Top-1 / top-5 percent, mean over files. Ours reads 24 s, CLEWS 20 s. The Gate 1 model is matched to `data/cqt_bank/db.npy`, the other two to the release DB.

| Files | v0.6.0 encoder | Gate 1 A, step 1,500 | CLEWS |
|---|---|---|---|
| 150 covers | 58.1 / 63.9 | 59.6 / 65.9 | 92.6 / 96.6 |
| The 55 of them where v0.6.0 has top-1 under 20 | 2.8 / 10.8 | 15.3 / 24.0 | 86.3 / 93.3 |
| 81 unaccompanied | 1.4 / 2.7 | 42.6 / 54.6 | 42.8 / 58.9 |
| 変わらないもの, guitar `cHjwtac6ztk` | 0 / 2 | 66 / 80 | 91 / 99 |
| 変わらないもの, piano `PKeh84JX5RQ` | 1 / 11 | 17 / 26 | 84 / 91 |

- CLEWS reads a plain CQT like ours, so the input is not what hides the song. It learned from covers; ours learned from Original and karaoke pairs.
- **Songs outside the DB**, simulated by removing the sung work. With a threshold that wrongly names 5% of windows, CLEWS still names the right song in 78.8% of the cover windows, and in 66.2% at 1%. For unaccompanied singing it is 22.0% and 11.9%: the ranking is good, the distance alone does not decide. Talk and game sound were not tested.
- **Cost:** 196.8M parameters (about 750 MiB in FP32), 1.9 GiB peak RSS, 688 ms on one CPU thread and 260 ms on four per 20 s window (median of 10).
- **In our pipeline it is one song better.** In our encoder's place, LiveSingRangeEval Overall is 82.0 against 80.5 (`benchmarks/same-db-baselines`). It is too large to ship: 196.8M params, 687 ms per 20 s window on one CPU thread.
- Limits: the covers were chosen by a melody check, so covers that check rejects are missing. The licence of the weights on Zenodo was not confirmed. CLEWS may have seen some of these songs in training.

Scripts and per-file scores: `artifacts/cover-probe/` (local).

### Encoder B, first run (2026-12-27)

`CQTResNetCover(32, (1,2,2,1))`, 1.50M params, 1,500 steps, half contrastive loss and half CLEWS relation loss, `scripts/gate1_train.py --arm cover32 --vocals covers --distil .5`. The dev works of `covers_split.json` are out of every training pool. Aligned cover pairs that CLEWS puts further apart than 1.5 (6.7% of the anchors) are dropped as wrong alignments.

Numbers fixed before the run, on the 100 dev covers (one per work; "hard" is the 38 that v0.6.0 finds under 20% of the time):

| | Pass | Stop | v0.6.0 |
| --- | --- | --- | --- |
| Covers80 p160 meanpool MAP | ≥ 0.48 | < 0.40 | 0.330 |
| dev covers top-1, 8 s | ≥ 65% | | 47.1% |
| hard covers top-1, 8 s | ≥ 40% | < 25% | 1.9% |
| unaccompanied top-5, 24 s | ≥ 45% | | |
| real / DeFormer ratio | ≥ 0.35 | | |
| with v0.6.0 (weight 0.35): 17-VOD 24 s top-5 | ≥ 0.755 | | 0.756 |
| with v0.6.0 (weight 0.35): AUROC singing vs not | ≥ 0.925 | < 0.910 | |

Checked before training: v0.6.0 and CLEWS joined in one vector (weight 0.35) and put through the v0.7.2 pipeline change one range on A1+A2, 야화 at 5688 s of `8Xlc9NOKjMY`. The label file called it "Unknown Song", but its own setlist matches it to a DB song and the audio aligns with that song at 21.4, against at most 6.1 for 100 other songs. The label was corrected on 2026-12-27 after a listen. v0.7.2 now scores 80.5 and the joined vector 82.0; on the old label they scored 82.4 and 73.5.

Results of `artifacts/gate1/B1_step1500.pt` (local), all against the fixed numbers above. "Joined" is one vector, v0.6.0 at 0.65 and B at 0.35.

| | v0.6.0 | B alone | Joined | Against the fixed numbers |
| --- | --- | --- | --- | --- |
| Covers80 p160 meanpool MAP | 0.330 | 0.317 | 0.337 | B under the stop line |
| dev covers top-1, 8 s | 47.1 | 50.3 | 53.7 | B fails |
| dev covers top-1, 24 s | 56.4 | 70.5 | 61.5 | |
| hard covers top-1, 8 s | 1.9 | 23.7 | 4.6 | B under the stop line |
| hard covers top-1, 24 s | 2.8 | 44.8 | 8.5 | |
| unaccompanied top-5, 24 s | 2.7 | 67.0 | 5.9 | B passes |
| real / DeFormer ratio | | 0.723 | 0.724 | B passes |
| 17-VOD 24 s top-5 | 0.756 | 0.763 | 0.779 | Joined passes |
| 17-VOD AUROC singing vs not, 24 s | 0.932 | 0.940 | 0.951 | Joined passes |

B learned unaccompanied singing and hard covers. It did not improve Covers80, and why is unknown. At weight 0.35 the joined vector loses nearly all of what B adds on unaccompanied singing and hard covers; the weight is the reason, see the next section.

#### Joining the scores instead of the vectors, and evidence over the whole song (2026-12-27)

Each song's score at a step is its best similarity anywhere in the song, normalised over all songs. The scores of A (v0.6.0) and B are added and averaged over the last steps. "Accepted" also needs the margin over the second song to pass a threshold that wrongly names 5% of the Not Singing and Unknown Song steps of the 17 VODs. Raw cosine, no Stage 2, so these are not LiveSingRangeEval numbers. `artifacts/cover-probe/fuse.py` (local). Percent, top-1 / accepted.

| | 17 VODs | Unaccompanied | Accompanied covers |
| --- | --- | --- | --- |
| A, 1 step | 62.3 / 42.1 | 0.6 / 0.0 | 69.1 / 46.0 |
| A, 9 steps | 67.9 / 51.7 | 1.1 / 0.0 | 78.4 / 57.3 |
| A, 30 steps | 66.2 / 47.6 | 1.9 / 0.0 | 83.5 / 59.9 |
| B, 9 steps | 71.5 / 59.3 | 58.5 / 36.4 | 88.0 / 76.7 |
| B, 30 steps | 73.8 / 57.2 | 77.6 / 26.7 | 94.0 / 80.3 |
| 0.3 A + 0.7 B, 9 steps | 75.0 / 63.1 | 41.9 / 18.1 | 90.5 / 77.9 |
| 0.3 A + 0.7 B, 30 steps | 74.5 / 56.4 | 49.5 / 8.2 | 94.6 / 77.7 |

- One joined vector does the same as adding scores once B weighs enough. At weight 0.85 with 9 steps it gives 74.8 / 62.9, 46.5 / 20.8 and 90.6 / 79.2; at 0.35 it gives 70.5 / 58.0, 2.3 / 0.1 and 84.2 / 66.3. B's similarities are spread less than A's, so a small weight hides it. One vector keeps one DB and one search, so there is no reason to add scores.
- 9 steps accept more right songs on the VODs than 30. Averaging longer ranks unaccompanied singing better but separates it worse from talk and unknown songs.
- The 0.3 / 0.7 weight was picked on these same files, from four, so its numbers are optimistic. B alone involves no such choice.
- Three of the 17 DB-song ranges of A1 and A2 drop out inside the song. In 야화 A has no signal after the first quarter, with any averaging; B names the song in 74 / 100 / 100 / 100% of the steps per quarter with 30 steps. In 残酷な天使のテーゼ B gives 65 / 100 / 93 / 73. In ア・プリオリ B fails and A gives 75 / 100 / 84 / 4.

#### B2: the same recipe for 6,000 steps (started 2026-12-27 22:21 KST)

Only the number of steps changes, and the learning rate decays over all 6,000. Fixed before the result: B2 replaces B1 if hard covers top-1 at 8 s is at least 30% (B1 23.7), unaccompanied top-5 at 24 s is at least 60% (B1 67.0) and Covers80 is not below 0.317.

The joined vector then goes through the v0.7.2 pipeline (`artifacts/ab-step1/`, local). The weight is picked on 9 of the 17 dev VODs and read on the other 8, with the site's thresholds unchanged. It has to name more DB songs than v0.7.2 on those 8 without more false-alarm seconds, and keep A1+A2 at 80.5 or higher.

Results of `artifacts/gate1/B2_step6000.pt` (local), 20 minutes of training. B2 meets all three conditions and replaces B1.

| | v0.6.0 | B1 | B2 |
| --- | --- | --- | --- |
| Covers80 p160 meanpool MAP | 0.330 | 0.317 | 0.455 |
| dev covers top-1, 8 s / 24 s | 47.1 / 56.4 | 50.3 / 70.5 | 65.6 / 83.3 |
| hard covers top-1, 8 s / 24 s | 1.9 / 2.8 | 23.7 / 44.8 | 43.8 / 67.7 |
| unaccompanied top-5, 24 s | 2.7 | 67.0 | 80.0 |
| accompanied top-5, 24 s | 83.7 | 89.9 | 94.6 |
| real / DeFormer ratio | | 0.723 | 0.798 |
| 17-VOD top-1, 8 s / 24 s | 0.637 / 0.711 | - / 0.708 | 0.647 / 0.775 |
| 17-VOD AUROC singing vs not, 24 s | 0.932 | 0.940 | 0.959 |

The joined vector in the v0.7.2 pipeline, 17 dev VODs, site thresholds unchanged. `pick` is the 9 VODs the weight is picked on, `held` the other 8.

| | DB songs found, pick | False alarm, pick | DB songs found, held | False alarm, held | Unknown kept, held |
| --- | --- | --- | --- | --- | --- |
| v0.7.2 | 128/153 | 5404 s | 96/114 | 2900 s | 103/126 |
| B2 at 0.35 | 131/153 | 5470 s | 99/114 | 3060 s | 100/126 |
| B2 at 0.7 | 133/153 | 5486 s | 100/114 | 3015 s | 101/126 |
| B2 at 0.85 | 133/153 | 5297 s | 100/114 | 3152 s | 100/126 |

The pick is 0.85. On the held VODs it finds 4 more DB songs and has 252 s more false alarm, so it fails the rule fixed above and is not adopted.

#### B3: the same recipe for 15,000 steps (2026-12-27, about 23:05 KST)

Only the number of steps changes. Fixed before the result: B3 replaces B2 if dev covers top-1 at 8 s is at least 68.6 (B2 65.6), Covers80 is at least 0.445 and unaccompanied top-5 at 24 s is at least 75%. The pipeline check uses weight 0.85 and the same rule as B2.

Added at 23:03 KST, before B3 finished: B2 alone (weight 1.0) was run after the three weights above. It finds 132/153 and 100/114 DB songs with 5285 s and 2768 s of false alarm, less than v0.7.2 on both halves. It was tried after the held VODs had been read, so for B2 this is not a clean pass. For B3 the primary check is therefore B3 alone, weight 1.0, against the same rule; 0.85 is secondary. A1+A2 with B2 at 0.85 gives Overall 82.0 (v0.7.2 80.5): all DB songs found, no false name, boundary score unchanged.

#### The lock is what stops unaccompanied singing (2026-12-27, 23:20 KST)

B2 alone in the whole tracker, on the 81 unaccompanied files (50 works) and the accompanied covers of the same works, `artifacts/ab-step1/clips.py` (local). Every work weighs the same.

| | Right song first in Stage 1, 24 s | Seconds named right | Files with 30% or more named right | Files with a wrong name |
| --- | --- | --- | --- | --- |
| unaccompanied | 66.8 | 5.9 | 7.8 | 0.0 |
| accompanied | 90.7 | 86.2 | 91.5 | 2.2 |

Stage 1 ranks the song first and Stage 2 (bass, chroma and onset alignment) then rejects it, since there is no bass and no beat to align. So the tracker gets a second way to lock: the 24 s Stage-1 winner stays the same song for 5 steps, its position advances at playback speed within 3 s per step, and it leads the second song by a margin m. A song locked this way stays locked while Stage 1 keeps it first.

Fixed before the result: m is the smallest of 0.08, 0.1, 0.12, 0.15, 0.2 for which the 9 pick VODs have no more false alarm than v0.7.2 (5404 s), no more than 4 wrong songs and at least 132 DB songs. It passes if the 8 held VODs then have no more than 2900 s of false alarm and at least 96 DB songs. The unaccompanied files are only read.

Result with B2 alone: m = 0.12 is picked (pick: 5389 s, 4 wrong songs, 133 DB songs). On the held VODs it gives 3125 s of false alarm and 100 DB songs, so it fails: the limit was 2900 s. On the files:

| | B2 alone | with the second lock, m = 0.12 | m = 0.08 |
| --- | --- | --- | --- |
| unaccompanied, seconds named right | 5.9 | 37.9 | 50.4 |
| unaccompanied, files right / wrong | 7.8 / 0.0 | 47.7 / 0.0 | 63.0 / 0.0 |
| accompanied, seconds named right | 86.2 | 91.5 | 91.7 |
| accompanied, files right / wrong | 91.5 / 2.2 | 96.7 / 2.2 | 96.7 / 2.2 |

Three ranges make the extra held false alarm: `at2LUvZR11g` 1227-1407 s named You, `kdjrtt31lFA` 6505-6709 s named 애상, `slUdTG3fR2s` 5486-5565 s named 愛言葉Ⅴ. The user listened to the first two and confirmed You and 애상, so both draft labels were wrong. 愛言葉Ⅴ is probably a real mistake: the setlist has 사랑의 말4 (愛言葉Ⅳ) there.

With B3 the second lock runs at m = 0.12, fixed here before B3 finished, against the same limits.

#### B3 results (2026-12-28, 00:13 KST)

`artifacts/gate1/B3_step15000.pt` (local). B3 meets all three conditions and replaces B2.

| | v0.6.0 | B2 | B3 |
| --- | --- | --- | --- |
| Covers80 p160 meanpool MAP | 0.330 | 0.455 | 0.478 |
| dev covers top-1, 8 s / 24 s | 47.1 / 56.4 | 65.6 / 83.3 | 71.2 / 86.0 |
| hard covers top-1, 8 s / 24 s | 1.9 / 2.8 | 43.8 / 67.7 | 51.3 / 71.8 |
| unaccompanied top-5, 24 s | 2.7 | 80.0 | 83.2 |
| accompanied top-5, 24 s | 83.7 | 94.6 | 95.4 |
| 17-VOD top-1, 8 s / 24 s | 0.637 / 0.711 | 0.647 / 0.775 | 0.683 / 0.790 |

The user confirmed that `kdjrtt31lFA` 6527-6741 s is 애상 and `at2LUvZR11g` 1229-1457 s is You; both draft labels said otherwise and are corrected. Neither song was on the exclusion list, because the labels did not name them, and covers of both were in the training pool. The two ranges are therefore left out below. `eval/training_exclusions.json` now holds both songs for later runs. `artifacts/ab-step1/rescore.py` (local) scores every run on the old labels, the corrected ones and the corrected ones without these ranges.

| Held VODs | DB songs found | False alarm, old labels | False alarm, two ranges left out | A1+A2 Overall |
| --- | --- | --- | --- | --- |
| v0.7.2 | 96/114 | 2900 s | 2851 s | 80.5 |
| B2 alone | 100/114 | 2768 s | 2768 s | 80.9 |
| B3 alone (primary check) | 99/114 | 2855 s | 2855 s | 81.2 |
| B3 at 0.85 | 100/114 | 3256 s | 3256 s | 82.0 |
| B2 alone, second lock at 0.12 | 100/114 | 3125 s | 2765 s | not run |
| B3 alone, second lock at 0.12 | 100/114 | 3345 s | 2985 s | not run |

- B3 alone passes the rule as it was fixed: 99 songs against 96, 2855 s against the 2900 s limit, 81.2 against 80.5. On corrected labels v0.7.2 itself drops to 2851 s, so false alarm is equal, not lower.
- B3 with the second lock fails with either label set: 5471 s on the pick VODs (limit 5404) and 2985 s on the held ones.
- B2 with the second lock meets the limits once the two ranges are left out. This is not a clean pass: only the labels this lock disagreed with were checked, and the held VODs had been read before.
- With B3 the second lock names 41.9% of unaccompanied seconds right (5.3 without it), 50.3% of files, with no wrong name. Accompanied: 92.3% of seconds, 2.2% of files with a wrong name.
- A second-lock result that B3 adds and B2 does not: `KdibVjzQB8k` 7974-8122 s named Blessing. The setlist does not list it. Nobody has listened to it.
- One core needs 10.08 ms per 8 s window in FP32 and 9.32 ms in INT8 (v0.6.0 encoder 9.66 and 8.94). B3 alone replaces the current encoder, so vector size and search stay the same.
- The VOD gain is narrow. B3 names 1,940 s more DB-song time right than v0.7.2 over the 17 VODs; Lemon gives 1,207 s of that and ベテルギウス 427 s.
- 부엉이 (`4bb522df`) and フクロウ (`04b7e411`) are two DB works for the Korean and Japanese version of one song. Naming one for the other counts as a wrong song, about 1,300-1,400 s in every run.

## v0.8.0 pre-release (2026-12-28)

The user chose B3 as the release encoder ("B3 좋다.") without the second lock, which stays unbuilt in `src/`.

- **Duplicates:** 15 work ids were merged into the work they repeat. 부엉이 and フクロウ are one work now, on the user's instruction to normalise duplicates. The rule is in `docs/catalog-metadata.md`; remixes and movie versions stay separate.
- **Start net:** `src/live_caught/start_net.py`, 1.14M parameters, reads 60 s of CQT and gives the probability of every frame being the start of the backing. It is trained on synthetic streams (`scripts/train_start_net.py`, 16,000 steps, seed 0): an earlier song's end, waiting music, talk, false starts and microphone hiss before a catalog track. `refine.snap_starts` lets it decide the start of a song outside the DB alone, and combines it with the reference alignment for a DB song. It adds about 1 s of CPU time per song.
- **Start error** on the 31 songs of A1 and A2, absolute seconds:

| | Mean | Median |
| --- | --- | --- |
| v0.7.2 (30 songs) | 3.30 | 0.60 |
| B3 without the start net | 3.22 | 0.60 |
| B3 with the start net | 1.60 | 0.30 |

  The target of a sub-second mean is not met. The four largest errors make 28.3 s of the 49.6 s total: 가을 안부 −12.4 (other music plays just before it), 残酷な天使のテーゼ +5.9, ア・プリオリ +5.3 and 살아가는거야 +4.7. The same net after 8,000 steps had a mean of 1.32; the final file is shipped because choosing a step by these songs would be choosing on the test set. These songs were never trained on, but their errors shaped the augmentations, so an unseen stream may do worse. End errors did not change.
- **17 dev VODs, the 8 held ones, after refinement:**

| | Time right | DB songs found | Wrong songs | False alarm | Unknown kept |
| --- | --- | --- | --- | --- | --- |
| v0.7.2 | 71.9% | 96/115 | 2 (268 s) | 2375 s | 102/124 |
| B3 without the start net | 70.0% | 100/115 | 2 (430 s) | 2310 s | 106/124 |
| B3 with the start net | 71.9% | 102/115 | 2 (474 s) | 2328 s | 105/124 |

- **A1+A2 Overall** 83.0 (v0.7.2 80.5).
- **ONNX:** full dynamic quantization of this architecture fails the parity gate (0.9976 on random probes, 0.917 on the worst of 230 stream windows). Per-channel weights do not help. `export_onnx.py` keeps the first blocks, the neck, the pooling and the head in float32; one thread needs the same time.
- **Licence:** the training mix has DeFormer (CC BY-NC 4.0) vocals, so the weights and the DB made with them are for non-commercial use.
- **Live site:** `build_http_db` writes the DB's Stage-1 score map to `manifest.json` as `s1_map`, and `HttpVectorDB` applies it to the reported score. The page at `/db/` only checks range requests and shows no search score.
- **chan-necessity reads the live `/db/`:** its userscript (`apps/monkey-script/src/live-caught/assets.ts`) pins the v0.7.2 encoder but takes the DB from `https://ranolp.github.io/live-caught/db/`, which has no version in the path. Putting the v0.8.0 DB there breaks song matching in every installed copy, because the two encoders' vectors do not match. So `/db/` stays on v0.7.2, and v0.7.2 and v0.8.0 also have their own paths, `/db/v0.7.2/` and `/db/v0.8.0/` (`DB_VERSIONS` in `deploy-db-pages.yml`). Its TypeScript DB reader must also apply `s1_map`, and accept 32-byte vectors: `/db/v0.8.0/` uses `pq_m` 32 since 2026-12-28, when nothing used it yet, while `/db/v0.7.2/` and `/db/` keep 16.

## Inputs for the next training: v0.8.0 regressions on a new VOD (reported 2026-12-28)

chan-necessity ran v0.7.2 and v0.8.0 on the same audio of https://chzzk.naver.com/video/16880991. Times are VOD seconds. "Song zero" is `start_s - songPos_s`, where second 0 of the original falls in the VOD. The true values were measured there from the audio against the DB chroma, not taken from a model.

| Song | True song zero | v0.7.2 | v0.8.0 |
| --- | --- | --- | --- |
| 言って。 (`e3532518`) | 689.4 | locks at 711.2, song zero 689.4 | locks at 689.6, song zero 606.8 until 733.6 (82.6 s off); 689.4 from 762.8 on |
| サムライハート (`380d79de`) | 396.4 karaoke, 390.0 MV, 400.0 New Version | locks at 390.6 | locks at 414.6 (24 s later), song zero 400.0, right for New Version; unknown before that |

- **言って。 repeats itself at that distance.** In the DB, its first 36 s of vectors match the part 82 s later better than any other lag of 10 s or more: cosine 0.693 with v0.8.0 vectors (median lag 0.361), 0.857 with v0.6.0 vectors (0.438). So the 82.6 s error is most likely the second verse taken for the first. v0.8.0 vectors separate the two better than v0.6.0 ones, so a worse encoder is not the likely cause. The earlier lock, made before the verses differ, is the first thing to test.
- **サムライハート has no explanation yet.** Encoder, start net, DB and score map were not separated.
- One VOD only. 変わらないもの (3243-3276.8) and Blueming (3457-3495.6, 3531-3615), new in v0.8.0, are unverified: do not use them as labels.

What the next run does with this:

1. Keep both songs (`eval/training_exclusions.json` now holds both) and this VOD out of training and use them as a check: song zero within 2 s for 言って。, lock no later than 390.6 for サムライハート.
2. Report song-position error next to the song-name score. The current gates count a right name at a wrong position as right.
3. Before training, replay the VOD with one part swapped at a time (encoder and its DB, start net, score map) to find which one causes each regression.
4. Do not add same-song repeats as negatives to fix the position: that crashed Top-1 from 93.3% to 66.7% before (`docs/experiments.md:31`). Try the tracker first: when a later step of the same song fits another offset better, move the position and correct the part already reported.

## Does Covers80 follow the number of training songs (started 2026-12-28 19:56 KST)

B3 stops at Covers80 MAP 0.478 with 648 cover songs, and longer training flattens (0.317, 0.455, 0.478 at 1,500, 6,000 and 15,000 steps). This run tests whether the number of songs is the limit.

- **List:** SHS100K TRAIN split of 2017 (`NovaFrost/SHS100K2`), 5,324 songs. The 2025 list by SecondHandSongs has only 1,704 training songs. 299 songs are dropped because the title matches Covers80 or an evaluation song, one more has fewer than two usable versions; 5,024 remain before downloads fail. The match is by title only, so a song with a different title is not caught.
- **Data:** two versions per song by different performers, nested subsets in one shuffled order (`scripts/shs_subset.py`). Pairs are aligned with the melody path of `cover_bank.py` and filtered by the CLEWS teacher.
- **Runs:** `CQTResNetCover(32, (1,2,2,1))`, 6,000 steps, `--vocals shs --distil .5`, seed 0, with 648 songs, 2,000 songs and every usable song (at most 5,000). All 192 pairs of a batch come from SHS100K; no Japanese or Korean song is in the pairs. Only the number of songs changes.

Fixed before any result, on Covers80 p160 meanpool MAP: the number of songs is the limit if the largest run is at least 0.05 above the 648 run and the 2,000 run lies between them. Then the full recipe is trained with SHS100K first. Below 0.02 the idea is refuted and window length is next. Between the two, a second seed decides.

Added 2026-12-29 00:20 KST, before any run of this comparison: about 130 songs an hour become usable, so 2,000 are there only around 12:30. A run on 1,300 songs is put in between. It is a hint only; the verdict still needs 2,000 and the largest run.

## Architecture arms on the covers mix (started 2026-12-28 23:27 KST)

Proposed and disputed with Gemini Neon. One change per arm against a fresh control, `--vocals covers --distil .5`, 6,000 steps, today's exclusion list.

| Arm | Change | Why |
| --- | --- | --- |
| C | none, `CQTResNetCover(32, (1,2,2,1))` | control; B2 used an older exclusion list |
| F | no frequency stride at stage 3 (`--fine-freq`) | 144 bins shrink to 9 before pooling, 8 semitones per bin; CQTNet and Dvinet+ keep the axis and reach 0.857 and 0.902 |
| I | half InstanceNorm in stages 1-3, not in the stem or the skip paths (`--ibn`) | unrelated songs with alike sound score too close; an earlier version with it in the stem too lost talk rejection |
| T | teacher temperature 0.25 instead of 0.5, only pairs with both sides taught (`--teacher-t .25 --teacher-paired`) | at 0.5 the relation loss asks for a gap of about 0.39 in cosine at most |
| P | half of the distillation weight regresses the CLEWS vector through a layer used only in training (`--projector`) | adds the teacher's whole space, not only relations inside a batch |
| W48 | 48 channels instead of 32 (`--width 48`), 2.2 times the parameters | kept only from +0.03 on average, because it costs about twice the CPU time |
| W16 | 16 s windows (`--frames 400`), scored on Covers80 only | separates "8 s holds too little music" from "the encoder is weak"; pursued further only if meanpool MAP is at least 0.06 above C of the same seed |

Fixed before any arm result. The primary score is the mean of the changes in Covers80 p160 meanpool MAP and in dev covers top-1 at 8 s, both as fractions. An arm is kept if, on seeds 0 and 1 against the control of the same seed, the primary score is at least +0.02 on average and positive on both, neither of its two parts is negative on average, and on average no guard falls: 17-VOD top-1 at 8 s and 24 s by more than 0.015, 17-VOD AUROC at 24 s by more than 0.010, unaccompanied top-5 at 24 s by more than 3 points. If the two controls differ by more than 0.02 in the primary score, a third seed is run for the control and the arm. An arm whose primary score is not positive on seed 0 has already failed and gets no second seed. Kept arms are then combined. Song position on the VOD of `v080-regressions` is checked before any release, not here.

### Results of the arms

Covers80 is p160 meanpool / maxcos MAP. Dev covers and VOD are top-1.

| Run | Covers80 | dev 8 s | dev 24 s | VOD 8 s | VOD 24 s | VOD AUROC 24 s | unaccompanied top-5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| C seed 0 | 0.441 / 0.364 | 65.0% | 83.3% | 0.6485 | 0.7795 | 0.963 | 80.2% |
| C seed 1 | 0.460 / 0.377 | 64.5% | 82.0% | 0.6436 | 0.7766 | 0.963 | 79.0% |
| F seed 0 | 0.486 / 0.448 | 68.9% | 86.0% | 0.6599 | 0.7847 | 0.964 | 80.6% |
| F seed 1 | 0.478 / 0.457 | 67.9% | 84.4% | 0.6636 | 0.7816 | 0.960 | 82.5% |
| I seed 0 | 0.462 / 0.445 | 66.5% | 84.0% | 0.6519 | 0.7819 | 0.958 | 79.8% |
| T seed 0 | 0.384 / 0.333 | 59.6% | 78.4% | 0.6129 | 0.7525 | 0.902 | 68.0% |

- **F is kept:** primary score +0.042 and +0.026, mean +0.034; no guard falls. Its ONNX export and CPU time are not measured yet; by operation count it costs 1.48 times the control.
- **I is open:** +0.018 on seed 0, seed 1 follows.
- **T is dropped:** primary score -0.056 on seed 0, and VOD AUROC falls by 0.061. It changed two things at once (temperature and paired teaching), so which one hurts is unknown.
- **W16 passes its gate:** Covers80 0.545 / 0.586 against 0.441 / 0.364 of C seed 0 (+0.104, needed +0.06). Both read the same whole recordings, so the gain comes from training and matching on longer windows.

### 16 s windows, second stage (rules fixed 2026-12-29 02:50 KST, before any dev or VOD score of a 16 s encoder)

A release needs a match after 8 s of singing too. So the DB holds 16 s windows only; 24 s of query is five 16 s windows and 8 s of query is one 8 s window through the same network, which pools over time.

| Arm | Change |
| --- | --- |
| W16 | as trained above, 8 s queries never seen against 16 s references |
| W16X | on half of the steps the cover side and half of the negatives are an 8 s cut at a random place (`--short .5`) |
| FW16 | W16 with F |

The arm rule above applies unchanged, against C of the same seed. If W16X is kept, F is added to it. Known cost: an 8 s query fits several 16 s windows of one song equally well, so the start position is up to 8 s less certain before alignment; the position check on the VOD stays a release condition.

- **W16 alone cannot be released:** dev covers top-1 at 24 s is 85.9% (C 83.3%), at 8 s it falls to 21.8% (C 65.0%), because it never met an 8 s query. W16X is the test of the repair.
- **FW16 became FW16X:** F with 16 s windows does not fit 3.8 GiB. It is trained with `--short .5 --split`, so a long step runs in two passes split by pair; only a short step passes references and covers separately.
- **S648 (SHS100K, 648 songs):** Covers80 0.372 / 0.268, below the 0.441 / 0.364 of C with 648 Japanese and Korean works plus the vocal data. It is the base of the song-count comparison, not a verdict.
- **S1300 (SHS100K, 1,300 songs):** Covers80 0.500 / 0.380, +0.128 over S648 with twice the songs, and above C (0.441) without any Japanese, Korean or vocal data. One seed, and by the rule a hint only: the verdict needs S2000. Dev 24 s 64.9%, unaccompanied top-5 3.6%, VOD AUROC 0.469: SHS100K alone cannot replace the vocal data.
- **S2000 (SHS100K, 2,000 songs):** Covers80 0.476 / 0.336: +0.104 over S648 but 0.024 below S1300. Dev 8 s 42.2%, 24 s 61.3%; VOD 24 s 0.6645, AUROC 0.458, unaccompanied top-5 6.1%. No verdict yet: the rule also needs the largest run, and that one must be above 0.476. From 1,300 to 2,000 songs nothing was gained; with one seed each, a real stop and seed noise (0.019 between the two C runs) cannot be told apart. All runs have 6,000 steps, so more songs also mean fewer looks at each song.
- **Smax (SHS100K, 3,800 songs), read 2026-12-29 23:48 KST: the number of songs is the limit.** Covers80 0.626 / 0.481: +0.254 over S648, with S2000 (0.476) between them, so the rule fixed before any result is met. Dev 8 s 54.2%, 24 s 74.7%; VOD 8 s 0.4937, 24 s 0.7104, AUROC 0.535. One seed per size, and S1300 was above S2000, so the slope between neighbouring sizes is not known. Next by the rule: the full recipe with SHS100K first. AUROC near 0.5 again shows SHS100K alone cannot replace the vocal data.
- **FS** (set 2026-12-29 06:33 KST, before any result): F with 36 of the 72 cover pairs per batch drawn from the 1,300 SHS100K songs (`--vocals covers_shs --songs 1300`). Control: F of the same seed. Same rule as the other arms.
- **FS, seed 0: not kept.** Against F_s0: Covers80 0.533 (+0.047), dev top-1 at 8 s 64.9% (-4.0 points), so the primary score is +0.004. VOD 8 s 0.6374 (-0.023) breaks its guard; 24 s 0.7726, AUROC 0.965, unaccompanied top-5 79.4%. Swapping half of our own cover pairs for SHS100K buys western covers with Japanese and Korean ones.
- **FM** (set 2026-12-29 07:17 KST, before any result): all 72 of our cover pairs stay; 32 SHS100K pairs replace the 24 instrumental and 8 self-supervised pairs (`--vocals covers_shs_nomr --songs 1300`). Control F of the same seed, same rule.
- **W16X, seed 0:** Covers80 0.516 / 0.464, dev 8 s 65.2%, 24 s 81.8%, VOD 8 s 0.6809, 24 s 0.7951, unaccompanied top-5 84.2%. The primary score is +0.038 and 8 s queries work again. **VOD AUROC at 24 s falls to 0.940 from 0.963, more than the 0.010 the rule allows.** Talk scores too close to songs; it is not kept unless a repair or seed 1 brings the average back.
- **W16, VOD:** 8 s 0.2944, 24 s 0.7858, AUROC 0.969, unaccompanied top-5 89.2%. The AUROC loss comes from the mixed lengths, not from the longer window.

### Repair of talk rejection (agreed with Gemini Neon, 2026-12-29 04:10 KST, before any result)

The first guess was wrong: too few negatives per length would leave talk scoring higher, but in W16X talk scores lower than in W16 (mean of the best matches 0.456 against 0.497). What fell is the score of true matches (0.77 against 0.81 at 16 s, 0.63 at 8 s against 0.77 in C). New guess: the 8 s cuts send gradient into the 16 s references and blur them.

| Arm | Change against W16X |
| --- | --- |
| W16G | a quarter of the steps instead of half; on them the 16 s references are fixed targets, there is no CLEWS loss and all 48 negatives are 8 s cuts (`--short .25 --short-frozen`) |
| FW16G | W16G with F; long steps run in two passes split by pair (`--split`) |

Same rule. The guess is refuted if W16G's AUROC at 24 s stays below 0.950, or if dev top-1 at 8 s falls below 60%.

- **FW16X, seed 0:** Covers80 0.552 / 0.527, dev 8 s 70.3%, 24 s 85.9%, VOD 8 s 0.7132, 24 s 0.8000, unaccompanied top-5 89.3%; the primary score is +0.082, the best so far. VOD AUROC at 24 s is again 0.940, so it breaks the same guard as W16X.
- **W16G, seed 0: the guess is refuted on both criteria.** VOD AUROC at 24 s is 0.817 (8 s: 0.615) and dev top-1 at 8 s is 51.6%. Covers80 0.520 / 0.474, dev 24 s 84.1%, VOD 8 s 0.5667, 24 s 0.7907, unaccompanied top-5 86.1%. The fixed references, the missing CLEWS loss on short steps and the smaller share of short steps changed together, so this run does not say which one hurts. FW16G is cancelled.
- **FW16Y** (set 2026-12-29 05:25 KST, before any result) changes one thing against FW16X: a quarter of the steps are short instead of half (`--short .25`). Question: does a smaller share bring AUROC at 24 s back to 0.953 or more (the control minus 0.010) while dev top-1 at 8 s stays at or above the control's 65.0%? If not, the share is not the lever either.
- **FW16Y, seed 0: refuted, the share is not the lever.** VOD AUROC at 24 s 0.933 and at 8 s 0.817, dev 8 s 60.8%. Covers80 0.574 / 0.589, dev 24 s 87.3%, VOD 8 s 0.6418, 24 s 0.7966, unaccompanied top-5 90.9%. More long steps help 16 s windows and hurt 8 s ones. AUROC falls at both shares and did not fall in W16, the arm without short steps. No second seed.
- **FW16P** (set 2026-12-29 06:41 KST, before any result): new guess: AUROC falls because a pass holds one length only, so BatchNorm sees two kinds of batches. Half of the cover sides and negatives keep an 8 s cut at the start of the 16 s window with zeros behind it (`--pad .5`), mixed inside every pass; an 8 s query is padded the same way. The exposure to 8 s equals FW16X's. Refuted if AUROC at 24 s stays below 0.953.
- **FW16** (same time): F at 16 s without any short step. It will fail at 8 s like W16. It is the second encoder of the fallback: F with its own 8 s DB answers until 16 s of singing exist, FW16 afterwards. That costs a second DB and a second encoder call, and it is a proposal for the user, not a kept arm.
- **FW16P, seed 0: passes every check of the rule.** Against C_s0: Covers80 0.568 / 0.550 (+0.127), dev top-1 at 8 s 73.3% (+8.3 points), primary +0.105. Dev 24 s 87.3%, hard 8 s 50.2%, VOD 8 s 0.7353 (+0.087), 24 s 0.8045 (+0.025), AUROC at 24 s 0.958 (-0.005, limit -0.010), unaccompanied top-5 90.7% (+10.5 points). Not guarded but lower: AUROC at 8 s is 0.900 against 0.933. The AUROC criterion is met; that does not show the BatchNorm guess is right (see the review below). Seed 1 decides, against C_s1.
- FW16 stopped 08:08 KST while loading or in its first steps: the two-encoder fallback is not needed if FW16P holds. FM moves to the better base before it ran: **FMW16P** = FW16P with FM's mix, control FW16P of the same seed.
- **FW16P is kept.** Seed 1 against C_s1: Covers80 0.562 / 0.542 (+0.102), dev top-1 at 8 s 72.4% (+7.9 points), primary +0.091; mean of both seeds +0.098. Dev 24 s 86.9%, hard 8 s 48.4%, VOD 8 s 0.7197, 24 s 0.8017, unaccompanied top-5 89.8%, AUROC at 24 s 0.950 (-0.013). The AUROC guard holds only just: -0.009 on average, limit -0.010. AUROC at 8 s falls to 0.900 and 0.908 from 0.933 and 0.932.
- **FW16P loses the song position after 8 s of singing.** Check: 80 SHS100K pairs none of these encoders saw, 957 queries, true song given, melody-path alignment as the truth (`artifacts/cover-probe/position.py`). Share within 2 s of the true position at 8 s: C 22.3%, F 22.8%, FW16P 8.3%, with a median error of -3.6 s, because an 8 s cut may lie anywhere in the matched 16 s window. At 24 s: C 26.2%, F 29.0%, FW16P 26.6%. The absolute shares are low because these are free covers with other arrangements and repeated parts; only the comparison counts.
- **FW16Pst** (set 2026-12-29 09:10 KST, before any result): FW16P whose 8 s cut is always the first half of the window (`--pad-start`), so a match also tells the start. It replaces FW16P if on seed 0 it passes the arms rule against C_s0 and its share within 2 s is at least 20% at 8 s and at least 25% at 24 s. FMW16P stops at step 860 to make room and resumes from there later.
- **FW16Pst, seed 0: does not replace FW16P.** It repairs the position (within 2 s: 21.0% at 8 s, 28.9% at 24 s; both bars met) but breaks the AUROC guard: 0.928 at 24 s against 0.963 of C_s0. Covers80 0.551 / 0.633, dev 8 s 68.2%, 24 s 86.1%, hard 8 s 48.0%, VOD 8 s 0.6593, 24 s 0.7823, unaccompanied top-5 85.8%; primary +0.071. So FW16P stays, and its position after 8 s of singing is open.
- **Outside review by Gemini Neon (2026-12-29 10:25 KST).** Numbers in this list are its own, run on the CPU from the saved checkpoints, unless marked as rechecked.
  - The ranking gain of FW16P is real: +0.064 primary score over F (95% interval +0.034 to +0.096), no shared works between training and tests. 45 of the 100 dev covers share a YouTube channel with a training cover, which lifts the absolute dev scores of C and F, but FW16P gains more on the unseen channels.
  - **FW16P is a provisional choice, not a release candidate.** The AUROC guard holds by 0.001 after seven 16 s runs judged on the same dev sets, and seed 1 alone fails it. It needs a third seed and a full tracker replay first.
  - **The BatchNorm guess is not shown.** FW16Pst has the same mixed passes and still loses AUROC, and FW16X's running statistics fit 16 s windows better than FW16P's. FW16P differs from FW16X in several ways at once, so the reason it keeps AUROC is unknown.
  - **Most of FW16P's position bias is a constant.** The 8 s cut lies on average 4 s into its window, and the check did not add those 4 s. Rechecked with the 4 s added: the median error at 8 s goes from -3.6 s to +0.2 s, the share within 2 s from 8.3% to 11.9% (C 22.3%), within 4 s from 14.8% to 21.7%, within 10 s from 27.9% to 28.8%. So it is centred, but still less exact than C. The aligner searches 10 s to each side, so the replay may work without new training.
  - The VOD AUROC counts only steps whose top song is right as positives, and skips the 4,023 steps labelled `Unknown Song`.
  - The 16 s arms drop 135 of 466 noise clips and 4 of 137 speech clips, because those are shorter than 16 s.
  - A padded 8 s query costs the CPU time of 16 s. `export_onnx.py` accepts 8 s inputs only.
- **Tracker replay of FW16P (rule fixed 2026-12-29 16:00 KST, before any result).** Full pipeline on the 17 dev VODs with the singing probability of v0.7.2 and without the start net, as in the earlier B3 comparison (`artifacts/ab-step1/pipe17.py`). 5 s and 8 s queries are padded, 16 s of query is one window and 24 s is five; offsets move by half of the unknown start (5.5 s and 4 s). Every context gets its own score map onto v0.7.2. FW16P_s0 passes if on the 8 held VODs it finds at least as many DB songs as B3 and its false-alarm time is at most 5% above B3's. B3 had 15,000 steps and FW16P 6,000, so F_s0 (6,000 steps, 8 s windows) runs through the same replay as the equal-steps control. `v080-regressions` comes after.
- **Tracker replay: FW16P is not adopted (2026-12-29).** It fails the false-alarm limit with every label set, and it finds no more songs than the v0.8.0 encoder (B3). On a setlist-corrected copy of the 17 dev VOD labels:

  | Encoder | Songs found, all 17 | False alarm, all 17 | Songs found, 8 held VODs | False alarm, 8 held VODs |
  |---|---|---|---|---|
  | A (v0.7.2) | 275/297 | 1,454 s | 120/131 | 215 s |
  | B3 (v0.8.0) | 288/297 | 1,158 s | 126/131 | 76 s |
  | F, seed 0 | 286/297 | 1,089 s | 125/131 | 62 s |
  | FW16P, seed 0 | 288/297 | 1,317 s | 125/131 | 295 s |

  With the gt2 labels the rule was fixed on, held VODs: B3 104/117 and 2,210 s, FW16P 104/117 and 2,361 s, against a limit of 2,320 s (1.05 x B3). With `eval/live_sing_range`: B3 121/126 and 1,293 s, FW16P 120/126 and 1,542 s. The Covers80, dev8 and acap5 gains do not reach the timeline. A third seed was stopped at about step 320 because it could not change this decision.
- **The 17-VOD labels are model proposals, not hand labels.** No gt2 range was edited after the v0.5.0 model proposed it; in `eval/live_sing_range` only `3TCowdo4WN4` and `8Xlc9NOKjMY` were edited. Nine "Unknown Song" ranges are songs on that day's setlist (Lemon in 6 VODs, ベテルギウス in 2, ドライフラワー in 1). B3, F and FW16P name all nine, v0.7.2 none; all three works are in the frozen training exclusions. Three VODs map 빌런 (스텔라장) to てにをは's ヴィラン, a different song. The nine were noticed because an encoder named them, so songs every encoder misses stay hidden and the recall above reads high.
- **Singing rule in these replays:** they use v0.7.2's singing probability with B3's `viterbi` [4, 10]. That probability needs [1, 10]; the mismatch halves the Unknown ranges kept for every encoder alike (A 210 to 105 of 252). The scripts now use [1, 10] but were not rerun. The released v0.8.0 setting is correct with its own singing head.
- **chzzk VOD 16880991:** A, B3, F and FW16P give the same final ranges, so the encoder alone does not explain the reported v0.8.0 errors. Single windows of 言って。 align 82.6 s off, on a repeated passage. This replay has no compressed HTTP DB and no 60 s horizon; the next item adds them. The start net is not referenced in chan-necessity's engine, so it plays no part.
- **Replay in chan-necessity's TypeScript engine (2026-12-29):** uint8 encoder, CPU aligner, each release's own HTTP DB (both `pq_m` 16), 10 cut points 0.2 s apart. The 10 runs share one recording, so they show sensitivity to the cut, not 10 independent samples. "Shown" is when the song first appears in the timeline.

  | Song | Release | Horizon | Final start, median / latest | Shown, median / latest | Runs that first show a wrong song zero |
  |---|---|---|---|---|---|
  | 言って。 (true zero 689.4) | v0.7.2 | 60 s | 692.2 / 692.2 | 720.3 / 721.8 | 10/10, all 606.8, 46-50 s long |
  | 言って。 | v0.8.0 | 60 s | 692.2 / 759.2 | 719.3 / 788.0 | 6/10, 606.8 or 648.1, 50-110 s long |
  | 言って。 | v0.8.0 | none | 689.4 / 689.4 | 719.3 / 788.0 | 6/10, as above |
  | サムライハート (true zeros 390.0-400.0) | v0.7.2 | 60 s | 402.5 / 413.6 | 432.4 / 443.4 | not compared |
  | サムライハート | v0.8.0 | 60 s | 417.7 / 479.0 | 447.7 / 505.4 | not compared |
  | サムライハート | v0.8.0 | none | 391.6 / 391.6 | 447.7 / 503.4 | not compared |

  - The 82.6 s error is the first lock landing on a repeated passage. It is not new in v0.8.0, and the engine corrects it once more audio arrives.
  - The late start has two parts. v0.8.0 confirms サムライハート 15 s later (median), and the 60 s horizon then drops the opening that would have been filled in afterwards.
  - A longer horizon alone is not a fix. At 90 s and 120 s the wrong zero of 言って。 stays for about 240 s, to the end of the test clip, in 4-5 of 10 v0.8.0 runs and 2 of 10 v0.7.2 runs.
  - The engine probes 2 DB leaves where v0.8.0's Python client probes 8. Probing 8 moves the サムライハート median start from 417.7 to 408.0, leaves the latest at 475.0, and does not remove the 言って。 error.
  - Not tested: the fp16 encoder and the GPU aligner the browser uses, and v0.8.0's encoder on a less compressed DB. The later confirmation is therefore not split between encoder and DB.
  - Lyrics settle which position is right. Whisper large-v3-turbo text of 708-780 s matches the LRCLIB lyrics at song zero 689.4 (similarity 0.72-1.00 per 12 s) and not at 606.8 (0.10-0.43). So 606.8 is a wrong position, not the singer starting from a later section. 692-713 s is instrumental in the lyrics at either zero, so lyrics cannot decide before about 720 s.
  - Following only the last 6 or 10 position samples instead of the take's median is worse and was dropped: with v0.7.2 the wrong zero of 言って。 lasts 50-76 s instead of 46-50 s (medians 62 and 50), and new wrong values appear near 758. First-shown times did not change.
  - A CTC aligner on the unseparated audio does find the position. Torchaudio's MMS_FA with romanised LRCLIB lyrics ranks 690.5 first of all zeros from 560 to 784.5 on 715-740 s, and 690.0 first on 740-784 s. It took 12 s for 100 s of audio on 6 CPU threads. The English-only `bookbot/wav2vec2-ljspeech-gruut` fails the same test. One song only.
  - **Whole recordings, live path, v0.8.0** (19 VODs in `data/demo_vods` plus this one). Of 312 takes of 60 s or more, 150 first show a song zero more than 3 s from the engine's own final zero. The final zero can be wrong too, so this is not an error rate.
  - One cause is a bug, not the encoder: `posHist` in chan-necessity kept the position samples of an earlier take of the same song, and a new take used them until its own first sample. It showed positions past the end of the song in 29 segments (212 s in total), all 29 on an earlier take's zero. Fixed in chan-necessity's working tree by ignoring samples that end more than 20 s before the take. After the fix: 2 s in total, and in 19 of 20 recordings the same names appear at the same times. In the other one a take of 打上花火 is split in two in the live list, first shown at the same time.
  - **Lyrics as a position check.** 176 takes had LRCLIB lyrics matching the DB recording's length within 2.5 s; 136 of the 307 takes looked up had none. MMS_FA costs over the whole take single out one zero (best at least 0.5 per token ahead of any other) in 121 takes. In 103 of those it is within 2 s of the engine's final zero, in 10 it is more than 15 s away. 寄り酔い and ベテルギウス are among the 10 in several recordings. 怪獣の花唄 is 7.5-8 s off in 5 recordings, which points to a lyric-file offset.
  - Replayed on those 121 takes: when the last 30 s of lyrics fit another zero the engine has already observed better by 1.0 per token, switch to it. Time with a wrong zero falls from 7,455 s to 2,435 s of 21,725 s (34% to 11%). Two takes that were right become wrong for 25 s in total. Letting lyrics pick any zero, not only observed ones, breaks 8 right takes for 310 s. Truth here is the lyric zero over the whole take, so the same model gives both truth and correction, and only takes with a clear lyric answer count. MMS_FA is non-commercial and has not been run in a browser. No recording with a known mid-take repeat was tested.
  - **No lyric model is needed for this.** Same replay on the 118 of those takes whose original recording is on disk, comparing the last 30 s with the original at each observed zero (best lag within 1 s). Loudness rises per mel band (40 bands, 50 fps), switch at a correlation gain of 0.05: wrong-zero time 7,390 s to 2,195 s of 21,310 s (35% to 10%), no right take broken. MFCC at 0.1: 2,175 s, none broken. The rises cut to 10 bands, 25 fps and 4 bits (about 30 KB for a 4-minute song, before compression) at 0.05: 2,265 s, one right take wrong for 10 s. Limits: thresholds were picked on these takes, the true zeros still come from the lyric check, the first lock of 言って。 and a take that repeats a passage are not among them, and singing without accompaniment was not scored separately.
  - **First pipeline version (replaced by the band levels below):** `src/live_caught/position.py` takes the onsets from the encoder's own 144-bin log-CQT (12 bands, 25 fps) and scores all windows at every lag with one FFT, on the device of its input. Same 118 takes, query normalised per window so nothing looks ahead: 4-bit reference rows (36 KB for a 4-minute song) at a gain of 0.05 give 2,205 s wrong, two right takes wrong for 30 s in total; at 0.1, 2,380 s and none. 4,262 windows take 0.27 s on the GPU; one window takes 1 to 2 ms on one CPU thread. Averaging the rows to 5 fps, the rate the DB stores, leaves 4,095 to 4,220 s, so the DB needs new rows. 言って。: 689 ranks first of all zeros from 560 to 749 at every step from 705 s to 780 s; 606.8 scores 0.04 to 0.45 lower. `tests/test_position.py` checks the FFT against direct correlation. Not yet in the DB format or either tracker. Weighting the bands equally, by half or by raw energy changes nothing (2,190 to 2,225 s).
  - **Vowels as IPA coordinates (the user's design), same 118 takes.** A 408-parameter linear map from the spectral envelope to tongue height, backness and lip rounding, trained on the originals of other songs with aligned lyrics (5 folds), compared by correlation over 30 s. "First" is the share of windows where the true zero beats every other observed zero; seconds are wrong-zero time at a gain of 0.1 (7,390 s with no correction). Full mix: against the lyrics' coordinates 78.2%, 3,755 s; with the vowels permuted 11 to 13%, so the vowels carry the position; against the original recording's coordinates 85.0%, 2,310 s; onsets alone 83.3%, 2,190 s; onsets plus the original's coordinates (half each) 86.0%, 2,130 s. Textbook formant positions in place of the learned map: 49.8%, 8,175 s, worse than no correction.
  - **Without accompaniment the vowels are what works.** Same takes with only the separated voice as input, a stand-in for a cappella: onsets against the full original 70.0%, 7,115 s, 11 right takes broken; the vowel coordinates against the original's voice 83.1%, 3,450 s, 8 broken; against the lyrics 80.8%, 2,820 s, 8 broken; onsets (full original) plus lyric coordinates 82.8%, 3,530 s, 2 broken. The margin needs to be larger here than for the full mix.
  - **Singing off the original pitch:** the third of takes with the most frames over 1.5 semitones off: melody 42.2%, vowels against the lyrics 56.7%, against the original 58.9%, onsets 57.0% (on-pitch third 87 to 96%). That third may also hold bad pitch tracks and wrong true zeros. Limits of all three items: margins were picked on these takes, the true zeros come from a lyric model, the stand-in is not a real a cappella recording, and coordinates of a voice-only stream against a full-mix reference were not run.
  - **Band levels replace onsets in `position.py`.** Each half-octave band's level minus its own 1 s mean, 12.5 rows per second, 2 bits: 37.5 B/s, 9 KB for a 4-minute song against 36 KB for the onset rows (about 23 MB against 90 MB for 2,500 originals). Same 118 takes, window features computed only from audio heard so far, reference is the full original, gain 0.1: full mix 2,115 s wrong and no right take broken (onsets 2,190 s, 0); separated voice as input 2,655 s, one right take wrong for 25 s (onsets 7,115 s, 11 broken). True zero first in 84.9% and 75.5% of windows (onsets 83.3% and 70.0%). Onsets keep only rises, so accompaniment attacks missing from the stream dominate; levels also keep the held notes and gaps.
  - Also tried: rises over the loudest neighbour bin (SuperFlux), square-root companding, 6 and 24 bands, a CCA projection between mix and separated voice: none beats the levels in both conditions. For the levels, 3 and 4 bits gain nothing over 2; 1 bit (19 B/s) costs 50 s on the mix and 305 s on the voice; 8.3 and 6.2 rows per second cost 100 s or more on the voice. zlib saves only 15% more. Adding the vowel coordinates: full mix 86.7% against 86.1% and 2,175 s against 2,060 s; voice 84.0% against 77.6% and 2,700 s against 2,790 s, for one voice separation per original (reference from the separated voice). So the levels go in first; the vowels wait for real a cappella takes. The encoding was picked on these same takes.
  - **True zeros corrected for 10 of the 118 takes; the seconds in the items above predate this.** The lyric timings of 怪獣の花唄 (6 takes), ベテルギウス (3) and ア・プリオリ (1) belong to another version of the recording than the one on disk: the audio of the takes agrees on -7.6 s, -54.9 s and -15.4 s. The first two rest on separate streams agreeing within 0.3 s, the third on one take. Wrong-zero time without correction is 6,295 s of 21,310 s (30%), not 7,390 s.
  - **Metric: the 118 real takes with accompaniment decide; voice-only is a guard, not the target (user, 2026-12-29).** Gain 0.1, corrected zeros, wrong seconds (true zero first): onsets 915 s (89.7%), levels 785 s (92.6%), vowels 1,065 s (91.8%), levels plus vowels 925 s (93.5%). Levels against onsets, resampling songs: 20 to 275 s less, 0.7 to 5.9 points more. Adding vowels to levels: 5 s less to 390 s more, 0.1 to 1.9 points more. By group, levels: original key 220 s, shifted key 565 s; backing like the original's 85 s, middle 265 s, unlike 435 s; Japanese 555 s, Korean 230 s. Levels are at or below onsets in every group and break no right take. Voice-only: levels 1,560 s, vowels 2,210 s, both 1,455 s, onsets 5,885 s. These runs use features of the whole take at 25 rows per second; `position.py` itself, before the correction, was within 55 s of them on the mix.
  - **Where the remaining 785 s come from (20 takes):** 450 s the engine has not yet proposed the true zero (355 s of it in two takes that never get it), 200 s another candidate scores higher, 135 s the true zero ranks first but gains less than 0.1. In those two takes a search over the whole original with the levels finds the true zero in 71 of 71 windows. Without correction (6,295 s) the engine is off by 3 to 10 s for 3,565 s, 10 to 60 s for 1,170 s and more for 1,560 s; why was not checked.
  - **Searching the whole original instead of the engine's zeros**, `position.py`, heard audio only, 0.5 ms per window on the GPU: mix 840 s to 440 s at gain 0.1 (2 right takes wrong for 45 s) and 355 s at 0.15 (1, 20 s). Voice-only gets worse, 1,425 s to 3,505 s (19 broken) and 3,165 s: with weak evidence more places can win by chance. Not in either tracker.
  - **Replayed through the client engine (2026-12-30), 20 streams, 120 takes, 21,660 s shown:** with the DB of `v0.8.0-pre.2` and the correction in chan-necessity, 380 s are at a wrong place in the song, against 1,145 s before. The estimate from the same takes was about 380 s. All 20 timelines, and the time each name first appears, are identical to the run before. The rule was picked on these same streams, so an unseen stream may do worse. A song has several recordings in the DB: a take shown on another recording of its song is scored through the map between the two, not counted as wrong.
  - For the next training: score the time to a correct first lock and the first-lock position on repeated passages, not only the final range.
- **Next steps for FW16P (closed by the replay above):** (1) no training: add 4 s to its 8 s offsets, calibrate the scores, and replay the 8 held VODs and the VOD of `v080-regressions` through the full tracker against B3. (2) Only if the position fails there: one run whose 8 s cut starts between 2 s and 6 s. (3) A third seed.
- **FMW16P, seed 0: not kept.** Against FW16P_s0: Covers80 0.646 / 0.585 (+0.078, the best so far), dev top-1 at 8 s 69.8% (-3.5 points), primary +0.021. Two guards break: VOD AUROC at 24 s 0.915 (-0.043) and VOD 8 s 0.6990 (-0.036). Dev 24 s 85.0%, hard 8 s 44.0%, VOD 24 s 0.7919, unaccompanied top-5 91.5%. As in FS, SHS100K songs raise Covers80 and lower the Japanese and Korean covers. No second seed.
- **CPU cost** (ONNX FP32, one thread of the dev machine at nice 19 with a training run beside it, median of 35 calls): C 9.9 ms for 8 s and 19.3 ms for 16 s; F 14.5 ms and 28.6 ms. One call comes every 2 s, so all are far from the limit. WASM in the browser and INT8 are not measured.

## Lyric timing from sounds stored in the DB (idea, measured 2026-12-30)

- **Use:** the DB keeps how vowels and consonants of the original's voice move over time. The user gives lyrics without times, and dynamic programming places them on the song.
- **Set-up:** 56 originals (34 Japanese), voice separated with HDEMUCS, log-mel at 50 rows/s. The estimator is trained on the other songs in 5 folds. Vowels are IPA chart coordinates plus a "singing" flag; consonants add 3 values, one per class: stop, fricative, nasal/liquid/glide. The reference times come from MMS_FA, not from a person, and only lyric lines that MMS_FA could place are used.
- **Consonants are what makes it work.** Linear estimator, median error of a vowel start: vowels only 0.55 s, with consonants 0.05 s, with the consonant classes swapped 0.44 s. Line starts within 1 s: 51%, 69%, 52%.
- **Larger estimator** (two hidden layers) with consonants: median vowel error 0.04 s, line-start median 0.12 s, line starts within 0.3 s 55% and within 1 s 72%. 27 of 56 songs have at least 80% of their lines within 1 s.
- **Nearly half of the misses are wrong reference times.** Judged by each line's median shift, 490 of 2,537 lines are more than 1 s off, and 223 of them are in 4 songs whose lyric file does not fit the DB's recording. 怪獣の花唄, ベテルギウス and ア・プリオリ are shifted as a whole by 7.7, 55 and 15.7 s, which matches the zeros measured from streams above; they should have been left out. In さようなら、花泥棒さん the shift grows in steps (2, 14, 27, 38 s). On the missed lines of these songs MMS_FA scores the found place higher than the lyric time (0.43 against 0.25, 0.54 / 0.26, 0.46 / 0.20, 0.32 / 0.19).
- **Larger estimator without those 4 songs:** line starts within 1 s 80%, within 0.3 s 61%, median 0.08 s. The 4 songs were still in the training folds.
- **The other 267 missed lines** (128 of them by 1 to 2 s): on 123 MMS_FA scores below 0.25 at both places, so it cannot judge them (15% of the good lines are like that too); on 59 the lyric time scores higher, so the estimator is wrong; on 24 the found place scores higher; 61 are within 0.05 of each other.
- **What the app needs (chan-necessity, 2026-12-30):** a start time per lyric line and per recording, with a confidence so weak lines can keep their old time. One shift per song cannot fix さようなら、花泥棒さん or サムライハート; per-syllable times have no use there yet. Choosing another LRCLIB upload does not help either: every upload of the first three songs starts at 0 to 1.05 s, and a stated length can be wrong (`39694044` says 291 s but has the times of the 231 s version).
- **Pronunciation:** the app has no text-to-pronunciation code, and a Japanese dictionary (`kuromoji`, `lindera-wasm-ipadic`) is about 18 MB against a 2.1 MB script, so it belongs in the DB build. 12 of the 20 uploads of 怪獣の花唄 are romanised.
- **Check lines:** サムライハート in VOD `16880991`, 414 to 438 s, seven lines timed with Whisper turbo (not by a person, windows differ by 0.1 to 0.2 s). The repeated "Hey! Hey!" lines are not reliable.
- **Open:** Row rate and bits per value for storage are not measured; 7 values at 50 rows/s and 4 bits would be 175 B/s by calculation. Lyrics need a text-to-pronunciation step.
