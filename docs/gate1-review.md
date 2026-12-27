# Gate 1 review and specification

Written by Gemini 4 Neon (`thought_level` xhigh) on 2026-12-27, from the plan and data as they stood that day. What main checked and decided is in [encoder-training-plan.md](encoder-training-plan.md), "Gate 1 after the review"; that section wins where the two differ.

## Findings (Sorted by Severity)

### S0 — Critical (Will break training or invalidate Gate 1 results if not fixed before spending GPU time)

1. **GradCache + sequential micro-batch BatchNorm causes domain-pure micro-batches, talk-AUROC collapse risk, and 12× tail-biased `running_mean`/`running_var` corruption** *(Addresses Q4)*
   - **Claim:** The GradCache loop in [cover_vram_dry_run.py:39-48](../scripts/cover_vram_dry_run.py) splits `[refs, qrys, negs]` sequentially into micro-batches of 128 and runs both Pass 1 (`no_grad`) and Pass 2 (backward) in `.train()` mode. For the 688-shingle batch (`640` music + `48` open-set negatives), micro-batch #5 is **100% negatives (48/48)**, micro-batches #0–2 are **100% references**, and micro-batches #3–4 are **100% queries**. Worse, `CQTResNetCover` places `nn.BatchNorm1d(576)` directly before `Linear(576, 128, bias=False)` ([models.py:359-360](../src/live_caught/models.py)), where stats are over `B` vectors only (no spatial dims). Normalizing a talk-only micro-batch with talk-only stats repeats the exact `InstanceNorm2d` failure that collapsed talk AUROC `0.97 → 0.53` ([experiments.md:36](../docs/experiments.md)) and creates the MoCo BatchNorm shortcut leak (He et al., CVPR 2020).
   - **Evidence:** Simulating the exact loop in [cover_vram_dry_run.py:39-48](../scripts/cover_vram_dry_run.py) for 50 steps (`640` samples $\sim \mathcal{N}(0, 1)$, `48` negatives $\sim \mathcal{N}(2, 0.25)$; true global mean `0.129`, var `1.205`) yields `running_mean = 0.416` (**+0.286 error, 3.2× bias toward the negative domain**), `running_var = 0.837` (**−31%**, missing between-domain variance), and `num_batches_tracked = 600` (12× expected). By contrast, v0.6.0 ([artifacts/cycle3/train.py:118](../artifacts/cycle3/train.py)) passed `torch.cat([ar, aq, norm(ng)])` in a single mixed batch.
   - **Required change:** (1) **Stratify every micro-batch** to equal size (e.g., `432 = 4 × 108` or `6 × 72`) with identical proportions of clean refs, augmented queries, unaccompanied vocals, and open-set negatives; (2) **freeze BN running-stat updates in Pass 1** (save/restore `running_mean`, `running_var`, `num_batches_tracked` around the `no_grad` pass) and scale `bn.momentum = 0.1 / n_micro` in Pass 2; (3) before Gate 1, run a 50-step sanity check asserting `train()` vs `eval()` embedding cosine ≥ 0.98 on a mixed validation batch and comparing `auroc_vs_notsinging` against a no-GradCache `CQTResNetPrecision(32)` control.

2. **Feeding unchecked `data/covers/` with `peak_z < 4.5` at 2× weight amplifies wrong-song label noise** *(Addresses Q2, Q6)*
   - **Claim:** [encoder-training-plan.md:25](../docs/encoder-training-plan.md) routes every `data/covers/` file with `align_song_pair_zeromean` `peak_z < 4.5` to the unaligned cover branch at **2× weight**. Because `data/covers/` labels come from YouTube title search without audio verification, **every wrong-song search collision has `peak_z < 4.5`** and would receive double weight.
   - **Evidence:** In [data/covers/manifest.jsonl](../data/covers/manifest.jsonl) (3,278 post-exclusion files / 704 works), 62 works (299 files) have ≤2-character title variants (`비`, `마음`, `Villain`, `虹`, `奏`, `恋`, `唱`). Spot-checking just those immediately surfaced blatant wrong-song pairs under the same `work_id`: `비 (폴킴)` vs `비(悲) [김정민]`, `마음 (아이유)` vs `마음짓기 (心做し)`, `K/DA - VILLAIN` vs `Villain - teniwoha`, and `虹 - Aqua Timez` vs `虹 / 菅田将暉`. In addition, 2 post-work-exclusion files belong to eval streamers missed because [collect_covers.py](../scripts/collect_covers.py) lacks the `STREAMER` filter ([verify_acappella.py:161](../scripts/verify_acappella.py)): `H6i0CozPI2E` (`PJX 유람`) and `FMpl3axJ1mE` (`달콤레나`).
   - **Required change:** Exclude `data/covers/` from Gate 1 (use only melody/alignment-verified data). Before Gate 2 uses `data/covers/`, apply the `STREAMER` filter (dropping `H6i0CozPI2E`, `FMpl3axJ1mE`) and require either `align_song_pair_zeromean` `peak_z >= 4.5` (aligned branch) OR Qmax chroma confirmation (`z >= 4.5, above == 0`, unaligned branch), **dropping** unconfirmed `peak_z < 4.5` files.

3. **No evaluation, DB, or export script can load `CQTResNetCover`, and `benchmarks/acappella-real/run.py` silently mismatches `--model` and `--db`** *(Addresses Q1, Q6)*
   - **Claim:** All 7 downstream scripts hardcode `CQTResNetPrecision`, and [benchmarks/acappella-real/run.py:40-41,63,70](../benchmarks/acappella-real/run.py) defaults `--db` to the v0.6.0 `.lcvdb.npz` without checking model/DB compatibility. Passing `--model new.pt` without rebuilding `--db` silently queries new-encoder embeddings against v0.6.0 DB embeddings (~0% score).
   - **Evidence:** Direct inspection confirmed `CQTResNetCover` is absent from [benchmarks/acappella-real/run.py:70](../benchmarks/acappella-real/run.py), [benchmarks/covers80/run.py:222](../benchmarks/covers80/run.py), [artifacts/cycle3/recall.py:46](../artifacts/cycle3/recall.py), [scripts/export_onnx.py](../scripts/export_onnx.py), [src/live_caught/dbbuild.py](../src/live_caught/dbbuild.py), [scripts/build_demo_timelines_fast.py](../scripts/build_demo_timelines_fast.py), and [scripts/train_singing_head.py:197](../scripts/train_singing_head.py) (which also hardcodes `in_dim=384`).
   - **Required change:** Add a shared `load_encoder(path, device)` dispatcher (detecting `CQTResNetCover` via `"neck.0.block.0.weight" in sd` and deriving `blocks` from stage keys) across the 3 Gate 1 eval scripts (`acappella-real`, `covers80`, `recall.py`). In [benchmarks/acappella-real/run.py](../benchmarks/acappella-real/run.py), add `--db-from-bank` (re-embedding `data/cqt_bank/db.npy` on GPU in ~20–30 s like [recall.py:9](../artifacts/cycle3/recall.py)) and raise an error if `--model` is non-default while `--db` is still the v0.6.0 default.

4. **Gate 1 thresholds are obsolete, blocked on an uncomputed 2.8 h DeFormer VOD run, and too tight on 17-VOD recall for a 1,500-step from-scratch run** *(Addresses Q3, Q6)*
   - **Claim:** [encoder-training-plan.md:57](../docs/encoder-training-plan.md) gates on `B_unacc` (DeFormer vocals of A1+A2, which does not exist yet and costs 2.8 h GPU, line 86), says `"debug masking first"` (referring to failed Wiener masking), omits `benchmarks/acappella-real` and `Covers80`, lacks any DeFormer-artifact check, and demands `17-VOD 24 s top-5 ≥ 0.750` at 1,500 steps.
   - **Evidence:** On [artifacts/cycle3/recall.py](../artifacts/cycle3/recall.py), even 100%-accompanied-optimized models trained on **720 works** (only 126–128 excluded) barely clear `0.750` after **3,000–5,000 steps** at `lr=1.5e-3`: `mix.log` (3,000 steps) = `0.7528`, `neg.log` (3,800 steps) = `0.7563` (`AUROC 0.932`), `wide.log` (`2.93M`, 5,000 steps) = `0.7557` (`AUROC 0.926`). Gate 1 has **~20% fewer accompanied works** (269 excluded), devotes 45% of its batch to vocals/a cappella, and uses `lr=3e-4` in the plan (line 38), risking false-killing a working model at 1,500 steps. Meanwhile, **all 50 `acappella_test` works ALREADY have both 60 s DeFormer clips in [data/vocals_deformer/manifest.jsonl](../data/vocals_deformer/manifest.jsonl) and 84 real human recordings in [eval/acappella_test.json](../eval/acappella_test.json)** (plus 11 non-DeFormer `original_vocal` stems across 8 of those works), enabling a zero-extra-GPU DeFormer-vs-real artifact test.
   - **Required change:** Replace Gate 1 thresholds with the concrete `acappella-real` + `deformer-heldout` anti-artifact ratio + relaxed `17-VOD` + `Covers80` criteria in the Revised Gate 1 Spec below. Defer the 2.8 h A1+A2 DeFormer separation to Gate 4.

---

### S1 — High (Material leakage, data-quality, capacity, or benchmark-validity issues)

5. **`eval/acappella_test.json` has 3 duplicate stream-clip pairs, 1 "almost a cappella" track driving 23% of the v0.6.0 baseline, and 28.6% channel overlap with `covers_acappella` train** *(Addresses Q1)*
   - **Claim:** Work-level exclusion is clean (`0` overlap with the 211 VOD exclusions; 50 distinct closure groups; 0 test `video_id`s in `data/covers`), **but** the 84-file test set contains duplicate performances, one non-pure a cappella outlier, asymmetric baseline leakage for v0.6.0, and heavy singer/channel overlap with `covers_acappella` train.
   - **Evidence:**
     - **3 duplicate performances** inside `eval/acappella_test.json` (by `same_recording` envelope xcorr on `artifacts/acappella-verify/cov/*.npz`): `f7ea62ff` `ey_jN0e1MLU` ↔ `P02L99SRW9E` (**0.950**, VLUP 라즈 24-09-07); `49ac6a12` `Y8lxkQ6CFcg` ↔ `5Zj-oJg0Wlo` (**0.870**, Ayunda Risu flos); `8d3c6f07` `IxLaUb-1ago` ↔ `9zKDFx5gA8U` (**0.354**, Hoshimachi Suisei 2020/07/08, giving Suisei 2/3 weight in that 3-file work).
     - **Contaminated outlier**: `-FxVzdvSnTs` is titled `（ほぼ）アカペラ` ("almost a cappella") and scores `62.5%` `top5_24s` on v0.6.0 ([livecaught.json:685-693](../benchmarks/acappella-real/results/livecaught.json)). Just **3 works** (`8edef3f4` `53.8%`, `bc464ed4` `46.2%`, `cbfb2a48` `31.3%`) generate **2.62 pp of the 2.74% baseline (96%)**; the remaining 47 works average `0.09%`.
     - **Channel/singer overlap**: **17 channels** appear in both `test` and `train` of [verdicts.jsonl](../data/covers_acappella/verdicts.jsonl), covering **24 / 84 test files (28.6%)** (e.g., `コーくん` 3/4, `彼凪汰-HINATA-` 2/8, `FANG` 2/8, `毎日歌ってみた` 2/11, `Vsinger Library` 2/5, `神巧の歌雜翻譯基地` 2/4), plus shared VTubers across clipper channels.
     - **v0.6.0 seen-work asymmetry**: **50/50** test works were in `data/cqt_bank/db.json` when v0.6.0 trained (**47/50** in `!isval` train, **21/50** in `pairs.json`). Thus v0.6.0's `83.7%` on `accompanied` covers is **in-distribution**, whereas Gate 1 models enforcing `frozen_exclusions()` are **zero-shot**. This also means **you must NOT warm-start Gate 1 or a fast-fail probe from v0.6.0 weights**.
     - **`NOT_SOLO` filter bug**: [verify_acappella.py:187-193](../scripts/verify_acappella.py) removes the 9 `NOT_SOLO` videos from `test` only, leaving 5 of them (`ZxQ-U-RwRrc` choir, `YJkqfDW76s8` multi-track overdub, `92DavnNahJM`, `iTMoHjwzye4`, `NSnHzdWgBrg`) inside `split == "train" & form == "solo"`. Also, line 186 (`assert_clean` before split) crashes if `verify_acappella.py verdict` is ever re-run.
   - **Required change:** Keep `eval/acappella_test.json` frozen for continuity, **but** (a) deduplicate those 3 duplicate clips and report sensitivity with/without `-FxVzdvSnTs` in benchmark output (or mark them in the scorer's work-mean weighting); (b) exclude the 17 test channels (and the 9 `NOT_SOLO` video IDs) from `covers_acappella` training; (c) never warm-start from `v0.6.0`; (d) fix [verify_acappella.py:186](../scripts/verify_acappella.py) to check `assert_clean` against `EXCLUSIONS` only (or on `train` only).

6. **`data/vocals_deformer` contains silent/instrumental clips (`vocal_share = 0.0000`) that poison positive pairs** *(Addresses Q2)*
   - **Claim:** Filtering [data/vocals_deformer/manifest.jsonl](../data/vocals_deformer/manifest.jsonl) only by `frozen_exclusions()` leaves 663 clips, including pure instrumental tracks and Vocaloid/instrumental-break windows where DeFormer outputs near-silence. Pairing `(Original, silent DeFormer clip)` pulls silence/noise toward music and degrades `auroc_vs_notsinging`.
   - **Evidence:** Among the 663 non-excluded clips, **7 have `vocal_share < 0.05`** (including `Wh5zxEx_-d4` and `3q2lZusQaJ4` at `0.0000`, `cQKGUgOfD8U` `ECHO` at `0.0141`, `XogSflwXgpw` at `0.0299`) and **13 have `vocal_share < 0.10`**. On 9 checked clips (`vocal_share >= 0.15`), band-envelope xcorr against `artifacts/acappella-verify/orig` confirms **exact `+0.00 s` lag (`[0]*9` @ 10 fps)** at `start_s`.
   - **Required change:** Filter `data/vocals_deformer` to `vocal_share >= 0.10` (`650` clips / `650` works) AND enforce an **8 s shingle active-vocal gate** during sampling (require ≥ 50% of frames in the sampled 8 s DeFormer shingle to exceed `-20 dB` relative to the clip's 90th-percentile frame energy).

7. **`CQTResNetCover(48)` (4.81M params) has elevated overfitting risk on 711 works before SHS100K, plus an oversized temporal RF (~12.4 s)** *(Addresses Q4)*
   - **Claim:** Scaling from 1.33M to 4.81M params (3.6×) on only 711 non-excluded works (253 solo a cappella works) risks memorizing the small training catalog, and its temporal RF (~12.4 s) exceeds the 8.0 s shingle by 1.55× and the 5.0 s `--fast-lock` window by 2.5×.
   - **Evidence:** (1) [experiments.md:35](../docs/experiments.md): `CQT-ResNet-P-L` (2.93M) overfitted on 135 songs (`80.6%` vs `87.5%` for 1.33M). (2) [wide.log](../artifacts/cycle3/wide.log) vs [neg.log](../artifacts/cycle3/neg.log): `CQTResNetPrecision(48)` (2.93M) beat `base_c=32` on synthetic `val_top1` (`0.894` vs `0.856`) yet scored **lower** on real 17-VOD `24s top-1` (`0.7032` vs `0.7110`) and `AUROC` (`0.926` vs `0.932`). (3) In [models.py:342-357](../src/live_caught/models.py), stem `(25,5) s=2` + stages `[1,2,2,2]` with `dilation=(1,2)` already reach ~213 frames (8.5 s) before `self.neck`, and two `TemporalBottleneck` blocks (`k=5, d=1,2`) add +3.84 s → **~12.4 s RF** (`T=125 → 16` frames for 5 s input).
   - **Required change:** Keep `CQTResNetPrecision(32)` as the Gate 1 control arm (run **first** as the fast-fail canary, no GradCache). If `CQTResNetCover(48)` trails `CQTResNetPrecision(32)` on real evals while beating it on internal `val_top1`, drop directly to `CQTResNetCover(48, blocks=(1,2,2,1))` (`3.32M`, `19.1 ms` QUInt8, [cover.txt](../benchmarks/cpu-latency/results/cover.txt)) or `CQTResNetCover(32)` before Stage 2. Also fix optimizer param groups (`weight_decay=0.0` for all `ndim < 2` params: BN affine, biases, `ChannelFreqGeMPool.raw_p`; [cover_vram_dry_run.py:23](../scripts/cover_vram_dry_run.py) decays everything at `1e-2`). Note: `ChannelFreqGeMPool` in `bf16` tested finite on all-zero and `1e-4`-sparse inputs (`y/dx/dp` all finite), but running GeM/ASP in `fp32` and re-checking ONNX QUInt8 parity on **trained** weights (not random weights as in [cover.py:32](../benchmarks/cpu-latency/cover.py)) is required before export.

---

### S2 — Medium (Scoring limitations, statistical resolution, stale plan items)

8. **Scoring biases and statistical resolution of `eval/acappella_test.json` (84 files / 50 works)** *(Addresses Q1)*
   - **Claim:** The test set has (a) unmasked silence/talk capping oracle recall around ~75–85%, (b) slope-1 tempo-lock penalty in `top5_24s` ([gpu_batch.py:157-161](../src/live_caught/gpu_batch.py)), (c) selection bias toward pitch-stable original-key singers, (d) a truncated-window edge case (`cGBcAQKQ324`, `steps=7 < M=9`, [acappella-real/run.py:85](../benchmarks/acappella-real/run.py)), and (e) statistical resolution sufficient for ≥15 pp gate jumps vs v0.6.0, **not** for 2–5 pp model ablations.
   - **Evidence:**
     - **Silence/talk ceiling**: `match.jsonl` gives median `silent = 18.7%` across the 84 test files (`22/84 > 25%`, max `37.9%`), and [acappella-real/run.py:87](../benchmarks/acappella-real/run.py) averages every 2 s step equally.
     - **Selection bias**: [verify_acappella.py](../scripts/verify_acappella.py) rejected **357 / 871 (41%)** of referenced `solo` candidates (`song_not_confirmed`), testing only top-2 global-chroma transpositions (`oti[:2]`, line 109). Consequently, **43 / 84 (51%)** test files sit within ±0.5 semitone of the Original (`voc_shift ∈ {0, 1}`).
     - **CI method & power**: Because windows within a track are autocorrelated and tracks within a work share melody/DB-neighborhood difficulty, the independent unit is the **work ($N = 50$)**. Use a **work-level cluster bootstrap** ($B = 10{,}000$ resamples of the 50 work-mean scores $s_w$; paired work-level bootstrap on $\Delta_w = s_{w,A} - s_{w,B}$ for model comparisons). Computed numbers:
       - v0.6.0 `top5_24s`: `2.74%`, work SD `10.7%`, SE `1.52%`, 95% cluster-bootstrap CI **`[0.1%, 6.1%]`**.
       - For a working model at `20–50%` recall with realistic work-level SD `0.28–0.38` (cf. `accompanied` across 45 works: SD `0.251`, SE `3.7 pp`; worst-case binary SD `0.50` → SE `7.1 pp`): single-model 95% CI half-width is **`±7.8 to ±10.5 pp`** (`±13.9 pp` worst case); 80%-power MDE ($\alpha=0.05$) vs v0.6.0 is **`11–14 pp`** (resolves Gate 1's `+15–17 pp` and Gate 4's `+25 pp` gains); paired MDE between two close models ($r=0.5\text{–}0.7$) is **`8.5–14 pp`** (**cannot** resolve 2–5 pp ablations).
   - **Required change:** Report **both `top5_8s`** (tempo-drift-free) and **`top5_24s`** (pipeline-matched) with **work-level cluster-bootstrap 95% CIs**, skip or flag `steps < M` files consistently, and never use `acappella-real` alone to pick between <8 pp ablations. Always pair with `recall.py` (`auroc_vs_notsinging`), since `acappella-real` has no open-set negatives.

9. **Stale, contradictory, or low-value items in `docs/encoder-training-plan.md` to drop or correct** *(Addresses Q2, Q6)*
   - **Claim & Evidence:**
     - **Drop Wiener Original−MR anchors** ([plan:27](../docs/encoder-training-plan.md)): failed Gate 0 ([plan:89](../docs/encoder-training-plan.md), 221 < 250 works; shifted control passes 20,046/20,055; TJ/KY bass left 0.35–0.36 vs DeFormer 0.016).
     - **Drop stereo mid-side extraction & harmonic sparsification** ([plan:28](../docs/encoder-training-plan.md)): although 200/200 sampled `.opus` files in `data/opus`, `data/covers/audio`, and `data/covers_acappella/audio` are stereo (RFC 7845 `OpusHead` byte 9 = 2), we already have 650 DeFormer clips + ~1,130 melody-verified real a cappella tracks + ~156 non-DeFormer studio/MR-removed vocals; raw stereo DSP adds pipeline complexity for inferior separation.
     - **Drop `20% at 5 s windows for --fast-lock` inside Stage 2** ([plan:38](../docs/encoder-training-plan.md)): different `T` (`125` vs `200`) forces a tiny separate micro-batch (~13 samples) through `BN1d(576)` and collides with `CQTResNetCover`'s 12.4 s RF; only revisit if 5 s `--fast-lock` actually regresses in Gate 4.
     - **Drop Gate 3 `late IBN`** ([plan:59](../docs/encoder-training-plan.md)): IBN already collapsed talk AUROC (`0.97 → 0.53`, [experiments.md:36](../docs/experiments.md)).
     - **Reconcile step counts, LR, and Gate 0 status**: Stage 1 says `2,500 steps` ([plan:37](../docs/encoder-training-plan.md)) vs Gate 1 `1,500 steps` ([plan:57](../docs/encoder-training-plan.md)); `lr=3e-4` ([plan:38](../docs/encoder-training-plan.md)) is 4–5× lower than the `1.2e-3–1.5e-3` used from scratch in [train_db_only.py:630](../scripts/train_db_only.py) and [cycle3/train.py:9](../artifacts/cycle3/train.py); Gate 0 ONNX latency already **passed** (`22.99/25.11 ms`, min cos `0.9999620` in [benchmarks/cpu-latency/results/cover.txt](../benchmarks/cpu-latency/results/cover.txt)) but is omitted from "Status and resume"; update Risk 3 ([plan:67](../docs/encoder-training-plan.md)) from "Synthetic Original−MR vocals" to DeFormer artifact overfitting; fix minor line ref `models.py:272` → `278` ([plan:10](../docs/encoder-training-plan.md)). (Note: checked Covers80 title overlap with `catalog/works.jsonl` — `I_Love_You` and `Lady` are different compositions, so **0 Covers80 overlaps** exist in the current catalog.)
   - **Required change:** Update `docs/encoder-training-plan.md` to drop the above items and adopt the revised Gate 1 spec below.

---

## Direct Answers Summary (Q1–Q6)

- **Q1 (Test set & CI):** Work-disjoint and usable for Gate 1 (`+15–17 pp`) and Gate 4 (`+25 pp`) jumps, but has 3 duplicate stream-clip pairs, 1 "almost a cappella" outlier (`-FxVzdvSnTs`), 28.6% channel overlap with `covers_acappella` train, unmasked silence (~18.7% median), pitch-stability selection bias (51% within ±0.5 st), v0.6.0 seen-work asymmetry (47/50 works seen by v0.6.0), and missing `CQTResNetCover`/DB-parity wiring in `benchmarks/acappella-real/run.py`. Use **work-level cluster bootstrap ($N=50$, $B=10{,}000$)**; 95% CI is `±8–11 pp`, 80%-power MDE vs v0.6.0 is `11–14 pp` (cannot resolve 2–5 pp ablations).
- **Q2 (Gate 1 inputs, mix & unaligned pairing):** Drop Wiener anchors, stereo mid-side, and unchecked `data/covers/` from Gate 1. Use **exact-aligned** `Original↔MR` (25%), `Original↔Live` (15%), `Original↔DeFormer` (20%, `vocal_share ≥ 0.10`, active shingles only), **Qmax-backtracked / lag-aligned real a cappella** (25%: 15% `solo` + 7% `arranged` + 3% non-DeFormer `original_vocal`), and self-sup `db.npy` (15%) + 48 open-set negatives. **How to pair unaligned files:** For Gate 1, **backtrack the Qmax DP path** on the already-computed 5 fps chroma in `artifacts/acappella-verify/{cov,voc,orig}/*.npz` (tested on 20 random train `solo` files: **median 49.2 s** span vs `voc`, **127.7 s** vs `orig`, 20/20 ≥ 16 s; runs in <20 s CPU with Numba) — avoiding cold-start random-match noise — and use 1D envelope-xcorr lag for `original_vocal` (`156/159` have `voc_shift == 0`). Reserve `bpwr-k` MIL for **Gate 2** after Gate 1 warmup and Qmax verification of `data/covers/`.
- **Q3 (Gate 1 pass/kill & DeFormer artifact check):** Replace unmeasured `B_unacc` with `benchmarks/acappella-real` (`top5_24s ≥ 20%`, `top5_8s ≥ 15%`, lower 95% CI `> 10%`) + a **same-50-works DeFormer-artifact check** comparing the 50 excluded clips already in `data/vocals_deformer/` against the 84 real recordings of those exact 50 works (`acappella_real.top5_8s / deformer_heldout.top5_8s ≥ 0.35`; kill/debug if DeFormer `≥ 40%` while real `< 10%`), plus `17-VOD 24s top-5 ≥ 0.720`, `AUROC ≥ 0.910`, `Covers80 meanpool ≥ 0.360`.
- **Q4 (`CQTResNetCover(48)` & GradCache BN risks):** Yes — **stratify micro-batches** and **freeze BN running stats in Pass 1 / scale momentum by `1/n_micro` in Pass 2** before any training; test `CQTResNetPrecision(32)` first without GradCache; exclude 1D params/`raw_p` from weight decay; monitor 4.81M overfitting against `CQTResNetPrecision(32)` and `CQTResNetCover(48, blocks=(1,2,2,1))`.
- **Q5 (Smallest fast-fail GPU experiment):** Cannot warm-start from `v0.6.0` (trained on 47/50 test works). Run a **from-scratch 800-step canary** at **432 shingles/step** (`192` pairs + `48` open-set negatives):
  - **Canary A (Recipe check — `CQTResNetPrecision(32)`, no GradCache, single 432-shingle forward):** ~`0.25 s/step` (cf. `cycle3/neg.log` `0.24 s/step` @ 560 shingles) → `800 × 0.25 s = 3.3 min` + `~2.5 min` eval = **`~6 GPU min`**. Falsifies the data/recipe/DeFormer-artifact hypothesis first.
  - **Canary B (Arch + Stratified GradCache-BN check — `CQTResNetCover(48)`, `micro=108`, 4 equal micro-batches):** scaled from measured `0.84 s/step` @ `688` shingles → `0.84 × (432/688) = 0.527 s/step` compute (`~0.63 s/step` with +20% memmap/aug overhead) → `800 × 0.63 s = 8.4 min` (compute floor `7.0 min`, ceiling `10.0 min`) + `~3 min` eval = **`~11.5 GPU min`** (`10–13 min`).
  - Both canaries together = **`~17.5 GPU min`** (or extend passing arms directly to 1,500 steps for full Gate 1: **`~9 min` Precision(32) + `~19 min` Cover(48) ≈ 28 GPU min total**).
- **Q6 (Wrong / drop):** Unverified `data/covers/` `peak_z < 4.5` at 2× weight, Wiener anchors, stereo mid-side extraction, 5 s mixed-length windows in Stage 2, Gate 3 `late IBN`, `B_unacc` dependency in Gate 1, `lr=3e-4` from scratch, and missing `CQTResNetCover` eval/DB wiring.

---

## Revised Gate 1 Specification (Implementer-Ready)

### 0. Pre-Flight Prerequisites (CPU / <2 min)
1. **Shared encoder loader** (`src/live_caught/models.py` or helper): detect `CQTResNetCover` vs `CQTResNetPrecision` from `state_dict` keys (`"neck.0.block.0.weight" in sd`, infer `base_c` from `stem.0.weight.shape[0]` and `blocks` from `stages.*` indices). Wire into [benchmarks/acappella-real/run.py](../benchmarks/acappella-real/run.py), [benchmarks/covers80/run.py](../benchmarks/covers80/run.py), and [artifacts/cycle3/recall.py](../artifacts/cycle3/recall.py).
2. **DB-from-bank eval mode**: add `--db-from-bank` to [benchmarks/acappella-real/run.py](../benchmarks/acappella-real/run.py) (re-embedding `data/cqt_bank/db.npy` on GPU using `--model`, refusing default v0.6.0 `--db` when `--model` changes), plus `--deformer-heldout` mode scoring the 50 excluded clips in `data/vocals_deformer/` on the exact same DB and 50 works, plus work-level cluster bootstrap 95% CIs ($B=10{,}000$) and deduplicated-clip reporting.
3. **Precompute memmap CQT banks + Qmax anchors (CPU, `nice -n 19 taskset -c 12-23`, ≤4 workers)**:
   - `data/cqt_bank/voc_deformer.npy` + `.json`: uint8 (`round(log_cqt * 15)`) for all 650 clean DeFormer clips (`vocal_share >= 0.10`), plus per-2s-step active-energy mask (≥50% of 8 s window frames within 20 dB of clip's 90th-percentile energy).
   - `data/cqt_bank/acap_train.npy` + `.json` + `pairs_acap.json`: uint8 log-CQT for all filtered train a cappella files + Numba Qmax-backtracked `(t_orig_25fps, t_cov_25fps)` 8 s anchors:
     - For `solo` and `arranged`: backtrack `orig` if `orig_z >= 4.5` (full-song span), else `voc` if `voc_z >= 4.5` (adding `start_s`); emit anchor every 2 s along path where ≥45% of the 8 s span has `R[i,j]=True`, local slope ∈ `[0.75, 1.33]`, and cover window has ≥50% loud frames.
     - For `original_vocal` (`same >= 0.40`, `voc_shift == 0`): align via `same_recording` 1D envelope-xcorr lag + `start_s`; emit active 8 s anchors every 2 s.
4. **GradCache BN unit test** (50 steps, CPU or 10 s GPU): verify `num_batches_tracked == 50`, no domain-pure micro-batches, and `train()` vs `eval()` cosine ≥ 0.98 on a mixed val batch.

### 1. Training Inputs & Exact Filters
Every loader asserts `assert_clean(work_ids, source_keys)` against `frozen_exclusions()` (**269 excluded works**: 211 VOD closure + 58 `acappella_test` closure) at startup.

| Pool | Source File | Filter | Expected Yield |
|---|---|---|---|
| **Orig ↔ MR** | `data/cqt_bank/pairs.json` + `db.npy` | `work_id ∉ bad_w`, keys `∉ bad_k`, same `work_id`, `T > 260` | 262 pairs / 227 works |
| **Orig ↔ Live** | `data/cqt_bank/pairs_live.json` + `live.npy` | `work_id ∉ bad_w`, keys `∉ bad_k`, same `work_id`, `T > 260` | 234 pairs / 134 works |
| **Orig ↔ DeFormer** | `data/vocals_deformer/manifest.jsonl` + `db.npy` | `work_id ∉ bad_w`, `key ∉ bad_k`, `key ∈ db.json`, `vocal_share >= 0.10`, active 8 s shingle mask | 650 clips / 650 works |
| **Orig ↔ Real Solo** | `data/covers_acappella/verdicts.jsonl` | `split == "train"`, `form == "solo"`, `not synth`, `cover_kind != "vocals_only"`, `video_id ∉ NOT_SOLO`, `channel ∉ test_channels`, `≥1` Qmax anchor | ~330 files / ~220 works |
| **Orig ↔ Real Arranged** | `data/covers_acappella/verdicts.jsonl` | `split == "train"`, `form == "arranged"`, `not synth`, `channel ∉ test_channels`, `≥1` Qmax anchor | ~680 files / ~330 works |
| **Orig ↔ Non-DeFormer Stem** | `data/covers_acappella/verdicts.jsonl` | `split == "train"`, `form == "original_vocal"`, `not synth`, `voc_shift == 0`, `same >= 0.40`, `channel ∉ test_channels` | ~150 files / ~110 works |
| **Self-Sup Tracks** | `data/cqt_bank/db.npy` | `work_id ∉ bad_w`, `key ∉ bad_k`, `T > 260` | 969 tracks / 685 works |
| **Open-Set Negatives** | `data/cqt_bank/neg_{ko,bgm,noise,speech}.npy` + `cqt_cache_librispeech` | `T > 201`, `!isval(clip_id)` | 3,115 + 155 clips |

- **Excluded from Gate 1:** `data/covers/` (unverified labels), Wiener anchors, stereo mid-side views, and `5 s` windows.
- **Internal work-disjoint validation split (checkpoint sanity only):** reserve 10% of non-excluded works by `sha1(work_id) % 10 == 0` (~68 works; never pick checkpoints on Covers80 or test VODs).

### 2. Batch Composition, Augmentations & Stratified GradCache
- **Step batch size:** **432 shingles** = **192 positive pairs** (192 distinct `work_id`s sampled without replacement per step, guaranteeing zero same-work false negatives) + **48 open-set negatives**:
  - `48` pairs (25%): `Orig ↔ MR` (random side swap 50/50, ±0.32 s jitter).
  - `29` pairs (15%): `Orig ↔ Official Live` (50/50 side swap, ±0.32 s jitter).
  - `38` pairs (20%): `Orig ↔ DeFormer Vocal` (Original as clean/light-aug ref, DeFormer vocal as query; 25% of steps also swap sides so DB/query are symmetric).
  - `48` pairs (25%): `Orig ↔ Real A Cappella` (`29` `solo` + `13` `arranged` + `6` `original_vocal`, using Qmax/xcorr anchors with ±0.40 s jitter; Original as ref, vocal as query, 25% side swap).
  - `29` pairs (15%): Self-supervised single tracks (`db.npy`, ±0.48 s offset).
  - `48` open-set negatives (exact `cycle3/train.py:55-57` mix: Korean/general/LibriSpeech speech, BGM, speech+BGM at −15..+5 dB, noise).
- **Augmentations (power-domain `expm1`/`log1p`, matching [cycle3/train.py:80-99](../artifacts/cycle3/train.py)):**
  - **Clean/ref side:** light tilt/EQ + SpecAugment (`apply_live_domain=False`, or light pitch shift matched with query on paired anchor).
  - **MR & Live query side:** ±6 st pitch (`±12` bins), ±6% tempo, **donor overlay reduced to `p = 0.15` (MR) / `p = 0.10` (Live)**, speech overlay `p = 0.40` (−15..+6 dB), 8-band EQ, SpecAugment, per-shingle CMVN.
  - **DeFormer & Real A Cappella query side:** **donor overlay = `0.0`**, **±6 st pitch**, **±10% tempo**, mic bandpass/8-band EQ, light temporal reverb blur (`p = 0.35`), SpecAugment, and **low-bin noise floor fill** (add `neg_noise` at −30..−12 dB in power domain to bass bins `0..36` with `p = 0.70` so unaccompanied inputs never have exact-zero bass artifacts), then per-shingle CMVN.
- **Stratified GradCache (for `CQTResNetCover(48)`):**
  - Partition the 432 shingles into **`4` equal micro-batches of `108`** (`48` refs + `48` qrys + `12` open-set negs in EVERY micro-batch, stratified across all 5 positive sources).
  - Pass 1 (`torch.no_grad()`): save BN `running_mean`/`running_var`/`num_batches_tracked`, run all 4 micro-batches in `bf16` autocast (with `ChannelFreqGeMPool` and `AttentiveStatsPool` in `fp32`), restore BN buffers, compute loss gradient `z.grad`.
  - Pass 2: set `bn.momentum = 0.1 / 4 = 0.025` (or restore `0.1` after), recompute each micro-batch with autograd and `.backward(g_i)`, clip grad norm `1.0`, `opt.step()`.

### 3. Loss, Optimizer & Schedule
- **Loss:** Symmetric InfoNCE (`ShingleContrastiveLoss(temperature=0.07)` in [train.py:10-44](../src/live_caught/train.py)) over the 192 pairs + 48 open-set negatives (plus safety mask zeroing off-diagonal logits for any duplicate `work_id` if a pool ever wraps).
- **Optimizer:** `AdamW`, **2 param groups**: `weight_decay = 1e-2` on `ndim >= 2` weights, **`weight_decay = 0.0`** on `ndim < 2` (biases, BN affine, `ChannelFreqGeMPool.raw_p`).
- **LR & Steps (from scratch, seed 0):**
  - **Canary / Early-stop check at step `800`**, **Gate 1 completion at step `1,500`**:
  - Linear warmup `100` steps → cosine decay `1.0e-3 → 3.0e-5` over `1,500` steps.
  - **Run order:**
    1. **Arm A (`CQTResNetPrecision(32)`, no GradCache, single 432-shingle forward):** eval at step `800` (~6 GPU min total); if it passes Canary Kill checks, finish to `1,500` (~9 GPU min total).
    2. **Arm B (`CQTResNetCover(48)`, stratified GradCache `micro=108`):** only start if Arm A passes the step-800 Canary; eval at step `800` (~11.5 GPU min) and `1,500` (~19 GPU min total).
  - **Resource envelope:** `nice -n 19 taskset -c 12-23`, `OMP_NUM_THREADS=2`, `2` loader workers, `torch.cuda.set_per_process_memory_fraction(3.8 * 2**30 / total_mem)`, `np.memmap` banks (RSS < 5 GiB).

### 4. Evaluation Commands (All Measurable With Existing Disk Data, ~3 GPU min per checkpoint)
```bash
# 1. Real unaccompanied singing (50 held-out works, 84 files + 89 accompanied) + 50-work DeFormer anti-artifact check
nice -n 19 taskset -c 12-23 env OMP_NUM_THREADS=2 uv run python benchmarks/acappella-real/run.py \
  --model artifacts/gate1/<arm>_step<N>.pt --db-from-bank --deformer-heldout \
  --out artifacts/gate1/<arm>_step<N>_acappella.json

# 2. 17-VOD Stage-1 recall & open-set Not-Singing AUROC (263 song performances, 7,750 windows)
nice -n 19 taskset -c 12-23 env OMP_NUM_THREADS=2 uv run python artifacts/cycle3/recall.py \
  artifacts/gate1/<arm>_step<N>.pt

# 3. Covers80 cross-arrangement diagnostic (p160 meanpool & maxcos MAP, ~50 s)
nice -n 19 taskset -c 12-23 env OMP_NUM_THREADS=2 uv run python -I benchmarks/covers80/run.py \
  embed-ours --model artifacts/gate1/<arm>_step<N>.pt --out-tag gate1_<arm>_step<N>
nice -n 19 taskset -c 12-23 env OMP_NUM_THREADS=2 uv run python -I benchmarks/covers80/run.py \
  rank --model gate1_<arm>_step<N>
```

### 5. Exact Pass / Kill Numbers

| Metric | Baseline (v0.6.0) | Step-800 Canary Kill | Gate 1 Pass (Step 1,500) | Gate 1 Kill (Step 1,500) |
|---|---:|---:|---:|---:|
| **`acappella-real` `top5_24s`** (50 works, deduped) | `2.7%` (CI `[0.1, 6.1]`) | `< 10.0%` (and `top5_8s < 8%`) | **`≥ 20.0%`** & 95% CI low `> 10.0%` | `< 12.0%` |
| **`acappella-real` `top5_8s`** (tempo-drift-free) | `2.2%` | `< 8.0%` | **`≥ 15.0%`** | `< 10.0%` |
| **DeFormer Anti-Artifact Ratio** (`real_top5_8s / deformer50_top5_8s`) | N/A | DeFormer `≥ 40%` & real `< 10%` | **`≥ 0.35`** (both arms) | `< 0.25` when DeFormer `≥ 40%` |
| **17-VOD `24s top-5`** (`recall.py`) | `0.756` (`neg.pt`) | `< 0.640` | **`≥ 0.720`** | `< 0.680` |
| **17-VOD `24s AUROC vs Not Singing`** (`recall.py`) | `0.932` (`neg.pt`) | `< 0.850` | **`≥ 0.910`** (`8s ≥ 0.830`) | `< 0.880` |
| **`acappella-real` `accompanied top5_24s`** (45 unseen works) | `83.7%` *(seen)* | `< 55.0%` | **`≥ 70.0%`** | `< 60.0%` |
| **`Covers80 p160 meanpool MAP`** | `0.330` | `< 0.280` | **`≥ 0.360`** | `< 0.300` |
| **Arch selection (`Cover(48)` vs `Precision(32)`)** | — | `Cover(48)` AUROC drops `> 3 pp` vs `Precision(32)` → debug GradCache BN | Advance `Cover(48)` if it matches/beats `Precision(32)` on ≥2 of (`acappella-real`, `17-VOD`, `Covers80`) without AUROC loss; else test `Cover-M (3.32M)` before Gate 2 | — |

---

## What Was Not Verified

1. **No audio listening:** None of the 84 `acappella_test` clips (including high-v0.6.0-hit files `DBoU56m-QgI`, `K6IVB34z5uI`, `-FxVzdvSnTs`), none of the 1,538 kept a cappella files, and none of the DeFormer clips were listened to by a human or inspected as raw waveforms.
2. **No GPU execution:** No training, VRAM dry run, or benchmark inference was run (`acappella-real`, `recall.py`, `covers80`, `cover_vram_dry_run`). Step timings for `432` shingles and `CQTResNetPrecision(32)` are scaled from the recorded `0.84 s/step` (`micro=128`) / `0.73 s/step` (`micro=64`) at `688` shingles and `artifacts/cycle3/neg.log` (`0.24 s/step` @ 560 shingles).
3. **No raw `.opus`/`.flac` decoding:** `ffmpeg` was not on the sandbox PATH and `soundfile` was not installed. DeFormer-to-Original alignment (`+0.00 s`, 9/9 clips) was verified at 10 fps using precomputed `artifacts/acappella-verify/{voc,orig}/*.npz` band envelopes (not 25 fps CQT frames), and stereo channel count was checked by parsing RFC 7845 `OpusHead` headers on 200 sampled files per directory rather than all 8,425 audio files.
4. **No full `data/covers/` audio verification:** Neither `align_song_pair_zeromean` nor Qmax matching was run on the 3,278 non-excluded files in `data/covers/`, so its overall wrong-song rate is unmeasured (only proven non-zero via short-title homonym collisions).
5. **No trained-weight ONNX QUInt8 parity or full-pipeline LSRE check:** `CQTResNetCover(48)` ONNX QUInt8 cosine (`0.9999620`) is only verified on random weights; trained-weight quantization error, 5 s `--fast-lock` recall, and full Stage 1+2+3 `LiveSingRangeEval` (`Trust`/`Overall`) remain unmeasured until Gate 1/4.
6. **Limited Qmax-backtracking sample & streamer regex coverage:** Qmax path backtracking was verified on 20 random `train` `solo` files (not `arranged` or all 1,130 train files), and eval-streamer leak detection in `data/covers/` only checked the 9 names in [verify_acappella.py:161](../scripts/verify_acappella.py) (unlisted aliases or clip channels of eval streamers were not exhaustively audited).
