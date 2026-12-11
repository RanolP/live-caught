# Stage-2 GPU speed-up: handoff (2026-12-10)

## State
- No edits were made to `src/live_caught/gpu_align.py` or `scripts/build_demo_timelines_fast.py`; both are as they were.
- No GPU run was done. The work stopped while waiting for `cycle1_par.sh` / `build_db.py` to finish.
- A profiling wrapper exists in the session scratchpad and may be lost: `artifacts/stage2_speed/prof.py`. It monkeypatches `GpuAligner._run` and `prefetch` with a `cuda.synchronize` and timers, counts groups, items and nfft sizes, and then calls `main()` of the build script. Run it with the normal CLI args plus `--max-s 1200` (about 600 steps).

## Measured (from existing logs only, nothing new)
- 8Xlc9NOKjMY (6551 s, 3272 steps), reference log `data/eval_timelines_cycle1/8Xlc9NOKjMY.log`: total 65 s; stage2_gpu 52.4 s, extract 5.1, vote 3.7, cqt 1.2, encode 1.1; 99922 alignments prefetched (hits) with 0 CPU fallbacks; peak GPU 786 MiB.
- That is about 30 alignments per step and 9816 `prefetch` calls, so about 5.3 ms per call. Each call splits into several nfft groups: full-track (coarse=None) jobs get an nfft from each ref length, so there are many small groups. Each group runs about 40 kernel launches, a Python fill loop over its items and one `.cpu()` sync.
- Hypothesis, not yet profiled: the time goes to launch, sync and Python overhead, not FFT compute. This would explain why 3 processes in parallel give no gain (GPU time-slicing across contexts).

## Parity notes
- The output JSON has a `cost` block (wall_s, cpu_s, ...) that always differs. The byte compare has to drop `cost` first, e.g. `jq -S 'del(.cost)'` on both files followed by `cmp`. `scripts/check_timeline_parity.py` is a looser check (2 s boundaries, 99.5 % top-1).
- Reference outputs: `data/eval_timelines_cycle1/<vid>.json`, built with `--db artifacts/build/m-1d678809d516e411/db.lcvdb.npz --works catalog/works.jsonl --singing --emit-live`.
- Risk to bit identity: merging groups changes `lmax` (the padded length used in the z-score sums) and the batch size J of the cuFFT and einsum calls. Either can change float rounding. Plan: first check bit equality of `AlignmentScore` directly (old cache vs new cache on the same jobs) before running whole VODs.

## Plan (ordered, lowest risk first)
1. Profile with `prof.py`: time per group, groups per step, distribution of J, and the split between sync and fill.
2. Changes that keep each group's shapes identical, which should stay bit-identical:
   - add `GpuAligner.prefetch_many([(q, jobs), ...])` for the 3 contexts of a step;
   - make all ref tracks resident on the GPU once, as one concatenated tensor with offsets;
   - build `win` by gather instead of the per-item Python loop;
   - keep the results on the GPU and do one `.cpu()` per step.
   Keep `prefetch` as is, because `scripts/build_tuning_cache.py` calls it and reads `_cache`.
3. Larger change, which may break bit identity, so ask main first: compute full-range xcorr curves for all (step, cand) pairs ahead of time in big batches across steps. The tracker's (coarse, radius) window then becomes a masked argmax on the GPU. Precompute `extract_multisignal` for every (step, ctx) window and the Stage-1 candidates for every step on the GPU up front.
4. User target, from main: all 17 dev VODs in about 17 s in one process. This needs:
   - batching across VODs (one step loop advancing every tracker);
   - caching CQT and embeddings on disk under `artifacts/`, keyed by (vid, model);
   - porting the tracker to tensor state;
   - a `--video-ids` multi-VOD entry point that writes the same per-VOD JSON.

## Done-when (from the brief)
- Full 8Xlc9NOKjMY output equals the reference (with `cost` dropped) and `total` is under 65 s.
- `PYTHONPATH=src uv run --no-project --with numpy,pytest python -m pytest -q tests` gives 25 passed, 1 skipped.
- Before any GPU run, wait until `pgrep -f "cycle1_pa[r].sh|build_db.py"` prints nothing.
