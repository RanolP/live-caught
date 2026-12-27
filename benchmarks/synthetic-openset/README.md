# synthetic-openset

Open-set stress test on synthetic audio: 60 catalog songs, 30 unknown songs and 30 talk clips drawn from a split of 300 songs with seed 42, under four degradations (`clean_same_key`, `key_shifted`, `live_degraded_key`, `heavy_degraded`). It reports Top-1, offset hit, AUROC and TPR at 1% false alarm, with and without AS-Norm.

- `dsp.py`: the zero-training 2DFTM-Chroma floor. About 17 s on CPU. At 6 s with AS-Norm M=3, `live_degraded_key` is 61.7% Top-1 / 0.820 AUROC and `heavy_degraded` is 30.0% / 0.633.
- `neural.py`: trains CQT candidates on 240 disjoint songs (seed 1234) and scores them on the same seed-42 evaluation split as `dsp.py`. It needs a CUDA GPU. Results are in `docs/experiments.md` section 2: `CQT-ResNet-P` reaches 93.3% / 0.905 on `live_degraded_key`.

```bash
uv run python benchmarks/synthetic-openset/dsp.py
uv run python benchmarks/synthetic-openset/neural.py
```

Nothing is written; the printed numbers are the result. Audio comes from `src/live_caught/synth.py`, so no data download is needed.
