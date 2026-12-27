# acappella-real

Does Stage 1 find the song when a person sings it with no accompaniment? The set is `eval/acappella_test.json`: 84 real solo recordings of 50 works, none of them made by a separator and none of their works allowed in training.

Every 2 s step asks whether the sung work, or a linked version of it, is among the first 1 or 5 candidates of the release DB. Accompanied covers of the same works (`data/covers`, 45 of the 50 works) go through the same path as the reference. Each work weighs the same. Stage 2 and the tracker are not involved.

| Input | Files / works | Top-1, 8 s | Top-5, 8 s | Top-1, 24 s | Top-5, 24 s |
|---|---:|---:|---:|---:|---:|
| Unaccompanied | 81 / 50 | 0.6% | 2.2% | 1.1% | 2.7% (0.1 to 5.9) |
| Accompanied covers | 89 / 45 | 69.1% | 78.8% | 77.5% | 83.7% (76.1 to 90.4) |

LiveCaught (v0.6.0 encoder and DB, the encoder v0.7.2 ships). Brackets are 95% intervals from resampling works. Three of the 84 recordings are second uploads of the same performance and are left out. Three works give almost all of the 2.7%. Differences under about 10 points between two models are not resolved by 50 works.

LiveCaught was trained on the released versions of most of these works, while the next encoder will not be. The comparison is therefore harder for the next encoder.

The accompanied covers come from search and were not checked one by one. How the set was made is in [docs/encoder-training-plan.md](../../docs/encoder-training-plan.md).

```bash
nice -n 19 taskset -c 12-23 uv run python benchmarks/acappella-real/run.py
```

About 1 minute and 1.5 GiB of GPU memory. Needs `data/covers_acappella/audio` and `data/covers/audio`. Per-file scores: [results/livecaught.json](results/livecaught.json).
