# Benchmarks

One directory per benchmark. Each holds its runner, a README with the question, method, results and the command to reproduce them, and small committed results where there are any. Large caches go to `artifacts/benchmarks/<id>/`, which is gitignored.

| Benchmark | Question | Headline | Needs |
|---|---|---|---|
| [`cpu-latency`](cpu-latency/README.md) | Does the encoder fit one CPU core in real time? | `CQT-ResNet-P` INT8: 9.51 ms per 8 s window, 1.31 MB | CPU |
| [`synthetic-openset`](synthetic-openset/README.md) | How do candidate encoders hold up on degraded, key-shifted, open-set audio? | `CQT-ResNet-P` 93.3% Top-1 / 0.905 AUROC on `live_degraded_key` (DSP floor 61.7% / 0.820) | CPU (`dsp.py`), GPU (`neural.py`) |
| [`stream-timing`](stream-timing/README.md) | How close are detected song starts to human timestamps? | 11 / 11 songs, start MAE 5.51 s (v0.4.0) | local VOD ground truth |
| [`live-sing-range`](live-sing-range/README.md) | How accurate is the full timeline on whole VODs? | v0.8.0-pre.2 Overall 66.3, mean of two dev VODs and one test VOD | local VOD audio |
| [`same-db-baselines`](same-db-baselines/README.md) | Do public cover-ID and live-song-ID baselines beat v0.7.2 under the same DB and scorer? | Alone at most 24.0 Overall (CLEWS); in our pipeline 39.2 to 66.5; v0.7.2 63.3, v0.8.0-pre.2 66.3 | `score`: CPU; full rerun: GPU |
| [`db-access`](db-access/README.md) | How much does one stream read from the published DB? | 0.2 MB per minute, or 14 to 15 MB when reads are not kept (v0.8.0, 22 MB DB) | local VOD audio, CPU |
| [`acappella-real`](acappella-real/README.md) | Does Stage 1 find a song sung with no accompaniment? | Top-5 at 24 s: 2.7%, against 83.7% on accompanied covers of the same songs | local audio, GPU |

Run every benchmark from the repo root with `uv run python benchmarks/<id>/<script>.py`. `same-db-baselines` also has its own uv project for the model environment. `remove/` (Re-MOVE, its own python 3.8 uv project) and `hashprint/` hold two baselines that `covers80` and `same-db-baselines` score.

## Not run

Prior evaluations close to ours that live-caught has no score on. They stay off the site until we run them. Numbers are as published.

**Concert setlists** (Wang et al., ISMIR 2014, https://archives.ismir.net/ismir2014/paper/000211.pdf). 20 full concerts by known artists, each song matched against the artist's 1,152 studio tracks, offline. Not run: the concert audio is not distributed. Random 4.6% MAP; landmark audio fingerprint 6.0% MAP, 4.8% P@1; chroma cover-song ID 91.5% MAP, 90.4% P@1.

**Known-artist live song ID** (Rafii et al., ICASSP 2014; Tsai et al., ISMIR 2016, https://archives.ismir.net/ismir2016/paper/000098.pdf). A few seconds recorded on a phone at a concert, matched against that artist's studio tracks. Not run: both papers use Gracenote's internal benchmark. Rafii et al. 2014: top-1 accuracy 77.0% (6 s query), 86.0% (9 s query); 68.0% MRR as run by Tsai et al. Hashprint (Tsai et al. 2016): 79.0% MRR.

**ASID** (Yesiler et al., ICASSP 2021, https://arxiv.org/abs/2101.02098) and its 2026 re-evaluation (https://arxiv.org/abs/2611.17070). 75 concerts, 99.5 hours, searched by windows of 120 to 240 s; DAP and DLP are the precision of detected segments and of detected length, and neither counts false positives or scores boundaries. Not run: the dataset's metadata files are no longer online (`docs/prior-work.md` A4). Re-MOVE as published 80.3% DAP, 60.5% DLP; Re-MOVE re-run in 2026 77.9% / 57.3%; CLEWS 90.3% / 68.9%; NAVE 91.0% / 70.5%.

**DJ-mix monitoring** (Sonnleitner et al., ISMIR 2016, https://archives.ismir.net/ismir2016/paper/000187.pdf). 10 continuous DJ mixes with tempo and pitch changes, 723 references, scored each second; the tracks are exact recordings, not sung versions. Not run. Qfp (Sonnleitner et al. 2016): 87.6% accuracy per second.

Da-TACOS, SHS100K and Discogs-VI are larger version-ID sets, and BAF is a broadcast set with speech over music. They release features, YouTube links or access on request rather than audio.
