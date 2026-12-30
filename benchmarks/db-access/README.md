# db-access

How many bytes does one stream read from the published DB, and how long do the lookups take? DB size alone does not answer this ([issue #1](https://github.com/RanolP/live-caught/issues/1)).

## Method

`run.py` replays the dev VODs A1 (94 min) and A2 (109 min) in stream order through `HttpVectorDB` on the v0.8.0 DB (910 songs). Every 2 s step searches Stage 1 with the 8, 16 and 24 s contexts and fetches the Stage-2 data of every candidate. The tracker skips some of these lookups, so the figures are an upper bound. Lookup time is compute on 4 CPU threads with the DB on local disk; network time is measured separately.

Recall uses windows that lie fully inside a hand-labelled range of a database song, every third step.

## Results

The published v0.8.0 DB stores each Stage-1 vector in 32 bytes (22.3 MB in all). The 16-byte DB is built from the same input (18.0 MB). The client keeps its reads and uses `nprobe=8` by default.

Bytes and time for one stream, `nprobe=2` unless stated:

| Setting | Stream | Total read | Average per minute | Requests per step | Lookup per step | RAM |
|---|---|---|---|---|---|---|
| 16 bytes, `keep_reads=False` | A1 | 854.1 MB | 9.11 MB | 12.19 | 24.5 ms | 2.0 MB |
| 16 bytes, `keep_reads=False` | A2 | 1,095.6 MB | 10.04 MB | 13.17 | 24.7 ms | 1.9 MB |
| 16 bytes, keep reads | A1 | 17.0 MB | 0.18 MB | 0.36 | 24.2 ms | 18.8 MB |
| 16 bytes, keep reads | A2 | 17.2 MB | 0.16 MB | 0.32 | 24.3 ms | 18.9 MB |
| 32 bytes, keep reads | A1 | 21.0 MB | 0.22 MB | 0.39 | 24.7 ms | 22.8 MB |
| 32 bytes, keep reads | A2 | 21.1 MB | 0.19 MB | 0.34 | 25.0 ms | 22.9 MB |
| 32 bytes, keep reads, `nprobe=8` (default) | A1 | 21.7 MB | 0.23 MB | 0.4 | 46.5 ms | 23.5 MB |
| 32 bytes, keep reads, `nprobe=8` (default) | A2 | 21.7 MB | 0.20 MB | 0.34 | 46.2 ms | 23.4 MB |
| 32 bytes, keep reads, `nprobe=16` | A1 | 21.7 MB | 0.23 MB | 0.4 | 76.7 ms | 23.5 MB |
| 32 bytes, keep reads, `nprobe=16` | A2 | 21.7 MB | 0.20 MB | 0.34 | 75.6 ms | 23.5 MB |

Opening the DB reads another 0.41 MB. With reads kept, a stream reads about 0.9 MB per minute in the first 10 minutes and 0.04 or less in the last 10. One song's Stage-2 read from GitHub Pages took 3.6 ms at the median and 4.3 ms at p95 (40 reads from one machine).

The labelled song is ranked first / is among the candidates, in % of windows:

| Context | Stream | Exact in-memory index | 16 bytes, `nprobe=2` | 16 bytes, `nprobe=16` | 32 bytes, `nprobe=2` | 32 bytes, `nprobe=8` | 32 bytes, `nprobe=16` |
|---|---|---|---|---|---|---|---|
| 8 s | A1 | 69.9 / 84.8 | 43.6 / 65.2 | 55.1 / 78.7 | 49.0 / 67.2 | 61.5 / 77.7 | 62.8 / 81.8 |
| 8 s | A2 | 76.8 / 86.8 | 59.9 / 72.5 | 66.8 / 81.1 | 61.3 / 72.5 | 69.9 / 81.1 | 72.2 / 84.5 |
| 16 s | A1 | 87.3 / 93.3 | 69.0 / 87.0 | 77.1 / 90.1 | 76.8 / 90.1 | 82.4 / 92.3 | 84.9 / 92.3 |
| 16 s | A2 | 86.9 / 97.0 | 81.8 / 91.4 | 84.2 / 93.8 | 84.2 / 93.8 | 86.6 / 95.8 | 88.1 / 96.1 |
| 24 s | A1 | 92.7 / 95.6 | 76.4 / 90.5 | 82.5 / 91.6 | 86.9 / 94.5 | 89.8 / 94.9 | 90.9 / 95.3 |
| 24 s | A2 | 94.2 / 99.1 | 85.2 / 96.6 | 88.6 / 97.2 | 89.2 / 97.2 | 92.0 / 98.5 | 92.6 / 98.8 |

- Without kept reads the client downloads the same blobs again and again: 47 to 61 times the 16-byte DB per stream.
- Both causes of the recall gap count: the 16-byte vectors and probing only 2 leaves.
- The site's scores come from the exact index, so these byte counts do not describe the system that earned them. The effect on the final timeline is not measured.

The site's rows "Reference data read, first 30 min" and "Read requests, first 30 min" are the v0.8.0-pre.2 DB (32 bytes, `nprobe=8`, opening included; `first_30min` in `results/v0.8.0-pre.2.json`, run with `--settings keep_reads_nprobe8`), mean of A1 (18.7 MB, 897 requests) and A2 (20.9 MB, 1,029 requests). The v0.7.2 DB (16 bytes) read 12.0 MB in 622 requests. The first 30 minutes hold most of the reads, because blobs are kept. The other models load their whole reference DB once, so their figures are its size and one request.

## Reproduce

Needs the VOD audio and the v0.8.0 release files. Export the DB with `scripts/export_http_db.py` (add `--pq-m 16` for the 16-byte one), then:

```sh
uv run python benchmarks/db-access/run.py data/demo_vods/3TCowdo4WN4.opus data/demo_vods/8Xlc9NOKjMY.opus --onnx artifacts/release/cqt_resnet_p_db_only_8s_v0.8.0_singing_uint8.onnx --db <exported db dir> --exact artifacts/release/live_caught_music_db_v0.8.0.lcvdb.npz artifacts/release/catalog_works_v0.8.0.jsonl --probe-url https://ranolp.github.io/live-caught/db/v0.8.0-pre.1/ --out benchmarks/db-access/results/v0.8.0-pq32.json
```
