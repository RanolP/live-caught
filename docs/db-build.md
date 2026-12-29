# DB build pipeline

The music DB is rebuilt from the catalog, never edited in place (see `docs/catalog-metadata.md`, "Rebuild, never remap"). The build runs in three steps, proposed by the user ("prepare: download + convert to pcm을 충분히 잘 병렬화 with limit로 수행 / embed: gpu로 배칭 임베딩 / compile: httpdb로 변환").

## Gate

`scripts/check_catalog.py` must pass before `prepare` runs. It is a precondition, not a step.

## Steps

1. **prepare**: download every source URL in the catalog, in parallel with a concurrency limit. It keeps the downloaded opus file only, keyed by the source video id. PCM is not stored: 16 kHz float32 PCM is about 15 MB for a 4-minute song (about 20 GB for 1,300 sources).
2. **embed**: decode opus to PCM, compute the CQT and run the model, batched on the GPU. Its output is keyed by (source video id, model id). The CQT settings belong to the model, so they live in this step. Whether the CQT runs fast enough on the GPU is not yet measured.
3. **compile**: read the catalog, attach each source's embeddings to its work's `song_id`, and write the full-vector `.lcvdb.npz` plus the HTTP B+Tree DB (a read-only projection).

Each source also gets band-level rows (`src/live_caught/position.py`): 12 bands, 12.5 rows a second, 2 bits a value, about 9 KB for a 4-minute song. They tell repeated passages of one song apart. The HTTP DB keeps them in packs of their own (`s2_lv_pack_XXXX.bin`), so a client reads them only for the recording it is following.

## Why the cache keys are source ids

Download and embedding results are keyed by the source video id, not by `song_id`. A merge, a moved URL or a renamed source key changes only the catalog, so only `compile` reruns. `prepare` runs only for new sources. `embed` runs for new sources, and for every source when the model changes.

## Incremental embed across versions

`embed` reuses the previous version's results ("embed도 이전 버전에서 incremental이 가능하면 좋겠음"). This works because the embedding store holds no metadata: metadata lives only in the catalog ("metadata는 완전히 분리했으니"), so the store's schema is fixed once here and a catalog change never invalidates it. Each row carries only the source it came from (source video id), the model id, its time offset and its vectors.

## Embeddings are build outputs; the opus cache is the durable store

Adding songs freely and improving the model fundamentally must both stay possible ("저런 성질을 지니면 자유롭게 곡을 추가하는 것과 모델 학습을 근본적으로 개선하는 걸 같이 할 수 없어. 개선해."). An earlier draft keyed rows by an embedding space version and required every new model to pass a compatibility check against old rows; that tied model training to the old space, so it is dropped.

Instead, vectors are disposable outputs of a model, and only the catalog and the local opus files persist:

- The model id names the network weights plus everything that shapes its vectors (CQT frontend settings, window and hop).
- Adding songs under one model embeds only the new sources.
- A new model gets a new model id and re-embeds every source from the local opus cache on the GPU, with no download and no compatibility constraint on training.
- The model, the `.lcvdb.npz`, the HTTP DB and the values tuned for that model (the Stage-1 weight in `src/live_caught/tracking.py:210`, the singing head in `src/live_caught/singing.py`) ship together. Loading a DB with a different model id fails.

Stage-2 tracks (`src/live_caught/signals.py`) are model-free DSP, so they are keyed by (source video id, DSP version) and survive a model change.

The cost is keeping the opus files locally across releases: about 2 MB per source at 64 kbps, about 2.5 GB for 1,300 sources and 25 GB at 10×. The opus files are a private local cache and are never published.

The v0.5.0 and v0.6.0-dev `.lcvdb.npz` files predate this schema (rows carry integer arrangement ids, no source), so they cannot be extended under this schema; `build_db.py` embeds every source from the opus cache instead.

## Implementation (`scripts/build_db.py`, `src/live_caught/dbbuild.py`)

`build_db.py prepare|embed|compile|verify|check-model|all --model <pt>`. Decisions made:

- Source key `yt:<id>` / `nico:<smNNN>`; download concurrency 3 (`--jobs`).
- Caches under `data/` (gitignored): `opus/<key>.opus`, `emb/<model_id>/<key>.npz` (source, model_id, offsets, float32 vectors), `s2/<dsp_version>/<key>.npy` (packed int8).
- Model id = `m-` + hash of weights sha256, arch, frontend config, no CMVN, window 8 s, hop 2 s, shingle z-score, bf16 autocast. DSP version = hash of `signals.py` + frontend config.
- `embed`: CPU worker processes decode opus and compute the CQT (and Stage-2); the GPU runs the model in batches of 128. The CQT stays on the CPU: it was not the bottleneck (see measurements).
- `compile` writes `artifacts/build/<model_id>/db.lcvdb.npz` (stamped with model id + DSP version; `ExternalVectorDB.load(expect_model_id=...)` raises on mismatch) and `site/` (manifest carries `model_id`).
- Measured (1,418 sources, 5.3 GB opus, 12 CPU workers + RTX GPU): prepare 53 min cold, full re-embed 135 s (95 ms/source, GPU busy 49 s, GPU peak 0.29 GB), compile 1 s npz + 24 s HTTP DB.
