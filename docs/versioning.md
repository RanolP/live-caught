# Versioning

A release is tagged `vMAJOR.MINOR.PATCH`. That one number names the model weights, the Music Vector DB and the song catalog shipped together (see the release assets in `README.md`).

- **MINOR**: new model weights. Retraining changes the embedding space, so the DB is re-embedded from scratch and a DB from another MINOR cannot be used with these weights.
- **PATCH**: the same weights with DB or catalog rows changed, such as songs added (commit `2de898f` added 24 songs to the v0.5.0 DB this way). Any DB within one MINOR works with that MINOR's weights.
- A MINOR also marks a change to the inference pipeline that changes eval scores while keeping the weights and DB: `v0.7.0` adds offline boundary refinement (`src/live_caught/refine.py`) to the `v0.6.0` weights, head and DB, and its release re-attaches those `v0.6.0` assets under their original names.
- **MAJOR**: not decided yet; releases stay on `0.x`.
- **Pre-release**: `vMAJOR.MINOR.PATCH-pre.N`, N from 1, for a version whose final release is not out yet. Each new build takes the next N, also when only the DB changed; `v0.8.0` without a suffix is only the final release. A published version is never overwritten and its tag is never moved.

PATCH is kept rather than versioning as `MAJOR.MINOR` because eval scores depend on the DB as well as the weights: "Database songs found" changes when songs are added. A score is reported against the full `MAJOR.MINOR.PATCH` it was measured on.
