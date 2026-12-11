"""Regression: replaying the tracker with default params over a tuning cache reproduces the production timeline."""
import json

import pytest

from live_caught.admin import tuning as TU


def test_default_replay_reproduces_cached_timeline():
    caches = sorted(p.parent for p in TU.CACHE_DIR.glob("*/meta.json")) if TU.CACHE_DIR.is_dir() else []
    if not caches or not TU.DB_PATH.exists():
        pytest.skip("no tuning cache (scripts/build_tuning_cache.py) or release DB on this machine")
    ref = json.loads((caches[0] / "timeline.json").read_text(encoding="utf-8"))
    tl, stats = TU.replay_vod(caches[0], TU.base_config())
    assert tl["segments"] == ref["segments"]
    assert tl["live"] == ref["live"]
