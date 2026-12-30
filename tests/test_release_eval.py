import copy
import json
from pathlib import Path

import pytest


def test_dataset_holds_only_reviewed_labels_that_cover_each_recording(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import release_eval as E

    config = json.loads(E.CONFIG.read_text(encoding="utf-8"))
    files, notes = E.build(config)
    songs = json.loads(files["songs.json"])
    for vid in config["recordings"]:
        assert vid in notes
        gt = json.loads(files[f"ranges/{vid}.json"])
        assert {key for r in gt["ranges"] for key in r} == {"start", "end", "label"}
        assert {r["label"] for r in gt["ranges"]} <= {*songs, "Unknown Song", "Not Singing"}

    works = E.read_jsonl(E.ROOT / "catalog/works.jsonl")
    source = E.R.load_gt(E.GT_DIR / f"{config['recordings'][0]}.json")
    for change in ({"reviewed": False}, {"start": 1}, {"label": "not-a-song"}):
        bad = copy.deepcopy(source)
        bad["ranges"][0].update(change)
        with pytest.raises(SystemExit):
            E.recording(bad, works)
