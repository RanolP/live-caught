"""Build the LiveSingRangeEval dataset release (tag LSREval@<version>), and publish it with --publish.

  uv run python scripts/release_eval.py

The version and its recordings are in configs/lsreval.json. Only the labels go in, never audio.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

from release import BUILD_DIR, ROOT, digest, require_clean_main, run
from live_caught import range_eval as R  # release.py puts src/ on the path

CONFIG = ROOT / "configs/lsreval.json"
GT_DIR = ROOT / "eval/live_sing_range"
POSITIONS = ROOT / "eval/song_positions.json"


def read_jsonl(path: Path) -> dict[str, dict]:
    return {row["id"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}


def recording(gt: dict, works: dict[str, dict]) -> dict:
    """The final labels of one recording; the drafts and review state stay in the repository."""
    vid, ranges = gt["video_id"], gt["ranges"]
    if ranges[0]["start"] != 0 or ranges[-1]["end"] != gt["duration_s"] or any(a["end"] != b["start"] for a, b in zip(ranges, ranges[1:])):
        raise SystemExit(f"{vid}: the ranges do not cover the whole recording")
    for r in ranges:
        if not r.get("reviewed"):
            raise SystemExit(f"{vid}: the range at {r['start']} s is not reviewed")
        if R.label_class(r["label"]) == "song" and r["label"] not in works:
            raise SystemExit(f"{vid}: {r['label']} is not in catalog/works.jsonl")
    return {key: gt[key] for key in ("format", "video_id", "split", "streamer", "duration_s")} | {
        "ranges": [{key: r[key] for key in ("start", "end", "label")} for r in ranges],
    }


def build(config: dict) -> tuple[dict[str, str], str]:
    """The files of the dataset by name, and the release notes."""
    works, artists = (read_jsonl(ROOT / f"catalog/{name}.jsonl") for name in ("works", "artists"))
    recordings = [recording(R.load_gt(GT_DIR / f"{vid}.json"), works) for vid in config["recordings"]]
    splits = {}
    for gt in recordings:
        if splits.setdefault(gt["streamer"], gt["split"]) != gt["split"]:
            raise SystemExit(f"{gt['streamer']} is in both dev and test")

    songs = sorted({r["label"] for gt in recordings for r in gt["ranges"] if R.label_class(r["label"]) == "song"})
    positions = json.loads(POSITIONS.read_text(encoding="utf-8"))
    dump = lambda value: json.dumps(value, ensure_ascii=False, indent=1) + "\n"  # noqa: E731
    files = {f"ranges/{gt['video_id']}.json": dump(gt) for gt in recordings}
    files["songs.json"] = dump({
        song: {"title": works[song]["title"], "artists": [artists[a]["name"]["original"] for a in works[song]["artists"]]}
        for song in songs
    })
    files["song_positions.json"] = dump({vid: positions[vid] for vid in config["recordings"] if vid in positions})

    rows = []
    for gt in recordings:
        n = Counter(R.label_class(r["label"]) for r in gt["ranges"])
        vid = gt["video_id"]
        rows.append(f"| [`{vid}`](https://www.youtube.com/watch?v={vid}) | {gt['split']} | {gt['duration_s'] / 3600:.2f} h "
                    f"| {n['song']} | {n[R.UNKNOWN]} | {n[R.NOT_SINGING]} |")
    notes = "\n".join([
        f"# LiveSingRangeEval {config['version']}", "",
        "Hand labels for full, uncut singing streams. Every moment of a recording has one label: a song ID, "
        "`Unknown Song` (a song outside the live-caught database) or `Not Singing`.", "",
        "| Recording | Split | Length | Song ranges | Unknown Song ranges | Not Singing ranges |",
        "|---|---|---:|---:|---:|---:|", *rows, "",
        "- `ranges/<video_id>.json`: the labels, with start and end in seconds.",
        "- `songs.json`: title and artists of each song ID.",
        "- `song_positions.json`: the stream time at which each original recording would have started, for "
        f"{', '.join(f'`{vid}`' for vid in config['recordings'] if vid in positions)}.", "",
        "The dataset is for evaluation only, never training. Choose thresholds on `dev`, not on `test`. It contains no audio.", "",
    ])
    return files, notes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--publish", action="store_true", help="push clean main and create the GitHub release")
    args = parser.parse_args()
    if args.publish:
        require_clean_main()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    tag, name = f"LSREval@{config['version']}", f"LSREval_{config['version']}"
    files, notes = build(config)

    output = BUILD_DIR / name
    output.mkdir(parents=True, exist_ok=True)
    archive, manifest, notes_file = output / f"{name}.zip", output / "SHA256SUMS", output / "notes.md"
    with zipfile.ZipFile(archive, "w") as z:
        for path, text in sorted({**files, "README.md": notes}.items()):
            # ZipInfo's fixed default date keeps the archive identical between builds.
            z.writestr(zipfile.ZipInfo(f"{name}/{path}"), text, zipfile.ZIP_DEFLATED)
    manifest.write_text(f"{digest(archive)}  {archive.name}\n", encoding="utf-8")
    notes_file.write_text(notes, encoding="utf-8")
    print(f"{tag}: {len(config['recordings'])} recordings in {archive}", flush=True)

    if args.publish:
        run("git", "push", "origin", "main")
        # Clients read releases/latest for the model, so a dataset release never becomes the latest one.
        # gh refuses a tag that already has a release.
        run("gh", "release", "create", tag, "--target", "main", "--title", f"LiveSingRangeEval {config['version']}",
            "--notes-file", notes_file, "--latest=false", archive, manifest)


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Release build failed: {exc}") from exc
