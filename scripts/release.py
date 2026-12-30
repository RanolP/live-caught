"""Build the release files, recordings of LiveSingRangeEval, eval tables, and release notes."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from export_onnx import RELEASE_SUFFIXES, export_onnx
from export_site_timelines import export_timelines, work_ids
from score_site_eval import DATASET, RELEASES, ROOT, score_release

SITE_CONFIG = ROOT / "configs/site_timelines.json"
ASSET_DIR = ROOT / "artifacts/release"
BUILD_DIR = ROOT / "data/release_build"
ENCODER = "cqt_resnet_p_db_only_8s_{}"
INPUT_NAMES = {
    "weights": ENCODER + ".pt",
    "head": "singing_head_{}.pt",
    "start_net": "start_net_{}.pt",
    "db": "live_caught_music_db_{}.lcvdb.npz",
    "works": "catalog_works_{}.jsonl",
    "artists": "catalog_artists_{}.jsonl",
}
SCORE_ROWS = {
    "Overall": "overall",
    "Time labelled correctly": "right",
    "Database songs found": "db_found",
    "Songs outside the database flagged": "unk_marked",
    "No misidentification": "no_misid",
    "No false alarm": "no_false",
    "Boundary Detection": "bscore",
    "Song Consolidation": "one_piece",
    "Position Detection": "position",
}


def pct(score: float | None) -> str:
    if score is None:
        return "N/A"
    number = f"{score * 100:.1f}"
    return number.replace("-", "−") + "%"


def edit_html(html: str, version: str, scores: dict[str, float | None]) -> str:
    table = re.search(r'(<table id="eval-releases">)(.*?)(</table>)', html, re.S)
    if table is None:
        raise SystemExit("web/index.html: missing #eval-releases table")
    body = table[2]
    header = re.search(r"<thead><tr>(.*?)</tr></thead>", body)
    if header is None:
        raise SystemExit("web/index.html: missing #eval table header")
    versions = re.findall(r'<th scope="col">([^<]+)</th>', header[1])
    column = versions.index(version) if version in versions else len(versions)
    if column == len(versions):
        body = body.replace("</tr></thead>", f'<th scope="col">{version}</th></tr></thead>', 1)
        body = body.replace(f'colspan="{len(versions) + 1}"', f'colspan="{len(versions) + 2}"')

    seen = set()

    def edit_row(match: re.Match[str]) -> str:
        label = match[2]
        cells = re.findall(r"<td>([^<]*)</td>", match[3])
        if label not in SCORE_ROWS or label in seen or len(cells) != len(versions):
            raise SystemExit(f"web/index.html: unexpected #eval row {label!r}")
        seen.add(label)
        cells[column:column + 1] = [pct(scores[SCORE_ROWS[label]])]
        return match[1] + "".join(f"<td>{value}</td>" for value in cells) + "</tr>"

    body = re.sub(r'(<tr><th scope="row">([^<]+)(?:<sup>\d+</sup>)?</th>)(.*?)</tr>', edit_row, body)
    if seen != SCORE_ROWS.keys():
        raise SystemExit(f"web/index.html: missing #eval rows {sorted(SCORE_ROWS.keys() - seen)}")
    return html[:table.start(2)] + body + html[table.end(2):]


def edit_readme(readme: str, version: str, scores: dict[str, float | None]) -> tuple[str, str]:
    section = re.search(
        r"^## Benchmark Summary \(`v[^`]+`\)\n(?P<intro>.*?)^(?P<table>\| Row \|[^\n]*\n(?:\|[^\n]*\n)+)",
        readme, re.M | re.S,
    )
    if section is None:
        raise SystemExit("README.md: missing Benchmark Summary table")
    header, separator, *rows = [line.strip("|").split("|") for line in section["table"].splitlines()]
    versions = [cell.strip().strip("*`") for cell in header[1:]]
    column = versions.index(version) if version in versions else len(versions)
    if column == len(versions):
        versions.append(version)
        separator.append("---:")
    latest = versions[-1]
    headings = [f"`{tag}`" for tag in versions]
    lines = ["| Row | " + " | ".join(headings[:-1] + [f"**{headings[-1]}**"]) + " |",
             "|" + "|".join(separator) + "|"]
    notes = ["| Row | " + " | ".join(headings) + " |", lines[1]]
    seen = set()
    for label, *cells in rows:
        label = label.strip()
        if label not in SCORE_ROWS or label in seen:
            raise SystemExit(f"README.md: unexpected Benchmark Summary row {label!r}")
        seen.add(label)
        cells = [cell.strip().strip("*") for cell in cells]
        cells[column:column + 1] = [pct(scores[SCORE_ROWS[label]])]
        if len(cells) != len(versions):
            raise SystemExit(f"README.md: unexpected column count for {label!r}")
        notes.append("| " + " | ".join([label, *cells]) + " |")
        numbers = [float("-inf") if cell == "N/A" else float(cell.rstrip("%").replace("−", "-")) for cell in cells]
        if numbers[-1] > max(numbers[:-1], default=float("-inf")):
            cells[-1] = f"**{cells[-1]}**"
        lines.append("| " + " | ".join([label, *cells]) + " |")
    if seen != SCORE_ROWS.keys():
        raise SystemExit(f"README.md: missing Benchmark Summary rows {sorted(SCORE_ROWS.keys() - seen)}")

    updated = [f"## Benchmark Summary (`{latest}`)\n", section["intro"], "\n".join(lines) + "\n"]
    return readme[:section.start()] + "".join(updated) + readme[section.end():], "\n".join(notes)


def write_outputs(path: Path, outputs: dict[str, dict]) -> None:
    """eval/releases/<version>.json: the ranges and shown places of each recording, one recording per line."""
    lines = (f' {json.dumps(vid)}: {json.dumps(out, separators=(",", ":"))}' for vid, out in outputs.items())
    path.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def release_output(timeline: dict) -> dict:
    return {
        "ranges": [{"start_s": round(r["start_s"], 1), "end_s": round(r["end_s"], 1), "label": r["label"]} for r in timeline["ranges"]],
        "positions": [{k: p[k] for k in ("t", "s", "zero", "src")} for p in timeline["positions"]],
    }


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_asset(path: Path, expected: str) -> None:
    if digest(path) != expected:
        raise SystemExit(f"Refusing to overwrite a different asset: {path}")


def run(*command: str | Path, env: dict[str, str] | None = None) -> None:
    args = list(map(str, command))
    print(shlex.join(args), flush=True)
    subprocess.run(args, cwd=ROOT, env=env, check=True)


def require_clean_main() -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain", "--untracked-files=all"):
        raise SystemExit("--publish requires a clean working tree")
    if git("branch", "--show-current") != "main":
        raise SystemExit("--publish requires the main branch")


def version_arg(value: str) -> str:
    if re.fullmatch(r"v(?:0|[1-9]\d*)(?:\.(?:0|[1-9]\d*)){2}(?:-pre\.[1-9]\d*)?", value) is None:
        raise argparse.ArgumentTypeError("expected vMAJOR.MINOR.PATCH or vMAJOR.MINOR.PATCH-pre.N")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", type=version_arg)
    for key in INPUT_NAMES:
        # releases up to v0.7.2 have no start net
        parser.add_argument(f"--{key.replace('_', '-')}", type=Path, required=key != "start_net")
    parser.add_argument("--merges", type=Path, help="JSON mapping merged work IDs to kept work IDs")
    parser.add_argument("--reuse-assets-from", type=version_arg, help="reattach an existing version's inputs under their original names; ONNX is exported as the new version")
    parser.add_argument("--out", type=Path, help="preview all outputs here instead of updating the checkout and artifacts/release")
    parser.add_argument("--publish", action="store_true", help="push clean main, create the GitHub release, and dispatch Pages")
    parser.add_argument("--prerelease", action="store_true", help="with --publish: mark the GitHub release as a pre-release and leave the live site alone")
    args = parser.parse_args()
    if args.prerelease and not args.publish:
        parser.error("--prerelease needs --publish")
    if args.publish and args.prerelease != ("-pre." in args.version):
        parser.error("a pre-release is versioned vX.Y.Z-pre.N and published with --prerelease; vX.Y.Z is the final release")
    db_versions = next(line for line in (ROOT / ".github/workflows/deploy-db-pages.yml").read_text().splitlines() if "DB_VERSIONS:" in line)
    if args.publish and not args.prerelease and args.version not in db_versions.split():
        parser.error(f"add {args.version} to DB_VERSIONS in deploy-db-pages.yml first, or its DB will not be on the site")
    if args.out and args.publish:
        parser.error("--out and --publish are mutually exclusive")
    if args.publish:
        require_clean_main()
    output = args.out.resolve() if args.out else BUILD_DIR / args.version
    if args.out and output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "data"):
        parser.error("--out must be outside the checkout or under data/")
    assets = output if args.out else ASSET_DIR
    asset_version = args.reuse_assets_from or args.version
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="build-", dir=output) as directory:
        stage = Path(directory)
        inputs = {key: stage / template.format(asset_version) for key, template in INPUT_NAMES.items() if getattr(args, key)}
        for key, path in inputs.items():
            source = getattr(args, key)
            target = assets / path.name
            if args.reuse_assets_from:
                old = ASSET_DIR / path.name
                check_asset(old, digest(source))
                if not args.out:
                    path.hardlink_to(old)
                    continue
                source = old
            if target.exists():
                check_asset(target, digest(source))
            shutil.copyfile(source, path)

        # The ONNX exports always carry the new version's name, also when the inputs are reused.
        stem = stage / ENCODER.format(args.version)
        onnx = [stage / f"{stem.name}_{suffix}.onnx" for suffix in RELEASE_SUFFIXES]
        export_onnx(inputs["weights"], stem, inputs["head"], gate=True, scratch=stage)
        checksums = {path: digest(path) for path in sorted([*inputs.values(), *onnx])}
        for path, checksum in checksums.items():
            target = assets / path.name
            if target.exists():
                check_asset(target, checksum)

        config = json.loads(SITE_CONFIG.read_text(encoding="utf-8"))
        shown_videos = config["recordings"].values()
        videos = json.loads(DATASET.read_text(encoding="utf-8"))["recordings"]
        baseline = ROOT / config["baseline"]
        audio_dir = ROOT / config["audio_dir"]
        raw = stage / "raw_timelines"
        raw.mkdir()
        env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.getenv("PYTHONPATH"))))}
        merge_map = json.loads(args.merges.read_text(encoding="utf-8")) if args.merges else {}
        if not isinstance(merge_map, dict) or any(not isinstance(value, str) for value in merge_map.values()):
            raise SystemExit("--merges must contain a JSON object mapping merged work IDs to kept work IDs")

        for video in videos:
            source = audio_dir / f"{video}.opus"
            if not source.is_file():
                raise SystemExit(f"Missing recording audio: {source}")
        for video in shown_videos:
            (baseline / video / "timeline.json").stat()
        for video in dict.fromkeys([*videos, *shown_videos]):
            # The builder caches decoded audio beside the input path.
            audio = raw / f"{video}.opus"
            audio.symlink_to(audio_dir / audio.name)
            run(sys.executable, "scripts/build_demo_timelines_fast.py", video, "--audio", audio, "--out", raw,
                "--model", inputs["weights"], "--head", inputs["head"], "--db", inputs["db"], "--works", inputs["works"],
                "--viterbi", *map(str, config["viterbi"]), "--tracker", json.dumps(config["tracker"]),
                *config["flags"], *(["--start-net", inputs["start_net"]] if "start_net" in inputs else []), env=env)

        out = stage / "web/public/timelines"
        shutil.copytree(ROOT / "web/public/timelines", out)
        # The Pages build generates works.json from this checked-in catalog.
        shown = work_ids(ROOT / "catalog/works.jsonl")
        export_timelines(shown_videos, raw, baseline, inputs["works"], merge_map, shown, out,
                         model_label=config["model_labels"].get(asset_version))
        outputs = {video: release_output(json.loads((raw / f"{video}.json").read_text(encoding="utf-8"))) for video in videos}
        scored = stage / RELEASES.relative_to(ROOT) / f"{args.version}.json"
        scored.parent.mkdir(parents=True)
        write_outputs(scored, outputs)
        scores = score_release(args.version, outputs, merge_map)
        html = edit_html((ROOT / "web/index.html").read_text(encoding="utf-8"), args.version, scores)
        readme, table = edit_readme((ROOT / "README.md").read_text(encoding="utf-8"), args.version, scores)
        (stage / "web/index.html").write_text(html, encoding="utf-8")
        (stage / "README.md").write_text(readme, encoding="utf-8")
        site_files = [scored, *sorted((stage / "web/public/timelines").glob("*.json")), stage / "web/index.html", stage / "README.md"]
        for src in site_files:
            dst = (output if args.out else ROOT) / src.relative_to(stage)
            if dst.is_file() and dst.read_bytes() == src.read_bytes():
                continue
            if args.publish:
                raise SystemExit(f"Build changes {dst.relative_to(ROOT)}. Run the local build and commit its changes before publishing.")
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.replace(dst)

        assets.mkdir(parents=True, exist_ok=True)
        manifest = output / "SHA256SUMS"
        (stage / manifest.name).write_text(
            "".join(f"{checksum}  {path.name}\n" for path, checksum in checksums.items()), encoding="utf-8",
        )
        for path, checksum in checksums.items():
            target = assets / path.name
            try:
                target.hardlink_to(path)
            except FileExistsError:
                check_asset(target, checksum)
        (stage / manifest.name).replace(manifest)

        notes = output / "notes.md"
        if not args.publish or not notes.exists():
            changes = (f"The release reuses the `{asset_version}` inputs under their original names and exports the ONNX encoders from them as `{args.version}`."
                       if args.reuse_assets_from else f"The release bundles the `{args.version}` inputs and quantized ONNX exports.")
            dataset = json.loads(DATASET.read_text(encoding="utf-8"))["version"]
            names = "\n".join(f"- `{path.name}`" for path in checksums)
            (stage / notes.name).write_text(
                "## LiveSingRangeEval (full uncut streams, hand-labelled)\n\n"
                f"The scores are the mean over the recordings of LiveSingRangeEval {dataset}. See `docs/live-sing-range-eval.md` for row definitions.\n\n"
                f"{table}\n\n## What changed\n\n- {changes}\n\n## Release Assets\n\n{names}\n- `SHA256SUMS`\n",
                encoding="utf-8",
            )
            (stage / notes.name).replace(notes)

    print(f"{args.version}: Overall {pct(scores['overall'])}. {len(checksums)} assets in {assets}. Checksums and notes in {output}.", flush=True)
    release_assets = [*(assets / path.name for path in checksums), manifest]
    if args.publish:
        require_clean_main()
        run("git", "push", "origin", "main")
        run("gh", "release", "create", args.version, "--target", "main", "--title", args.version,
            "--notes-file", output / "notes.md", *(["--prerelease"] if args.prerelease else []), *release_assets)
        if not args.prerelease:
            run("gh", "workflow", "run", "deploy-db-pages.yml", "--ref", "main")


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Release build failed: {exc}") from exc
