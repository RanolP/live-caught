"""Export a partitioned constant-RAM HTTP database ready for GitHub Pages (or R2/S3).

Examples:
  # Export from a local .lcvdb.npz file into ./site/ (GitHub Pages root)
  uv run python scripts/export_http_db.py \
      --input artifacts/release/live_caught_music_db_v0.3.0.lcvdb.npz \
      --catalog catalog/works.jsonl \
      --output-dir site

  # Pull the latest GitHub Release .lcvdb.npz and build ./site/ automatically (CI / Pages)
  uv run python scripts/export_http_db.py --from-release latest --output-dir site
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from live_caught.catalog import SongCatalog
from live_caught.httpdb import (
    GH_PAGES_LIMIT_BYTES,
    GH_PAGES_WARN_BYTES,
    HttpDBConfig,
    HttpVectorDB,
    build_http_db,
)
from live_caught.vectordb import ExternalVectorDB

DEFAULT_REPO = os.environ.get("GITHUB_REPOSITORY", "RanolP/live-caught")


INDEX_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>live-caught · Constant-RAM HTTP Vector DB</title>
  <style>
    :root {
      --bg: #ffffff;
      --fg: #111827;
      --muted: #6b7280;
      --border: #e5e7eb;
      --card: #f9fafb;
      --accent: #2563eb;
      --ok: #15803d;
      --warn: #b45309;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --bg: #0b0f17;
        --fg: #f3f4f6;
        --muted: #9ca3af;
        --border: #1f2937;
        --card: #111827;
        --accent: #60a5fa;
        --ok: #4ade80;
        --warn: #fbbf24;
      }
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font: 14px/1.55 system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--fg);
      padding: 28px 20px 48px;
    }
    main { max-width: 820px; margin: 0 auto; }
    h1 { font-size: 20px; font-weight: 600; margin: 0 0 6px; }
    h2 { font-size: 14px; font-weight: 600; margin: 24px 0 8px; }
    p { margin: 0 0 12px; color: var(--muted); }
    code, pre { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 10px;
      margin: 16px 0 20px;
    }
    .tile {
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      background: var(--card);
    }
    .tile .k { font-size: 11px; color: var(--muted); }
    .tile .v { font-size: 16px; font-weight: 600; margin-top: 2px; font-variant-numeric: tabular-nums; }
    .btn {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      background: var(--accent);
      color: #fff;
      border: 0;
      border-radius: 6px;
      padding: 8px 14px;
      font: 500 13px/1 system-ui, sans-serif;
      cursor: pointer;
    }
    .btn:disabled { opacity: 0.6; cursor: wait; }
    pre {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px;
      overflow-x: auto;
      white-space: pre-wrap;
      margin: 10px 0 0;
    }
    .ok { color: var(--ok); }
    .warn { color: var(--warn); }
    table { width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }
    th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 500; }
    td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  </style>
</head>
<body>
  <main>
    <h1>live-caught HTTP Vector DB</h1>
    <p>Partitioned Acoustic B+Tree (<code>lcvt1</code>) served via static HTTP <code>Range</code> requests for O(1) client RAM.</p>

    <div class="grid" id="stats"></div>

    <h2>Live Browser HTTP Range Probe</h2>
    <p>Fetches <code>s1_meta.bin</code>, one 64 KB Stage-1 leaf via <code>Range</code>, one paged <code>s2_dir.bin</code> slot, and one <code>LCS2</code> song blob directly in this tab.</p>
    <button class="btn" id="probe-btn">Run HTTP Range Probe</button>
    <pre id="probe-out">Click "Run HTTP Range Probe" to verify 206 Partial Content and binary parsing.</pre>

    <h2>Published Packs</h2>
    <table>
      <thead><tr><th>File</th><th>Role</th><th class="num">Size</th></tr></thead>
      <tbody id="packs"></tbody>
    </table>
  </main>
  <script>
    const fmtBytes = (b) => {
      if (b >= 1024 * 1024 * 1024) return `${(b / (1024 ** 3)).toFixed(2)} GB`;
      if (b >= 1024 * 1024) return `${(b / (1024 ** 2)).toFixed(2)} MB`;
      if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
      return `${b} B`;
    };
    const dec = new TextDecoder();
    let manifest = null;

    async function inflateRaw(bytes) {
      const ds = new DecompressionStream('deflate-raw');
      const writer = ds.writable.getWriter();
      writer.write(bytes);
      writer.close();
      return new Uint8Array(await new Response(ds.readable).arrayBuffer());
    }

    function resolvePackUrl(kind, packId, relPath) {
      const rules = (manifest.origins && manifest.origins[kind]) || [];
      for (const r of rules) {
        if (packId <= r.max_pack) {
          const base = r.base_url.endsWith('/') ? r.base_url : `${r.base_url}/`;
          return new URL(relPath, new URL(base, new URL('./', window.location.href))).toString();
        }
      }
      return new URL(`./${relPath}`, window.location.href).toString();
    }

    async function loadManifest() {
      const res = await fetch('./manifest.json');
      if (!res.ok) throw new Error(`manifest.json HTTP ${res.status}`);
      manifest = await res.json();
      const s = manifest.stats;
      const tiles = [
        ['Version', `${manifest.version} (${manifest.format})`],
        ['Songs / Stage-2', `${s.songs.toLocaleString()} / ${s.stage2_arrangements.toLocaleString()}`],
        ['Stage-1 Shingles', `${s.unique_shingles.toLocaleString()} (${s.leaf_count} leaves)`],
        ['Tree Depth / Leaf Cap', `depth ${s.tree_depth} · ${fmtBytes(s.max_observed_leaf_bytes)}`],
        ['Stage-1 / Stage-2', `${fmtBytes(s.stage1_total_bytes)} / ${fmtBytes(s.stage2_total_bytes)}`],
        ['Total Site Payload', `${fmtBytes(s.total_bytes)} (${((s.total_bytes / (1024 ** 3)) * 100).toFixed(1)}% of 1 GB)`],
      ];
      document.getElementById('stats').innerHTML = tiles
        .map(([k, v]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v}</div></div>`)
        .join('');

      const rows = [
        [manifest.files.s1_meta.path, 'Stage-1 pinned metadata + L0 root', manifest.files.s1_meta.size_bytes],
        ...manifest.files.s1_leaf_packs.map((p) => [p.path, `Stage-1 leaf pack #${p.pack_id}`, p.size_bytes]),
        ...Object.entries(manifest.files.s1_route_packs || {}).flatMap(([lv, list]) =>
          list.map((p) => [p.path, `Stage-1 L${lv} route pack #${p.pack_id}`, p.size_bytes]),
        ),
        [manifest.files.s2_dir.path, 'Stage-2 paged directory (12 B/song)', manifest.files.s2_dir.size_bytes],
        ...manifest.files.s2_packs.map((p) => [p.path, `Stage-2 + metadata pack #${p.pack_id}`, p.size_bytes]),
      ];
      document.getElementById('packs').innerHTML = rows
        .map(([f, role, sz]) => `<tr><td><code>db/${f}</code></td><td>${role}</td><td class="num">${fmtBytes(sz)}</td></tr>`)
        .join('');
    }

    async function runProbe() {
      const btn = document.getElementById('probe-btn');
      const out = document.getElementById('probe-out');
      btn.disabled = true;
      const lines = [];
      try {
        if (!manifest) await loadManifest();
        const t0 = performance.now();

        // 1. Fetch s1_meta.bin (pinned startup blob)
        const metaRes = await fetch('./s1_meta.bin');
        const metaBuf = await metaRes.arrayBuffer();
        const mv = new DataView(metaBuf);
        const magic = dec.decode(new Uint8Array(metaBuf, 0, 4));
        const embedDim = mv.getUint16(8, true);
        const pqM = mv.getUint16(10, true);
        const pqK = mv.getUint16(12, true);
        const cohortN = mv.getUint16(14, true);
        const depth = mv.getUint16(16, true);
        const rootLen = mv.getUint32(28, true);
        lines.push(`[1] GET db/s1_meta.bin -> HTTP ${metaRes.status} (${fmtBytes(metaBuf.byteLength)})`);
        lines.push(`    magic=${magic} dim=${embedDim} PQ=${pqM}x${pqK} cohort=${cohortN} depth=${depth} root=${fmtBytes(rootLen)}`);

        // Parse L0 root node right at the tail of s1_meta.bin
        const rootOff = 32 + pqM * pqK * (embedDim / pqM) * 4 + cohortN * embedDim;
        const rv = new DataView(metaBuf, rootOff, rootLen);
        const rMagic = dec.decode(new Uint8Array(metaBuf, rootOff, 4));
        const rLevel = rv.getUint16(4, true);
        const rChildren = rv.getUint16(6, true);
        let childPack = rv.getUint32(16, true);
        let childOff = rv.getUint32(16 + 4 * rChildren, true);
        let childLen = rv.getUint32(16 + 8 * rChildren, true);
        lines.push(`    L0 root: magic=${rMagic} level=${rLevel} children=${rChildren}`);

        // Walk down if depth > 1
        let curLevel = rLevel;
        while (curLevel > 0) {
          const rRel = `s1_l${curLevel - 1}_pack_${String(childPack).padStart(4, '0')}.bin`;
          const rUrl = resolvePackUrl('stage1_route', childPack, rRel);
          const rr = await fetch(rUrl, { headers: { Range: `bytes=${childOff}-${childOff + childLen - 1}` } });
          const rb = await rr.arrayBuffer();
          const ndv = new DataView(rb);
          const nCh = ndv.getUint16(6, true);
          curLevel = ndv.getUint16(4, true);
          childPack = ndv.getUint32(16, true);
          childOff = ndv.getUint32(16 + 4 * nCh, true);
          childLen = ndv.getUint32(16 + 8 * nCh, true);
          lines.push(`    Range route ${rRel} -> HTTP ${rr.status} (${fmtBytes(rb.byteLength)})`);
        }

        // 2. Fetch one Stage-1 leaf via HTTP Range
        const leafRel = `s1_leaf_pack_${String(childPack).padStart(4, '0')}.bin`;
        const leafUrl = resolvePackUrl('stage1_leaf', childPack, leafRel);
        const leafRes = await fetch(leafUrl, { headers: { Range: `bytes=${childOff}-${childOff + childLen - 1}` } });
        const leafBuf = await leafRes.arrayBuffer();
        const lv = new DataView(leafBuf);
        const lMagic = dec.decode(new Uint8Array(leafBuf, 0, 4));
        const lCount = lv.getUint32(4, true);
        const lFlags = lv.getUint32(12, true);
        const leafBody = (lFlags & 1)
          ? await inflateRaw(new Uint8Array(leafBuf, 16))
          : new Uint8Array(leafBuf, 16);
        const firstSongIdx = new DataView(leafBody.buffer, leafBody.byteOffset, leafBody.byteLength).getUint32(0, true);
        lines.push(`[2] Range ${leafRel} [${childOff}..${childOff + childLen - 1}] -> HTTP ${leafRes.status} (${fmtBytes(leafBuf.byteLength)} -> ${fmtBytes(leafBody.byteLength)} raw)`);
        lines.push(`    magic=${lMagic} flags=${lFlags} (${(lFlags & 1) ? 'deflate-raw' : 'raw'}) shingles=${lCount} first_song_idx=${firstSongIdx}`);

        // 3. Fetch 12-byte s2_dir slot via HTTP Range
        const dirOff = firstSongIdx * 12;
        const dirRes = await fetch('./s2_dir.bin', { headers: { Range: `bytes=${dirOff}-${dirOff + 11}` } });
        const dirBuf = await dirRes.arrayBuffer();
        const dv = new DataView(dirBuf);
        const s2Pack = dv.getUint32(0, true);
        const s2Off = dv.getUint32(4, true);
        const s2Len = dv.getUint32(8, true);
        lines.push(`[3] Range db/s2_dir.bin [${dirOff}..${dirOff + 11}] -> HTTP ${dirRes.status} -> pack=${s2Pack} off=${s2Off} len=${fmtBytes(s2Len)}`);

        // 4. Fetch LCS2 song blob (Stage-2 + embedded SongWork JSON) via HTTP Range
        const s2Rel = `s2_pack_${String(s2Pack).padStart(4, '0')}.bin`;
        const s2Url = resolvePackUrl('stage2', s2Pack, s2Rel);
        const s2Res = await fetch(s2Url, { headers: { Range: `bytes=${s2Off}-${s2Off + s2Len - 1}` } });
        const s2Buf = await s2Res.arrayBuffer();
        const sv = new DataView(s2Buf);
        const sMagic = dec.decode(new Uint8Array(s2Buf, 0, 4));
        const metaLen = sv.getUint32(8, true);
        const nArrs = sv.getUint16(12, true);
        const sFlags = sv.getUint8(15);
        const s2Body = (sFlags & 2)
          ? await inflateRaw(new Uint8Array(s2Buf, 16))
          : new Uint8Array(s2Buf, 16);
        const work = JSON.parse(dec.decode(s2Body.subarray(0, metaLen)));
        lines.push(`[4] Range ${s2Rel} [${s2Off}..${s2Off + s2Len - 1}] -> HTTP ${s2Res.status} (${fmtBytes(s2Buf.byteLength)} -> ${fmtBytes(s2Body.byteLength)} raw)`);
        lines.push(`    magic=${sMagic} flags=${sFlags} (${(sFlags & 1) ? '4bit-sqrt' : 'int8'}${(sFlags & 2) ? '+deflate-raw' : ''}) arrangements=${nArrs} song="${(work.title && ((work.title.ko || [])[0] || work.title.original)) || work.canonical_title}" artist="${(work.artist_names || []).join(', ') || work.artist || '-'}" uuid=${work.id || work.song_id}`);

        const ms = (performance.now() - t0).toFixed(1);
        const totalRx = metaBuf.byteLength + leafBuf.byteLength + dirBuf.byteLength + s2Buf.byteLength;
        lines.push(`\nPASS in ${ms} ms · total transferred ${fmtBytes(totalRx)} (of ${fmtBytes(manifest.stats.total_bytes)} DB)`);
        out.textContent = lines.join('\n');
      } catch (err) {
        lines.push(`ERROR: ${err.message}`);
        out.textContent = lines.join('\n');
      } finally {
        btn.disabled = false;
      }
    }

    document.getElementById('probe-btn').addEventListener('click', runProbe);
    loadManifest().catch((err) => {
      document.getElementById('probe-out').textContent = `Failed to load manifest: ${err.message}`;
    });
  </script>
</body>
</html>
"""


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip GitHub Bearer auth when redirected to signed S3/CDN download URLs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None and "api.github.com" not in newurl:
            for h in list(new_req.headers.keys()):
                if h.lower() in ("authorization", "accept"):
                    del new_req.headers[h]
            for h in list(new_req.unredirected_hdrs.keys()):
                if h.lower() in ("authorization", "accept"):
                    del new_req.unredirected_hdrs[h]
        return new_req


def _github_token() -> str | None:
    return os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")


def _github_api_json(url: str) -> dict:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "live-caught-exporter"}
    token = _github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _download_asset(asset: dict, dst: Path) -> Path:
    token = _github_token()
    if token and asset.get("url"):
        url = str(asset["url"])
        headers = {
            "User-Agent": "live-caught-exporter",
            "Authorization": f"Bearer {token}",
            "Accept": "application/octet-stream",
        }
    else:
        url = str(asset["browser_download_url"])
        headers = {"User-Agent": "live-caught-exporter"}

    opener = urllib.request.build_opener(_StripAuthRedirectHandler())
    req = urllib.request.Request(url, headers=headers)
    with opener.open(req, timeout=180) as resp, open(dst, "wb") as f:
        shutil.copyfileobj(resp, f)
    return dst


def fetch_release_inputs(repo: str, tag: str, tmp_dir: Path) -> tuple[Path, Path, str]:
    """Download `.lcvdb.npz` and optional `catalog_works_*.jsonl` from a GitHub Release."""
    if tag == "latest":
        rel = _github_api_json(f"https://api.github.com/repos/{repo}/releases/latest")
    else:
        rel = _github_api_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")

    resolved_tag = str(rel["tag_name"])
    assets = rel.get("assets", [])
    db_asset = next((a for a in assets if str(a["name"]).endswith(".lcvdb.npz")), None)
    if db_asset is None:
        raise FileNotFoundError(f"Release {resolved_tag} in {repo} has no .lcvdb.npz asset")

    db_dst = tmp_dir / db_asset["name"]
    print(f"Downloading {db_asset['name']} ({db_asset['size'] / 1024 / 1024:.2f} MB) from {repo}@{resolved_tag}...")
    _download_asset(db_asset, db_dst)

    cat_asset = next((a for a in assets if str(a["name"]).startswith("catalog_works_") and str(a["name"]).endswith(".jsonl")), None)
    if cat_asset is not None:
        cat_dst = tmp_dir / cat_asset["name"]
        print(f"Downloading {cat_asset['name']}...")
        _download_asset(cat_asset, cat_dst)
    else:
        cat_dst = ROOT / "catalog" / "works.jsonl"
    return db_dst, cat_dst, resolved_tag


def main() -> None:
    parser = argparse.ArgumentParser(description="Build partitioned constant-RAM HTTP DB for GitHub Pages / R2 / S3.")
    parser.add_argument("--input", type=Path, default=None, help="Path to input .lcvdb.npz file")
    parser.add_argument("--catalog", type=Path, default=ROOT / "catalog" / "works.jsonl", help="Path to works.jsonl")
    parser.add_argument("--from-release", type=str, default=None, help="Download .lcvdb.npz from GitHub Release tag or 'latest'")
    parser.add_argument("--repo", type=str, default=DEFAULT_REPO, help="GitHub owner/repo for --from-release")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "site", help="Static site output directory")
    parser.add_argument("--version", type=str, default=None, help="Version tag written into manifest.json")
    parser.add_argument("--leaf-max-kb", type=int, default=64, help="Hard byte cap per Stage-1 leaf page in KB")
    parser.add_argument("--branch-factor", type=int, default=384, help="Max children per routing node")
    parser.add_argument("--pack-max-mb", type=int, default=16, help="Max pack file size in MiB")
    parser.add_argument("--pq-m", type=int, default=16, help="Residual PQ subvectors (16=default fast/compact, 32=max S1 Top-1)")
    parser.add_argument("--boundary-ratio", type=float, default=0.94, help="Voronoi border replication ratio (<=0 disables)")
    parser.add_argument("--no-compress", action="store_true", help="Disable per-leaf and per-song deflate-raw compression")
    parser.add_argument("--stage2-int8", action="store_true", help="Keep 8-bit Stage-2 tracks instead of 4-bit sqrt packing")
    parser.add_argument("--stage1-origin", type=str, default="./", help="Base URL for Stage-1 leaf & route packs")
    parser.add_argument("--stage2-origin", type=str, default="./", help="Base URL for Stage-2 + metadata packs")
    parser.add_argument(
        "--omit-remote-packs",
        action="store_true",
        help="Remove packs whose origin is an external http(s) URL so the GitHub Pages artifact stays under 1 GB",
    )
    parser.add_argument("--enforce-pages-limit", action="store_true", help="Exit non-zero if site exceeds 1 GB GitHub Pages cap")
    parser.add_argument("--verify", action="store_true", help="Run a local constant-RAM roundtrip check after building")
    args = parser.parse_args()

    if args.input is None and args.from_release is None:
        parser.error("Provide either --input <file.lcvdb.npz> or --from-release <tag|latest>")

    tmp_ctx = tempfile.TemporaryDirectory(prefix="lc_httpdb_") if args.from_release else None
    try:
        if args.from_release:
            assert tmp_ctx is not None
            db_path, cat_path, version_tag = fetch_release_inputs(args.repo, args.from_release, Path(tmp_ctx.name))
            if args.version:
                version_tag = args.version
        else:
            db_path = args.input
            cat_path = args.catalog
            version_tag = args.version or db_path.stem

        print(f"Loading {db_path} + {cat_path}...")
        ext_db = ExternalVectorDB.load(db_path)
        catalog = SongCatalog.load(cat_path)

        site_dir = args.output_dir
        db_out = site_dir / "db"
        if db_out.exists():
            shutil.rmtree(db_out)
        db_out.mkdir(parents=True, exist_ok=True)

        cfg = HttpDBConfig(
            leaf_max_bytes=args.leaf_max_kb * 1024,
            branch_factor=args.branch_factor,
            pack_max_bytes=args.pack_max_mb * 1024 * 1024,
            pq_m=args.pq_m,
            boundary_ratio=args.boundary_ratio if args.boundary_ratio > 0 else None,
            compress_leaves=not args.no_compress,
            stage2_4bit=not args.stage2_int8,
            compress_stage2=not args.no_compress,
            stage1_leaf_origins=({"max_pack": 999_999, "base_url": args.stage1_origin},),
            stage1_route_origins=({"max_pack": 999_999, "base_url": args.stage1_origin},),
            stage2_origins=({"max_pack": 999_999, "base_url": args.stage2_origin},),
        )

        manifest = build_http_db(ext_db, catalog, db_out, config=cfg, version_tag=version_tag)

        if args.omit_remote_packs:
            if args.stage1_origin.startswith(("http://", "https://")):
                for p in manifest["files"]["s1_leaf_packs"]:
                    (db_out / p["path"]).unlink(missing_ok=True)
                for lv_list in manifest["files"]["s1_route_packs"].values():
                    for p in lv_list:
                        (db_out / p["path"]).unlink(missing_ok=True)
            if args.stage2_origin.startswith(("http://", "https://")):
                for p in manifest["files"]["s2_packs"]:
                    (db_out / p["path"]).unlink(missing_ok=True)

        # Write GitHub Pages static scaffolding
        (site_dir / ".nojekyll").write_text("", encoding="utf-8")
        # The demo page owns the site root; this probe page lives beside the DB files.
        (db_out / "index.html").write_text(INDEX_HTML, encoding="utf-8")

        site_bytes = sum(f.stat().st_size for f in site_dir.rglob("*") if f.is_file())
        st = manifest["stats"]
        print(
            f"\nExported partitioned HTTP DB to {site_dir}/\n"
            f"  Songs: {st['songs']} | Stage-2 tracks: {st['stage2_arrangements']}\n"
            f"  Stage-1: {st['unique_shingles']} unique shingles ({st['indexed_entries']} w/ border rep) -> "
            f"{st['leaf_count']} leaves (depth={st['tree_depth']}, max_leaf={st['max_observed_leaf_bytes']/1024:.1f} KB)\n"
            f"  Sizes: Stage-1={st['stage1_total_bytes']/1024/1024:.2f} MB | "
            f"Stage-2={st['stage2_total_bytes']/1024/1024:.2f} MB | "
            f"Published site={site_bytes/1024/1024:.2f} MB ({site_bytes/GH_PAGES_LIMIT_BYTES*100:.1f}% of 1 GB GH Pages limit)"
        )

        if site_bytes > GH_PAGES_LIMIT_BYTES:
            msg = (
                f"ERROR: site size ({site_bytes/1024/1024:.1f} MB) exceeds GitHub Pages' 1 GB limit. "
                f"Host packs on R2/S3 via --stage2-origin / --stage1-origin with --omit-remote-packs."
            )
            print(msg, file=sys.stderr)
            if args.enforce_pages_limit:
                sys.exit(1)
        elif site_bytes > GH_PAGES_WARN_BYTES:
            print(
                f"WARNING: site size ({site_bytes/1024/1024:.1f} MB) is approaching GitHub Pages' 1 GB limit.",
                file=sys.stderr,
            )

        if args.verify and not args.omit_remote_packs:
            with HttpVectorDB(db_out) as reader:
                q0 = ext_db._q_embs[0][:4].astype("float32")
                q0 /= (q0**2).sum(axis=1, keepdims=True) ** 0.5 + 1e-6
                offs = ext_db._row_offs[0][:4]
                cands = reader.search_stage1(q0, offs, nprobe=2, top_k=5)
                assert cands, "Verification search returned no candidates"
                top_bundle = reader.fetch_song(cands[0].song_idx)
                mem = reader.memory_bytes()
                tstats = reader.transport_stats()
                print(
                    f"  Verified roundtrip: top1={top_bundle.work.display_title!r} "
                    f"(song_idx={cands[0].song_idx}, score={cands[0].raw_score:.3f}, "
                    f"arrs={len(top_bundle.arrangements)}) | "
                    f"resident_RAM={mem['total_resident_bytes']/1024:.1f} KB | "
                    f"range_reqs={tstats.range_requests} ({tstats.bytes_read/1024:.1f} KB)"
                )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
