"""Validate catalog records. See docs/catalog-metadata.md."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "catalog"
sys.path.insert(0, str(ROOT / "src"))
from live_caught.admin.validate import validate
from live_caught.admin.catalog_ops import load

def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    works, artists = load(CATALOG / "works.jsonl"), load(CATALOG / "artists.jsonl")
    errors, warns = validate(works, artists)
    nsrc = sum(len(w.get("sources") or {}) for w in works)
    url_owner = {u for w in works for u in (w.get("sources") or {}).values()}
    null_orig = sum(w.get("title", {}).get("original") is None for w in works)
    print(f"works={len(works)} artists={len(artists)} sources={nsrc} unique_urls={len(url_owner)} "
          f"null_original={null_orig} no_artist={sum(1 for w in works if not w.get('artists'))}")
    for m in warns:
        print("WARN ", m)
    for m in errors:
        print("ERROR", m)
    print(f"{len(errors)} error(s), {len(warns)} warning(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
