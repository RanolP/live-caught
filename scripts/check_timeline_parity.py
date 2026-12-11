"""Compare two timeline JSONs: segments (song_id sequence, start/end within 2 s), per-step top-1 and null flag."""
from __future__ import annotations

import json
import sys


def main() -> int:
    ref = json.load(open(sys.argv[1]))
    new = json.load(open(sys.argv[2]))
    rs, ns = ref["segments"], new["segments"]
    seq_ok = [s["song_id"] for s in rs] == [s["song_id"] for s in ns]
    bound = max(
        (max(abs(a["start_s"] - b["start_s"]), abs(a["end_s"] - b["end_s"])) for a, b in zip(rs, ns)), default=0.0
    )
    n = min(len(ref["steps"]), len(new["steps"]))
    top = lambda st: st["k"][0]["s"] if st["k"] else None
    same = [top(ref["steps"][i]) == top(new["steps"][i]) for i in range(n)]
    top_ok = sum(same) / n

    def margin(st):
        k = st["k"]
        return (k[0]["v"] - (k[1]["v"] if len(k) > 1 else 0.0)) if k else 1.0

    keep = [i for i in range(n) if margin(ref["steps"][i]) > 1e-3]
    excl = n - len(keep)
    top_m = sum(same[i] for i in keep) / max(1, len(keep))
    nul_ok = sum(ref["steps"][i]["n"] == new["steps"][i]["n"] for i in range(n)) / n
    print(f"segments {len(rs)} vs {len(ns)}; song_id sequence identical: {seq_ok}; max boundary diff {bound:.1f}s")
    print(f"steps {len(ref['steps'])} vs {len(new['steps'])}; plain top-1 agreement {top_ok*100:.2f}%; null agreement {nul_ok*100:.2f}%")
    print(f"top-1 agreement on margin>1e-3 steps {top_m*100:.2f}% ({len(keep)} steps; {excl} excluded as ties)")
    ok = seq_ok and bound <= 2.0 and len(rs) == len(ns) and top_m >= 0.995 and nul_ok >= 0.995 and len(ref["steps"]) == len(new["steps"])
    print("PARITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
