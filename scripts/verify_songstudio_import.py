"""Post-embed checks for the SongStudio import: Original<->MR pair alignment flags + self-retrieval top-1."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from train_db_only import align_song_pair_zeromean
from build_v030_db import encode_cqt_gpu
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision
from live_caught.vectordb import ExternalVectorDB, dequantize_unit_int8

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "artifacts" / "release"
CACHE = ROOT / "data" / "cqt_cache_sources"

def cq(url):
    p = CACHE / f"{hashlib.sha1(url.encode()).hexdigest()[:20]}.npy"
    return np.load(p).astype(np.float32) if p.exists() else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delta", type=Path, required=True)
    ap.add_argument("--old-db", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    recs = [json.loads(l) for l in a.delta.read_text().splitlines() if l.strip()]
    old = {str(s) for s in np.load(a.old_db, allow_pickle=True)["song_ids"].tolist()}
    by = {}
    for r in recs:
        by.setdefault(r["song_id"], {})[r["kind"]] = r["url"]
    new = {s: k for s, k in by.items() if s not in old}
    works = {}
    artn = {}
    for l in (ROOT / "catalog/artists.jsonl").read_text().splitlines():
        if l.strip():
            x = json.loads(l); artn[x["id"]] = x["name"].get("original") or x["id"]
    for l in (ROOT / "catalog/works.jsonl").read_text().splitlines():
        w = json.loads(l)
        ti = w["title"]; name = ti.get("original") or (ti.get("ko") or ["?"])[0]
        ar = ", ".join(artn.get(a, a) for a in w.get("artists", {}))
        works[w["id"]] = {"canonical_title": name, "artist": ar}
    # 1) pair alignment
    suspect, aligned, noncached = [], 0, 0
    for s, k in new.items():
        if "original" in k and "karaoke_mr" in k:
            if k["original"] == k["karaoke_mr"]:
                suspect.append({"song": works[s]["canonical_title"], "artist": works[s]["artist"], "why": "same_url", **k}); continue
            co, cm = cq(k["original"]), cq(k["karaoke_mr"])
            if co is None or cm is None:
                noncached += 1; continue
            res = align_song_pair_zeromean(co, cm)
            if res is None:
                suspect.append({"song": works[s]["canonical_title"], "artist": works[s]["artist"], "why": "alignment_fail", **k})
            else:
                aligned += 1
    # 2) self-retrieval
    db = ExternalVectorDB.load(REL / "live_caught_music_db_v0.6.0-dev.lcvdb.npz")
    Q = dequantize_unit_int8(np.concatenate(db._q_embs)); S = np.concatenate(db._row_sids)
    sid_idx = db._sid_to_idx
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    model.load_state_dict(torch.load(REL / "cqt_resnet_p_db_only_8s_v0.5.0.pt", map_location="cuda", weights_only=True))
    Qt = torch.from_numpy(Q).cuda()
    hit_song_aligned = hit_song_shift = n_songs = 0; src_hit = src_n = 0; misses = []
    for s, k in new.items():
        urls = [u for u in k.values() if cq(u) is not None]
        if not urls: continue
        n_songs += 1; ha = hs = False
        for u in urls:
            c = cq(u)
            e, o = encode_cqt_gpu(model, fe, c, window_s=8.0, hop_s=2.0)
            mid = len(e) // 2
            q_al = e[mid]
            # shifted query: re-slice starting 1 s off the 2 s hop grid
            e2, _ = encode_cqt_gpu(model, fe, c[:, 25:], window_s=8.0, hop_s=2.0)
            q_sh = e2[min(mid, len(e2) - 1)]
            for qq, tag in ((q_al, "al"), (q_sh, "sh")):
                qv = torch.from_numpy(qq[None]).cuda(); qv = torch.nn.functional.normalize(qv, dim=1)
                top = int((qv @ Qt.T).argmax())
                ok = int(S[top]) == sid_idx[s]
                if tag == "al": ha |= ok
                else:
                    hs |= ok; src_n += 1; src_hit += ok
        hit_song_aligned += ha; hit_song_shift += hs
        if not hs: misses.append(f'{works[s]["canonical_title"]}|{works[s]["artist"]}')
    out = {"new_songs": len(new), "pairs_aligned": aligned, "pairs_noncached": noncached, "suspect_pairs": suspect,
           "self_retrieval": {"songs_eval": n_songs, "top1_any_source_grid_aligned": hit_song_aligned / max(n_songs, 1),
                              "top1_any_source_1s_shifted": hit_song_shift / max(n_songs, 1),
                              "per_source_shifted": src_hit / max(src_n, 1), "misses_shifted": misses}}
    a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "suspect_pairs"}, ensure_ascii=False, indent=1), "suspects", len(suspect))

if __name__ == "__main__":
    main()
