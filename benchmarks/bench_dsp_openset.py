"""M1 Benchmark: Zero-training 2DFTM-Chroma DSP baseline on synthetic open-set stress test."""

from __future__ import annotations

import time
import numpy as np

from live_caught.baseline_dsp import TwoDFTMChromaEncoder
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.retrieval import ShingleIndex, compute_auroc, tpr_at_far
from live_caught.synth import (
    SR,
    degrade_live_stream,
    make_song_spec,
    render_song,
    render_talk_negative,
)


def run_benchmark(
    n_catalog: int = 60,
    n_unknown: int = 30,
    n_cohort_songs: int = 20,
    n_talk_neg: int = 30,
    song_dur_s: float = 24.0,
    seed: int = 42,
) -> None:
    rng = np.random.default_rng(seed)
    frontend = LogFreqFrontend(LogFreqConfig(bins_per_octave=12))
    encoder = TwoDFTMChromaEncoder(frontend, n_time_coeffs=16)

    t0 = time.perf_counter()
    catalog_specs = [make_song_spec(i, rng) for i in range(n_catalog)]
    unknown_specs = [make_song_spec(1000 + i, rng) for i in range(n_unknown)]
    cohort_specs = [make_song_spec(2000 + i, rng) for i in range(n_cohort_songs)]

    catalog_audio = [render_song(s, duration_s=song_dur_s) for s in catalog_specs]
    unknown_audio = [render_song(s, duration_s=song_dur_s) for s in unknown_specs]
    cohort_audio = [render_song(s, duration_s=song_dur_s) for s in cohort_specs]
    talk_audio = [render_talk_negative(12.0, rng) for _ in range(n_talk_neg)]
    print(f"Synthesized {n_catalog} catalog + {n_unknown} unknown + {n_cohort_songs} cohort songs + {n_talk_neg} talk clips in {time.perf_counter() - t0:.2f}s\n")

    for window_s in (4.0, 6.0, 8.0):
        hop_s = 1.0
        # Build catalog index
        ref_embs, ref_sids, ref_offs = [], [], []
        for sid, aud in enumerate(catalog_audio):
            embs, offs = encoder.encode_audio(aud, window_s=window_s, hop_s=hop_s)
            ref_embs.append(embs)
            ref_sids.append(np.full(len(embs), sid, dtype=np.int32))
            ref_offs.append(offs)
        ref_embs = np.concatenate(ref_embs, axis=0)
        ref_sids = np.concatenate(ref_sids, axis=0)
        ref_offs = np.concatenate(ref_offs, axis=0)

        # Build impostor cohort
        coh_embs = []
        for aud in cohort_audio:
            e, _ = encoder.encode_audio(aud, window_s=window_s, hop_s=2.0)
            coh_embs.append(e)
        for aud in talk_audio[:10]:
            e, _ = encoder.encode_audio(aud, window_s=window_s, hop_s=2.0)
            coh_embs.append(e)
        coh_embs = np.concatenate(coh_embs, axis=0)

        index = ShingleIndex(ref_embs, ref_sids, ref_offs, cohort=coh_embs, asnorm_top_k=50)

        # Build query slices (each query is window_s + 2*hop_s so we can test M=1 and M=3)
        clip_dur_s = window_s + 2.0 * hop_s
        clip_samples = int(round(clip_dur_s * SR))
        max_start_s = song_dur_s - clip_dur_s - 0.5

        slices: dict[str, list[tuple[int, float, np.ndarray]]] = {
            "clean_same_key": [],
            "key_shifted": [],
            "live_degraded_key": [],
            "heavy_degraded": [],
        }
        for sid, spec in enumerate(catalog_specs):
            st_s = float(rng.uniform(1.0, max_start_s))
            st_n = int(round(st_s * SR))

            # 1. Clean same key
            slices["clean_same_key"].append((sid, st_s, catalog_audio[sid][st_n : st_n + clip_samples]))

            # 2. Key-shifted (±1..±6 semitones, non-zero)
            shift = int(rng.choice([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]))
            aud_ks = render_song(spec, duration_s=song_dur_s, key_shift_semitones=shift)
            slices["key_shifted"].append((sid, st_s, aud_ks[st_n : st_n + clip_samples]))

            # 3. Live singing over key-shifted MR + broadcast degradation
            aud_live = render_song(
                spec,
                duration_s=song_dur_s,
                key_shift_semitones=shift,
                vocal_gain=1.6,
                mr_gain=0.8,
                live_vocal_style=True,
                rng=rng,
            )
            clip_live = degrade_live_stream(aud_live[st_n : st_n + clip_samples], rng, snr_db=8.0)
            slices["live_degraded_key"].append((sid, st_s, clip_live))

            # 4. Heavy degradation (3 dB SNR, loud vocals)
            aud_heavy = render_song(
                spec,
                duration_s=song_dur_s,
                key_shift_semitones=shift,
                vocal_gain=2.0,
                mr_gain=0.6,
                live_vocal_style=True,
                rng=rng,
            )
            clip_heavy = degrade_live_stream(aud_heavy[st_n : st_n + clip_samples], rng, snr_db=3.0)
            slices["heavy_degraded"].append((sid, st_s, clip_heavy))

        # Open-set negatives: unknown songs (2 clips each) + talk clips
        neg_clips: list[np.ndarray] = []
        for aud in unknown_audio:
            for _ in range(2):
                st_n = int(round(float(rng.uniform(0.5, max_start_s)) * SR))
                neg_clips.append(degrade_live_stream(aud[st_n : st_n + clip_samples], rng, snr_db=10.0))
        for aud in talk_audio:
            neg_clips.append(aud[:clip_samples])

        print(f"=== Window = {window_s:.1f}s (Catalog: {len(ref_embs)} shingles) ===")
        for mode_name, n_hops, use_asnorm in [
            ("RawCos  M=1", 1, False),
            ("AS-Norm M=1", 1, True),
            ("AS-Norm M=3", 3, True),
        ]:
            neg_scores = []
            for clip in neg_clips:
                q_emb, q_off = encoder.encode_audio(clip, window_s=window_s, hop_s=hop_s)
                res = index.match_sequence(q_emb[:n_hops], q_off[:n_hops], use_asnorm=use_asnorm)
                neg_scores.append(res.score)
            neg_arr = np.array(neg_scores, dtype=np.float32)

            print(f"  [{mode_name}]")
            for sname, items in slices.items():
                pos_scores = []
                correct = 0
                off_ok = 0
                for sid, true_off, clip in items:
                    q_emb, q_off = encoder.encode_audio(clip, window_s=window_s, hop_s=hop_s)
                    res = index.match_sequence(q_emb[:n_hops], q_off[:n_hops], use_asnorm=use_asnorm)
                    pos_scores.append(res.score)
                    if res.song_id == sid:
                        correct += 1
                        if abs(res.offset_s - true_off) <= 1.5:
                            off_ok += 1
                pos_arr = np.array(pos_scores, dtype=np.float32)
                top1 = correct / len(items) * 100.0
                off_acc = off_ok / max(1, correct) * 100.0
                auroc = compute_auroc(pos_arr, neg_arr)
                tpr1, _ = tpr_at_far(pos_arr, neg_arr, 0.01)
                print(
                    f"    {sname:<20s} | Top-1: {top1:5.1f}% | Off≤1.5s: {off_acc:5.1f}% | "
                    f"AUROC: {auroc:.3f} | TPR@1%FAR: {tpr1*100:5.1f}%"
                )
        print()


if __name__ == "__main__":
    run_benchmark()
