"""M2 Sanity Benchmark: Train & evaluate neural CQT candidates on the open-set stress test.

Training uses a completely disjoint set of songs (seed=1234) from the evaluation
catalog/unknown/cohort songs (seed=42, identical to bench_dsp_openset.py).
"""

from __future__ import annotations

import time
import numpy as np
import torch

from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTBCResNet, CQTMobileNet, CQTResNetPrecision, count_params
from live_caught.retrieval import ShingleIndex, compute_auroc, tpr_at_far
from live_caught.synth import (
    SR,
    degrade_live_stream,
    make_song_spec,
    render_song,
    render_talk_negative,
)
from live_caught.train import ShingleContrastiveLoss, cqt_augment_batch


def build_train_cqts(
    frontend: LogFreqFrontend,
    n_songs: int = 240,
    n_talk: int = 60,
    dur_s: float = 24.0,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute (ref_cqts, live_cqts, talk_cqts) for fast GPU training."""
    rng = np.random.default_rng(seed)
    ref_list, live_list, talk_list = [], [], []
    for i in range(n_songs):
        spec = make_song_spec(10_000 + i, rng)
        ref_aud = render_song(spec, duration_s=dur_s)
        ref_cqt = frontend.log_cqt(ref_aud, cmvn=True)
        # Render 2 distinct live-degraded key-shifted versions per song
        v_pair = []
        for _ in range(2):
            shift = int(rng.integers(-6, 7))
            snr = float(rng.uniform(3.0, 11.0))
            v_gain = float(rng.uniform(1.2, 2.1))
            m_gain = float(rng.uniform(0.55, 0.95))
            live_aud = render_song(
                spec,
                duration_s=dur_s,
                key_shift_semitones=shift,
                vocal_gain=v_gain,
                mr_gain=m_gain,
                live_vocal_style=True,
                rng=rng,
            )
            live_aud = degrade_live_stream(live_aud, rng, snr_db=snr)
            v_pair.append(frontend.log_cqt(live_aud, cmvn=True))
        ref_list.append(ref_cqt)
        live_list.append(v_pair)

    for _ in range(n_talk):
        talk_aud = render_talk_negative(12.0, rng)
        talk_list.append(frontend.log_cqt(talk_aud, cmvn=True))

    return (
        np.stack(ref_list, axis=0),  # (N, F, T)
        np.array(live_list, dtype=np.float32),  # (N, 2, F, T)
        np.stack(talk_list, axis=0),  # (K, F, T_talk)
    )


def train_model(
    model: torch.nn.Module,
    ref_cqts: np.ndarray,
    live_cqts: np.ndarray,
    talk_cqts: np.ndarray,
    win_frames: int = 150,
    steps: int = 700,
    batch_size: int = 64,
    lr: float = 2e-3,
    device: str = "cuda",
    seed: int = 7,
) -> float:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = model.to(device)
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)
    criterion = ShingleContrastiveLoss(temperature=0.07)

    n_songs, F_bins, T_total = ref_cqts.shape
    n_talk, _, T_talk = talk_cqts.shape
    max_t = T_total - win_frames - 10
    max_t_talk = T_talk - win_frames

    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        # Sample distinct songs in each batch (no false negatives in InfoNCE!)
        sids = rng.choice(n_songs, size=batch_size, replace=False)
        starts = rng.integers(5, max_t, size=batch_size)
        jitters = rng.integers(-6, 7, size=batch_size)  # ±0.24s offset jitter
        v_ids = rng.integers(0, 2, size=batch_size)

        x_ref = np.empty((batch_size, 1, F_bins, win_frames), dtype=np.float32)
        x_qry = np.empty((batch_size, 1, F_bins, win_frames), dtype=np.float32)
        for i in range(batch_size):
            s = int(sids[i])
            t_r = int(starts[i])
            t_q = int(np.clip(t_r + int(jitters[i]), 0, T_total - win_frames))
            r_seg = ref_cqts[s, :, t_r : t_r + win_frames]
            q_seg = live_cqts[s, int(v_ids[i]), :, t_q : t_q + win_frames]
            x_ref[i, 0] = (r_seg - r_seg.mean()) / (r_seg.std() + 1e-4)
            x_qry[i, 0] = (q_seg - q_seg.mean()) / (q_seg.std() + 1e-4)

        # Hard negative talk shingles
        n_neg = 16
        neg_ids = rng.integers(0, n_talk, size=n_neg)
        neg_starts = rng.integers(0, max(1, max_t_talk), size=n_neg)
        x_neg = np.empty((n_neg, 1, F_bins, win_frames), dtype=np.float32)
        for i in range(n_neg):
            seg = talk_cqts[int(neg_ids[i]), :, int(neg_starts[i]) : int(neg_starts[i]) + win_frames]
            x_neg[i, 0] = (seg - seg.mean()) / (seg.std() + 1e-4)

        t_ref = torch.from_numpy(x_ref).to(device, non_blocking=True)
        t_qry = torch.from_numpy(x_qry).to(device, non_blocking=True)
        t_neg = torch.from_numpy(x_neg).to(device, non_blocking=True)

        # GPU-side CQT pitch-shift + SpecAugment + noise
        t_qry = cqt_augment_batch(t_qry, max_shift_bins=12, freq_mask_bins=14, time_mask_frames=20, noise_std=0.18)

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z_ref = model(t_ref)
            z_qry = model(t_qry)
            z_neg = model(t_neg)
            loss = criterion(z_ref, z_qry, z_neg)
        loss.backward()
        opt.step()
        sched.step()

    torch.cuda.synchronize()
    return time.perf_counter() - t0


@torch.no_grad()
def encode_audio_neural(
    model: torch.nn.Module,
    frontend: LogFreqFrontend,
    audio: np.ndarray,
    window_s: float = 6.0,
    hop_s: float = 1.0,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    cqt = frontend.log_cqt(audio, cmvn=False)
    shingles, offsets = frontend.slice_shingles(cqt, window_s=window_s, hop_s=hop_s)
    # Per-shingle CMVN
    mean = shingles.mean(axis=(1, 2), keepdims=True)
    std = shingles.std(axis=(1, 2), keepdims=True) + 1e-4
    shingles = ((shingles - mean) / std)[:, None, :, :]  # (N, 1, F, W)
    x = torch.from_numpy(shingles).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = model(x)
    return z.float().cpu().numpy(), offsets


def build_eval_suite(seed: int = 42, window_s: float = 6.0, hop_s: float = 1.0):
    rng = np.random.default_rng(seed)
    n_catalog, n_unknown, n_cohort, n_talk = 60, 30, 20, 30
    song_dur_s = 24.0
    catalog_specs = [make_song_spec(i, rng) for i in range(n_catalog)]
    unknown_specs = [make_song_spec(1000 + i, rng) for i in range(n_unknown)]
    cohort_specs = [make_song_spec(2000 + i, rng) for i in range(n_cohort)]

    catalog_audio = [render_song(s, duration_s=song_dur_s) for s in catalog_specs]
    unknown_audio = [render_song(s, duration_s=song_dur_s) for s in unknown_specs]
    cohort_audio = [render_song(s, duration_s=song_dur_s) for s in cohort_specs]
    talk_audio = [render_talk_negative(12.0, rng) for _ in range(n_talk)]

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
        shift = int(rng.choice([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]))

        slices["clean_same_key"].append((sid, st_s, catalog_audio[sid][st_n : st_n + clip_samples]))
        aud_ks = render_song(spec, duration_s=song_dur_s, key_shift_semitones=shift)
        slices["key_shifted"].append((sid, st_s, aud_ks[st_n : st_n + clip_samples]))

        aud_live = render_song(
            spec, duration_s=song_dur_s, key_shift_semitones=shift,
            vocal_gain=1.6, mr_gain=0.8, live_vocal_style=True, rng=rng,
        )
        slices["live_degraded_key"].append((sid, st_s, degrade_live_stream(aud_live[st_n : st_n + clip_samples], rng, snr_db=8.0)))

        aud_heavy = render_song(
            spec, duration_s=song_dur_s, key_shift_semitones=shift,
            vocal_gain=2.0, mr_gain=0.6, live_vocal_style=True, rng=rng,
        )
        slices["heavy_degraded"].append((sid, st_s, degrade_live_stream(aud_heavy[st_n : st_n + clip_samples], rng, snr_db=3.0)))

    neg_clips: list[np.ndarray] = []
    for aud in unknown_audio:
        for _ in range(2):
            st_n = int(round(float(rng.uniform(0.5, max_start_s)) * SR))
            neg_clips.append(degrade_live_stream(aud[st_n : st_n + clip_samples], rng, snr_db=10.0))
    for aud in talk_audio:
        neg_clips.append(aud[:clip_samples])

    return catalog_audio, cohort_audio, talk_audio, slices, neg_clips


def evaluate_model(
    name: str,
    model: torch.nn.Module,
    frontend: LogFreqFrontend,
    eval_suite,
    window_s: float = 6.0,
    hop_s: float = 1.0,
) -> None:
    model.eval()
    catalog_audio, cohort_audio, talk_audio, slices, neg_clips = eval_suite

    ref_embs, ref_sids, ref_offs = [], [], []
    for sid, aud in enumerate(catalog_audio):
        embs, offs = encode_audio_neural(model, frontend, aud, window_s=window_s, hop_s=hop_s)
        ref_embs.append(embs)
        ref_sids.append(np.full(len(embs), sid, dtype=np.int32))
        ref_offs.append(offs)
    index = ShingleIndex(
        np.concatenate(ref_embs, axis=0),
        np.concatenate(ref_sids, axis=0),
        np.concatenate(ref_offs, axis=0),
        cohort=np.concatenate(
            [encode_audio_neural(model, frontend, a, window_s=window_s, hop_s=2.0)[0] for a in cohort_audio]
            + [encode_audio_neural(model, frontend, a, window_s=window_s, hop_s=2.0)[0] for a in talk_audio[:10]],
            axis=0,
        ),
        asnorm_top_k=50,
    )

    print(f"=== {name} ({count_params(model)/1e6:.2f}M params) | 6.0s window, 144 bins ===")
    for mode_name, n_hops in [("AS-Norm M=1", 1), ("AS-Norm M=3", 3)]:
        neg_scores = []
        for clip in neg_clips:
            q_emb, q_off = encode_audio_neural(model, frontend, clip, window_s=window_s, hop_s=hop_s)
            neg_scores.append(index.match_sequence(q_emb[:n_hops], q_off[:n_hops], use_asnorm=True).score)
        neg_arr = np.array(neg_scores, dtype=np.float32)

        print(f"  [{mode_name}]")
        for sname, items in slices.items():
            pos_scores, correct, off_ok = [], 0, 0
            for sid, true_off, clip in items:
                q_emb, q_off = encode_audio_neural(model, frontend, clip, window_s=window_s, hop_s=hop_s)
                res = index.match_sequence(q_emb[:n_hops], q_off[:n_hops], use_asnorm=True)
                pos_scores.append(res.score)
                if res.song_id == sid:
                    correct += 1
                    if abs(res.offset_s - true_off) <= 1.5:
                        off_ok += 1
            pos_arr = np.array(pos_scores, dtype=np.float32)
            auroc = compute_auroc(pos_arr, neg_arr)
            tpr1, _ = tpr_at_far(pos_arr, neg_arr, 0.01)
            print(
                f"    {sname:<20s} | Top-1: {correct/len(items)*100:5.1f}% | "
                f"Off≤1.5s: {off_ok/max(1,correct)*100:5.1f}% | "
                f"AUROC: {auroc:.3f} | TPR@1%FAR: {tpr1*100:5.1f}%"
            )
    print()


def main() -> None:
    frontend = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))  # 144 bins (2 bins/st)
    t0 = time.perf_counter()
    ref_cqts, live_cqts, talk_cqts = build_train_cqts(frontend, n_songs=240, n_talk=60)
    print(f"Prepared 240 disjoint training songs (480 live variants) + 60 talk clips in {time.perf_counter() - t0:.1f}s")
    eval_suite = build_eval_suite(seed=42, window_s=6.0, hop_s=1.0)

    candidates = [
        ("CQT-BCResNet-M", CQTBCResNet(base_c=64)),
        ("CQT-MobileNet-M", CQTMobileNet(width=1.0)),
        ("CQT-ResNet-P", CQTResNetPrecision(base_c=32)),
    ]
    for name, model in candidates:
        dt = train_model(model, ref_cqts, live_cqts, talk_cqts, steps=700, batch_size=64)
        print(f"Trained {name} in {dt:.1f}s on RTX 4070 Ti")
        evaluate_model(name, model, frontend, eval_suite)


if __name__ == "__main__":
    main()
