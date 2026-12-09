"""Deterministic synthetic musical benchmark & live-stream degradation generator.

Used for M0/M1 self-contained open-set stress testing before real VOD datasets
are downloaded. Every song has distinct tempo, key, chord progression, bass,
and melody so pitch-shift, vocal-overlay, and degradation tests are acoustically real.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, lfilter, fftconvolve

SR = 16_000


@dataclass(frozen=True)
class SongSpec:
    song_id: int
    bpm: float
    root_midi: int
    chords: tuple[tuple[int, ...], ...]  # chord intervals relative to root
    melody_steps: tuple[int, ...]  # semitone offsets per half-beat
    rhythm_mask: tuple[float, ...]


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _harmonic_tone(
    freq: float,
    n_samples: int,
    sr: int = SR,
    harmonics: tuple[float, ...] = (1.0, 0.5, 0.25, 0.12),
    vibrato_hz: float = 0.0,
    vibrato_cents: float = 0.0,
) -> np.ndarray:
    t = np.arange(n_samples, dtype=np.float32) / float(sr)
    if vibrato_hz > 0 and vibrato_cents > 0:
        mod = 2.0 ** ((vibrato_cents / 1200.0) * np.sin(2.0 * np.pi * vibrato_hz * t))
        phase = 2.0 * np.pi * np.cumsum(freq * mod) / float(sr)
    else:
        phase = 2.0 * np.pi * freq * t
    out = np.zeros(n_samples, dtype=np.float32)
    for h_idx, amp in enumerate(harmonics, start=1):
        if freq * h_idx < sr * 0.45:
            out += amp * np.sin(h_idx * phase)
    # Soft attack/release envelope
    att = min(int(0.015 * sr), n_samples // 4)
    rel = min(int(0.03 * sr), n_samples // 4)
    if att > 0:
        out[:att] *= np.linspace(0.0, 1.0, att, dtype=np.float32)
    if rel > 0:
        out[-rel:] *= np.linspace(1.0, 0.0, rel, dtype=np.float32)
    return out


def make_song_spec(song_id: int, rng: np.random.Generator) -> SongSpec:
    """Create a unique synthetic song spec."""
    bpm = float(rng.uniform(88.0, 152.0))
    root_midi = int(rng.integers(48, 65))  # C3..F4
    # Common pop chord voicings (major, minor, sus4, 7th, etc.)
    palette = [
        (0, 4, 7),
        (0, 3, 7),
        (2, 5, 9),
        (4, 7, 11),
        (5, 9, 12),
        (7, 11, 14),
        (9, 12, 16),
        (0, 5, 7),
        (7, 10, 14),
        (2, 5, 9, 12),
    ]
    n_chords = int(rng.choice([4, 6, 8]))
    chords = tuple(palette[int(i)] for i in rng.integers(0, len(palette), size=n_chords))
    scale = [0, 2, 4, 5, 7, 9, 11, 12, 14, 16]
    melody_steps = tuple(int(scale[int(i)]) for i in rng.integers(0, len(scale), size=n_chords * 4))
    rhythm_mask = tuple(float(x) for x in rng.choice([0.0, 0.6, 1.0], size=8, p=[0.2, 0.3, 0.5]))
    return SongSpec(
        song_id=song_id,
        bpm=bpm,
        root_midi=root_midi,
        chords=chords,
        melody_steps=melody_steps,
        rhythm_mask=rhythm_mask,
    )


def render_song(
    spec: SongSpec,
    duration_s: float = 28.0,
    key_shift_semitones: float = 0.0,
    include_vocals: bool = True,
    vocal_gain: float = 1.0,
    mr_gain: float = 1.0,
    live_vocal_style: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Render a synthetic song with optional key shift and live-style vocal overlay."""
    n_total = int(round(duration_s * SR))
    mr = np.zeros(n_total, dtype=np.float32)
    voc = np.zeros(n_total, dtype=np.float32)

    beat_s = 60.0 / spec.bpm
    bar_s = beat_s * 2.0  # 2 beats per chord for rich harmonic motion in 4-8s
    bar_samples = int(round(bar_s * SR))
    step_samples = max(1, bar_samples // 4)

    n_bars = int(np.ceil(n_total / bar_samples))
    for b in range(n_bars):
        chord = spec.chords[b % len(spec.chords)]
        start = b * bar_samples
        end = min(n_total, start + bar_samples)
        seg_len = end - start
        if seg_len <= 0:
            break

        # Bass (1 octave below root) + chord pad
        bass_freq = _midi_to_hz(spec.root_midi - 12 + chord[0] + key_shift_semitones)
        mr[start:end] += 0.35 * _harmonic_tone(
            bass_freq, seg_len, harmonics=(1.0, 0.6, 0.2)
        )
        for interval in chord:
            f = _midi_to_hz(spec.root_midi + interval + key_shift_semitones)
            mr[start:end] += 0.22 * _harmonic_tone(
                f, seg_len, harmonics=(1.0, 0.4, 0.2, 0.1)
            )

        # Melody (4 steps per bar)
        if include_vocals:
            for s_idx in range(4):
                st = start + s_idx * step_samples
                en = min(n_total, st + step_samples)
                mlen = en - st
                if mlen <= 0:
                    break
                r_weight = spec.rhythm_mask[(b * 4 + s_idx) % len(spec.rhythm_mask)]
                if r_weight <= 0.0:
                    continue
                m_note = spec.melody_steps[(b * 4 + s_idx) % len(spec.melody_steps)]
                detune = 0.0
                if live_vocal_style and rng is not None:
                    detune = float(rng.normal(0.0, 0.18))  # ±18 cents live pitch jitter
                mf = _midi_to_hz(spec.root_midi + 12 + m_note + key_shift_semitones + detune)
                voc[st:en] += r_weight * 0.45 * _harmonic_tone(
                    mf,
                    mlen,
                    harmonics=(1.0, 0.85, 0.55, 0.35, 0.2) if live_vocal_style else (1.0, 0.45, 0.2),
                    vibrato_hz=5.5 if live_vocal_style else 0.0,
                    vibrato_cents=28.0 if live_vocal_style else 0.0,
                )

    mix = mr_gain * mr + vocal_gain * voc
    peak = float(np.max(np.abs(mix))) + 1e-6
    return (mix / peak * 0.85).astype(np.float32)


def degrade_live_stream(
    audio: np.ndarray,
    rng: np.random.Generator,
    snr_db: float = 8.0,
    add_reverb: bool = True,
    bandpass: bool = True,
) -> np.ndarray:
    """Apply live-broadcast degradation: reverb, mic/codec bandpass, compression, noise."""
    x = np.asarray(audio, dtype=np.float32).copy()

    if add_reverb:
        ir_len = int(0.18 * SR)
        t = np.arange(ir_len, dtype=np.float32) / float(SR)
        ir = rng.normal(0.0, 1.0, size=ir_len).astype(np.float32) * np.exp(-t / 0.045)
        ir[0] = 1.0
        ir /= np.linalg.norm(ir) + 1e-6
        x = fftconvolve(x, ir, mode="full")[: len(x)].astype(np.float32)

    if bandpass:
        # Simulate broadcast EQ + low-bitrate codec bandwidth roll-off (120 Hz - 5.5 kHz)
        b, a = butter(3, [120.0 / (SR / 2.0), 5500.0 / (SR / 2.0)], btype="band")
        x = lfilter(b, a, x).astype(np.float32)

    # Soft dynamic compression (stream limiter)
    x = np.tanh(x * 1.8).astype(np.float32)

    # Additive colored noise + occasional transient burst (TTS/SFX proxy)
    sig_pow = float(np.mean(x * x)) + 1e-8
    noise = rng.normal(0.0, 1.0, size=len(x)).astype(np.float32)
    b_n, a_n = butter(2, 2500.0 / (SR / 2.0), btype="low")
    noise = lfilter(b_n, a_n, noise).astype(np.float32)
    noise_pow = float(np.mean(noise * noise)) + 1e-8
    target_noise_pow = sig_pow / (10.0 ** (snr_db / 10.0))
    x = x + noise * np.sqrt(target_noise_pow / noise_pow)

    peak = float(np.max(np.abs(x))) + 1e-6
    return (x / peak * 0.85).astype(np.float32)


def render_talk_negative(duration_s: float, rng: np.random.Generator) -> np.ndarray:
    """Render a non-singing speech/noise/random-BGM negative clip."""
    n = int(round(duration_s * SR))
    t = np.arange(n, dtype=np.float32) / float(SR)
    # Speech-like syllable amplitude modulation + gliding fundamental
    f0 = 150.0 + 45.0 * np.sin(2.0 * np.pi * 1.3 * t) + 20.0 * np.sin(2.0 * np.pi * 3.7 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(SR)
    voice = np.sin(phase) + 0.5 * np.sin(2 * phase) + 0.25 * np.sin(3 * phase)
    syllables = np.maximum(0.0, np.sin(2.0 * np.pi * 4.2 * t + rng.uniform(0, 6.28)))
    noise = rng.normal(0.0, 0.25, size=n).astype(np.float32)
    x = (voice * syllables + noise).astype(np.float32)
    b, a = butter(2, [180.0 / (SR / 2.0), 3400.0 / (SR / 2.0)], btype="band")
    x = lfilter(b, a, x).astype(np.float32)
    peak = float(np.max(np.abs(x))) + 1e-6
    return (x / peak * 0.7).astype(np.float32)
