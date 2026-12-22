"""Synthetic physics-inspired piano & drum audio + exact label generators for CPU training."""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

SR = 16000
HOP_LENGTH = 320  # 20ms per frame (50 fps)
PIANO_MIN_MIDI = 21  # A0
PIANO_MAX_MIDI = 108  # C8
PIANO_KEYS = 88

# 6-class drum kit mapping (index -> (name, GM MIDI note))
DRUM_CLASSES: list[tuple[str, int]] = [
    ("Kick", 36),
    ("Snare", 38),
    ("HiHat", 42),
    ("Crash", 49),
    ("Ride", 51),
    ("Tom", 45),
]
NUM_DRUM_CLASSES = len(DRUM_CLASSES)


def midi_to_hz(midi_note: int) -> float:
    return 440.0 * (2.0 ** ((midi_note - 69) / 12.0))


def synthesize_piano_sample(
    rng: np.random.Generator,
    duration: float = 2.0,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    min_midi: int = 48,  # C3
    max_midi: int = 84,  # C6
    n_events: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a piano waveform and aligned (onset, frame, velocity) rolls.

    Returns:
        wav: (n_samples,) float32
        onset: (n_frames, 88) float32 binary
        frame: (n_frames, 88) float32 binary
        velocity: (n_frames, 88) float32 in [0, 1]
    """
    n_samples = int(duration * sr)
    n_frames = n_samples // hop_length + 1
    wav = np.zeros(n_samples, dtype=np.float32)
    onset = np.zeros((n_frames, PIANO_KEYS), dtype=np.float32)
    frame = np.zeros((n_frames, PIANO_KEYS), dtype=np.float32)
    velocity = np.zeros((n_frames, PIANO_KEYS), dtype=np.float32)

    # Choose musically plausible event times (mix of chords and single notes)
    base_times = np.sort(rng.uniform(0.08, duration - 0.35, size=n_events))
    for t0 in base_times:
        chord_size = int(rng.choice([1, 1, 2, 3]))
        root = int(rng.integers(min_midi, max_midi - 7))
        intervals = [0] + list(rng.choice([3, 4, 5, 7], size=chord_size - 1, replace=False)) if chord_size > 1 else [0]
        note_dur = float(rng.uniform(0.22, 0.75))
        vel = float(rng.uniform(0.35, 1.0))

        start_idx = int(t0 * sr)
        end_idx = min(n_samples, start_idx + int(note_dur * sr))
        length = end_idx - start_idx
        if length < 160:
            continue
        t = np.arange(length, dtype=np.float32) / sr

        # Crisp piano-like attack + exponential decay
        attack = np.minimum(1.0, t / 0.008)
        for iv in intervals:
            midi = root + int(iv)
            if not (PIANO_MIN_MIDI <= midi <= PIANO_MAX_MIDI):
                continue
            f0 = midi_to_hz(midi)
            decay_rate = 3.5 + (midi - 48) * 0.05
            env = attack * np.exp(-decay_rate * t)
            sig = np.zeros(length, dtype=np.float32)
            # Additive harmonics with slight inharmonicity
            for h, amp in [(1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10), (5, 0.05)]:
                fh = f0 * h * np.sqrt(1.0 + 0.0002 * (h ** 2))
                if fh < sr * 0.45:
                    sig += amp * np.sin(2.0 * np.pi * fh * t)
            wav[start_idx:end_idx] += (sig * env * vel * 0.22).astype(np.float32)

            k = midi - PIANO_MIN_MIDI
            f_start = max(0, min(n_frames - 1, start_idx // hop_length))
            f_end = max(f_start + 1, min(n_frames, end_idx // hop_length))
            onset[f_start, k] = 1.0
            if f_start + 1 < n_frames:
                onset[f_start + 1, k] = 1.0
            frame[f_start:f_end, k] = 1.0
            velocity[f_start:f_end, k] = np.maximum(velocity[f_start:f_end, k], vel)

    # Light background noise for robustness
    wav += rng.normal(0.0, 0.004, size=n_samples).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = (wav / peak * 0.9).astype(np.float32)
    return wav, onset, frame, velocity


def _synth_drum_hit(rng: np.random.Generator, cls_idx: int, sr: int = SR) -> np.ndarray:
    if cls_idx == 0:  # Kick
        d = 0.22
        t = np.arange(int(d * sr), dtype=np.float32) / sr
        f = 52.0 + 130.0 * np.exp(-28.0 * t)
        phase = 2.0 * np.pi * np.cumsum(f) / sr
        click = rng.normal(0, 0.4, len(t)).astype(np.float32) * np.exp(-220.0 * t)
        return (np.sin(phase) * np.exp(-12.0 * t) + click).astype(np.float32)
    elif cls_idx == 1:  # Snare
        d = 0.18
        t = np.arange(int(d * sr), dtype=np.float32) / sr
        body = np.sin(2.0 * np.pi * 190.0 * t) * np.exp(-22.0 * t) * 0.6
        noise = rng.normal(0, 1.0, len(t)).astype(np.float32)
        sos = butter(2, [1200, 6500], btype="bandpass", fs=sr, output="sos")
        noise = sosfilt(sos, noise).astype(np.float32) * np.exp(-18.0 * t)
        return (body + noise).astype(np.float32)
    elif cls_idx == 2:  # HiHat (closed)
        d = 0.09
        t = np.arange(int(d * sr), dtype=np.float32) / sr
        noise = rng.normal(0, 1.0, len(t)).astype(np.float32)
        sos = butter(2, 5500, btype="highpass", fs=sr, output="sos")
        return (sosfilt(sos, noise).astype(np.float32) * np.exp(-42.0 * t) * 0.7).astype(np.float32)
    elif cls_idx == 3:  # Crash
        d = 0.55
        t = np.arange(int(d * sr), dtype=np.float32) / sr
        noise = rng.normal(0, 1.0, len(t)).astype(np.float32)
        sos = butter(2, [2800, 7600], btype="bandpass", fs=sr, output="sos")
        return (sosfilt(sos, noise).astype(np.float32) * np.exp(-5.0 * t) * 0.6).astype(np.float32)
    elif cls_idx == 4:  # Ride
        d = 0.38
        t = np.arange(int(d * sr), dtype=np.float32) / sr
        ring = (
            np.sin(2.0 * np.pi * 2450.0 * t)
            + 0.7 * np.sin(2.0 * np.pi * 3810.0 * t)
            + 0.5 * np.sin(2.0 * np.pi * 5170.0 * t)
        ) * 0.25
        return (ring * np.exp(-7.5 * t)).astype(np.float32)
    else:  # Tom
        d = 0.24
        t = np.arange(int(d * sr), dtype=np.float32) / sr
        f = 115.0 + 70.0 * np.exp(-16.0 * t)
        phase = 2.0 * np.pi * np.cumsum(f) / sr
        return (np.sin(phase) * np.exp(-10.0 * t) * 0.85).astype(np.float32)


def synthesize_drum_sample(
    rng: np.random.Generator,
    duration: float = 2.0,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    bpm: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a multi-instrument drum loop and onset roll (n_frames, 6)."""
    n_samples = int(duration * sr)
    n_frames = n_samples // hop_length + 1
    wav = np.zeros(n_samples, dtype=np.float32)
    onsets = np.zeros((n_frames, NUM_DRUM_CLASSES), dtype=np.float32)

    if bpm is None:
        bpm = float(rng.uniform(95.0, 145.0))
    step_sec = 60.0 / bpm / 4.0  # 16th note
    t_cur = float(rng.uniform(0.02, 0.08))
    step = 0
    while t_cur < duration - 0.12:
        hits: list[int] = []
        if step % 4 == 0 and rng.random() < 0.72:
            hits.append(0)  # Kick
        elif step % 2 == 0 and rng.random() < 0.18:
            hits.append(0)
        if step % 8 == 4 and rng.random() < 0.82:
            hits.append(1)  # Snare
        elif rng.random() < 0.08:
            hits.append(1)
        if step % 2 == 0 and rng.random() < 0.75:
            hits.append(2)  # HiHat
        if step == 0 and rng.random() < 0.35:
            hits.append(3)  # Crash
        if step % 4 == 2 and rng.random() < 0.32:
            hits.append(4)  # Ride
        if rng.random() < 0.16:
            hits.append(5)  # Tom

        start_idx = int(t_cur * sr)
        f_idx = max(0, min(n_frames - 1, start_idx // hop_length))
        for c in hits:
            hit_wav = _synth_drum_hit(rng, c, sr=sr) * float(rng.uniform(0.55, 1.0))
            end_idx = min(n_samples, start_idx + len(hit_wav))
            wav[start_idx:end_idx] += hit_wav[: end_idx - start_idx]
            onsets[f_idx, c] = 1.0
        t_cur += step_sec
        step += 1

    wav += rng.normal(0.0, 0.005, size=n_samples).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = (wav / peak * 0.9).astype(np.float32)
    return wav, onsets
