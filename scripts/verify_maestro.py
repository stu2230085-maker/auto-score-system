#!/usr/bin/env python3
"""Inspect MAESTRO v3.0.0 MIDI-only archive and verify PianoCRNN on real MIDI excerpts."""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

import mido
import numpy as np
import torch

from auto_score.features import compute_pseudo_cqt
from auto_score.models import PianoCRNN
from auto_score.synth_data import HOP_LENGTH, PIANO_KEYS, PIANO_MAX_MIDI, PIANO_MIN_MIDI, SR, midi_to_hz


def parse_midi_notes(mid: mido.MidiFile, max_sec: float = 4.0) -> list[tuple[int, float, float, int]]:
    """Extract (pitch, start_s, end_s, velocity) notes up to max_sec."""
    tempo = 500000
    t_sec = 0.0
    active: dict[int, tuple[float, int]] = {}
    notes: list[tuple[int, float, float, int]] = []
    for msg in mido.merge_tracks(mid.tracks):
        t_sec += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if t_sec > max_sec:
            break
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = (t_sec, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                s, vel = active.pop(msg.note)
                if t_sec > s:
                    notes.append((msg.note, s, t_sec, vel))
    for note, (s, vel) in active.items():
        if max_sec > s:
            notes.append((note, s, max_sec, vel))
    return notes


def render_notes_synth(notes: list[tuple[int, float, float, int]], duration: float = 4.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_samples = int(duration * SR)
    n_frames = n_samples // HOP_LENGTH + 1
    wav = np.zeros(n_samples, dtype=np.float32)
    onset = np.zeros((n_frames, PIANO_KEYS), dtype=np.float32)
    frame = np.zeros((n_frames, PIANO_KEYS), dtype=np.float32)
    for pitch, s, e, vel in notes:
        if not (PIANO_MIN_MIDI <= pitch <= PIANO_MAX_MIDI):
            continue
        start_i = int(s * SR)
        end_i = min(n_samples, int(e * SR))
        length = end_i - start_i
        if length < 120:
            continue
        t = np.arange(length, dtype=np.float32) / SR
        f0 = midi_to_hz(pitch)
        env = np.minimum(1.0, t / 0.008) * np.exp(-(3.5 + max(0, pitch - 48) * 0.05) * t)
        sig = np.zeros(length, dtype=np.float32)
        for h, amp in [(1, 1.0), (2, 0.45), (3, 0.22), (4, 0.10), (5, 0.05)]:
            fh = f0 * h * np.sqrt(1.0 + 0.0002 * (h ** 2))
            if fh < SR * 0.45:
                sig += amp * np.sin(2.0 * np.pi * fh * t)
        wav[start_i:end_i] += (sig * env * (vel / 127.0) * 0.2).astype(np.float32)
        k = pitch - PIANO_MIN_MIDI
        fs = max(0, min(n_frames - 1, start_i // HOP_LENGTH))
        fe = max(fs + 1, min(n_frames, end_i // HOP_LENGTH))
        onset[fs, k] = 1.0
        if fs + 1 < n_frames:
            onset[fs + 1, k] = 1.0
        frame[fs:fe, k] = 1.0
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = (wav / peak * 0.9).astype(np.float32)
    return wav, onset, frame


def main() -> None:
    zip_path = Path("data/maestro/maestro-v3.0.0-midi.zip")
    ckpt_path = Path("checkpoints/piano_crnn.pt")
    if not zip_path.exists():
        raise SystemExit(f"Missing {zip_path}; run scripts/download_datasets.py --dataset maestro first.")

    with zipfile.ZipFile(zip_path) as zf:
        midi_names = sorted(n for n in zf.namelist() if n.endswith((".midi", ".mid")))
        csv_names = [n for n in zf.namelist() if n.endswith("maestro-v3.0.0.csv")]
        splits: dict[str, int] = {}
        if csv_names:
            with zf.open(csv_names[0]) as f:
                for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                    sp = row.get("split", "unknown")
                    splits[sp] = splits.get(sp, 0) + 1

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model = PianoCRNN(**ckpt["config"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        o_th = float(ckpt.get("thresholds", {}).get("onset", 0.55))
        f_th = float(ckpt.get("thresholds", {}).get("frame", 0.55))

        tp_o = fp_o = fn_o = 0.0
        tp_f = fp_f = fn_f = 0.0
        sample_names = midi_names[:10]
        total_notes = 0
        for name in sample_names:
            with zf.open(name) as f:
                mid = mido.MidiFile(file=io.BytesIO(f.read()))
            notes = parse_midi_notes(mid, max_sec=4.0)
            total_notes += len(notes)
            wav, onset, frame = render_notes_synth(notes, duration=4.0)
            feat = compute_pseudo_cqt(wav, sr=SR, n_bins=88)
            t = min(len(feat), len(onset))
            with torch.no_grad():
                out = model(torch.from_numpy(feat[:t]).unsqueeze(0))
                po = (torch.sigmoid(out["onset"]).squeeze(0).numpy() >= o_th).astype(np.float32)
                pf = (torch.sigmoid(out["frame"]).squeeze(0).numpy() >= f_th).astype(np.float32)
            yo, yf = onset[:t], frame[:t]
            tp_o += float((po * yo).sum())
            fp_o += float((po * (1 - yo)).sum())
            fn_o += float(((1 - po) * yo).sum())
            tp_f += float((pf * yf).sum())
            fp_f += float((pf * (1 - yf)).sum())
            fn_f += float(((1 - pf) * yf).sum())

        def f1(tp: float, fp: float, fn: float) -> tuple[float, float, float]:
            p = tp / (tp + fp + 1e-8)
            r = tp / (tp + fn + 1e-8)
            return round(p, 4), round(r, 4), round(2 * p * r / (p + r + 1e-8), 4)

        op, or_, of1 = f1(tp_o, fp_o, fn_o)
        fp, fr, ff1 = f1(tp_f, fp_f, fn_f)
        report = {
            "archive": str(zip_path),
            "midi_file_count": len(midi_names),
            "splits": splits,
            "eval_excerpts": len(sample_names),
            "total_notes_in_excerpts": total_notes,
            "thresholds": {"onset": o_th, "frame": f_th},
            "onset": {"prec": op, "rec": or_, "f1": of1},
            "frame": {"prec": fp, "rec": fr, "f1": ff1},
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
