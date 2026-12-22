#!/usr/bin/env python3
"""Fine-tune PianoCRNN on real MAESTRO v3.0.0 MIDI excerpts (train/validation split)."""

from __future__ import annotations

import copy
import csv
import io
import json
import time
import zipfile
from pathlib import Path

import mido
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from auto_score.features import compute_pseudo_cqt
from auto_score.models import PianoCRNN
from auto_score.synth_data import HOP_LENGTH, PIANO_KEYS, PIANO_MAX_MIDI, PIANO_MIN_MIDI, SR, midi_to_hz
from auto_score.train import FocalBCEWithLogitsLoss, find_best_threshold


def parse_midi_notes_window(
    mid: mido.MidiFile,
    start_sec: float = 0.0,
    duration: float = 2.4,
) -> list[tuple[int, float, float, int]]:
    end_sec = start_sec + duration
    tempo = 500000
    t_sec = 0.0
    active: dict[int, tuple[float, int]] = {}
    notes: list[tuple[int, float, float, int]] = []
    for msg in mido.merge_tracks(mid.tracks):
        t_sec += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)
        if t_sec > end_sec:
            break
        if msg.type == "set_tempo":
            tempo = msg.tempo
        elif msg.type == "note_on" and msg.velocity > 0:
            active[msg.note] = (t_sec, msg.velocity)
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            if msg.note in active:
                s, vel = active.pop(msg.note)
                if t_sec > start_sec and s < end_sec:
                    notes.append((msg.note, max(0.0, s - start_sec), min(duration, t_sec - start_sec), vel))
    for note, (s, vel) in active.items():
        if s < end_sec:
            notes.append((note, max(0.0, s - start_sec), duration, vel))
    return notes


def render_notes_to_arrays(
    notes: list[tuple[int, float, float, int]],
    duration: float = 2.4,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        attack_t = float(rng.uniform(0.006, 0.012)) if rng is not None else 0.008
        decay = 3.5 + max(0, pitch - 48) * 0.05
        env = np.minimum(1.0, t / attack_t) * np.exp(-decay * t)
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

    if rng is not None:
        wav += rng.normal(0.0, 0.003, size=n_samples).astype(np.float32)
    peak = float(np.max(np.abs(wav)))
    if peak > 1e-6:
        wav = (wav / peak * 0.9).astype(np.float32)
    return wav, onset, frame


def load_maestro_split(
    zip_path: Path,
    split: str,
    max_samples: int,
    duration: float = 2.4,
    seed: int = 42,
) -> TensorDataset:
    rng = np.random.default_rng(seed)
    xs, ys_o, ys_f = [], [], []
    with zipfile.ZipFile(zip_path) as zf:
        csv_name = next(n for n in zf.namelist() if n.endswith("maestro-v3.0.0.csv"))
        rows = []
        with zf.open(csv_name) as f:
            for row in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
                if row.get("split") == split:
                    rows.append(row["midi_filename"])
        rng.shuffle(rows)
        name_map = {n.split("/", 1)[-1]: n for n in zf.namelist() if n.endswith((".midi", ".mid"))}
        for rel in rows:
            if len(xs) >= max_samples:
                break
            member = name_map.get(rel)
            if not member:
                continue
            with zf.open(member) as f:
                mid = mido.MidiFile(file=io.BytesIO(f.read()))
            notes = parse_midi_notes_window(mid, start_sec=float(rng.uniform(0.0, 12.0)), duration=duration)
            if len(notes) < 3:
                continue
            wav, onset, frame = render_notes_to_arrays(notes, duration=duration, rng=rng)
            feat = compute_pseudo_cqt(wav, sr=SR, n_bins=88)
            t = min(len(feat), len(onset))
            xs.append(feat[:t])
            ys_o.append(onset[:t])
            ys_f.append(frame[:t])
    return TensorDataset(
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ys_o)),
        torch.from_numpy(np.stack(ys_f)),
    )


def evaluate(model: PianoCRNN, loader: DataLoader) -> dict:
    model.eval()
    o_logits, f_logits, o_tgts, f_tgts = [], [], [], []
    with torch.no_grad():
        for x, yo, yf in loader:
            out = model(x)
            o_logits.append(out["onset"])
            f_logits.append(out["frame"])
            o_tgts.append(yo)
            f_tgts.append(yf)
    best_o = find_best_threshold(torch.cat(o_logits), torch.cat(o_tgts))
    best_f = find_best_threshold(torch.cat(f_logits), torch.cat(f_tgts))
    return {"onset": best_o, "frame": best_f}


def main() -> None:
    t0 = time.perf_counter()
    zip_path = Path("data/maestro/maestro-v3.0.0-midi.zip")
    ckpt_path = Path("checkpoints/piano_crnn.pt")
    metrics_out = Path("checkpoints/maestro_finetune_metrics.json")

    torch.manual_seed(42)
    train_ds = load_maestro_split(zip_path, "train", max_samples=180, duration=2.4, seed=42)
    val_ds = load_maestro_split(zip_path, "validation", max_samples=40, duration=2.4, seed=123)
    train_loader = DataLoader(train_ds, batch_size=12, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=12)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = PianoCRNN(**ckpt["config"])
    model.load_state_dict(ckpt["model_state_dict"])

    before = evaluate(model, val_loader)
    print(f"[Before] onset_F1={before['onset']['f1']:.4f}(@{before['onset']['thresh']:.2f} P={before['onset']['prec']:.3f} R={before['onset']['rec']:.3f}) frame_F1={before['frame']['f1']:.4f}")

    epochs = 12
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    crit_o = FocalBCEWithLogitsLoss(gamma=1.5, pos_weight=8.0)
    crit_f = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.0))

    best_score = 0.7 * before["onset"]["f1"] + 0.3 * before["frame"]["f1"]
    best_state = copy.deepcopy(model.state_dict())
    best_eval = before
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, yo, yf in train_loader:
            opt.zero_grad()
            out = model(x)
            loss = 2.2 * crit_o(out["onset"], yo) + crit_f(out["frame"], yf)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())
        sched.step()
        cur = evaluate(model, val_loader)
        score = 0.7 * cur["onset"]["f1"] + 0.3 * cur["frame"]["f1"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_eval = cur
            best_epoch = ep
        print(
            f"[FT] ep {ep:02d}/{epochs} loss={total_loss/len(train_loader):.4f} "
            f"onset_F1={cur['onset']['f1']:.4f}(@{cur['onset']['thresh']:.2f} P={cur['onset']['prec']:.3f} R={cur['onset']['rec']:.3f}) "
            f"frame_F1={cur['frame']['f1']:.4f}(@{cur['frame']['thresh']:.2f})"
        )

    elapsed = round(time.perf_counter() - t0, 2)
    improved = best_epoch > 0
    if improved:
        torch.save(
            {
                "model_state_dict": best_state,
                "config": ckpt["config"],
                "thresholds": {
                    "onset": best_eval["onset"]["thresh"],
                    "frame": best_eval["frame"]["thresh"],
                },
                "metrics": {
                    "source": "maestro-v3.0.0-midi-synth-ft",
                    "epoch": best_epoch,
                    "onset": best_eval["onset"],
                    "frame": best_eval["frame"],
                },
            },
            ckpt_path,
        )

    report = {
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "epochs": epochs,
        "elapsed_sec": elapsed,
        "improved": improved,
        "best_epoch": best_epoch,
        "before_maestro_val": before,
        "after_maestro_val": best_eval,
    }
    metrics_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {metrics_out} (improved={improved}, elapsed={elapsed}s)")


if __name__ == "__main__":
    main()
