"""CPU training script for PianoCRNN and DrumTCN models."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .features import compute_log_mel, compute_pseudo_cqt
from .models import DrumTCN, PianoCRNN, count_parameters
from .synth_data import (
    NUM_DRUM_CLASSES,
    SR,
    synthesize_drum_sample,
    synthesize_piano_sample,
)


def binary_f1(logits: torch.Tensor, targets: torch.Tensor, thresh: float = 0.5) -> tuple[float, float, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= thresh).float()
    tp = float((preds * targets).sum().item())
    fp = float((preds * (1.0 - targets)).sum().item())
    fn = float(((1.0 - preds) * targets).sum().item())
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    f1 = 2.0 * prec * rec / (prec + rec + 1e-8)
    return prec, rec, f1


def build_piano_dataset(n_samples: int, seed: int, duration: float = 1.6) -> TensorDataset:
    rng = np.random.default_rng(seed)
    xs, ys_o, ys_f, ys_v = [], [], [], []
    for _ in range(n_samples):
        wav, onset, frame, vel = synthesize_piano_sample(rng, duration=duration, sr=SR, n_events=5)
        feat = compute_pseudo_cqt(wav, sr=SR, n_bins=88)
        t = min(len(feat), len(onset))
        xs.append(feat[:t])
        ys_o.append(onset[:t])
        ys_f.append(frame[:t])
        ys_v.append(vel[:t])
    return TensorDataset(
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ys_o)),
        torch.from_numpy(np.stack(ys_f)),
        torch.from_numpy(np.stack(ys_v)),
    )


def build_drum_dataset(n_samples: int, seed: int, duration: float = 1.6) -> TensorDataset:
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for _ in range(n_samples):
        wav, onsets = synthesize_drum_sample(rng, duration=duration, sr=SR)
        feat = compute_log_mel(wav, sr=SR, n_mels=128)
        t = min(len(feat), len(onsets))
        xs.append(feat[:t])
        ys.append(onsets[:t])
    return TensorDataset(
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ys)),
    )


def train_piano(
    ckpt_dir: Path,
    n_train: int = 80,
    n_val: int = 20,
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 2e-3,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    train_ds = build_piano_dataset(n_train, seed=seed)
    val_ds = build_piano_dataset(n_val, seed=seed + 1000)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = PianoCRNN(n_freq=88, n_keys=88, hidden_size=128)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce_onset = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(12.0))
    bce_frame = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(6.0))

    history: list[dict] = []
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, yo, yf, yv in train_loader:
            opt.zero_grad()
            out = model(x)
            loss_o = bce_onset(out["onset"], yo)
            loss_f = bce_frame(out["frame"], yf)
            mask = yo > 0.5
            loss_v = ((out["velocity"] - yv) ** 2)[mask].mean() if mask.any() else torch.tensor(0.0)
            loss = loss_o + loss_f + 0.5 * loss_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())

        model.eval()
        with torch.no_grad():
            o_logits, f_logits, o_tgts, f_tgts = [], [], [], []
            for x, yo, yf, _ in val_loader:
                out = model(x)
                o_logits.append(out["onset"])
                f_logits.append(out["frame"])
                o_tgts.append(yo)
                f_tgts.append(yf)
            op, or_, of1 = binary_f1(torch.cat(o_logits), torch.cat(o_tgts), thresh=0.55)
            fp, fr, ff1 = binary_f1(torch.cat(f_logits), torch.cat(f_tgts), thresh=0.5)
        avg_loss = total_loss / max(1, len(train_loader))
        rec = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "val_onset_f1": round(of1, 4),
            "val_frame_f1": round(ff1, 4),
            "val_onset_prec": round(op, 4),
            "val_onset_rec": round(or_, 4),
        }
        history.append(rec)
        print(f"[PianoCRNN] ep {ep:02d}/{epochs} loss={avg_loss:.4f} onset_F1={of1:.4f} frame_F1={ff1:.4f}")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "piano_crnn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"n_freq": 88, "n_keys": 88, "hidden_size": 128},
            "metrics": history[-1],
        },
        ckpt_path,
    )
    elapsed = time.perf_counter() - t0
    return {
        "model": "PianoCRNN",
        "params": count_parameters(model),
        "n_train": n_train,
        "n_val": n_val,
        "epochs": epochs,
        "elapsed_sec": round(elapsed, 2),
        "checkpoint": str(ckpt_path),
        "initial": history[0],
        "final": history[-1],
        "history": history,
    }


def train_drum(
    ckpt_dir: Path,
    n_train: int = 80,
    n_val: int = 20,
    epochs: int = 12,
    batch_size: int = 8,
    lr: float = 3e-3,
    seed: int = 42,
) -> dict:
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    train_ds = build_drum_dataset(n_train, seed=seed + 50)
    val_ds = build_drum_dataset(n_val, seed=seed + 1050)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size)

    model = DrumTCN(n_mels=128, n_classes=NUM_DRUM_CLASSES, channels=64)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(8.0))

    history: list[dict] = []
    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, y in train_loader:
            opt.zero_grad()
            logits = model(x)
            loss = bce(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())

        model.eval()
        with torch.no_grad():
            all_logits, all_y = [], []
            for x, y in val_loader:
                all_logits.append(model(x))
                all_y.append(y)
            prec, rec_v, f1 = binary_f1(torch.cat(all_logits), torch.cat(all_y), thresh=0.55)
        avg_loss = total_loss / max(1, len(train_loader))
        rec = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "val_f1": round(f1, 4),
            "val_prec": round(prec, 4),
            "val_rec": round(rec_v, 4),
        }
        history.append(rec)
        print(f"[DrumTCN]   ep {ep:02d}/{epochs} loss={avg_loss:.4f} val_F1={f1:.4f} (P={prec:.3f} R={rec_v:.3f})")

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "drum_tcn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"n_mels": 128, "n_classes": NUM_DRUM_CLASSES, "channels": 64},
            "metrics": history[-1],
        },
        ckpt_path,
    )
    elapsed = time.perf_counter() - t0
    return {
        "model": "DrumTCN",
        "params": count_parameters(model),
        "n_train": n_train,
        "n_val": n_val,
        "epochs": epochs,
        "elapsed_sec": round(elapsed, 2),
        "checkpoint": str(ckpt_path),
        "initial": history[0],
        "final": history[-1],
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PianoCRNN & DrumTCN on CPU")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--n-train", type=int, default=80)
    parser.add_argument("--n-val", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    piano_res = train_piano(args.ckpt_dir, n_train=args.n_train, n_val=args.n_val, epochs=args.epochs, batch_size=args.batch_size)
    drum_res = train_drum(args.ckpt_dir, n_train=args.n_train, n_val=args.n_val, epochs=args.epochs, batch_size=args.batch_size)

    summary = {"piano": piano_res, "drum": drum_res}
    metrics_path = args.ckpt_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
