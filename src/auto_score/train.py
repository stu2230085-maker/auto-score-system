"""CPU training script for PianoCRNN and DrumTCN models with threshold calibration and Focal Loss."""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from .features import compute_log_mel, compute_pseudo_cqt
from .models import DrumTCN, PianoCRNN, count_parameters
from .synth_data import (
    NUM_DRUM_CLASSES,
    SR,
    synthesize_drum_sample,
    synthesize_piano_sample,
)


class FocalBCEWithLogitsLoss(nn.Module):
    """Binary Focal Loss on logits for highly imbalanced onset detection."""

    def __init__(self, gamma: float = 2.0, pos_weight: float = 1.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        t = targets.float()
        pw = torch.tensor(self.pos_weight, device=logits.device, dtype=logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, t, pos_weight=pw, reduction="none")
        probs = torch.sigmoid(logits)
        pt = probs * t + (1.0 - probs) * (1.0 - t)
        focal = ((1.0 - pt).clamp(min=1e-6) ** self.gamma) * bce
        return focal.mean()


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


def find_best_threshold(
    logits: torch.Tensor,
    targets: torch.Tensor,
    thresholds: list[float] | None = None,
) -> dict[str, float]:
    """Sweep probability thresholds on validation logits to maximize F1."""
    if thresholds is None:
        thresholds = [round(t, 2) for t in np.linspace(0.25, 0.85, 13).tolist()]
    best = {"thresh": 0.5, "prec": 0.0, "rec": 0.0, "f1": -1.0}
    probs = torch.sigmoid(logits)
    t_flat = targets.float()
    for th in thresholds:
        preds = (probs >= th).float()
        tp = float((preds * t_flat).sum().item())
        fp = float((preds * (1.0 - t_flat)).sum().item())
        fn = float(((1.0 - preds) * t_flat).sum().item())
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1 = 2.0 * prec * rec / (prec + rec + 1e-8)
        if f1 > best["f1"]:
            best = {
                "thresh": round(float(th), 2),
                "prec": round(prec, 4),
                "rec": round(rec, 4),
                "f1": round(f1, 4),
            }
    return best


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
    n_train: int = 320,
    n_val: int = 48,
    epochs: int = 18,
    batch_size: int = 16,
    lr: float = 2.5e-3,
    onset_pos_weight: float = 6.0,
    frame_pos_weight: float = 4.0,
    use_focal: bool = True,
    focal_gamma: float = 1.5,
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    onset_criterion: nn.Module = (
        FocalBCEWithLogitsLoss(gamma=focal_gamma, pos_weight=onset_pos_weight)
        if use_focal
        else nn.BCEWithLogitsLoss(pos_weight=torch.tensor(onset_pos_weight))
    )
    bce_frame = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(frame_pos_weight))
    onset_weight = 2.2 if use_focal else 1.4

    best_score = -1.0
    best_state = None
    best_rec: dict | None = None
    history: list[dict] = []

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for x, yo, yf, yv in train_loader:
            opt.zero_grad()
            out = model(x)
            loss_o = onset_criterion(out["onset"], yo)
            loss_f = bce_frame(out["frame"], yf)
            mask = yo > 0.5
            loss_v = ((out["velocity"] - yv) ** 2)[mask].mean() if mask.any() else torch.tensor(0.0)
            loss = onset_weight * loss_o + loss_f + 0.5 * loss_v
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            total_loss += float(loss.item())
        sched.step()

        model.eval()
        with torch.no_grad():
            o_logits, f_logits, o_tgts, f_tgts = [], [], [], []
            for x, yo, yf, _ in val_loader:
                out = model(x)
                o_logits.append(out["onset"])
                f_logits.append(out["frame"])
                o_tgts.append(yo)
                f_tgts.append(yf)
            cat_o = torch.cat(o_logits)
            cat_f = torch.cat(f_logits)
            cat_ot = torch.cat(o_tgts)
            cat_ft = torch.cat(f_tgts)
            op, or_, of1 = binary_f1(cat_o, cat_ot, thresh=0.55)
            fp, fr, ff1 = binary_f1(cat_f, cat_ft, thresh=0.5)
            best_o = find_best_threshold(cat_o, cat_ot)
            best_f = find_best_threshold(cat_f, cat_ft)
        avg_loss = total_loss / max(1, len(train_loader))
        rec = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "val_onset_f1": round(of1, 4),
            "val_frame_f1": round(ff1, 4),
            "val_onset_prec": round(op, 4),
            "val_onset_rec": round(or_, 4),
            "calibrated_onset_f1": best_o["f1"],
            "calibrated_onset_prec": best_o["prec"],
            "calibrated_onset_rec": best_o["rec"],
            "best_onset_thresh": best_o["thresh"],
            "calibrated_frame_f1": best_f["f1"],
            "best_frame_thresh": best_f["thresh"],
        }
        history.append(rec)
        score = 0.7 * best_o["f1"] + 0.3 * best_f["f1"]
        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_rec = rec
        print(
            f"[PianoCRNN] ep {ep:02d}/{epochs} loss={avg_loss:.4f} "
            f"onset_F1={best_o['f1']:.4f}(@{best_o['thresh']:.2f} P={best_o['prec']:.3f} R={best_o['rec']:.3f}) "
            f"frame_F1={best_f['f1']:.4f}(@{best_f['thresh']:.2f})"
        )

    assert best_state is not None and best_rec is not None
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "piano_crnn.pt"
    torch.save(
        {
            "model_state_dict": best_state,
            "config": {"n_freq": 88, "n_keys": 88, "hidden_size": 128},
            "thresholds": {
                "onset": best_rec["best_onset_thresh"],
                "frame": best_rec["best_frame_thresh"],
            },
            "metrics": best_rec,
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
        "use_focal": use_focal,
        "focal_gamma": focal_gamma if use_focal else None,
        "onset_pos_weight": onset_pos_weight,
        "frame_pos_weight": frame_pos_weight,
        "elapsed_sec": round(elapsed, 2),
        "checkpoint": str(ckpt_path),
        "initial": history[0],
        "best": best_rec,
        "final": history[-1],
        "history": history,
    }


def train_drum(
    ckpt_dir: Path,
    n_train: int = 160,
    n_val: int = 48,
    epochs: int = 16,
    batch_size: int = 16,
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(6.0))

    best_f1 = -1.0
    best_state = None
    best_rec: dict | None = None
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
        sched.step()

        model.eval()
        with torch.no_grad():
            all_logits, all_y = [], []
            for x, y in val_loader:
                all_logits.append(model(x))
                all_y.append(y)
            cat_l = torch.cat(all_logits)
            cat_y = torch.cat(all_y)
            prec, rec_v, f1 = binary_f1(cat_l, cat_y, thresh=0.55)
            best_d = find_best_threshold(cat_l, cat_y)
        avg_loss = total_loss / max(1, len(train_loader))
        rec = {
            "epoch": ep,
            "train_loss": round(avg_loss, 4),
            "val_f1": round(f1, 4),
            "val_prec": round(prec, 4),
            "val_rec": round(rec_v, 4),
            "calibrated_f1": best_d["f1"],
            "calibrated_prec": best_d["prec"],
            "calibrated_rec": best_d["rec"],
            "best_thresh": best_d["thresh"],
        }
        history.append(rec)
        if best_d["f1"] > best_f1:
            best_f1 = best_d["f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_rec = rec
        print(
            f"[DrumTCN]   ep {ep:02d}/{epochs} loss={avg_loss:.4f} "
            f"val_F1={best_d['f1']:.4f}(@{best_d['thresh']:.2f} P={best_d['prec']:.3f} R={best_d['rec']:.3f})"
        )

    assert best_state is not None and best_rec is not None
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "drum_tcn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": {"n_mels": 128, "n_classes": NUM_DRUM_CLASSES, "channels": 64},
            "thresholds": {"drum": best_rec["best_thresh"]},
            "metrics": best_rec,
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
        "best": best_rec,
        "final": history[-1],
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PianoCRNN & DrumTCN on CPU")
    parser.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--piano-train", type=int, default=320)
    parser.add_argument("--drum-train", type=int, default=160)
    parser.add_argument("--n-val", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--no-focal", action="store_true", help="Disable Focal Loss for PianoCRNN onset head")
    parser.add_argument("--focal-gamma", type=float, default=1.5)
    args = parser.parse_args()

    piano_res = train_piano(
        args.ckpt_dir,
        n_train=args.piano_train,
        n_val=args.n_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        use_focal=not args.no_focal,
        focal_gamma=args.focal_gamma,
    )
    drum_res = train_drum(
        args.ckpt_dir,
        n_train=args.drum_train,
        n_val=args.n_val,
        epochs=min(args.epochs, 16),
        batch_size=args.batch_size,
    )

    summary = {"piano": piano_res, "drum": drum_res}
    metrics_path = args.ckpt_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
