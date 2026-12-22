"""Lightweight CPU-friendly neural models for Piano & Drum Audio-to-MIDI."""

from __future__ import annotations

import torch
import torch.nn as nn


class PianoCRNN(nn.Module):
    """Multi-task CRNN (Onsets, Frames, Velocity) for 88-key piano transcription.

    Input:  (batch, time, n_freq) where n_freq=88 (pseudo-CQT) or 128 (Log-Mel).
    Output: dict with keys 'onset', 'frame', 'velocity' each of shape (batch, time, 88).
    """

    def __init__(self, n_freq: int = 88, n_keys: int = 88, hidden_size: int = 128) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        # Preserve frequency resolution; pool lightly via linear projection
        self.proj = nn.Sequential(
            nn.Linear(32 * n_freq, 192),
            nn.LayerNorm(192),
            nn.ReLU(inplace=True),
            nn.Dropout(0.15),
        )
        self.onset_gru = nn.GRU(192, hidden_size // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.onset_head = nn.Linear(hidden_size, n_keys)

        self.frame_gru = nn.GRU(192 + n_keys, hidden_size // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.frame_head = nn.Linear(hidden_size, n_keys)
        self.vel_head = nn.Linear(hidden_size, n_keys)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # x: (B, T, F)
        b, t, f = x.shape
        h = self.conv(x.unsqueeze(1))  # (B, C, T, F)
        h = h.permute(0, 2, 1, 3).contiguous().view(b, t, -1)  # (B, T, C*F)
        feat = self.proj(h)  # (B, T, 192)

        o_seq, _ = self.onset_gru(feat)
        onset_logits = self.onset_head(o_seq)  # (B, T, 88)

        # Condition frame head on detached onset probabilities (Onsets & Frames style)
        o_prob = torch.sigmoid(onset_logits).detach()
        f_in = torch.cat([feat, o_prob], dim=-1)
        f_seq, _ = self.frame_gru(f_in)
        frame_logits = self.frame_head(f_seq)
        velocity = torch.sigmoid(self.vel_head(o_seq))
        return {
            "onset": onset_logits,
            "frame": frame_logits,
            "velocity": velocity,
        }


class _DilatedResBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float = 0.15) -> None:
        super().__init__()
        pad = dilation  # kernel_size=3 symmetric padding
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=pad, dilation=dilation),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class DrumTCN(nn.Module):
    """Temporal Convolutional Network for 6-class multi-label drum onset detection.

    Input:  (batch, time, n_mels)
    Output: logits of shape (batch, time, n_classes)
    """

    def __init__(self, n_mels: int = 128, n_classes: int = 6, channels: int = 64) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Conv1d(n_mels, channels, kernel_size=1),
            nn.BatchNorm1d(channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            _DilatedResBlock(channels, dilation=1),
            _DilatedResBlock(channels, dilation=2),
            _DilatedResBlock(channels, dilation=4),
            _DilatedResBlock(channels, dilation=8),
        )
        self.head = nn.Conv1d(channels, n_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, M) -> (B, M, T)
        h = self.in_proj(x.transpose(1, 2))
        h = self.blocks(h)
        logits = self.head(h).transpose(1, 2)  # (B, T, C)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
