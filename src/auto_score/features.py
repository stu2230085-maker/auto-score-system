"""Audio feature extraction (Log-Mel & pseudo-CQT) using NumPy/SciPy."""

from __future__ import annotations

import numpy as np
from scipy.signal import stft


def hz_to_mel(hz: np.ndarray | float) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def mel_to_hz(mel: np.ndarray | float) -> np.ndarray:
    return 700.0 * (10.0 ** (np.asarray(mel, dtype=np.float64) / 2595.0) - 1.0)


def create_mel_filterbank(
    sr: int,
    n_fft: int,
    n_mels: int = 128,
    fmin: float = 27.5,
    fmax: float | None = None,
) -> np.ndarray:
    """Create a triangular Mel filterbank matrix of shape (n_mels, n_fft // 2 + 1)."""
    if fmax is None:
        fmax = sr / 2.0
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_points = mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        f_left, f_center, f_right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        if f_center > f_left:
            up = (fft_freqs - f_left) / (f_center - f_left)
            fb[m] = np.maximum(fb[m], np.where((fft_freqs >= f_left) & (fft_freqs <= f_center), up, 0.0))
        if f_right > f_center:
            down = (f_right - fft_freqs) / (f_right - f_center)
            fb[m] = np.maximum(fb[m], np.where((fft_freqs >= f_center) & (fft_freqs <= f_right), down, 0.0))
    return fb


def create_logfreq_filterbank(
    sr: int,
    n_fft: int,
    n_bins: int = 88,
    fmin: float = 27.5,
    bins_per_octave: int = 12,
) -> np.ndarray:
    """Pseudo-CQT log-frequency triangular filterbank aligned to piano keys (A0=27.5Hz)."""
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    centers = fmin * (2.0 ** (np.arange(n_bins) / bins_per_octave))
    ratio = 2.0 ** (1.0 / bins_per_octave)

    fb = np.zeros((n_bins, n_freqs), dtype=np.float32)
    for i, fc in enumerate(centers):
        f_left = fc / ratio
        f_right = fc * ratio
        # Ensure minimum bandwidth covers at least one FFT bin at low frequencies
        bin_hz = sr / n_fft
        f_left = min(f_left, fc - bin_hz)
        f_right = max(f_right, fc + bin_hz)
        mask_up = (fft_freqs >= f_left) & (fft_freqs <= fc)
        mask_dn = (fft_freqs > fc) & (fft_freqs <= f_right)
        fb[i, mask_up] = (fft_freqs[mask_up] - f_left) / max(fc - f_left, 1e-6)
        fb[i, mask_dn] = (f_right - fft_freqs[mask_dn]) / max(f_right - fc, 1e-6)
        # Normalize area to avoid high-freq domination
        s = fb[i].sum()
        if s > 0:
            fb[i] /= np.sqrt(s)
    return fb


def compute_log_mel(
    wav: np.ndarray,
    sr: int = 16000,
    n_fft: int = 1024,
    hop_length: int = 320,
    n_mels: int = 128,
    fmin: float = 27.5,
    fmax: float | None = None,
) -> np.ndarray:
    """Return normalized Log-Mel spectrogram of shape (n_frames, n_mels)."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    noverlap = n_fft - hop_length
    _, _, Zxx = stft(
        wav,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Zxx).astype(np.float32)  # (n_freqs, n_frames)
    fb = create_mel_filterbank(sr, n_fft, n_mels=n_mels, fmin=fmin, fmax=fmax)
    mel = fb @ (mag ** 2)
    log_mel = np.log1p(mel * 100.0).T  # (n_frames, n_mels)
    mean = float(log_mel.mean())
    std = float(log_mel.std()) + 1e-6
    return ((log_mel - mean) / std).astype(np.float32)


def compute_pseudo_cqt(
    wav: np.ndarray,
    sr: int = 16000,
    n_fft: int = 2048,
    hop_length: int = 320,
    n_bins: int = 88,
    fmin: float = 27.5,
) -> np.ndarray:
    """Return normalized pseudo-CQT spectrogram aligned to 88 piano keys: (n_frames, n_bins)."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    noverlap = n_fft - hop_length
    _, _, Zxx = stft(
        wav,
        fs=sr,
        window="hann",
        nperseg=n_fft,
        noverlap=noverlap,
        boundary="zeros",
        padded=True,
    )
    mag = np.abs(Zxx).astype(np.float32)
    fb = create_logfreq_filterbank(sr, n_fft, n_bins=n_bins, fmin=fmin, bins_per_octave=12)
    cqt = fb @ mag
    log_cqt = np.log1p(cqt * 50.0).T  # (n_frames, n_bins)
    mean = float(log_cqt.mean())
    std = float(log_cqt.std()) + 1e-6
    return ((log_cqt - mean) / std).astype(np.float32)
