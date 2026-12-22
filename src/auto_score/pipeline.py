"""End-to-end transcription pipeline: audio/YouTube -> PianoCRNN + DrumTCN -> MIDI & MusicXML."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import wavfile

from .features import compute_log_mel, compute_pseudo_cqt
from .models import DrumTCN, PianoCRNN
from .postprocess import (
    decode_drum_hits,
    decode_piano_notes,
    estimate_bpm,
    export_midi,
    export_musicxml,
    maybe_render_pdf_musescore,
    quantize_events,
)
from .synth_data import SR


def _load_wav_mono(path: Path, target_sr: int = SR) -> np.ndarray:
    sr, data = wavfile.read(str(path))
    if data.dtype == np.int16:
        wav = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        wav = data.astype(np.float32) / 2147483648.0
    else:
        wav = data.astype(np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sr != target_sr and len(wav) > 0:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(sr, target_sr)
        wav = resample_poly(wav, target_sr // g, sr // g).astype(np.float32)
    return wav


def _download_youtube_audio(url: str, work_dir: Path) -> Path:
    yt_dlp = shutil.which("yt-dlp")
    if not yt_dlp:
        raise RuntimeError("yt-dlp is not installed. Install with `pip install yt-dlp`.")
    out_tpl = str(work_dir / "source.%(ext)s")
    subprocess.run(
        [yt_dlp, "-x", "--audio-format", "wav", "--audio-quality", "0", "-o", out_tpl, url],
        check=True,
    )
    wavs = list(work_dir.glob("source*.wav"))
    if not wavs:
        raise RuntimeError("yt-dlp finished but no WAV file was found.")
    return wavs[0]


def _maybe_separate_demucs(wav_path: Path, work_dir: Path) -> dict[str, Path]:
    demucs = shutil.which("demucs")
    if not demucs:
        return {"piano": wav_path, "drums": wav_path}
    subprocess.run([demucs, "-n", "htdemucs", "-o", str(work_dir / "stems"), str(wav_path)], check=True)
    stem_dir = work_dir / "stems" / "htdemucs" / wav_path.stem
    drums = stem_dir / "drums.wav"
    other = stem_dir / "other.wav"
    return {
        "piano": other if other.exists() else wav_path,
        "drums": drums if drums.exists() else wav_path,
    }


def _load_models(ckpt_dir: Path) -> tuple[PianoCRNN, DrumTCN, dict[str, float]]:
    piano_ckpt = torch.load(ckpt_dir / "piano_crnn.pt", map_location="cpu", weights_only=True)
    piano_model = PianoCRNN(**piano_ckpt["config"])
    piano_model.load_state_dict(piano_ckpt["model_state_dict"])
    piano_model.eval()
    p_th = piano_ckpt.get("thresholds", {})

    drum_ckpt = torch.load(ckpt_dir / "drum_tcn.pt", map_location="cpu", weights_only=True)
    drum_model = DrumTCN(**drum_ckpt["config"])
    drum_model.load_state_dict(drum_ckpt["model_state_dict"])
    drum_model.eval()
    d_th = drum_ckpt.get("thresholds", {})

    thresholds = {
        "onset": float(p_th.get("onset", 0.55)),
        "frame": float(p_th.get("frame", 0.45)),
        "drum": float(d_th.get("drum", 0.55)),
    }
    return piano_model, drum_model, thresholds


def transcribe(
    input_source: str | Path | np.ndarray,
    output_dir: str | Path = "outputs",
    ckpt_dir: str | Path = "checkpoints",
    use_demucs: bool = False,
    bpm_override: float | None = None,
    quantize: bool = True,
    render_pdf: bool = False,
) -> dict[str, Any]:
    """Run full Audio-to-MIDI-to-MusicXML transcription pipeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    piano_model, drum_model, thresholds = _load_models(Path(ckpt_dir))

    if isinstance(input_source, np.ndarray):
        piano_wav = input_source.astype(np.float32)
        drum_wav = piano_wav
    else:
        src_str = str(input_source)
        if src_str.startswith(("http://", "https://")):
            wav_path = _download_youtube_audio(src_str, out_dir)
        else:
            wav_path = Path(src_str)
        stems = _maybe_separate_demucs(wav_path, out_dir) if use_demucs else {"piano": wav_path, "drums": wav_path}
        piano_wav = _load_wav_mono(stems["piano"])
        drum_wav = _load_wav_mono(stems["drums"])

    p_feat = compute_pseudo_cqt(piano_wav, sr=SR, n_bins=88)
    d_feat = compute_log_mel(drum_wav, sr=SR, n_mels=128)

    with torch.no_grad():
        p_out = piano_model(torch.from_numpy(p_feat).unsqueeze(0))
        onset_p = torch.sigmoid(p_out["onset"]).squeeze(0).numpy()
        frame_p = torch.sigmoid(p_out["frame"]).squeeze(0).numpy()
        vel_p = p_out["velocity"].squeeze(0).numpy()

        d_logits = drum_model(torch.from_numpy(d_feat).unsqueeze(0))
        drum_p = torch.sigmoid(d_logits).squeeze(0).numpy()

    piano_events = decode_piano_notes(
        onset_p,
        frame_p,
        vel_p,
        onset_thresh=thresholds["onset"],
        frame_thresh=thresholds["frame"],
    )
    drum_events = decode_drum_hits(drum_p, thresh=thresholds["drum"])

    bpm = bpm_override if bpm_override is not None else estimate_bpm(piano_events + drum_events)
    if quantize:
        piano_events = quantize_events(piano_events, bpm=bpm, grid_div=4)
        drum_events = quantize_events(drum_events, bpm=bpm, grid_div=4)

    midi_path = export_midi(piano_events, drum_events, out_dir / "transcription.mid", bpm=bpm)
    xml_path = export_musicxml(midi_path, out_dir / "score.musicxml")
    pdf_path = maybe_render_pdf_musescore(xml_path, out_dir / "score.pdf") if render_pdf else None

    return {
        "bpm": bpm,
        "thresholds": thresholds,
        "piano_notes": len(piano_events),
        "drum_hits": len(drum_events),
        "midi_path": str(midi_path),
        "musicxml_path": str(xml_path),
        "pdf_path": str(pdf_path) if pdf_path else None,
    }
