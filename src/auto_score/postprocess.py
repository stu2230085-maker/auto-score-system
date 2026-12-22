"""MIDI decoding, BPM estimation, quantization, and MusicXML export."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess

import mido
import numpy as np

from .synth_data import DRUM_CLASSES, HOP_LENGTH, PIANO_MIN_MIDI, SR


@dataclass
class NoteEvent:
    pitch: int
    start: float  # seconds
    end: float    # seconds
    velocity: int # 1..127
    is_drum: bool = False


def decode_piano_notes(
    onset_probs: np.ndarray,
    frame_probs: np.ndarray,
    vel_preds: np.ndarray,
    onset_thresh: float = 0.5,
    frame_thresh: float = 0.45,
    frame_sec: float = HOP_LENGTH / SR,
    min_note_sec: float = 0.04,
) -> list[NoteEvent]:
    """Convert piano probability rolls (T, 88) into NoteEvent list."""
    t_len, n_keys = onset_probs.shape
    notes: list[NoteEvent] = []
    for k in range(n_keys):
        t = 0
        while t < t_len:
            if onset_probs[t, k] >= onset_thresh:
                # Peak check against immediate neighbor
                if t + 1 < t_len and onset_probs[t + 1, k] > onset_probs[t, k]:
                    t += 1
                    continue
                end_t = t + 1
                while end_t < t_len and frame_probs[end_t, k] >= frame_thresh:
                    # Stop if a strong re-onset occurs
                    if end_t > t + 1 and onset_probs[end_t, k] >= onset_thresh and onset_probs[end_t - 1, k] < onset_thresh:
                        break
                    end_t += 1
                start_s = t * frame_sec
                end_s = max(start_s + min_note_sec, end_t * frame_sec)
                vel = int(np.clip(round(float(vel_preds[t, k]) * 127.0), 20, 127))
                notes.append(NoteEvent(pitch=PIANO_MIN_MIDI + k, start=start_s, end=end_s, velocity=vel, is_drum=False))
                t = end_t
            else:
                t += 1
    notes.sort(key=lambda n: (n.start, n.pitch))
    return notes


def decode_drum_hits(
    drum_probs: np.ndarray,
    thresh: float = 0.5,
    frame_sec: float = HOP_LENGTH / SR,
    min_gap_frames: int = 3,
) -> list[NoteEvent]:
    """Convert drum onset probabilities (T, 6) into drum NoteEvents."""
    t_len, n_cls = drum_probs.shape
    events: list[NoteEvent] = []
    for c in range(min(n_cls, len(DRUM_CLASSES))):
        gm_pitch = DRUM_CLASSES[c][1]
        last_hit = -min_gap_frames
        for t in range(t_len):
            p = float(drum_probs[t, c])
            if p >= thresh and (t - last_hit) >= min_gap_frames:
                prev_p = float(drum_probs[t - 1, c]) if t > 0 else 0.0
                next_p = float(drum_probs[t + 1, c]) if t + 1 < t_len else 0.0
                if p >= prev_p and p >= next_p:
                    start_s = t * frame_sec
                    vel = int(np.clip(round(p * 127.0), 40, 127))
                    events.append(NoteEvent(pitch=gm_pitch, start=start_s, end=start_s + 0.08, velocity=vel, is_drum=True))
                    last_hit = t
    events.sort(key=lambda n: (n.start, n.pitch))
    return events


def estimate_bpm(events: list[NoteEvent], default_bpm: float = 120.0) -> float:
    """Estimate BPM from inter-onset intervals (IOI)."""
    onsets = sorted({round(e.start, 3) for e in events})
    if len(onsets) < 4:
        return default_bpm
    iois = np.diff(onsets)
    iois = iois[(iois >= 0.12) & (iois <= 1.2)]
    if len(iois) == 0:
        return default_bpm
    # Convert candidate IOIs to BPM folded into [80, 160]
    bpms = 60.0 / iois
    while np.any(bpms < 80.0):
        bpms = np.where(bpms < 80.0, bpms * 2.0, bpms)
    while np.any(bpms > 160.0):
        bpms = np.where(bpms > 160.0, bpms / 2.0, bpms)
    hist, edges = np.histogram(bpms, bins=16, range=(80.0, 160.0))
    best = int(np.argmax(hist))
    return float(round(0.5 * (edges[best] + edges[best + 1]), 1))


def quantize_events(events: list[NoteEvent], bpm: float, grid_div: int = 4) -> list[NoteEvent]:
    """Snap note start/end times to a 1/(4*grid_div) note grid (grid_div=4 -> 16th notes)."""
    grid_sec = 60.0 / max(bpm, 40.0) / grid_div
    out: list[NoteEvent] = []
    for e in events:
        qs = round(e.start / grid_sec) * grid_sec
        qe = max(qs + grid_sec, round(e.end / grid_sec) * grid_sec) if not e.is_drum else qs + grid_sec
        out.append(NoteEvent(pitch=e.pitch, start=qs, end=qe, velocity=e.velocity, is_drum=e.is_drum))
    return out


def export_midi(
    piano_events: list[NoteEvent],
    drum_events: list[NoteEvent],
    out_path: str | Path,
    bpm: float = 120.0,
    ticks_per_beat: int = 480,
) -> Path:
    """Write combined Piano (Ch 0) + Drums (Ch 9) Standard MIDI file."""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mid = mido.MidiFile(ticks_per_beat=ticks_per_beat)
    tempo = mido.bpm2tempo(bpm)

    def sec_to_tick(sec: float) -> int:
        return max(0, int(round(mido.second2tick(sec, ticks_per_beat, tempo))))

    # Piano track
    p_track = mido.MidiTrack()
    p_track.append(mido.MetaMessage("set_tempo", tempo=tempo, time=0))
    p_track.append(mido.MetaMessage("track_name", name="Piano", time=0))
    msgs: list[tuple[int, int, mido.Message]] = []
    for e in piano_events:
        msgs.append((sec_to_tick(e.start), 1, mido.Message("note_on", channel=0, note=e.pitch, velocity=e.velocity, time=0)))
        msgs.append((sec_to_tick(e.end), 0, mido.Message("note_off", channel=0, note=e.pitch, velocity=0, time=0)))
    msgs.sort(key=lambda x: (x[0], x[1]))
    prev_tick = 0
    for tick, _, msg in msgs:
        msg.time = tick - prev_tick
        p_track.append(msg)
        prev_tick = tick
    mid.tracks.append(p_track)

    # Drum track (channel 9 in 0-indexed mido)
    d_track = mido.MidiTrack()
    d_track.append(mido.MetaMessage("track_name", name="Drums", time=0))
    d_msgs: list[tuple[int, int, mido.Message]] = []
    for e in drum_events:
        d_msgs.append((sec_to_tick(e.start), 1, mido.Message("note_on", channel=9, note=e.pitch, velocity=e.velocity, time=0)))
        d_msgs.append((sec_to_tick(e.end), 0, mido.Message("note_off", channel=9, note=e.pitch, velocity=0, time=0)))
    d_msgs.sort(key=lambda x: (x[0], x[1]))
    prev_tick = 0
    for tick, _, msg in d_msgs:
        msg.time = tick - prev_tick
        d_track.append(msg)
        prev_tick = tick
    mid.tracks.append(d_track)

    mid.save(str(out))
    return out


def export_musicxml(midi_path: str | Path, out_xml_path: str | Path) -> Path:
    """Convert MIDI to MusicXML via music21."""
    from music21 import converter

    out = Path(out_xml_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    score = converter.parse(str(midi_path))
    score.write("musicxml", fp=str(out))
    return out


def maybe_render_pdf_musescore(musicxml_path: str | Path, out_pdf_path: str | Path) -> Path | None:
    """Render PDF using MuseScore CLI if installed."""
    for exe in ("mscore", "musescore", "musescore4", "musescore3"):
        found = shutil.which(exe)
        if found:
            out = Path(out_pdf_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([found, "-o", str(out), str(musicxml_path)], check=True)
            return out
    return None
