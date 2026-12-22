"""Unit and end-to-end tests for auto_score pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from auto_score.features import compute_log_mel, compute_pseudo_cqt
from auto_score.models import DrumTCN, PianoCRNN
from auto_score.pipeline import transcribe
from auto_score.postprocess import (
    decode_drum_hits,
    decode_piano_notes,
    estimate_bpm,
    export_midi,
    export_musicxml,
    quantize_events,
)
from auto_score.synth_data import SR, synthesize_drum_sample, synthesize_piano_sample
from auto_score.train import FocalBCEWithLogitsLoss, find_best_threshold


class TestAutoScore(unittest.TestCase):
    def test_features_shapes(self) -> None:
        rng = np.random.default_rng(0)
        wav, _, _, _ = synthesize_piano_sample(rng, duration=1.0, sr=SR)
        cqt = compute_pseudo_cqt(wav, sr=SR, n_bins=88)
        mel = compute_log_mel(wav, sr=SR, n_mels=128)
        self.assertEqual(cqt.shape[1], 88)
        self.assertEqual(mel.shape[1], 128)
        self.assertFalse(np.isnan(cqt).any())
        self.assertFalse(np.isnan(mel).any())

    def test_model_forward_backward(self) -> None:
        p = PianoCRNN(n_freq=88, n_keys=88, hidden_size=64)
        x_p = torch.randn(2, 50, 88)
        out_p = p(x_p)
        self.assertEqual(out_p["onset"].shape, (2, 50, 88))
        self.assertEqual(out_p["frame"].shape, (2, 50, 88))
        self.assertEqual(out_p["velocity"].shape, (2, 50, 88))
        (out_p["onset"].mean() + out_p["frame"].mean() + out_p["velocity"].mean()).backward()

        d = DrumTCN(n_mels=128, n_classes=6, channels=32)
        x_d = torch.randn(2, 50, 128)
        out_d = d(x_d)
        self.assertEqual(out_d.shape, (2, 50, 6))
        out_d.mean().backward()

    def test_focal_loss_and_threshold(self) -> None:
        targets = torch.tensor([0.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        logits = torch.tensor([-3.0, -1.0, 1.2, 2.5, 0.1, 1.8])
        crit = FocalBCEWithLogitsLoss(gamma=1.5, pos_weight=4.0)
        loss = crit(logits, targets)
        self.assertTrue(torch.isfinite(loss) and loss.item() > 0.0)
        best = find_best_threshold(logits, targets)
        self.assertGreaterEqual(best["f1"], 0.99)
        self.assertTrue(0.25 <= best["thresh"] <= 0.85)

    def test_postprocess_midi_musicxml(self) -> None:
        rng = np.random.default_rng(1)
        _, onset, frame, vel = synthesize_piano_sample(rng, duration=1.5, sr=SR, n_events=5)
        _, d_onsets = synthesize_drum_sample(rng, duration=1.5, sr=SR)
        p_events = decode_piano_notes(onset, frame, vel, onset_thresh=0.5, frame_thresh=0.5)
        d_events = decode_drum_hits(d_onsets, thresh=0.5)
        self.assertGreater(len(p_events), 0)
        self.assertGreater(len(d_events), 0)
        bpm = estimate_bpm(p_events + d_events)
        self.assertTrue(60.0 <= bpm <= 180.0)
        q_p = quantize_events(p_events, bpm=bpm)
        with tempfile.TemporaryDirectory() as td:
            mid = export_midi(q_p, d_events, Path(td) / "test.mid", bpm=bpm)
            xml = export_musicxml(mid, Path(td) / "test.musicxml")
            self.assertTrue(mid.exists() and mid.stat().st_size > 0)
            self.assertTrue(xml.exists() and xml.stat().st_size > 100)

    def test_transcribe_with_checkpoints(self) -> None:
        ckpt_dir = Path("checkpoints")
        if not (ckpt_dir / "piano_crnn.pt").exists():
            self.skipTest("Checkpoints not trained yet.")
        rng = np.random.default_rng(7)
        pw, _, _, _ = synthesize_piano_sample(rng, duration=1.6, sr=SR, n_events=5)
        dw, _ = synthesize_drum_sample(rng, duration=1.6, sr=SR)
        mix = np.clip(0.6 * pw + 0.4 * dw, -1.0, 1.0)
        with tempfile.TemporaryDirectory() as td:
            res = transcribe(mix, output_dir=td, ckpt_dir=ckpt_dir)
            self.assertIn("thresholds", res)
            self.assertTrue(Path(res["midi_path"]).exists())
            self.assertTrue(Path(res["musicxml_path"]).exists())


if __name__ == "__main__":
    unittest.main()
