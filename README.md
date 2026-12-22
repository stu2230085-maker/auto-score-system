# Auto-Score System (自動楽譜システム)

YouTube URL またはローカル WAV から、ピアノ（`PianoCRNN`）とドラム（`DrumTCN`）の Audio-to-MIDI 採譜を行い、MIDI / MusicXML（オプションで MuseScore PDF）を出力する軽量 CPU 対応パイプライン。

## 構成
- `src/auto_score/features.py`: NumPy/SciPy ベースの Log-Mel & 擬似 CQT 特徴量抽出
- `src/auto_score/synth_data.py`: ピアノ・ドラム合成音源＋フレーム精度ラベル生成器
- `src/auto_score/models.py`: `PianoCRNN` (Onsets/Frames/Velocity) と `DrumTCN` (6クラス打楽器)
- `src/auto_score/train.py`: CPU 学習・検証 F1 計測・チェックポイント保存
- `src/auto_score/postprocess.py`: ピークピッキング、BPM 推定、クオンタイズ、MIDI/MusicXML 出力
- `src/auto_score/pipeline.py`: `transcribe()` エンドツーエンド API（`yt-dlp` / `Demucs` フック内蔵）
- `scripts/download_datasets.py`: MAESTRO v3.0.0 / E-GMD 取得ヘルパー

## 実行例
```bash
# CPU 学習
PYTHONPATH=src python3 -m auto_score.train --ckpt-dir checkpoints --n-train 96 --n-val 24 --epochs 14

# テスト
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 実データセット確認（dry-run）
python3 scripts/download_datasets.py --dataset maestro --dry-run
```
