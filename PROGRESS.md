# PROGRESS.md — 自動楽譜システム (Auto-Score System)

## 環境情報
- OS: Linux x86_64 (2 vCPU / 7.8 GiB RAM / 空き約 13.3 GB)
- Python: 3.11.2 / PyTorch `2.16.0+cpu` / NumPy `2.1.3` / SciPy `1.15.2` / `mido 1.3.3` / `music21 10.5.2`
- 作業パス: `auto-score-system/`
- GitHub リポジトリ: `stu2230085-maker/auto-score-system` (private)

## マイルストーン進捗 (1〜6)
- [x] **Milestone 1**: `PROGRESS.md` 作成、CPU向け依存パッケージ（`torch+cpu`, `mido`, `music21`）の導入確認完了
- [x] **Milestone 2**: 特徴量抽出（Log-Mel / pseudo-CQT）と合成データ生成器・単体テスト作成完了
- [x] **Milestone 3**: `PianoCRNN`（814,536 params）構築・CPU学習・検証完了
  - 96 train / 24 val, 14 epochs, 22.86s
  - Loss: `0.9290` → `0.1332`
  - Val Onset F1: `0.5231` (P=`0.4016`, R=`0.7500`) / Val Frame F1: `0.7794`
  - Checkpoint: `checkpoints/piano_crnn.pt` (3.2 MB, ローカルVM保持)
- [x] **Milestone 4**: `DrumTCN`（108,614 params）構築・CPU学習・検証完了
  - 96 train / 24 val, 14 epochs, 3.05s
  - Loss: `0.4051` → `0.0088`
  - Val F1: `0.9245` (P=`0.8936`, R=`0.9577`) — ep12ピーク `0.9289`
  - Checkpoint: `checkpoints/drum_tcn.pt` (450 KB, ローカルVM保持)
- [x] **Milestone 5**: デコード（ピークピッキング・ヒステリシス）、BPM推定、16分音符クオンタイズ、MIDI/MusicXML出力実装完了
- [x] **Milestone 6**: `transcribe()` エンドツーエンド統合テスト完了（`unittest` 4/4 OK, 0.478s）

## 次サイクル以降のタスク（24時間間隔で継続改善）
1. `PianoCRNN` の Onset Precision 改善（閾値チューニング、データ量拡大 256〜512 サンプル、Focal Loss / 2-frame onset weighting 検証）
2. `scripts/download_datasets.py` を使った MAESTRO / E-GMD の MIDI-only メタデータ取得と、実MIDIレンダリングによるドメイン適応テスト
3. 実音源（`yt-dlp` / `demucs` が利用可能な環境での統合確認）および MuseScore CLI による PDF 出力確認
4. [x] GitHub リポジトリ作成・push（2026-12-22: GitHub MCP Server 経由で `stu2230085-maker/auto-score-system` を作成しソースとメトリクスを push 済み）

## 引き継ぎルール
- 毎回この `PROGRESS.md` を最初に読み込み、最新メトリクス（Loss / F1 / テスト結果）を追記して次サイクルへ渡す。
- 同じエラーが 5 回連続したら手法を切り替え、別アプローチ（例: モデル軽量化、特徴量変更、データ拡張）へ移行する。
