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
- [x] **Milestone 4**: `DrumTCN`（108,614 params）構築・CPU学習・検証完了
- [x] **Milestone 5**: デコード（ピークピッキング・ヒステリシス）、BPM推定、16分音符クオンタイズ、MIDI/MusicXML出力実装完了
- [x] **Milestone 6**: `transcribe()` エンドツーエンド統合テスト完了

## 学習ログ（改善履歴）
### Cycle 1 — ベースライン (2026-12-21)
- `PianoCRNN`: 96 train / 24 val, 14 ep, 22.86s, Loss `0.9290` → `0.1332`, Onset F1 `0.5231` (P=`0.4016`, R=`0.7500`), Frame F1 `0.7794`
- `DrumTCN`: 96 train / 24 val, 14 ep, 3.05s, Loss `0.4051` → `0.0088`, Val F1 `0.9245` (P=`0.8936`, R=`0.9577`)
- Test: `unittest` 4/4 OK (0.478s)

### Cycle 2 — 閾値キャリブレーション・損失調整・データ拡大 (2026-12-22, branch `feat/piano-onset-tuning`)
- 変更内容:
  - `train.py`: `CosineAnnealingLR` 追加、`PianoCRNN` の `onset_pos_weight` を `12.0 → 6.0`（onset重み `1.4x`）、`frame_pos_weight` を `6.0 → 4.0` に調整、`find_best_threshold()` による検証セット最適閾値探索と最良エポック保存を追加
  - `pipeline.py`: チェックポイント内の `thresholds` を自動で読み込んで推論するよう更新
  - `tests/test_pipeline.py`: 閾値探索とチェックポイント閾値読み込みテストを追加
- 実測結果:
  - `PianoCRNN`: 240 train / 40 val, 16 ep, 53.49s, Loss `0.7081` → `0.1093`
    - Best ep16: Calibrated Onset F1 **`0.6657`** (+0.1426, P=`0.6788`, R=`0.6530`, thresh=`0.50`) / Frame F1 **`0.8046`** (+0.0252, thresh=`0.55`)
  - `DrumTCN`: 160 train / 40 val, 16 ep, 4.84s, Loss `0.3377` → `0.0052`
    - Best ep13: Calibrated Val F1 **`0.9485`** (+0.0240, P=`0.9539`, R=`0.9431`, thresh=`0.80`)
  - Test: `unittest` **5/5 OK** (0.665s)
  - Checkpoints: ローカルVM保持（`piano_crnn.pt`, `drum_tcn.pt`）

## 次サイクル以降のタスク（24時間間隔で継続改善）
1. `PianoCRNN` の更なる Onset F1 改善（Onset Focal Loss / データ数 400+ / 時間軸2倍解像度 or Conformerブロック比較）
2. `scripts/download_datasets.py` を使った MAESTRO / E-GMD の MIDI-only メタデータ取得と、実MIDIレンダリングによるドメイン適応テスト
3. 実音源（`yt-dlp` / `demucs` が利用可能な環境での統合確認）および MuseScore CLI による PDF 出力確認
4. [x] GitHub リポジトリ作成・push（2026-12-22: `stu2230085-maker/auto-score-system` 作成済み）

## 引き継ぎルール
- 毎回この `PROGRESS.md` を最初に読み込み、最新メトリクス（Loss / F1 / テスト結果）を追記して次サイクルへ渡す。
- 同じエラーが 5 回連続したら手法を切り替え、別アプローチ（例: モデル軽量化、特徴量変更、データ拡張）へ移行する。
