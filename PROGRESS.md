# PROGRESS.md — 自動楽譜システム (Auto-Score System)

## 環境情報
- OS: Linux x86_64 (2 vCPU / 7.8 GiB RAM / 空き約 13.3 GB)
- Python: 3.11.2 / PyTorch `2.16.0+cpu` / NumPy `2.1.3` / SciPy `1.15.2` / `mido 1.3.3` / `music21 10.5.2`
- 作業パス: `auto-score-system/`
- GitHub リポジトリ: `stu2230085-maker/auto-score-system` (private)

## マイルストーン進捗 (1〜6 + 運用基盤)
- [x] **Milestone 1**: `PROGRESS.md` 作成、CPU向け依存パッケージ導入確認完了
- [x] **Milestone 2**: 特徴量抽出（Log-Mel / pseudo-CQT）と合成データ生成器・単体テスト作成完了
- [x] **Milestone 3**: `PianoCRNN`（814,536 params）構築・CPU学習・検証完了
- [x] **Milestone 4**: `DrumTCN`（108,614 params）構築・CPU学習・検証完了
- [x] **Milestone 5**: デコード（ピークピッキング・ヒステリシス）、BPM推定、16分音符クオンタイズ、MIDI/MusicXML出力実装完了
- [x] **Milestone 6**: `transcribe()` エンドツーエンド統合テスト完了
- [x] **GitHub リポジトリ & PR運用**: private リポジトリ作成、PR #1・PR #3 マージ済み
- [x] **MAESTRO MIDI-only 検証**: v3.0.0（55.71 MB, 1,276曲）取得＆ゼロショット評価完了（`scripts/verify_maestro.py`）
- [ ] **GitHub Actions CI**: `.github/workflows/ci.yml` はローカル作成済み（GitHub MCP の OAuth に `workflow` スコープがないため未 push）

## 学習・評価ログ
### Cycle 1 — ベースライン (2026-12-21)
- `PianoCRNN` (96/24, 14 ep): Onset F1 `0.5231` (P=`0.4016`, R=`0.7500`), Frame F1 `0.7794`, Loss `0.1332`
- `DrumTCN` (96/24, 14 ep): Val F1 `0.9245` (P=`0.8936`, R=`0.9577`), Loss `0.0088`
- Test: `unittest` 4/4 OK (0.478s)

### Cycle 2 — 閾値キャリブレーション・損失調整・データ拡大 (2026-12-22, PR #1 merged)
- `PianoCRNN` (240/40, 16 ep): Onset F1 **`0.6657`** (P=`0.6788`, R=`0.6530`, @0.50), Frame F1 **`0.8046`** (@0.55), Loss `0.1093`
- `DrumTCN` (160/40, 16 ep): Val F1 **`0.9485`** (P=`0.9539`, R=`0.9431`, @0.80), Loss `0.0052`
- Test: `unittest` 5/5 OK (0.665s)

### Cycle 3 — Onset Focal Loss + データ拡大 (2026-12-22, PR #3 merged)
- `PianoCRNN` (320/48, 18 ep, `gamma=1.5`): Onset F1 **`0.7623`** (P=`0.7646`, R=`0.7600`, @0.55), Frame F1 **`0.8526`** (@0.55), Loss `0.0794`
- `DrumTCN` (160/48, 16 ep): Val F1 **`0.9437`** (P=`0.9207`, R=`0.9679`, @0.60), Loss `0.0068`
- Test: `unittest` 5/5 OK (0.646s)

### MAESTRO v3.0.0 ゼロショット検証 (2026-12-22, `scripts/verify_maestro.py`)
- Archive: 1,276 MIDI files (`train: 962, validation: 137, test: 177`), SHA256 `70470ee253295c8d2c71e6d9d4a815189e35c89624b76d22fce5a019d5dde12c`
- Eval (10曲の冒頭4秒, 計230ノート, 合成音声レンダリング):
  - Onset: Precision **`0.7224`** / Recall `0.3882` / F1 **`0.5050`** (@0.55)
  - Frame: Precision **`0.7161`** / Recall `0.6612` / F1 **`0.6876`** (@0.55)
  - 課題: 合成学習時の音域（C3–C6）と和音密度に対し、実曲（88鍵・高密度）で Recall が低下 → 次サイクルで MAESTRO 実MIDIレンダリング混入ファインチューニングを行う。

## 残タスク（これから進める部分）
1. MAESTRO 実MIDIレンダリングを学習データに混入したファインチューニング（Recall 低下解消）
2. E-GMD MIDI-only データ検証と実音源向け拡張
3. 実音源（`yt-dlp` / `demucs` / 実WAV）および MuseScore CLI による PDF 出力確認
4. `.github/workflows/ci.yml` の GitHub 反映（`workflow` 権限付与 or ブラウザUIで作成）

## 引き継ぎルール
- 毎回この `PROGRESS.md` を最初に読み込み、最新メトリクス（Loss / F1 / テスト結果）を追記して次サイクルへ渡す。
- 同じエラーが 5 回連続したら手法を切り替え、別アプローチへ移行する。
