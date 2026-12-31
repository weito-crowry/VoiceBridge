# 開発計画

## 初期移行で完了する範囲

- Haas-ASR の音声入力アプリを `voicebridge` パッケージへ分離し、GUI、設定名、起動スクリプトを VoiceBridge に統一する。
- Haas-ASR の ONNX 認識アダプターと Haas-ja-v1.5-int8 重みを外部依存として参照する。
- 音声キャプチャ、VAD、区間分割、常駐 ASR、GUI イベント配送、手動録音、バッファ操作を維持する。
- Windows Python 3.14 のセットアップ、ローカル回帰、GitHub Actions のテストを整備する。

## 次に進める項目

1. **ライセンス確認**: pykakasi 2.3.0 は GPL-3.0-or-later、pystray は LGPLv3、Windows SoundFile wheel の libsndfile は LGPL 系。VoiceBridge は Apache-2.0 のソースとしているが、依存を含む配布形態と義務の整理は未完了。権利者確認とライセンス表記・NOTICE の整備が済むまで wheel / sdist を生成・公開しない。
2. **Haas backend 契約**: 現時点では `HAAS_ASR_BACKEND_PATH` から Haas-ASR checkout の `ondevice.onnx.run.OnnxTranscriber` を読み込む。安定した公開APIまたは別パッケージが整った段階で、互換性と配布条件を再評価する。
3. **モデル管理**: Haas-ja-v1.5-int8 の入手元、使用・再配布条件、版識別を VoiceBridge の依存文書へ明記する。重みを本リポジトリや配布物へ含めない。
4. **Windows 実機確認**: 実マイクのデバイス選択、トレイ復帰、外部アプリへの Ctrl+V を利用者の環境で確認する。CI は実マイクや利用者の外部ウィンドウを操作しない。
5. **依存棚卸し**: Python 直接依存と wheel が同梱するネイティブライブラリ、推移依存の SPDX 表記を配布前に固定版で再確認する。

## 初回移行で作らないもの

- Haas のモデル重み、音声サンプル、ユーザー設定、仮想環境を含む Git 管理対象。
- 権利関係を整理する前の wheel、sdist、インストーラー、公開配布物。
- 起動時の自動起動登録や音声・文章ログ。
