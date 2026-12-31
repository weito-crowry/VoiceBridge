# VoiceBridge 開発指示

この指示はリポジトリ全体に適用します。作業前に [DEVELOPMENT_CONSTRAINTS.md](DEVELOPMENT_CONSTRAINTS.md) と対象範囲の [README_ja.md](README_ja.md)、[ARCHITECTURE.md](ARCHITECTURE.md)、[DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md)、現行コードを確認してください。

## 必須ルール

- Windows ネイティブ、PowerShell、Python 3.14 を使います。Python の依存と実行方法は `pyproject.toml`、`requirements.txt`、既存スクリプトを正とします。
- ChatGPT が要件・設計・受入条件・最終レビューを担当し、Codex が指定範囲の実装・テスト・検証を担当します。ユーザーが明示した仕様で再承認待ちにしません。
- ユーザーが明示して例外を指示しない限り、サブエージェント・委譲・追加 worktree を使いません。安全な現在 checkout を優先し、作業前に Git 状態を確認して既存変更・未追跡ファイル・ローカル資産を保持します。
- 1 GitHub Issue に 1 PR とします。TaskHub に設計、受入条件、検証結果・証跡を記録し、PR、branch、commit、実行した検証を報告します。Codex App Server の native Thread ID と取得可能な Turn ID を報告し、取得できない場合はその旨を明記します。
- 音声、暫定認識文、確定認識文、履歴をディスクやログへ保存しません。永続化してよいのは既存仕様のユーザー設定だけです。
- 音声 callback を非ブロッキングに保ちます。Tk、VAD、ASR、待機、ファイル I/O を callback から呼ばず、有界キューの状態と overflow を明示します。音声コマンドは確定認識だけから実行し、暫定認識や手動録音からは実行しません。
- Haas-ASR のコードとモデル重みは外部管理です。Issue [#1](https://github.com/weito-crowry/VoiceBridge/issues/1) のライセンス確認が完了するまで配布パッケージの build/publish は保留しますが、通常のソース開発・テスト・ローカル実行は続けます。
- Python のサイズ基準、既存超過、生成物、CI 検査範囲は [DEVELOPMENT_CONSTRAINTS.md](DEVELOPMENT_CONSTRAINTS.md) に従います。目的のない分割や、今回の課題と無関係なリファクタリングをしません。既存設計にない安全ゲートを追加しません。

## 検証

変更に関係する検証を行い、開始した各コマンドの最終終了コードと結果を報告します。通常のローカル回帰は `python -m compileall -q voicebridge` と `python -m unittest discover -s voicebridge/tests -v` です。実マイク・実アプリの受入と CI の結果は区別します。
