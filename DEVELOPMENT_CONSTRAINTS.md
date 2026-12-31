# VoiceBridge 開発制約

## 目的と現行契約

本書は [AGENTS.md](AGENTS.md) から参照する詳細ルールです。実装と既存の製品仕様は [README_ja.md](README_ja.md)、[ARCHITECTURE.md](ARCHITECTURE.md)、[DEVELOPMENT_PLAN.md](DEVELOPMENT_PLAN.md) を起点に確認します。文書だけを根拠に現行コードの動作を変えず、不一致があれば作業報告に記録します。

開発は Windows ネイティブの PowerShell と Python 3.14 で行います。要件・設計・受入条件・レビューは ChatGPT、実装・テスト・検証は Codex が担当します。合意済み仕様を実装中に再承認待ちへ戻さず、通常の実装判断は自律的に解決します。

## TaskHub と Git

- TaskHub の課題に設計または作業範囲、受入条件、検証方法を置きます。実装後は commit、PR、検証コマンドと終了状態、未実施項目、必要な証跡をコメントし、指定の `review_pending` へ移します。
- 1 GitHub Issue に 1 PR を対応させます。PR本文と TaskHub の記録から対応関係を追えるようにします。
- まず既存 checkout の `git status --short --branch`、branch、HEAD、差分を確認します。安全に使える既存 checkout を優先し、ユーザーが明示しない限り別 worktree やサブエージェントを作りません。
- 作業前からある変更、未追跡ファイル、設定、音声、モデル、データ、証跡を保持します。`reset --hard`、`clean`、無断の stash・削除・上書きを行いません。意図したファイルだけを stage します。
- 完了報告には branch、commit SHA、push 先、PR、変更ファイル、テストと CI の結果を含めます。Codex App Server の native Thread ID と取得できる Turn ID を記載し、利用可能な ID がない実行は `未取得` とします。存在しない ID を作りません。
- 設計・仕様にない禁止、承認、再実行の gate を追加しません。問題に関係しない大規模な整理は別 TaskHub 課題へ分けます。

## Python ファイルサイズ

### 基準

| 対象 | 対象ファイル | 上限 | 判定 |
| --- | --- | ---: | --- |
| 製品・開発用 Python | `voicebridge/**/*.py` のうち `voicebridge/tests/` 外 | 600 physical lines かつ 40 KiB (40,960 bytes) | どちらかを超えたらサイズ超過 |
| テスト Python | `voicebridge/tests/**/*.py` | 800 physical lines | 行数が上限を超えたらサイズ超過。byte 数の別上限は置かない |

新規モジュールは上限内で作ります。超過中の既存モジュールは、計測済みの行数・byte 数を一時 baseline として扱い、変更でその値を増やしません。責務を移す段階的分割で減ったら baseline も下げます。baseline はコードサイズ検査や分割を先送りするために引き上げません。例外が必要な場合は対象 path、metric、値、理由、TaskHub 課題を明記します。機械的な行数合わせだけの分割はしません。

### 既存超過の記録

次の値は clean な base commit `f1ec3f21cf2405e718588a2db2452a23445c6d6a` の tracked Python bytes から計測しました。行数は物理行数、byte 数は Git blob の raw bytes です。

| ファイル | physical lines | bytes | 超過 |
| --- | ---: | ---: | --- |
| `voicebridge/app.py` | 1,542 | 70,698 | 行数・byte 数 |
| `voicebridge/core.py` | 886 | 32,836 | 行数 |
| `voicebridge/runtime.py` | 951 | 34,669 | 行数 |

現行テストでは `voicebridge/tests/test_app.py` が 702 行で最大です。テストファイルはすべて 800 行以下です。

この文書整備では上記を分割しません。段階分割は TaskHub #1014 (`app.py`)、#1015 (`core.py`)、#1016 (`runtime.py`) に分けました。CI 用サイズ検査は TaskHub #1017 です。各課題は未着手で、責務境界の確認と実装を一つずつ行います。

### 計測方法と対象外

対象は Git で管理する VoiceBridge の first-party Python ファイルです。物理行数は `len(blob.splitlines())`、byte 数は `len(blob)` で数えます。CRLF/LF の違いと最終改行の有無で行数が変わらない方法にします。スコープは製品コード、開発用 Python、テストを分けて記録します。

`.venv`、`__pycache__`、bytecode、テスト cache、coverage、ログ、ローカル録音、設定、モデル、build/dist、wheel、ダウンロード物は生成物・ユーザー資産として Git に追加せず、サイズ計測の対象にも含めません。第三者ライブラリと Haas-ASR はリポジトリ外で管理します。新たな生成 Python を first-party ソースとしてコミットする場合は、既存の生成手順と理由を示して通常のサイズ基準に含めます。既存超過を包括的な除外にしません。

上記で確認した実際のサイズ検査には、関数・メソッド・クラスごとの数値上限はありません。VoiceBridge でも任意の method 行数や class 行数を追加しません。レビューでは一つの責務を保つかを確認し、読みやすさや変更単位を損なう場合は凝集した境界で分割します。

### CI とローカル検証

現行 [.github/workflows/ci.yml](.github/workflows/ci.yml) は Windows runner と Python 3.14 で依存を導入し、`python -m compileall -q voicebridge` と `python -m unittest discover -s voicebridge/tests -v` を実行します。現行 workflow に Python サイズ検査はありません。今回の変更は文書のみなので workflow やコードを変更せず、サイズ検査が既に自動化されているとは扱いません。

自動検査を追加する別課題では、tracked Python の physical lines と raw bytes を計測し、新規ファイルの上限超過と既存 baseline の増加を報告・失敗にします。検査はサイズ値、path、超過 metric を出し、baseline の一覧も段階分割に合わせて更新します。その課題が完了するまでは、Python ファイルを新設・変更する PR のレビューに上記の実測値を記録し、既存 CI の compile と unittest を引き続き実行します。

## テスト、生成物、音声プライバシー

- 既存テストを変更範囲に応じて実行します。ローカル基本回帰は Python 3.14 の `python -m compileall -q voicebridge` と `python -m unittest discover -s voicebridge/tests -v` です。CI は実マイクやユーザーの外部ウィンドウを受入対象にしません。必要な実機確認は unit test / CI と分けて報告します。
- テストの入力は fake、synthetic、または一時領域に閉じた fixture を優先します。ユーザーの設定や実データを変更しません。テスト用録音、認識文、履歴、デバッグ本文をファイル・ログ・TaskHub・Git に残しません。
- マイク callback は現在のブロックのコピー、録音所有状態のタグ付け、レベル値の更新、有界キューへの enqueue に限定します。Tk 呼出し、VAD/ASR 推論、ディスク I/O、待機、blocking queue 操作を入れません。
- 録音 ingress queue は有界に保ち、満杯や PortAudio 欠落は状態表示と発話分割へ反映します。確定 ASR job は FIFO で保持し、暫定 ASR は latest-wins で古い preview を置換します。確定音声を過負荷時に黙って捨てたり、無制限 queue に置き換えたりしません。
- 暫定認識ではコマンドを実行しません。VAD の確定認識のみが音声コマンド候補です。手動録音からの認識結果は常に文字起こしとして扱い、コマンドを実行しません。
- 録音音声、暫定文、確定文、履歴、診断結果はプロセスのメモリ内に限ります。既存設定だけを `%APPDATA%\VoiceBridge\settings.json` へ保存します。画面表示を永続ログに変えません。

## 外部依存とライセンス

- 依存バージョンは `pyproject.toml` と `requirements.txt` に従います。更新時は現在の Python 3.14 環境で使えることを確認します。大きなモデルや backend を通常の Python 依存に同梱しません。
- Haas-ASR backend checkout と Haas-ja-v1.5-int8 weights は VoiceBridge の外で管理します。VoiceBridge は設定された外部 path からロードし、backend のコードや重みをコピー・vendor しません。
- Silero VAD ONNX は既存 setup script の固定版と SHA-256 検証を使います。ローカルに取得されたモデルは ignored asset のままにし、Git や distribution に追加しません。
- [GitHub Issue #1](https://github.com/weito-crowry/VoiceBridge/issues/1) は依存物の再配布条件・NOTICE 等を調べる配布課題です。確認が終わるまで wheel、sdist、installer、public binary を build/publish しません。通常の source 開発、unit test、CI、ローカル実行や既存モデルを外部から使う開発を停止するルールではありません。

## 参照した他プロジェクトの実ファイル

確認日は 2027-01-01 です。数値は以下に記載したチェック実装とその policy / CI を読み取ったものです。

| 実在パス | 確認した制約 | VoiceBridge での扱い |
| --- | --- | --- |
| `D:\CodexBridge\AGENTS.md:18-24` | 責務に沿った分割、巨大 module を増やさない、行数だけを理由に意味のない分割をしない。AGENTS 自体に global 数値上限はない。 | これらの品質方針を採用。数値は同 repo の checker から別に確認。 |
| `D:\CodexBridge\docs\development\python_module_size_guardrail.md`、`D:\CodexBridge\docs\development\python_module_size_policy.json`、`D:\CodexBridge\scripts\check_python_module_size.py:12-25,62-66,227-255` | production は 1,500 physical LOC / 65,536 bytes。tests は 50,000 bytes 以上で exact baseline と責務レビュー、100,000 bytes 以上で強い reviewer attention。baseline は 0/0。対象と計測は stage-0 Git index blob。 | 数値は採用せず、VoiceBridge には NovelProduction の 600 / 40 KiB と 800 行を採用。tracked bytes と既存値を下げる baseline の考え方を参考にした。 |
| `D:\weito\Documents\src\NovelProduction\MCP\scripts\check_source_size.py:5-48`、`D:\weito\Documents\src\NovelProduction\.github\workflows\mcp-ci.yml:70-72` | `CORE/API/MCP` の production source は 600 lines / 40 KiB、tests は 800 lines。専用 script を CI から実行。line は UTF-8 text の LF count、bytes は file size。 | 上限値と CI で検査する方針を採用。VoiceBridge の計測では改行差を吸収するため physical lines を `bytes.splitlines()` で数える。NovelProduction の root/parent に `AGENTS.md` は存在しなかった。 |
| `D:\FX-LLM\AGENTS.md:9-15,31-37` | governance entrypoint と task lifecycle を指定するが、ここで確認した AGENTS 本文には module/function/class の数値上限はない。 | TaskHub に仕様・受入条件・検証記録を置く入口の考え方のみ参考。Phase taxonomy 等 FX-LLM 固有の規約は採用しない。 |
| `D:\FX-LLM\scripts\check_python_module_size.py:17-80`、`D:\FX-LLM\scripts\check_test_module_size.py:19-44,235-270`、`D:\FX-LLM\docs\design\refactoring\test_module_size_guardrail.md`、`D:\FX-LLM\.github\workflows\module-size.yml:55-63` | production は 1,500 physical LOC / 65,536 bytes。stage-0 blob から計測し、generator-owned / historical generated の2 file exclusion と11 module ceilings。tests は50 KB warning / 100 KB detailed reviewで、size alone は分割を要求しない。 | 1500/65536 と test byte tiers、FX 固有の除外・baseline は採用しない。サイズ規約と CI 検査を別 task に切り分け、VoiceBridge 専用の 600/40KiB/800 baseline にする。 |

パスの確認では `D:\FX-LLM` に完全な FX-LLM checkout を確認しました。`D:\weito\Documents\src\FX-LLM` は `src` だけのディレクトリで AGENTS / policy を含まず、`D:\weito\Documents\src\codexapp\FX-LLM` は存在しないため、参照元にはしませんでした。NovelProduction には root `AGENTS.md` がなく、上記の実 CI size script を参照しました。
