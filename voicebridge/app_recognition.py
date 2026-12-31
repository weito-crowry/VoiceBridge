"""GUI-thread recognition, command, buffer, and paste behavior.

The app object remains the owner of shared state. These operations run from Tk
callbacks or the app's Tk event poll, never from the audio callback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from voicebridge.core import (
    MeterStatus,
    deduplicate_overlap,
    normalize_wake_word,
    parse_voice_command,
)
from voicebridge.runtime import BarrierReached, RecognitionResult
from voicebridge.windows import (
    foreground_window,
    is_current_process_window,
    is_ignored_foreground_window,
    is_paste_target_window,
    is_window_valid,
    restore_foreground_window,
    send_ctrl_v,
    top_level_window,
    window_title,
)

if TYPE_CHECKING:
    from voicebridge.app import VoiceBridgeApp


def handle_recognition(app: "VoiceBridgeApp", result: RecognitionResult) -> None:
    segment, text = result.segment, result.text
    diagnostics = (
        app.runtime.diagnostics
        if app.runtime is not None and app.runtime.diagnostics is not None
        else app.runtime.capture.diagnostics if app.runtime is not None else None
    )
    if not app.gate.accept(segment):
        if diagnostics is not None:
            diagnostics.record_buffer_outcome("古いrevisionの認識結果を破棄")
        return
    if not segment.final:
        if segment.voice_only:
            if diagnostics is not None:
                diagnostics.record_buffer_outcome(
                    "停止中の暫定音声・コマンド判定せず・バッファ未変更"
                )
            return
        app._preview_segment = segment.segment_id
        app.interim_var.set(text)
        if diagnostics is not None:
            diagnostics.record_buffer_outcome(
                "暫定結果のため音声コマンドは判定せず・確定バッファ未変更"
            )
        return

    if app._preview_segment == segment.segment_id:
        app.interim_var.set("")
        app._preview_segment = None
    if segment.manual:
        if text.strip():
            app.buffer.append_speech(segment.segment_id, text)
            app._refresh_buffer()
            if diagnostics is not None:
                diagnostics.record_buffer_outcome(
                    f"手動認識 {len(text)} 文字を確定バッファへ追加・"
                    "手動録音は文字起こし専用のためコマンド判定なし"
                )
            if app.runtime is not None:
                app.runtime.capture.complete_manual_recording()
            app._set_status("手動認識結果を確定バッファに追加しました。音声コマンドは実行していません。")
        else:
            if diagnostics is not None:
                diagnostics.record_buffer_outcome("手動ASR結果が空のため未追加・録音保持")
            if app.runtime is not None:
                app.runtime.capture.fail_manual_recording("ASR結果が空でした")
            app._set_status("手動認識結果が空でした。録音を保持しています。")
        return
    if segment.overlap_prefix_samples and app._last_final_asr_text:
        text = deduplicate_overlap(app._last_final_asr_text, text)
    app._last_final_asr_text = result.text

    if segment.voice_only:
        if app.settings.voice_commands_enabled:
            command = parse_voice_command(
                text,
                allow_paste=app.settings.allow_voice_paste,
                wake_words=getattr(app.settings, "wake_words", ("ハース",)),
            )
            if command and command.action == "resume" and command.enabled and not command.content:
                app._request_capture_mode("resume_capture", segment.target_window)
                if diagnostics is not None:
                    diagnostics.record_buffer_outcome(
                        f"停止中の再開コマンドを実行・バッファ未変更・"
                        f"照合用読み: {app._short_reading(command.reading)}"
                    )
            elif diagnostics is not None:
                reason = (
                    "停止中は再開コマンドだけを受付"
                    if command is not None
                    else "登録ウェイクワード＋命令語の末尾一致なし"
                )
                reading = command.reading if command is not None else normalize_wake_word(text)
                diagnostics.record_buffer_outcome(
                    f"停止中・再開せず（{reason}）・照合用読み: {app._short_reading(reading)}"
                )
        elif diagnostics is not None:
            diagnostics.record_buffer_outcome(
                "停止中・音声コマンド無効のため再開せず・照合用読み: "
                f"{app._short_reading(normalize_wake_word(text))}"
            )
        return

    command = None
    if app.settings.voice_commands_enabled:
        command = parse_voice_command(
            text,
            allow_paste=app.settings.allow_voice_paste,
            wake_words=getattr(app.settings, "wake_words", ("ハース",)),
        )
    if command is None:
        if text.strip():
            app.buffer.append_speech(segment.segment_id, text)
            app._refresh_buffer()
            if diagnostics is not None:
                if app.settings.voice_commands_enabled:
                    detail = "コマンド未実行（登録語＋命令語の末尾条件に不一致）"
                else:
                    detail = "音声コマンド無効のため全文を追加"
                diagnostics.record_buffer_outcome(
                    f"確定認識 {len(text)} 文字をバッファへ追加・{detail}・"
                    f"照合用読み: {app._short_reading(normalize_wake_word(text))}"
                )
        elif diagnostics is not None:
            diagnostics.record_buffer_outcome(
                "確定ASR結果が空のためバッファ未変更・コマンド不一致"
            )
        return
    if command.content:
        app.buffer.append_speech(segment.segment_id, command.content)
        app._refresh_buffer()
        if diagnostics is not None:
            diagnostics.record_buffer_outcome(
                f"音声コマンド句を除いた {len(command.content)} 文字をバッファへ追加・"
                f"照合用読み: {app._short_reading(command.reading)}"
            )
    elif diagnostics is not None:
        diagnostics.record_buffer_outcome(
            f"音声コマンド一致・文章追加なし・照合用読み: "
            f"{app._short_reading(command.reading)}"
        )
    if not command.enabled:
        if diagnostics is not None:
            diagnostics.record_buffer_outcome(
                f"貼り付けコマンド一致・設定無効のため実行なし・照合用読み: "
                f"{app._short_reading(command.reading)}"
            )
        app._set_status("音声貼付は設定で無効です。設定画面で許可できます。")
        return
    app._execute_action(command.action, segment.target_window, from_voice=True)


def short_reading(reading: str) -> str:
    reading = reading.replace("\r", " ").replace("\n", " ").strip()
    return reading if len(reading) <= 160 else reading[:157] + "…"


def handle_barrier(app: "VoiceBridgeApp", event: BarrierReached) -> None:
    action = event.barrier.action
    target = event.barrier.target_window
    if action in ("copy", "paste"):
        app._transfer(action, target)
    elif action == "clear":
        app.buffer.clear()
        app._refresh_buffer()
        app._set_status("確定バッファをクリアしました。Ctrl+Alt+Z で直前の状態を復元できます。")
    elif action == "undo":
        restored = app.buffer.undo()
        app._refresh_buffer()
        app._set_status("直前の変更を取り消しました。" if restored else "取り消せる変更はありません。")
    elif action == "undo_last_speech":
        app._remove_last_speech()
    elif action == "show":
        app.show_window()
    elif action == "device-change":
        app._restart_capture(app._pending_device)


def execute_action(app: "VoiceBridgeApp", action: str, target_window: int | None, *, from_voice: bool) -> None:
    if action == "copy":
        app._copy_current()
    elif action == "paste":
        if from_voice and not app.settings.allow_voice_paste:
            app._set_status("音声貼付は設定で無効です。")
        else:
            app._transfer("paste", target_window)
    elif action == "clear":
        app.buffer.clear()
        app._refresh_buffer()
        app._set_status("確定バッファをクリアしました。取り消し操作で復元できます。")
    elif action == "undo":
        restored = app.buffer.undo()
        app._refresh_buffer()
        app._set_status("直前の変更を取り消しました。" if restored else "取り消せる変更はありません。")
    elif action == "pause":
        app._request_capture_mode("pause_capture", target_window)
    elif action == "resume":
        app._request_capture_mode("resume_capture", target_window)
    elif action == "show":
        app.show_window()


def remember_external_window(app: "VoiceBridgeApp", handle: int | None) -> None:
    handle = top_level_window(handle)
    if not is_paste_target_window(handle):
        return
    app._last_external_window = handle
    title = window_title(handle)
    app._last_external_title = title or f"HWND 0x{handle:X}"
    if hasattr(app, "paste_target_var"):
        app.paste_target_var.set(f"貼付先: {app._last_external_title}")


def track_external_foreground(app: "VoiceBridgeApp") -> None:
    previous = app._last_external_window
    if previous is not None and not is_window_valid(previous):
        app._last_external_window = None
        app._last_external_title = None
        app.paste_target_var.set("貼付先: 未選択")
    active = foreground_window()
    if is_paste_target_window(active) and active != app._last_external_window:
        app._remember_external_window(active)


def capture_gui_paste_target(app: "VoiceBridgeApp", _event: Any = None) -> None:
    # Widget bindings run before ttk's class binding moves focus into this app.
    active = foreground_window()
    if is_paste_target_window(active):
        app._remember_external_window(active)
    app._gui_paste_target = app._last_external_window


def paste_from_gui(app: "VoiceBridgeApp") -> None:
    target = app._gui_paste_target
    app._gui_paste_target = None
    app._request_fenced("paste", target)


def resolve_paste_target(app: "VoiceBridgeApp", requested: int | None) -> int | None:
    if requested is not None:
        if not is_window_valid(requested):
            return None
        requested = top_level_window(requested)
        if (
            requested is not None
            and not is_current_process_window(requested)
            and not is_ignored_foreground_window(requested)
        ):
            return requested
    fallback = app._last_external_window
    return fallback if is_paste_target_window(fallback) else None


def request_fenced(app: "VoiceBridgeApp", action: str, target_window: int | None = None) -> None:
    if action == "paste" and target_window is None:
        target_window = app._last_external_window
    if action == "toggle_capture":
        if app.runtime is None:
            app._set_status("モデル読込中です。")
            return
        if not app.runtime.capture_started:
            if app.ui_check:
                app._set_status("UI 確認モードではマイク連携を開始していません。")
            else:
                app._restart_capture(app._pending_device)
            return
        if app.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
            app._restart_capture(app._pending_device)
            return
        app.runtime.capture.request_fence(action, target_window)
        return
    if action not in {"copy", "paste", "clear", "undo", "undo_last_speech", "show"}:
        return
    if app.runtime is None:
        if action == "copy":
            app._copy_current()
        elif action == "undo_last_speech":
            app._remove_last_speech()
        elif action == "show":
            app.show_window()
        else:
            app._set_status("モデル読込中です。")
        return
    if not app.runtime.capture_started:
        if action == "show":
            app.show_window()
        elif not app.ui_check and action == "copy":
            app._copy_current()
        elif not app.ui_check and action == "undo_last_speech":
            app._remove_last_speech()
        elif not app.ui_check:
            app._set_status("マイクが停止中またはエラーです。選択したマイクを再適用してください。")
        else:
            app._set_status("UI 確認モードではマイク連携を開始していません。通常起動で操作できます。")
        return
    app.runtime.capture.request_fence(action, target_window)


def request_capture_mode(app: "VoiceBridgeApp", action: str, target_window: int | None = None) -> None:
    if app.runtime is None:
        return
    if not app.runtime.capture_started:
        if app.ui_check:
            app._set_status("UI 確認モードではマイク連携を開始していません。")
        elif action == "resume_capture":
            app._restart_capture(app._pending_device)
        else:
            app._set_status("マイクが停止中またはエラーです。マイクを再適用してください。")
        return
    if app.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
        app._restart_capture(app._pending_device)
        return
    app.runtime.capture.request_fence(action, target_window)


def toggle_capture(app: "VoiceBridgeApp") -> None:
    if app.runtime is None:
        app._set_status("モデル読込中です。")
        return
    if not app.runtime.capture_started:
        if app.ui_check:
            app._set_status("UI 確認モードではマイク連携を開始していません。")
        else:
            app._restart_capture(app._pending_device)
        return
    if app.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
        app._restart_capture(app._pending_device)
        return
    app.runtime.capture.request_fence("toggle_capture")


def transfer(app: "VoiceBridgeApp", action: str, target_window: int | None) -> None:
    text = app.buffer.text
    if not text:
        app._set_status("確定バッファは空です。")
        return
    if action == "copy":
        app._copy_text(text)
        app._set_status("確定バッファをコピーしました。バッファ内容は保持しています。")
        return

    target = app._resolve_paste_target(target_window)
    if target is None:
        app._copy_text(text)
        app._set_status("有効な外部貼付先がないため、コピーのみ行いました。バッファ内容は保持しています。")
        return
    app._copy_text(text)
    if not restore_foreground_window(target):
        app._set_status("貼付先ウィンドウを前面に戻せなかったため、コピーのみ行いました。バッファ内容は保持しています。")
        return
    if not is_paste_target_window(target) or foreground_window() != target:
        app._set_status("貼付直前に対象ウィンドウが変わったため、コピーのみ行いました。バッファ内容は保持しています。")
        return
    if not send_ctrl_v():
        app._set_status("貼付キーを送信できませんでした。バッファ内容は保持しています。")
        return
    if app.buffer.remove_transferred_prefix(text):
        app._refresh_buffer()
    app._set_status("Ctrl+V を送信しました。転送分をバッファから除きました。Ctrl+Alt+Z で復元できます。")


def copy_current(app: "VoiceBridgeApp") -> None:
    text = app.buffer.text
    if not text:
        app._set_status("確定バッファは空です。")
        return
    app._copy_text(text)
    app._set_status("確定バッファをコピーしました。バッファ内容は保持しています。")


def copy_text(app: "VoiceBridgeApp", text: str) -> None:
    app.root.clipboard_clear()
    app.root.clipboard_append(text)
    app.root.update()


def undo_last_speech(app: "VoiceBridgeApp") -> None:
    if app.runtime is not None and app.runtime.capture_started:
        app.runtime.capture.request_fence("undo_last_speech")
        return
    app._remove_last_speech()


def remove_last_speech(app: "VoiceBridgeApp") -> None:
    changed = app.buffer.undo_last_speech()
    app._refresh_buffer()
    app._set_status("最後の発話を取り消しました。" if changed else "取り消せる発話はありません。")


def refresh_buffer(app: "VoiceBridgeApp") -> None:
    app._text_is_updating = True
    app.editor.delete("1.0", "end")
    if app.buffer.text:
        app.editor.insert("1.0", app.buffer.text)
    app.editor.edit_modified(False)
    app._text_is_updating = False


def on_editor_changed(app: "VoiceBridgeApp", _event: Any = None) -> None:
    if app._text_is_updating or not app.editor.edit_modified():
        return
    app.buffer.replace_all(app.editor.get("1.0", "end-1c"))
    app.editor.edit_modified(False)
