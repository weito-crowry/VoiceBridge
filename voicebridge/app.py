from __future__ import annotations

import argparse
import os
import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox
from typing import Any

from voicebridge import __version__, app_capture, app_recognition, app_settings, app_ui
from voicebridge.core import (
    AppState,
    CaptureMode,
    RevisionGate,
    Settings,
    TranscriptBuffer,
    prepare_wake_word_reading,
)
from voicebridge.runtime import (
    AudioLoss,
    BarrierReached,
    CaptureModeChanged,
    LoadedRuntime,
    RecognitionResult,
    RuntimeErrorEvent,
    load_runtime,
)
from voicebridge.windows import (
    HotkeyListener,
    foreground_window,
    is_paste_target_window,
    top_level_window,
    window_title,
)


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RuntimeLoaded:
    runtime: LoadedRuntime


@dataclass(frozen=True)
class RuntimeLoadFailed:
    detail: str


@dataclass(frozen=True)
class HotkeyStatus:
    action: str
    ok: bool
    detail: str


class VoiceBridgeApp:
    def __init__(
        self,
        root: tk.Tk,
        *,
        ui_check: bool = False,
        startup_external_window: int | None = None,
    ) -> None:
        self.root = root
        self.ui_check = ui_check
        self.settings_path = self._settings_path()
        self.settings = Settings.load(self.settings_path)
        self._syncing_vad_sensitivity = False
        self._vad_apply_after_id: str | None = None
        self._vad_save_after_id: str | None = None
        self.state = AppState()
        self.buffer = TranscriptBuffer()
        self.gate = RevisionGate()
        self.events: queue.Queue[Any] = queue.Queue()
        self.commands: queue.SimpleQueue[tuple[str, str | None, int | None]] = queue.SimpleQueue()
        self.runtime: LoadedRuntime | None = None
        self._pending_runtime: LoadedRuntime | None = None
        self._load_lock = threading.Lock()
        self._closing = threading.Event()
        self._loader: threading.Thread | None = None
        self._hotkeys: HotkeyListener | None = None
        self._tray: Any = None
        self._preview_segment: int | None = None
        self._last_final_asr_text = ""
        self._text_is_updating = False
        self._pending_device: int | None = self.settings.input_device
        startup_target = top_level_window(startup_external_window)
        self._last_external_window = (
            startup_target if is_paste_target_window(startup_target) else None
        )
        self._last_external_title = (
            window_title(self._last_external_window) if self._last_external_window else None
        )
        self._gui_paste_target: int | None = None
        self._queue_overloaded = False
        self._device_choices: dict[str, int | None] = {}
        self._meter_startup_error = ""
        self._meter_switching = False
        self._meter_peak_percent = 0.0
        self._meter_peak_until = 0.0
        self._last_status = "モデル読込中です。読込が終わると、このアプリの起動中だけマイク入力を監視します。"

        self.root.title(f"VoiceBridge {__version__}")
        self.root.geometry("1020x950")
        self.root.minsize(800, 740)
        self.root.protocol("WM_DELETE_WINDOW", self.hide_to_tray)
        self._build_ui()
        self._refresh_buffer()
        self._setup_tray()
        if not self.ui_check:
            self._start_hotkeys()
        self.root.after(20, self._poll)
        self.root.after(50, self._update_meter_ui)
        self._start_loader()

    @staticmethod
    def _settings_path() -> Path:
        base = os.environ.get("APPDATA")
        if base:
            return Path(base) / "VoiceBridge" / "settings.json"
        return Path.home() / ".voicebridge" / "settings.json"

    def _build_ui(self) -> None:
        app_ui.build_ui(self)

    def _start_loader(self) -> None:
        self._meter_startup_error = ""

        def load() -> None:
            try:
                prepare_wake_word_reading()
                runtime = load_runtime(
                    self.settings,
                    self.events,
                    self.state,
                    root=ROOT,
                    foreground_window=foreground_window,
                    cancel=self._closing,
                    start_capture=not self.ui_check,
                )
            except Exception as exc:
                if not self._closing.is_set():
                    self.events.put(RuntimeLoadFailed(str(exc)))
                return
            with self._load_lock:
                if self._closing.is_set():
                    runtime.capture.stop()
                    runtime.inference.stop()
                    return
                self._pending_runtime = runtime
                self.events.put(RuntimeLoaded(runtime))

        self._loader = threading.Thread(target=load, name="Haas model loader", daemon=True)
        self._loader.start()

    def _setup_tray(self) -> None:
        try:
            import pystray
            from PIL import Image, ImageDraw

            image = Image.new("RGBA", (64, 64), (22, 78, 115, 255))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((25, 10, 39, 42), radius=7, fill="white")
            draw.arc((15, 20, 49, 52), start=0, end=180, fill="white", width=4)
            draw.line((32, 50, 32, 57), fill="white", width=4)
            draw.line((23, 58, 41, 58), fill="white", width=4)
            menu = pystray.Menu(
                pystray.MenuItem("ウィンドウを表示", lambda _icon, _item: self.commands.put(("show", None, None))),
                pystray.MenuItem("停止 / 再開", lambda _icon, _item: self.commands.put(("toggle", None, None))),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("完全終了", lambda _icon, _item: self.commands.put(("quit", None, None))),
            )
            self._tray = pystray.Icon("VoiceBridge", image, "VoiceBridge - 起動中", menu)
            self._tray.run_detached()
        except Exception as exc:
            self._last_status = f"トレイ初期化エラー: {exc}"

    def _start_hotkeys(self) -> None:
        if self.ui_check:
            return
        if self._hotkeys is not None:
            self._hotkeys.stop()
        try:
            self._hotkeys = HotkeyListener(
                self.settings.hotkeys,
                lambda action, target: self.commands.put(("hotkey", action, target)),
                lambda action, ok, detail: self.events.put(HotkeyStatus(action, ok, detail)),
            )
            self._hotkeys.start()
        except Exception as exc:
            self.events.put(HotkeyStatus("all", False, str(exc)))

    def _poll(self) -> None:
        if self._closing.is_set():
            return
        while True:
            try:
                command, action, target = self.commands.get_nowait()
            except queue.Empty:
                break
            if command == "show":
                self.show_window()
            elif command == "toggle":
                self._toggle_capture()
            elif command == "quit":
                self.close()
                return
            elif command == "hotkey" and action:
                self._request_fenced(action, target)

        while True:
            try:
                event = self.events.get_nowait()
            except queue.Empty:
                break
            self._handle_event(event)

        self._track_external_foreground()

        if self.runtime is not None:
            if not self.runtime.capture_started:
                if self.ui_check:
                    self.mode_var.set("状態: UI 確認モード（マイク未起動）")
                    self._set_tray_title("VoiceBridge - UI確認（マイク停止）")
                else:
                    self.mode_var.set("状態: マイクエラー。再適用で再試行できます。")
                    self._set_tray_title("VoiceBridge - マイクエラー")
                self.root.after(30, self._poll)
                return
            jobs = self.runtime.inference.jobs
            if jobs.overloaded:
                self._queue_overloaded = True
                self._set_status(
                    f"確定推論キューが {jobs.confirmed_count} 件まで蓄積しています。確定発話は保持され、FIFOで処理中です。"
                )
            else:
                if self._queue_overloaded:
                    self._set_status("確定推論キューの遅延が解消しました。")
                    self._queue_overloaded = False
                if self.state.mode is CaptureMode.ACTIVE:
                    self.mode_var.set("状態: 録音中・VAD監視中")
                    self._set_tray_title("VoiceBridge - 録音中")
                elif self.state.mode is CaptureMode.PAUSED_MONITORING:
                    self.mode_var.set("状態: 停止中・音声再開コマンドを待機（マイク監視中）")
                    self._set_tray_title("VoiceBridge - 停止中（音声再開待機）")
        self.root.after(30, self._poll)

    def _handle_event(self, event: Any) -> None:
        if isinstance(event, RuntimeLoaded):
            self.runtime = event.runtime
            self._apply_current_vad_settings()
            self._meter_startup_error = ""
            self._meter_switching = False
            if event.runtime.capture_started:
                self._set_status("モデル常駐完了。起動中のみマイクを監視しています。音声・文章は保存しません。")
            else:
                self._set_status("UI 確認モードです。ASR / VAD をロードし、マイク録音とグローバルホットキーは開始していません。")
            self._refresh_device_list()
            self._update_capture_ui()
        elif isinstance(event, RuntimeLoadFailed):
            self._meter_startup_error = event.detail
            self._set_status(f"起動できませんでした: {event.detail}")
            self.mode_var.set("状態: 起動失敗（設定または依存を確認してください）")
            self._refresh_device_list()
            messagebox.showerror("VoiceBridge", event.detail, parent=self.root)
        elif isinstance(event, RecognitionResult):
            self._handle_recognition(event)
        elif isinstance(event, BarrierReached):
            self._handle_barrier(event)
        elif isinstance(event, AudioLoss):
            self._set_status(event.detail)
            if self.runtime is not None:
                self.runtime.capture.diagnostics.set_error(event.detail)
            self.mode_var.set(
                f"状態: 音声欠落あり（callback {event.dropped_blocks} 件 / {event.dropped_samples} samples）"
            )
        elif isinstance(event, RuntimeErrorEvent):
            self._set_status(event.detail)
            if self.runtime is not None:
                self.runtime.capture.diagnostics.set_error(event.detail)
                if event.segment is not None and event.segment.manual:
                    self.runtime.capture.fail_manual_recording(event.detail)
                    self.runtime.capture.diagnostics.record_buffer_outcome(
                        "手動認識エラー・録音を保持"
                    )
            self.mode_var.set("状態: エラー。確定バッファの内容は保持しています。")
        elif isinstance(event, CaptureModeChanged):
            self.state.pause() if event.paused else self.state.resume()
            self._update_capture_ui()
            if event.paused:
                self._set_status("停止中です。音声再開のためマイク監視は継続しています。完全終了で解放できます。")
            else:
                self._set_status("音声入力を再開しました。")
        elif isinstance(event, HotkeyStatus):
            if not event.ok:
                self._set_status(f"ホットキー {event.action}: {event.detail}")

    def _handle_recognition(self, result: RecognitionResult) -> None:
        app_recognition.handle_recognition(self, result)

    @staticmethod
    def _short_reading(reading: str) -> str:
        return app_recognition.short_reading(reading)

    def _handle_barrier(self, event: BarrierReached) -> None:
        app_recognition.handle_barrier(self, event)

    def _execute_action(self, action: str, target_window: int | None, *, from_voice: bool) -> None:
        app_recognition.execute_action(self, action, target_window, from_voice=from_voice)

    def _remember_external_window(self, handle: int | None) -> None:
        app_recognition.remember_external_window(self, handle)

    def _track_external_foreground(self) -> None:
        app_recognition.track_external_foreground(self)

    def _capture_gui_paste_target(self, _event: Any = None) -> None:
        app_recognition.capture_gui_paste_target(self, _event)

    def _paste_from_gui(self) -> None:
        app_recognition.paste_from_gui(self)

    def _resolve_paste_target(self, requested: int | None) -> int | None:
        return app_recognition.resolve_paste_target(self, requested)

    def _request_fenced(self, action: str, target_window: int | None = None) -> None:
        app_recognition.request_fenced(self, action, target_window)

    def _request_capture_mode(self, action: str, target_window: int | None = None) -> None:
        app_recognition.request_capture_mode(self, action, target_window)

    def _toggle_capture(self) -> None:
        app_recognition.toggle_capture(self)

    def _transfer(self, action: str, target_window: int | None) -> None:
        app_recognition.transfer(self, action, target_window)

    def _copy_current(self) -> None:
        app_recognition.copy_current(self)

    def _copy_text(self, text: str) -> None:
        app_recognition.copy_text(self, text)

    def _undo_last_speech(self) -> None:
        app_recognition.undo_last_speech(self)

    def _remove_last_speech(self) -> None:
        app_recognition.remove_last_speech(self)

    def _refresh_buffer(self) -> None:
        app_recognition.refresh_buffer(self)

    def _on_editor_changed(self, _event: Any = None) -> None:
        app_recognition.on_editor_changed(self, _event)

    def _refresh_device_list(self) -> None:
        app_capture.refresh_device_list(self)

    def _device_selected(self, _event: Any = None) -> None:
        app_capture.device_selected(self, _event)

    def _update_meter_ui(self) -> None:
        app_capture.update_meter_ui(self)

    def _update_diagnostics_ui(self) -> None:
        app_capture.update_diagnostics_ui(self)

    def _on_vad_sensitivity_changed(self, value: str | float) -> None:
        app_capture.on_vad_sensitivity_changed(self, value)

    def _reset_vad_sensitivity(self) -> None:
        app_capture.reset_vad_sensitivity(self)

    def _sync_vad_sensitivity_from_threshold(self, threshold: float) -> None:
        app_capture.sync_vad_sensitivity_from_threshold(self, threshold)

    def _schedule_vad_sensitivity_apply(self) -> None:
        app_capture.schedule_vad_sensitivity_apply(self)

    def _schedule_vad_settings_save(self) -> None:
        app_capture.schedule_vad_settings_save(self)

    def _persist_vad_settings(self) -> None:
        app_capture.persist_vad_settings(self)

    def _apply_current_vad_settings(self) -> None:
        app_capture.apply_current_vad_settings(self)

    def _update_manual_ui(self) -> None:
        app_capture.update_manual_ui(self)

    def _toggle_manual_recording(self) -> None:
        app_capture.toggle_manual_recording(self)

    def _recognize_manual_recording(self) -> None:
        app_capture.recognize_manual_recording(self)

    def _discard_manual_recording(self) -> None:
        app_capture.discard_manual_recording(self)

    def _apply_device(self) -> None:
        app_capture.apply_device(self)

    def _restart_capture(self, device: int | None) -> None:
        app_capture.restart_capture(self, device)

    def _wake_word_display(self) -> str:
        return app_settings.wake_word_display(self)

    def _voice_resume_hint(self) -> str:
        return app_settings.voice_resume_hint(self)

    def _refresh_wake_word_help(self) -> None:
        app_settings.refresh_wake_word_help(self)

    def _open_settings(self) -> None:
        app_settings.open_settings(self)

    def _save_settings(self) -> None:
        app_settings.save_settings(self)

    def _update_capture_ui(self) -> None:
        app_capture.update_capture_ui(self)

    def _set_status(self, text: str) -> None:
        self._last_status = text
        self.status_var.set(text)

    def _set_tray_title(self, text: str) -> None:
        if self._tray is not None:
            try:
                self._tray.title = text
            except Exception:
                pass

    def show_window(self) -> None:
        self.root.deiconify()
        self.root.state("normal")
        self.root.lift()
        self.root.focus_force()

    def hide_to_tray(self) -> None:
        self.root.withdraw()
        self._set_status("トレイに常駐しています。B キーまたはトレイメニューから表示できます。")
        if self.state.mode is CaptureMode.ACTIVE:
            self._set_tray_title("VoiceBridge - 録音中（ウィンドウ非表示）")
        elif self.state.mode is CaptureMode.PAUSED_MONITORING:
            self._set_tray_title("VoiceBridge - 停止中（音声再開待機）")

    def close(self) -> None:
        if self._closing.is_set():
            return
        if self._vad_save_after_id is not None:
            self._vad_save_after_id = None
            self._save_settings()
        with self._load_lock:
            self._closing.set()
            runtime = self.runtime or self._pending_runtime
        self.state.stop()
        if runtime is not None:
            runtime.capture.stop()
            runtime.inference.stop()
        if self._hotkeys is not None:
            self._hotkeys.stop()
            self._hotkeys = None
        if self._tray is not None:
            try:
                self._tray.stop()
            except Exception:
                pass
        self.root.destroy()


def main() -> None:
    if os.name != "nt":
        raise SystemExit("VoiceBridge は Windows ネイティブ版です。")
    parser = argparse.ArgumentParser(description="VoiceBridge")
    parser.add_argument(
        "--ui-check",
        action="store_true",
        help="GUI / モデル起動を確認する。マイク録音とグローバルホットキーは開始しない。",
    )
    args = parser.parse_args()
    startup_external_window = foreground_window()
    root = tk.Tk()
    app = VoiceBridgeApp(
        root,
        ui_check=args.ui_check,
        startup_external_window=startup_external_window,
    )
    root.mainloop()


if __name__ == "__main__":
    main()
