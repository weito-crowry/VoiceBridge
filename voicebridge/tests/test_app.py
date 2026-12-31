from __future__ import annotations

import os
import queue
import subprocess
import sys
import tkinter as tk
from tkinter import ttk
import threading
import time
import unittest
import ctypes
from ctypes import wintypes
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicebridge.app import VoiceBridgeApp  # noqa: E402
from voicebridge.core import (  # noqa: E402
    MeterStatus,
    RevisionGate,
    Segment,
    Settings,
    TranscriptBuffer,
    normalize_wake_word,
    vad_threshold_from_sensitivity,
)
from voicebridge.runtime import ManualAudioState, RuntimeDiagnostics  # noqa: E402
from voicebridge.windows import foreground_window, top_level_window  # noqa: E402


class ManualRecognitionAppTests(unittest.TestCase):
    def _app(self) -> tuple[VoiceBridgeApp, RuntimeDiagnostics, list[str]]:
        app = object.__new__(VoiceBridgeApp)
        diagnostics = RuntimeDiagnostics()
        completed: list[str] = []
        app.gate = RevisionGate()
        app.buffer = TranscriptBuffer()
        app._preview_segment = None
        app._last_final_asr_text = ""
        app.settings = Settings(voice_commands_enabled=True)
        app.runtime = SimpleNamespace(
            diagnostics=diagnostics,
            capture=SimpleNamespace(
                complete_manual_recording=lambda: completed.append("complete"),
                fail_manual_recording=lambda detail: completed.append(detail),
            ),
        )
        app._refresh_buffer = lambda: None
        app._set_status = lambda _text: None
        return app, diagnostics, completed

    def test_manual_result_is_plain_text_even_when_it_matches_a_voice_command(self) -> None:
        app, diagnostics, completed = self._app()
        app.settings = Settings(wake_word_primary="大和", wake_word_aliases=["やまと"])
        segment = Segment(
            segment_id=-1,
            revision=1,
            audio=np.zeros(512, dtype=np.float32),
            start_sample=0,
            end_sample=512,
            final=True,
            reason="manual-recording",
            manual=True,
        )
        VoiceBridgeApp._handle_recognition(
            app,
            SimpleNamespace(segment=segment, text="やまと、クリア"),
        )
        self.assertEqual(app.buffer.text, "やまと、クリア")
        self.assertEqual(completed, ["complete"])
        self.assertIn("手動認識", diagnostics.snapshot().buffer_outcome)

    def test_final_asr_uses_custom_wake_word_and_appends_only_prefix_content(self) -> None:
        app, diagnostics, _completed = self._app()
        app.settings = Settings(wake_word_primary="大和", wake_word_aliases=["やまと"])
        executed: list[tuple[str, int | None, bool]] = []
        app._execute_action = lambda action, target, *, from_voice: executed.append(
            (action, target, from_voice)
        )
        segment = Segment(
            segment_id=41,
            revision=1,
            audio=np.zeros(512, dtype=np.float32),
            start_sample=0,
            end_sample=512,
            final=True,
            target_window=7654,
        )

        original = "残す文章、やまと、コピー。"
        diagnostics.asr_finished(segment, original, 0.001)
        VoiceBridgeApp._handle_recognition(
            app,
            SimpleNamespace(segment=segment, text=original),
        )

        self.assertEqual(app.buffer.text, "残す文章")
        self.assertEqual(executed, [("copy", 7654, True)])
        self.assertEqual(diagnostics.snapshot().latest_result, original)
        self.assertIn(
            f"照合用読み: {normalize_wake_word(original)}",
            diagnostics.snapshot().buffer_outcome,
        )

    def test_nonmatching_final_result_diagnostic_explains_why_no_command_ran(self) -> None:
        app, diagnostics, _completed = self._app()
        app.settings = Settings(wake_word_primary="大和", wake_word_aliases=["やまと"])
        text = "明日の予定を整理します"
        segment = Segment(
            segment_id=44,
            revision=1,
            audio=np.zeros(512, dtype=np.float32),
            start_sample=0,
            end_sample=512,
            final=True,
        )
        diagnostics.asr_finished(segment, text, 0.001)

        VoiceBridgeApp._handle_recognition(
            app,
            SimpleNamespace(segment=segment, text=text),
        )

        snapshot = diagnostics.snapshot()
        self.assertEqual(snapshot.latest_result, text)
        self.assertIn("末尾条件に不一致", snapshot.buffer_outcome)
        self.assertIn(f"照合用読み: {normalize_wake_word(text)}", snapshot.buffer_outcome)
        self.assertEqual(app.buffer.text, text)

    def test_interim_custom_wake_word_match_does_not_execute_a_command(self) -> None:
        app, _diagnostics, _completed = self._app()
        app.settings = Settings(wake_word_primary="大和", wake_word_aliases=["やまと"])
        previews: list[str] = []
        executed: list[str] = []
        app.interim_var = SimpleNamespace(set=previews.append)
        app._execute_action = lambda action, _target, *, from_voice: executed.append(action)
        segment = Segment(
            segment_id=43,
            revision=1,
            audio=np.zeros(512, dtype=np.float32),
            start_sample=0,
            end_sample=512,
            final=False,
        )

        VoiceBridgeApp._handle_recognition(
            app,
            SimpleNamespace(segment=segment, text="やまと、クリア"),
        )

        self.assertEqual(previews, ["やまと、クリア"])
        self.assertEqual(executed, [])
        self.assertEqual(app.buffer.text, "")

    def test_paused_voice_resume_uses_current_custom_wake_word(self) -> None:
        app, diagnostics, _completed = self._app()
        app.settings = Settings(wake_word_primary="神楽", wake_word_aliases=["かぐら"])
        resumed: list[tuple[str, int | None]] = []
        app._request_capture_mode = lambda action, target=None: resumed.append((action, target))
        segment = Segment(
            segment_id=42,
            revision=1,
            audio=np.zeros(512, dtype=np.float32),
            start_sample=0,
            end_sample=512,
            final=True,
            voice_only=True,
            target_window=8765,
        )

        text = "かぐら、再開"
        diagnostics.asr_finished(segment, text, 0.001)
        VoiceBridgeApp._handle_recognition(
            app,
            SimpleNamespace(segment=segment, text=text),
        )

        self.assertEqual(resumed, [("resume_capture", 8765)])
        self.assertEqual(app.buffer.text, "")
        self.assertIn("照合用読み: カグラ、サイカイ", diagnostics.snapshot().buffer_outcome)

    def test_empty_manual_result_keeps_recording_for_retry_and_does_not_change_buffer(self) -> None:
        app, diagnostics, completed = self._app()
        app.buffer.append_speech(50, "既存の文章")
        segment = Segment(
            segment_id=-2,
            revision=1,
            audio=np.zeros(512, dtype=np.float32),
            start_sample=0,
            end_sample=512,
            final=True,
            reason="manual-recording",
            manual=True,
        )
        VoiceBridgeApp._handle_recognition(
            app,
            SimpleNamespace(segment=segment, text="  "),
        )
        self.assertEqual(app.buffer.text, "既存の文章")
        self.assertEqual(completed, ["ASR結果が空でした"])
        self.assertIn("録音保持", diagnostics.snapshot().buffer_outcome)

    def test_manual_record_button_is_disabled_when_input_stream_has_failed(self) -> None:
        class Button:
            def __init__(self) -> None:
                self.options: dict[str, str] = {}

            def configure(self, **options: str) -> None:
                self.options.update(options)

        class Variable:
            value = ""

            def set(self, value: str) -> None:
                self.value = value

        app = object.__new__(VoiceBridgeApp)
        app.ui_check = False
        app.runtime = SimpleNamespace(
            capture_started=True,
            capture=SimpleNamespace(
                ingress=SimpleNamespace(
                    meter=SimpleNamespace(
                        read=lambda: SimpleNamespace(status=MeterStatus.ERROR)
                    )
                ),
                manual_snapshot=SimpleNamespace(state=ManualAudioState.IDLE),
            ),
        )
        app.manual_record_button = Button()
        app.manual_recognize_button = Button()
        app.manual_discard_button = Button()
        app.manual_status_var = Variable()

        VoiceBridgeApp._update_manual_ui(app)

        self.assertEqual(app.manual_record_button.options["state"], "disabled")
        self.assertIn("マイクエラー", app.manual_status_var.value)
        self.assertEqual(app.manual_recognize_button.options["state"], "disabled")
        self.assertEqual(app.manual_discard_button.options["state"], "disabled")

    def test_manual_recording_can_be_stopped_after_input_stream_failure(self) -> None:
        stopped: list[bool] = []
        capture = SimpleNamespace(
            manual_snapshot=SimpleNamespace(state=ManualAudioState.RECORDING),
            ingress=SimpleNamespace(
                meter=SimpleNamespace(
                    read=lambda: SimpleNamespace(status=MeterStatus.ERROR)
                )
            ),
            stop_manual_recording=lambda: stopped.append(True),
        )
        app = object.__new__(VoiceBridgeApp)
        app.ui_check = False
        app.runtime = SimpleNamespace(capture_started=True, capture=capture)
        app._set_status = lambda _text: None
        app._update_manual_ui = lambda: None

        VoiceBridgeApp._toggle_manual_recording(app)

        self.assertEqual(stopped, [True])

    def test_sensitivity_updates_are_debounced_and_apply_the_latest_threshold(self) -> None:
        class FakeRoot:
            def __init__(self) -> None:
                self.next_id = 0
                self.pending: dict[str, tuple[int, object]] = {}

            def after(self, delay: int, callback: object) -> str:
                self.next_id += 1
                call_id = f"after#{self.next_id}"
                self.pending[call_id] = (delay, callback)
                return call_id

            def after_cancel(self, call_id: str) -> None:
                self.pending.pop(call_id, None)

            def fire_all(self) -> None:
                callbacks = [item[1] for item in self.pending.values()]
                self.pending.clear()
                for callback in callbacks:
                    callback()

        class Variable:
            value = ""

            def set(self, value: str) -> None:
                self.value = value

        applied: list[tuple[float, int]] = []
        saved: list[float] = []
        app = object.__new__(VoiceBridgeApp)
        app.root = FakeRoot()
        app._syncing_vad_sensitivity = False
        app._vad_apply_after_id = None
        app._vad_save_after_id = None
        app.settings = Settings()
        app.runtime = SimpleNamespace(
            capture_started=True,
            capture=SimpleNamespace(
                update_detection_settings=lambda **settings: applied.append(
                    (settings["threshold"], settings["end_silence_ms"])
                )
            ),
        )
        app.vad_threshold_display_var = Variable()
        app._save_settings = lambda: saved.append(app.settings.vad_threshold)

        VoiceBridgeApp._on_vad_sensitivity_changed(app, "25")
        VoiceBridgeApp._on_vad_sensitivity_changed(app, "75")

        self.assertEqual(app.settings.vad_threshold, vad_threshold_from_sensitivity(75))
        self.assertEqual(app.vad_threshold_display_var.value, "感度 75%・閾値 0.300")
        self.assertEqual(len(app.root.pending), 2)
        self.assertEqual(sorted(delay for delay, _ in app.root.pending.values()), [80, 600])
        app.root.fire_all()
        self.assertEqual(applied, [(0.3, 800)])
        self.assertEqual(saved, [0.3])

    def test_existing_threshold_syncs_to_slider_without_changing_saved_value(self) -> None:
        class Variable:
            value: int | str = 0

            def set(self, value: int | str) -> None:
                self.value = value

        app = object.__new__(VoiceBridgeApp)
        app._syncing_vad_sensitivity = False
        app.settings = Settings(vad_threshold=0.72)
        app.vad_sensitivity_var = Variable()
        app.vad_threshold_display_var = Variable()

        VoiceBridgeApp._sync_vad_sensitivity_from_threshold(app, 0.72)

        self.assertEqual(app.vad_sensitivity_var.value, 23)
        self.assertEqual(app.vad_threshold_display_var.value, "感度 23%・閾値 0.720")
        self.assertEqual(app.settings.vad_threshold, 0.72)

    def test_reset_sensitivity_restores_default_threshold(self) -> None:
        class FakeRoot:
            def after(self, _delay: int, _callback: object) -> str:
                return "scheduled"

            def after_cancel(self, _call_id: str) -> None:
                pass

        class Variable:
            value: int | str = 0

            def set(self, value: int | str) -> None:
                self.value = value

        app = object.__new__(VoiceBridgeApp)
        app.root = FakeRoot()
        app._syncing_vad_sensitivity = False
        app._vad_apply_after_id = None
        app._vad_save_after_id = None
        app.settings = Settings(vad_threshold=0.73)
        app.vad_sensitivity_var = Variable()
        app.vad_threshold_display_var = Variable()

        VoiceBridgeApp._reset_vad_sensitivity(app)

        self.assertEqual(app.vad_sensitivity_var.value, 50)
        self.assertEqual(app.settings.vad_threshold, 0.5)
        self.assertEqual(app.vad_threshold_display_var.value, "感度 50%・閾値 0.500")

    def test_actual_app_scale_direction_labels_values_and_thresholds(self) -> None:
        class UiProbe(VoiceBridgeApp):
            def _setup_tray(self) -> None:
                pass

            def _start_loader(self) -> None:
                pass

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk GUI display unavailable: {exc}")
        try:
            app = UiProbe(root, ui_check=True)
            root.deiconify()
            root.update()
            scale = app.vad_sensitivity_scale
            measurements: list[tuple[int, int, float]] = []
            for sensitivity in (0, 50, 100):
                scale.set(sensitivity)
                root.update_idletasks()
                measurements.append(
                    (
                        scale.get(),
                        int(scale.coords(sensitivity)[0]),
                        app.settings.vad_threshold,
                    )
                )

            self.assertEqual([item[0] for item in measurements], [0, 50, 100])
            self.assertLess(measurements[0][1], measurements[1][1])
            self.assertLess(measurements[1][1], measurements[2][1])
            self.assertEqual([item[2] for item in measurements], [0.9, 0.5, 0.1])
            children = scale.master.winfo_children()
            labels = {
                widget.cget("text"): widget
                for widget in children
                if "text" in widget.keys()
            }
            low_label = labels["低感度 0%"]
            high_label = labels["高感度 100%"]
            self.assertLess(children.index(low_label), children.index(scale))
            self.assertLess(children.index(scale), children.index(high_label))
        finally:
            root.destroy()

    def test_settings_gui_saves_wake_word_names_and_updates_help_immediately(self) -> None:
        class UiProbe(VoiceBridgeApp):
            def _setup_tray(self) -> None:
                pass

            def _start_loader(self) -> None:
                pass

        try:
            root = tk.Tk()
        except tk.TclError as exc:
            self.skipTest(f"Tk GUI display unavailable: {exc}")
        try:
            app = UiProbe(root, ui_check=True)
            app.settings = Settings()
            saved: list[dict[str, object]] = []
            app._save_settings = lambda: saved.append(app.settings.to_dict())
            root.update()
            app._open_settings()
            settings_window = next(
                widget for widget in root.winfo_children() if isinstance(widget, tk.Toplevel)
            )

            descendants: list[tk.Widget] = []

            def collect(parent: tk.Misc) -> None:
                for child in parent.winfo_children():
                    descendants.append(child)
                    collect(child)

            collect(settings_window)
            aliases_text = next(
                widget
                for widget in descendants
                if isinstance(widget, tk.Text) and int(widget.cget("height")) == 3
            )
            save_button = next(
                widget
                for widget in descendants
                if isinstance(widget, ttk.Button) and widget.cget("text") == "保存"
            )
            primary_entry = next(
                widget
                for widget in descendants
                if isinstance(widget, ttk.Entry)
                and str(widget.grid_info().get("row")) == "7"
            )
            primary_entry.delete(0, "end")
            primary_entry.insert(0, "大和")
            aliases_text.delete("1.0", "end")
            aliases_text.insert("1.0", "ヤマト\nやまと")
            with patch("voicebridge.app_settings.messagebox.showerror") as show_error:
                save_button.invoke()
                self.assertFalse(show_error.called, show_error.call_args)

            self.assertEqual(app.settings.wake_words, ("大和", "ヤマト", "やまと"))
            self.assertIn("大和 / ヤマト / やまと", app.voice_resume_hint_var.get())
            self.assertEqual(saved[0]["wake_word_aliases"], ["ヤマト", "やまと"])
        finally:
            root.destroy()


class PasteTargetAppTests(unittest.TestCase):
    def _app(self) -> tuple[VoiceBridgeApp, list[str], list[str]]:
        app = object.__new__(VoiceBridgeApp)
        app.buffer = TranscriptBuffer()
        app.buffer.append_speech("test", "貼り付け対象")
        copied: list[str] = []
        statuses: list[str] = []
        app._copy_text = copied.append
        app._refresh_buffer = lambda: None
        app._set_status = statuses.append
        app._last_external_window = 1234
        return app, copied, statuses

    def test_gui_paste_keeps_last_external_target_after_app_activation(self) -> None:
        class Variable:
            value = ""

            def set(self, value: str) -> None:
                self.value = value

        app, _copied, _statuses = self._app()
        app._last_external_title = "Test Editor"
        app.paste_target_var = Variable()
        app._gui_paste_target = None
        with patch("voicebridge.app_recognition.foreground_window", return_value=4321):
            with patch("voicebridge.app_recognition.is_paste_target_window", return_value=False):
                app._capture_gui_paste_target()
        self.assertEqual(app._gui_paste_target, 1234)

        requested: list[tuple[str, int | None]] = []
        app._request_fenced = lambda action, target: requested.append((action, target))
        app._paste_from_gui()
        self.assertEqual(requested, [("paste", 1234)])
        self.assertIsNone(app._gui_paste_target)

    def test_invalid_target_copies_but_does_not_send_or_remove_buffer(self) -> None:
        app, copied, statuses = self._app()
        with patch("voicebridge.app_recognition.is_window_valid", return_value=False):
            with patch("voicebridge.app_recognition.send_ctrl_v") as send:
                app._transfer("paste", 7777)

        self.assertEqual(copied, ["貼り付け対象"])
        self.assertEqual(app.buffer.text, "貼り付け対象")
        self.assertIn("コピーのみ", statuses[-1])
        send.assert_not_called()

    def test_failed_foreground_restore_keeps_buffer_and_sends_no_keys(self) -> None:
        app, copied, statuses = self._app()
        with patch("voicebridge.app_recognition.top_level_window", return_value=7777):
            with patch("voicebridge.app_recognition.is_window_valid", return_value=True):
                with patch("voicebridge.app_recognition.is_current_process_window", return_value=False):
                    with patch("voicebridge.app_recognition.is_ignored_foreground_window", return_value=False):
                        with patch("voicebridge.app_recognition.restore_foreground_window", return_value=False):
                            with patch("voicebridge.app_recognition.send_ctrl_v") as send:
                                app._transfer("paste", 7777)

        self.assertEqual(copied, ["貼り付け対象"])
        self.assertEqual(app.buffer.text, "貼り付け対象")
        self.assertIn("前面に戻せなかった", statuses[-1])
        send.assert_not_called()

    def test_failed_key_injection_keeps_buffer_for_retry(self) -> None:
        app, copied, statuses = self._app()
        with patch("voicebridge.app_recognition.top_level_window", return_value=7777):
            with patch("voicebridge.app_recognition.is_window_valid", return_value=True):
                with patch("voicebridge.app_recognition.is_current_process_window", return_value=False):
                    with patch("voicebridge.app_recognition.is_ignored_foreground_window", return_value=False):
                        with patch("voicebridge.app_recognition.is_paste_target_window", return_value=True):
                            with patch("voicebridge.app_recognition.restore_foreground_window", return_value=True):
                                with patch("voicebridge.app_recognition.foreground_window", return_value=7777):
                                    with patch("voicebridge.app_recognition.send_ctrl_v", return_value=False):
                                        app._transfer("paste", 7777)

        self.assertEqual(copied, ["貼り付け対象"])
        self.assertEqual(app.buffer.text, "貼り付け対象")
        self.assertIn("キーを送信できません", statuses[-1])

    def test_successful_transfer_preserves_existing_buffer_undo_contract(self) -> None:
        app, copied, _statuses = self._app()
        with patch("voicebridge.app_recognition.top_level_window", return_value=7777):
            with patch("voicebridge.app_recognition.is_window_valid", return_value=True):
                with patch("voicebridge.app_recognition.is_current_process_window", return_value=False):
                    with patch("voicebridge.app_recognition.is_ignored_foreground_window", return_value=False):
                        with patch("voicebridge.app_recognition.is_paste_target_window", return_value=True):
                            with patch("voicebridge.app_recognition.restore_foreground_window", return_value=True):
                                with patch("voicebridge.app_recognition.foreground_window", return_value=7777):
                                    with patch("voicebridge.app_recognition.send_ctrl_v", return_value=True):
                                        app._transfer("paste", 7777)

        self.assertEqual(copied, ["貼り付け対象"])
        self.assertEqual(app.buffer.text, "")
        self.assertTrue(app.buffer.undo())
        self.assertEqual(app.buffer.text, "貼り付け対象")

    def test_real_ctrl_v_returns_to_test_tk_window_and_preserves_its_caret(self) -> None:
        if os.name != "nt":
            self.skipTest("Win32 foreground restoration is only available on Windows")

        child_source = r'''
import queue, sys, threading, tkinter as tk
root = tk.Tk()
root.title("VoiceBridge Test Paste Target")
root.geometry("360x120+80+80")
editor = tk.Text(root)
editor.pack(fill="both", expand=True)
editor.insert("1.0", "ABCD")
editor.mark_set("insert", "1.0+2c")
root.update_idletasks()
root.deiconify()
root.update()
editor.focus_force()
def paste(_event):
    editor.insert("insert", "<TEST-PASTE>")
    return "break"
editor.bind("<Control-v>", paste)
keys = []
editor.bind("<KeyPress>", lambda event: keys.append(str(event.keysym)), add="+")
commands = queue.Queue()
def reader():
    for line in sys.stdin:
        commands.put(line.strip())
threading.Thread(target=reader, daemon=True).start()
def pump():
    try:
        command = commands.get_nowait()
    except queue.Empty:
        command = ""
    if command == "READ":
        focus = str(root.focus_get())
        print("TEXT\t" + editor.get("1.0", "end-1c") + "\tFOCUS\t" + focus + "\tKEYS\t" + repr(keys), flush=True)
    elif command == "QUIT":
        root.destroy()
        return
    root.after(20, pump)
root.after(100, lambda: print("READY\t" + str(root.winfo_id()), flush=True))
root.after(20, pump)
root.mainloop()
'''
        process = subprocess.Popen(
            [sys.executable, "-c", child_source],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output: queue.Queue[str] = queue.Queue()
        reader = threading.Thread(
            target=lambda: [output.put(line.rstrip("\r\n")) for line in process.stdout or []],
            daemon=True,
        )
        reader.start()
        app_root: tk.Tk | None = None
        try:
            ready = output.get(timeout=10)
            self.assertTrue(ready.startswith("READY\t"), ready)
            target = int(ready.split("\t", 1)[1])

            class UiProbe(VoiceBridgeApp):
                def _setup_tray(self) -> None:
                    pass

                def _start_loader(self) -> None:
                    pass

            app_root = tk.Tk()
            app = UiProbe(
                app_root,
                ui_check=True,
                startup_external_window=target,
            )
            app_root.deiconify()
            app_root.lift()
            app_root.focus_force()
            self.assertEqual(app.paste_target_var.get(), "貼付先: VoiceBridge Test Paste Target")
            app_handle = top_level_window(app_root.winfo_id())
            self.assertIsNotNone(app_handle)
            ctypes.windll.user32.SetForegroundWindow(wintypes.HWND(app_handle))
            app_root.update_idletasks()
            self.assertEqual(foreground_window(), app_handle)
            app.buffer = TranscriptBuffer()
            app.buffer.append_speech("test", "貼り付け対象")
            copied: list[str] = []
            app._copy_text = copied.append

            app._transfer("paste", target)

            self.assertEqual(copied, ["貼り付け対象"])
            self.assertEqual(app.paste_target_var.get(), "貼付先: VoiceBridge Test Paste Target")
            self.assertEqual(foreground_window(), app._last_external_window)
            self.assertEqual(app.buffer.text, "", app.status_var.get())
            time.sleep(0.15)
            process.stdin.write("READ\n")
            process.stdin.flush()
            result = output.get(timeout=5)
            self.assertTrue(result.startswith("TEXT\tAB<TEST-PASTE>CD\tFOCUS\t"), result)
            self.assertEqual(app.buffer.text, "")
            self.assertTrue(app.buffer.undo())
            self.assertEqual(app.buffer.text, "貼り付け対象")
        finally:
            if app_root is not None:
                app_root.destroy()
            if process.poll() is None:
                try:
                    if process.stdin is not None:
                        process.stdin.write("QUIT\n")
                        process.stdin.flush()
                    process.wait(timeout=5)
                except (OSError, subprocess.TimeoutExpired):
                    process.terminate()
                    process.wait(timeout=5)
            reader.join(timeout=1)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()


if __name__ == "__main__":
    unittest.main()
