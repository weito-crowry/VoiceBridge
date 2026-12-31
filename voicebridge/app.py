from __future__ import annotations

import os
import queue
import threading
import time
import tkinter as tk
import argparse
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk
from typing import Any

from voicebridge import __version__
from voicebridge.core import (
    AppState,
    CaptureMode,
    MeterStatus,
    RevisionGate,
    Settings,
    TranscriptBuffer,
    deduplicate_overlap,
    normalize_wake_word,
    parse_voice_command,
    prepare_wake_word_reading,
    validate_wake_words,
    vad_sensitivity_from_threshold,
    vad_threshold_from_sensitivity,
)
from voicebridge.runtime import (
    AudioLoss,
    BarrierReached,
    CaptureModeChanged,
    CaptureService,
    LoadedRuntime,
    ManualAudioState,
    RecognitionResult,
    RuntimeErrorEvent,
    load_runtime,
)
from voicebridge.windows import (
    HotkeyListener,
    foreground_window,
    is_current_process_window,
    is_ignored_foreground_window,
    is_paste_target_window,
    is_window_valid,
    parse_hotkey,
    restore_foreground_window,
    send_ctrl_v,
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
        outer = ttk.Frame(self.root, padding=(18, 14))
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="VoiceBridge", font=("Segoe UI", 19, "bold")).pack(anchor="w")
        ttk.Label(
            outer,
            text="ローカル音声入力 • Haas-ja-v1.5-int8 • 確定バッファはメモリ内のみ",
            foreground="#475569",
        ).pack(anchor="w", pady=(2, 10))

        self.status_var = tk.StringVar(value=self._last_status)
        self.status_label = ttk.Label(
            outer, textvariable=self.status_var, wraplength=880, justify="left", foreground="#0f4c81"
        )
        self.status_label.pack(fill="x", pady=(0, 8))

        self.mode_var = tk.StringVar(value="状態: モデル読込中")
        ttk.Label(outer, textvariable=self.mode_var, font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.voice_resume_hint_var = tk.StringVar(value=self._voice_resume_hint())
        ttk.Label(
            outer,
            textvariable=self.voice_resume_hint_var,
            foreground="#7c2d12",
            wraplength=880,
            justify="left",
        ).pack(anchor="w", pady=(3, 9))

        mic_row = ttk.Frame(outer)
        mic_row.pack(fill="x", pady=(0, 8))
        ttk.Label(mic_row, text="入力マイク:").pack(side="left")
        self.device_var = tk.StringVar(value="既定のマイク")
        self.device_box = ttk.Combobox(mic_row, textvariable=self.device_var, state="readonly", width=46)
        self.device_box.pack(side="left", padx=(7, 8))
        self.device_box.bind("<<ComboboxSelected>>", self._device_selected)
        self.apply_device_button = ttk.Button(mic_row, text="マイクを適用", command=self._apply_device)
        self.apply_device_button.pack(side="left")

        meter_row = ttk.Frame(outer)
        meter_row.pack(fill="x", pady=(0, 9))
        ttk.Label(meter_row, text="入力レベル:").pack(side="left")
        self.meter_canvas = tk.Canvas(
            meter_row,
            width=260,
            height=20,
            background="#e2e8f0",
            highlightthickness=1,
            highlightbackground="#94a3b8",
        )
        self.meter_canvas.pack(side="left", padx=(8, 10))
        self._meter_bar = self.meter_canvas.create_rectangle(
            1, 1, 1, 19, fill="#16a34a", outline=""
        )
        self._meter_peak = self.meter_canvas.create_line(
            1, 1, 1, 19, fill="#c2410c", width=2, state="hidden"
        )
        self.meter_readout_var = tk.StringVar(value="マイク未起動・— dBFS")
        ttk.Label(meter_row, textvariable=self.meter_readout_var, width=36).pack(side="left")

        sensitivity_row = ttk.Frame(outer)
        sensitivity_row.pack(fill="x", pady=(0, 7))
        ttk.Label(sensitivity_row, text="VAD 発話感度:").pack(side="left")
        ttk.Label(sensitivity_row, text="低感度 0%").pack(side="left", padx=(9, 2))
        initial_sensitivity = vad_sensitivity_from_threshold(self.settings.vad_threshold)
        self.vad_sensitivity_var = tk.IntVar(value=initial_sensitivity)
        self.vad_sensitivity_scale = tk.Scale(
            sensitivity_row,
            from_=0,
            to=100,
            orient=tk.HORIZONTAL,
            resolution=1,
            showvalue=False,
            length=270,
            variable=self.vad_sensitivity_var,
            command=self._on_vad_sensitivity_changed,
            highlightthickness=0,
        )
        self.vad_sensitivity_scale.pack(side="left")
        ttk.Label(sensitivity_row, text="高感度 100%").pack(side="left", padx=(2, 9))
        self.vad_threshold_display_var = tk.StringVar(
            value=f"感度 {initial_sensitivity}%・閾値 {self.settings.vad_threshold:.3f}"
        )
        ttk.Label(
            sensitivity_row, textvariable=self.vad_threshold_display_var, width=24
        ).pack(side="left")
        ttk.Button(
            sensitivity_row,
            text="初期値に戻す",
            command=self._reset_vad_sensitivity,
        ).pack(side="left", padx=(8, 0))
        ttk.Label(
            outer,
            text="感度はVADの発話判定用です。入力音量やマイクゲインは変更しません。変更はすぐ反映し、設定保存は操作後にまとめます。",
            foreground="#475569",
            wraplength=880,
            justify="left",
        ).pack(anchor="w", pady=(0, 7))

        manual_row = ttk.Frame(outer)
        manual_row.pack(fill="x", pady=(0, 8))
        self.manual_record_button = ttk.Button(
            manual_row, text="録音", command=self._toggle_manual_recording
        )
        self.manual_record_button.pack(side="left", padx=(0, 6))
        self.manual_recognize_button = ttk.Button(
            manual_row, text="音声認識", command=self._recognize_manual_recording
        )
        self.manual_recognize_button.pack(side="left", padx=6)
        self.manual_discard_button = ttk.Button(
            manual_row, text="録音破棄", command=self._discard_manual_recording
        )
        self.manual_discard_button.pack(side="left", padx=6)
        self.manual_status_var = tk.StringVar(value="手動録音待機中。自動VAD認識とは独立しています。")
        ttk.Label(
            manual_row,
            textvariable=self.manual_status_var,
            wraplength=650,
            justify="left",
            foreground="#475569",
        ).pack(side="left", padx=(10, 0), fill="x", expand=True)

        diagnostics_frame = ttk.LabelFrame(outer, text="リアルタイム診断（メモリ内のみ）", padding=8)
        diagnostics_frame.pack(fill="x", pady=(0, 8))
        self.diag_capture_var = tk.StringVar(value="入力: 未起動 / VAD: —")
        ttk.Label(diagnostics_frame, textvariable=self.diag_capture_var).pack(anchor="w")
        self.vad_canvas = tk.Canvas(
            diagnostics_frame,
            width=300,
            height=16,
            background="#e2e8f0",
            highlightthickness=1,
            highlightbackground="#94a3b8",
        )
        self.vad_canvas.pack(anchor="w", pady=(3, 5))
        self._vad_probability_bar = self.vad_canvas.create_rectangle(
            1, 1, 1, 15, fill="#2563eb", outline=""
        )
        self._vad_threshold_line = self.vad_canvas.create_line(
            151, 0, 151, 16, fill="#c2410c", width=2
        )
        self.diag_queue_var = tk.StringVar(value="キュー: 確定 0 / 暫定 0・ASR 待機・完了 0")
        ttk.Label(diagnostics_frame, textvariable=self.diag_queue_var).pack(anchor="w")
        self.diag_result_var = tk.StringVar(value="最新認識: まだありません")
        ttk.Label(
            diagnostics_frame,
            textvariable=self.diag_result_var,
            wraplength=950,
            justify="left",
        ).pack(anchor="w", pady=(2, 0))
        self.diag_error_var = tk.StringVar(value="直近エラー: なし")
        ttk.Label(
            diagnostics_frame,
            textvariable=self.diag_error_var,
            foreground="#9f1239",
            wraplength=950,
            justify="left",
        ).pack(anchor="w", pady=(2, 0))

        buttons = ttk.Frame(outer)
        buttons.pack(fill="x", pady=(0, 10))
        ttk.Button(buttons, text="コピー", command=lambda: self._request_fenced("copy")).pack(side="left", padx=(0, 6))
        self.paste_button = ttk.Button(
            buttons, text="貼り付け", command=self._paste_from_gui
        )
        self.paste_button.pack(side="left", padx=6)
        self.paste_button.bind(
            "<ButtonPress-1>", self._capture_gui_paste_target, add="+"
        )
        ttk.Button(buttons, text="クリア", command=lambda: self._request_fenced("clear")).pack(side="left", padx=6)
        ttk.Button(buttons, text="最後の発話を取消", command=self._undo_last_speech).pack(side="left", padx=6)
        initial_target = (
            self._last_external_title
            or (f"HWND 0x{self._last_external_window:X}" if self._last_external_window else "未選択")
        )
        self.paste_target_var = tk.StringVar(value=f"貼付先: {initial_target}")
        ttk.Label(
            buttons,
            textvariable=self.paste_target_var,
            width=34,
            anchor="w",
        ).pack(side="left", padx=(12, 3), fill="x", expand=True)
        self.pause_button = ttk.Button(buttons, text="停止", command=self._toggle_capture)
        self.pause_button.pack(side="left", padx=6)
        ttk.Button(buttons, text="設定", command=self._open_settings).pack(side="left", padx=6)
        ttk.Button(buttons, text="トレイへ", command=self.hide_to_tray).pack(side="left", padx=6)
        ttk.Button(buttons, text="完全終了", command=self.close).pack(side="right")

        ttk.Label(outer, text="確定バッファ（編集できます）", font=("Segoe UI", 10, "bold")).pack(anchor="w")
        text_frame = ttk.Frame(outer)
        text_frame.pack(fill="both", expand=True, pady=(4, 8))
        self.editor = tk.Text(
            text_frame,
            height=14,
            wrap="word",
            undo=True,
            font=("Yu Gothic UI", 12),
            padx=9,
            pady=8,
        )
        scroll = ttk.Scrollbar(text_frame, orient="vertical", command=self.editor.yview)
        self.editor.configure(yscrollcommand=scroll.set)
        self.editor.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        self.editor.bind("<<Modified>>", self._on_editor_changed)

        ttk.Label(outer, text="暫定認識（まだ確定バッファには入りません）", font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self.interim_var = tk.StringVar(value="")
        self.interim_label = ttk.Label(
            outer,
            textvariable=self.interim_var,
            wraplength=880,
            justify="left",
            foreground="#64748b",
            padding=(8, 5),
            relief="groove",
        )
        self.interim_label.pack(fill="x", pady=(3, 6))
        ttk.Label(
            outer,
            text="グローバルキー: Ctrl+Alt+C コピー / V 貼付 / X クリア / Z 取消 / M 停止・再開 / B 表示。貼付は Ctrl+V のみで Enter は送りません。",
            foreground="#475569",
            wraplength=880,
            justify="left",
        ).pack(anchor="w")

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
        segment, text = result.segment, result.text
        diagnostics = (
            self.runtime.diagnostics
            if self.runtime is not None and self.runtime.diagnostics is not None
            else self.runtime.capture.diagnostics if self.runtime is not None else None
        )
        if not self.gate.accept(segment):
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
            self._preview_segment = segment.segment_id
            self.interim_var.set(text)
            if diagnostics is not None:
                diagnostics.record_buffer_outcome(
                    "暫定結果のため音声コマンドは判定せず・確定バッファ未変更"
                )
            return

        if self._preview_segment == segment.segment_id:
            self.interim_var.set("")
            self._preview_segment = None
        if segment.manual:
            if text.strip():
                self.buffer.append_speech(segment.segment_id, text)
                self._refresh_buffer()
                if diagnostics is not None:
                    diagnostics.record_buffer_outcome(
                        f"手動認識 {len(text)} 文字を確定バッファへ追加・"
                        "手動録音は文字起こし専用のためコマンド判定なし"
                    )
                if self.runtime is not None:
                    self.runtime.capture.complete_manual_recording()
                self._set_status("手動認識結果を確定バッファに追加しました。音声コマンドは実行していません。")
            else:
                if diagnostics is not None:
                    diagnostics.record_buffer_outcome("手動ASR結果が空のため未追加・録音保持")
                if self.runtime is not None:
                    self.runtime.capture.fail_manual_recording("ASR結果が空でした")
                self._set_status("手動認識結果が空でした。録音を保持しています。")
            return
        if segment.overlap_prefix_samples and self._last_final_asr_text:
            text = deduplicate_overlap(self._last_final_asr_text, text)
        self._last_final_asr_text = result.text

        if segment.voice_only:
            if self.settings.voice_commands_enabled:
                command = parse_voice_command(
                    text,
                    allow_paste=self.settings.allow_voice_paste,
                    wake_words=getattr(self.settings, "wake_words", ("ハース",)),
                )
                if command and command.action == "resume" and command.enabled and not command.content:
                    self._request_capture_mode("resume_capture", segment.target_window)
                    if diagnostics is not None:
                        diagnostics.record_buffer_outcome(
                            f"停止中の再開コマンドを実行・バッファ未変更・"
                            f"照合用読み: {self._short_reading(command.reading)}"
                        )
                elif diagnostics is not None:
                    reason = (
                        "停止中は再開コマンドだけを受付"
                        if command is not None
                        else "登録ウェイクワード＋命令語の末尾一致なし"
                    )
                    reading = command.reading if command is not None else normalize_wake_word(text)
                    diagnostics.record_buffer_outcome(
                        f"停止中・再開せず（{reason}）・照合用読み: {self._short_reading(reading)}"
                    )
            elif diagnostics is not None:
                diagnostics.record_buffer_outcome(
                    "停止中・音声コマンド無効のため再開せず・照合用読み: "
                    f"{self._short_reading(normalize_wake_word(text))}"
                )
            return

        command = None
        if self.settings.voice_commands_enabled:
            command = parse_voice_command(
                text,
                allow_paste=self.settings.allow_voice_paste,
                wake_words=getattr(self.settings, "wake_words", ("ハース",)),
            )
        if command is None:
            if text.strip():
                self.buffer.append_speech(segment.segment_id, text)
                self._refresh_buffer()
                if diagnostics is not None:
                    if self.settings.voice_commands_enabled:
                        detail = "コマンド未実行（登録語＋命令語の末尾条件に不一致）"
                    else:
                        detail = "音声コマンド無効のため全文を追加"
                    diagnostics.record_buffer_outcome(
                        f"確定認識 {len(text)} 文字をバッファへ追加・{detail}・"
                        f"照合用読み: {self._short_reading(normalize_wake_word(text))}"
                    )
            elif diagnostics is not None:
                diagnostics.record_buffer_outcome(
                    "確定ASR結果が空のためバッファ未変更・コマンド不一致"
                )
            return
        if command.content:
            self.buffer.append_speech(segment.segment_id, command.content)
            self._refresh_buffer()
            if diagnostics is not None:
                diagnostics.record_buffer_outcome(
                    f"音声コマンド句を除いた {len(command.content)} 文字をバッファへ追加・"
                    f"照合用読み: {self._short_reading(command.reading)}"
                )
        elif diagnostics is not None:
            diagnostics.record_buffer_outcome(
                f"音声コマンド一致・文章追加なし・照合用読み: "
                f"{self._short_reading(command.reading)}"
            )
        if not command.enabled:
            if diagnostics is not None:
                diagnostics.record_buffer_outcome(
                    f"貼り付けコマンド一致・設定無効のため実行なし・照合用読み: "
                    f"{self._short_reading(command.reading)}"
                )
            self._set_status("音声貼付は設定で無効です。設定画面で許可できます。")
            return
        self._execute_action(command.action, segment.target_window, from_voice=True)

    @staticmethod
    def _short_reading(reading: str) -> str:
        reading = reading.replace("\r", " ").replace("\n", " ").strip()
        return reading if len(reading) <= 160 else reading[:157] + "…"

    def _handle_barrier(self, event: BarrierReached) -> None:
        action = event.barrier.action
        target = event.barrier.target_window
        if action in ("copy", "paste"):
            self._transfer(action, target)
        elif action == "clear":
            self.buffer.clear()
            self._refresh_buffer()
            self._set_status("確定バッファをクリアしました。Ctrl+Alt+Z で直前の状態を復元できます。")
        elif action == "undo":
            restored = self.buffer.undo()
            self._refresh_buffer()
            self._set_status("直前の変更を取り消しました。" if restored else "取り消せる変更はありません。")
        elif action == "undo_last_speech":
            self._remove_last_speech()
        elif action == "show":
            self.show_window()
        elif action == "device-change":
            self._restart_capture(self._pending_device)

    def _execute_action(self, action: str, target_window: int | None, *, from_voice: bool) -> None:
        if action == "copy":
            self._copy_current()
        elif action == "paste":
            if from_voice and not self.settings.allow_voice_paste:
                self._set_status("音声貼付は設定で無効です。")
            else:
                self._transfer("paste", target_window)
        elif action == "clear":
            self.buffer.clear()
            self._refresh_buffer()
            self._set_status("確定バッファをクリアしました。取り消し操作で復元できます。")
        elif action == "undo":
            restored = self.buffer.undo()
            self._refresh_buffer()
            self._set_status("直前の変更を取り消しました。" if restored else "取り消せる変更はありません。")
        elif action == "pause":
            self._request_capture_mode("pause_capture", target_window)
        elif action == "resume":
            self._request_capture_mode("resume_capture", target_window)
        elif action == "show":
            self.show_window()

    def _remember_external_window(self, handle: int | None) -> None:
        handle = top_level_window(handle)
        if not is_paste_target_window(handle):
            return
        self._last_external_window = handle
        title = window_title(handle)
        self._last_external_title = title or f"HWND 0x{handle:X}"
        if hasattr(self, "paste_target_var"):
            self.paste_target_var.set(f"貼付先: {self._last_external_title}")

    def _track_external_foreground(self) -> None:
        previous = self._last_external_window
        if previous is not None and not is_window_valid(previous):
            self._last_external_window = None
            self._last_external_title = None
            self.paste_target_var.set("貼付先: 未選択")
        active = foreground_window()
        if is_paste_target_window(active) and active != self._last_external_window:
            self._remember_external_window(active)

    def _capture_gui_paste_target(self, _event: Any = None) -> None:
        # Widget bindings run before ttk's class binding moves focus into this app.
        active = foreground_window()
        if is_paste_target_window(active):
            self._remember_external_window(active)
        self._gui_paste_target = self._last_external_window

    def _paste_from_gui(self) -> None:
        target = self._gui_paste_target
        self._gui_paste_target = None
        self._request_fenced("paste", target)

    def _resolve_paste_target(self, requested: int | None) -> int | None:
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
        fallback = self._last_external_window
        return fallback if is_paste_target_window(fallback) else None

    def _request_fenced(self, action: str, target_window: int | None = None) -> None:
        if action == "paste" and target_window is None:
            target_window = self._last_external_window
        if action == "toggle_capture":
            if self.runtime is None:
                self._set_status("モデル読込中です。")
                return
            if not self.runtime.capture_started:
                if self.ui_check:
                    self._set_status("UI 確認モードではマイク連携を開始していません。")
                else:
                    self._restart_capture(self._pending_device)
                return
            if self.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
                self._restart_capture(self._pending_device)
                return
            self.runtime.capture.request_fence(action, target_window)
            return
        if action not in {"copy", "paste", "clear", "undo", "undo_last_speech", "show"}:
            return
        if self.runtime is None:
            if action == "copy":
                self._copy_current()
            elif action == "undo_last_speech":
                self._remove_last_speech()
            elif action == "show":
                self.show_window()
            else:
                self._set_status("モデル読込中です。")
            return
        if not self.runtime.capture_started:
            if action == "show":
                self.show_window()
            elif not self.ui_check and action == "copy":
                self._copy_current()
            elif not self.ui_check and action == "undo_last_speech":
                self._remove_last_speech()
            elif not self.ui_check:
                self._set_status("マイクが停止中またはエラーです。選択したマイクを再適用してください。")
            else:
                self._set_status("UI 確認モードではマイク連携を開始していません。通常起動で操作できます。")
            return
        self.runtime.capture.request_fence(action, target_window)

    def _request_capture_mode(self, action: str, target_window: int | None = None) -> None:
        if self.runtime is None:
            return
        if not self.runtime.capture_started:
            if self.ui_check:
                self._set_status("UI 確認モードではマイク連携を開始していません。")
            elif action == "resume_capture":
                self._restart_capture(self._pending_device)
            else:
                self._set_status("マイクが停止中またはエラーです。マイクを再適用してください。")
            return
        if self.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
            self._restart_capture(self._pending_device)
            return
        self.runtime.capture.request_fence(action, target_window)

    def _toggle_capture(self) -> None:
        if self.runtime is None:
            self._set_status("モデル読込中です。")
            return
        if not self.runtime.capture_started:
            if self.ui_check:
                self._set_status("UI 確認モードではマイク連携を開始していません。")
            else:
                self._restart_capture(self._pending_device)
            return
        if self.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
            self._restart_capture(self._pending_device)
            return
        self.runtime.capture.request_fence("toggle_capture")

    def _transfer(self, action: str, target_window: int | None) -> None:
        text = self.buffer.text
        if not text:
            self._set_status("確定バッファは空です。")
            return
        if action == "copy":
            self._copy_text(text)
            self._set_status("確定バッファをコピーしました。バッファ内容は保持しています。")
            return

        target = self._resolve_paste_target(target_window)
        if target is None:
            self._copy_text(text)
            self._set_status("有効な外部貼付先がないため、コピーのみ行いました。バッファ内容は保持しています。")
            return
        self._copy_text(text)
        if not restore_foreground_window(target):
            self._set_status("貼付先ウィンドウを前面に戻せなかったため、コピーのみ行いました。バッファ内容は保持しています。")
            return
        if not is_paste_target_window(target) or foreground_window() != target:
            self._set_status("貼付直前に対象ウィンドウが変わったため、コピーのみ行いました。バッファ内容は保持しています。")
            return
        if not send_ctrl_v():
            self._set_status("貼付キーを送信できませんでした。バッファ内容は保持しています。")
            return
        if self.buffer.remove_transferred_prefix(text):
            self._refresh_buffer()
        self._set_status("Ctrl+V を送信しました。転送分をバッファから除きました。Ctrl+Alt+Z で復元できます。")

    def _copy_current(self) -> None:
        text = self.buffer.text
        if not text:
            self._set_status("確定バッファは空です。")
            return
        self._copy_text(text)
        self._set_status("確定バッファをコピーしました。バッファ内容は保持しています。")

    def _copy_text(self, text: str) -> None:
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        self.root.update()

    def _undo_last_speech(self) -> None:
        if self.runtime is not None and self.runtime.capture_started:
            self.runtime.capture.request_fence("undo_last_speech")
            return
        self._remove_last_speech()

    def _remove_last_speech(self) -> None:
        changed = self.buffer.undo_last_speech()
        self._refresh_buffer()
        self._set_status("最後の発話を取り消しました。" if changed else "取り消せる発話はありません。")

    def _refresh_buffer(self) -> None:
        self._text_is_updating = True
        self.editor.delete("1.0", "end")
        if self.buffer.text:
            self.editor.insert("1.0", self.buffer.text)
        self.editor.edit_modified(False)
        self._text_is_updating = False

    def _on_editor_changed(self, _event: Any = None) -> None:
        if self._text_is_updating or not self.editor.edit_modified():
            return
        self.buffer.replace_all(self.editor.get("1.0", "end-1c"))
        self.editor.edit_modified(False)

    def _refresh_device_list(self) -> None:
        try:
            import sounddevice as sd

            devices = sd.query_devices()
        except Exception as exc:
            self._set_status(f"入力デバイス一覧を取得できません: {exc}")
            return
        choices = {"既定のマイク": None}
        for index, device in enumerate(devices):
            if int(device.get("max_input_channels", 0)) > 0:
                label = f"{index}: {device['name']}"
                choices[label] = index
        self._device_choices = choices
        labels = list(choices)
        self.device_box.configure(values=labels)
        selected = next((label for label, index in choices.items() if index == self.settings.input_device), labels[0])
        self.device_var.set(selected)

    def _device_selected(self, _event: Any = None) -> None:
        self._pending_device = self._device_choices.get(self.device_var.get())

    def _update_meter_ui(self) -> None:
        if self._closing.is_set():
            return
        now = time.monotonic()
        reading = None
        label = "マイク未起動・— dBFS"
        if self.ui_check:
            label = "マイク未起動（UI確認モード）・— dBFS"
        elif self._meter_startup_error:
            label = f"マイクエラー: {self._meter_startup_error}・— dBFS"
        elif self.runtime is None:
            label = "モデル読込中・マイク未起動・— dBFS"
        elif self._meter_switching:
            label = "マイク切替中・— dBFS"
        elif self.runtime.capture_started and self.runtime.capture.device != self._pending_device:
            label = "選択変更未適用・— dBFS"
        else:
            reading = self.runtime.capture.ingress.meter.read()
            if reading.status is MeterStatus.STARTING:
                label = "マイク起動中・— dBFS"
            elif reading.status is MeterStatus.ACTIVE:
                if reading.dbfs is None:
                    state = "入力待ち"
                elif reading.input_present:
                    state = "入力あり"
                else:
                    state = "無音"
                if self.state.mode is CaptureMode.PAUSED_MONITORING:
                    state = f"停止中・監視中 / {state}"
                dbfs = reading.dbfs
                label = f"{state}・{dbfs:.1f} dBFS" if dbfs is not None else f"{state}・— dBFS"
            elif reading.status is MeterStatus.ERROR:
                label = f"マイクエラー: {reading.detail or '入力を取得できません'}・— dBFS"
            elif reading.status is MeterStatus.STOPPED:
                label = "マイク停止中・— dBFS"
            else:
                label = "マイク未起動・— dBFS"

        percent = reading.bar_percent if reading and reading.status is MeterStatus.ACTIVE else 0.0
        show_peak = bool(
            reading
            and reading.status is MeterStatus.ACTIVE
            and (reading.peak_dbfs is not None or now < self._meter_peak_until)
        )
        if reading and reading.status is MeterStatus.ACTIVE and reading.peak_dbfs is not None:
            self._meter_peak_percent = max(self._meter_peak_percent, reading.peak_percent)
            self._meter_peak_until = now + 0.8
        elif now >= self._meter_peak_until:
            self._meter_peak_percent = percent
        if not reading or reading.status is not MeterStatus.ACTIVE:
            self._meter_peak_percent = 0.0
            self._meter_peak_until = 0.0

        self.meter_readout_var.set(label)
        width = max(1, self.meter_canvas.winfo_width() - 2)
        height = max(2, self.meter_canvas.winfo_height() - 2)
        fill_width = width * percent / 100.0
        self.meter_canvas.coords(self._meter_bar, 1, 1, 1 + fill_width, 1 + height)
        self.meter_canvas.itemconfigure(
            self._meter_bar,
            fill="#16a34a" if percent < 85.0 else "#d97706",
        )
        if show_peak:
            peak_x = 1 + width * self._meter_peak_percent / 100.0
            self.meter_canvas.coords(self._meter_peak, peak_x, 1, peak_x, 1 + height)
            self.meter_canvas.itemconfigure(self._meter_peak, state="normal")
        else:
            self.meter_canvas.itemconfigure(self._meter_peak, state="hidden")
        self._update_diagnostics_ui()
        self._update_manual_ui()
        self.root.after(50, self._update_meter_ui)

    def _update_diagnostics_ui(self) -> None:
        runtime = self.runtime
        diagnostics = (
            runtime.diagnostics
            if runtime is not None and runtime.diagnostics is not None
            else runtime.capture.diagnostics if runtime is not None else None
        )
        if diagnostics is None:
            self.diag_capture_var.set("入力: 0 frames / VAD: —・待機・閾値 0.50・終了無音 800 ms")
            self.diag_queue_var.set("キュー: 確定 0 / 暫定 0・ASR 待機・完了 0")
            self.diag_result_var.set("最新認識: まだありません")
            error = self._meter_startup_error or "なし"
            self.diag_error_var.set(f"直近エラー: {error}")
            probability = 0.0
            threshold = self.settings.vad_threshold
        else:
            snapshot = diagnostics.snapshot()
            probability = snapshot.vad_probability or 0.0
            threshold = snapshot.threshold
            vad_value = (
                f"{snapshot.vad_probability:.3f}"
                if snapshot.vad_probability is not None
                else "—"
            )
            stage = snapshot.vad_state
            if stage == "発話待機":
                stage = f"発話待機 {snapshot.candidate_frames}/3"
            elif stage == "無音経過":
                stage = f"無音経過 {snapshot.silence_ms:.0f}/{snapshot.end_silence_ms} ms"
            self.diag_capture_var.set(
                f"入力 {snapshot.input_frames:,} frames・VAD {vad_value} / 閾値 {snapshot.threshold:.2f}・"
                f"{stage}・区間 {snapshot.segment_ms:.1f} s"
            )
            jobs = runtime.inference.jobs
            preview_count = int(jobs.preview_pending)
            if snapshot.asr_in_progress:
                asr_state = f"ASR {snapshot.asr_kind} 推論中 {snapshot.asr_elapsed:.2f} s"
            else:
                asr_state = f"ASR 待機・直近 {snapshot.latest_asr_ms:.0f} ms"
            self.diag_queue_var.set(
                f"キュー: 確定 {jobs.confirmed_count} / 暫定 {preview_count}・"
                f"{asr_state}・完了 {snapshot.asr_completed}・失敗 {snapshot.asr_failed}"
            )
            if snapshot.latest_result:
                result_text = snapshot.latest_result.replace("\r", " ").replace("\n", " ").strip()
                if len(result_text) > 180:
                    result_text = result_text[:177] + "…"
                self.diag_result_var.set(
                    f"最新認識（{snapshot.latest_result_kind}）: {result_text}・"
                    f"バッファ: {snapshot.buffer_outcome}"
                )
            else:
                self.diag_result_var.set(
                    f"最新認識: まだありません・バッファ: {snapshot.buffer_outcome}"
                )
            self.diag_error_var.set(f"直近エラー: {snapshot.last_error or 'なし'}")

        width = max(1, self.vad_canvas.winfo_width() - 2)
        height = max(2, self.vad_canvas.winfo_height() - 2)
        self.vad_canvas.coords(
            self._vad_probability_bar,
            1,
            1,
            1 + width * min(1.0, max(0.0, probability)),
            1 + height,
        )
        threshold_x = 1 + width * min(1.0, max(0.0, threshold))
        self.vad_canvas.coords(
            self._vad_threshold_line, threshold_x, 0, threshold_x, height + 2
        )

    def _on_vad_sensitivity_changed(self, value: str | float) -> None:
        if self._syncing_vad_sensitivity:
            return
        sensitivity = min(100, max(0, int(round(float(value)))))
        threshold = vad_threshold_from_sensitivity(sensitivity)
        self.settings.vad_threshold = threshold
        self.vad_threshold_display_var.set(f"感度 {sensitivity}%・閾値 {threshold:.3f}")
        self._schedule_vad_sensitivity_apply()
        self._schedule_vad_settings_save()

    def _reset_vad_sensitivity(self) -> None:
        sensitivity = 50
        self._syncing_vad_sensitivity = True
        try:
            self.vad_sensitivity_var.set(sensitivity)
        finally:
            self._syncing_vad_sensitivity = False
        self._on_vad_sensitivity_changed(sensitivity)

    def _sync_vad_sensitivity_from_threshold(self, threshold: float) -> None:
        sensitivity = vad_sensitivity_from_threshold(threshold)
        self._syncing_vad_sensitivity = True
        try:
            self.vad_sensitivity_var.set(sensitivity)
        finally:
            self._syncing_vad_sensitivity = False
        self.vad_threshold_display_var.set(
            f"感度 {sensitivity}%・閾値 {threshold:.3f}"
        )

    def _schedule_vad_sensitivity_apply(self) -> None:
        if self._vad_apply_after_id is not None:
            try:
                self.root.after_cancel(self._vad_apply_after_id)
            except tk.TclError:
                pass
        self._vad_apply_after_id = self.root.after(80, self._apply_current_vad_settings)

    def _schedule_vad_settings_save(self) -> None:
        if self._vad_save_after_id is not None:
            try:
                self.root.after_cancel(self._vad_save_after_id)
            except tk.TclError:
                pass
        self._vad_save_after_id = self.root.after(600, self._persist_vad_settings)

    def _persist_vad_settings(self) -> None:
        self._vad_save_after_id = None
        self._save_settings()

    def _apply_current_vad_settings(self) -> None:
        self._vad_apply_after_id = None
        runtime = self.runtime
        if runtime is None:
            return
        if runtime.capture_started:
            runtime.capture.update_detection_settings(
                threshold=self.settings.vad_threshold,
                end_silence_ms=self.settings.end_silence_ms,
            )
        else:
            runtime.capture.diagnostics.configure_vad(
                self.settings.vad_threshold,
                self.settings.end_silence_ms,
            )

    def _update_manual_ui(self) -> None:
        runtime = self.runtime
        meter_status = (
            runtime.capture.ingress.meter.read().status if runtime is not None else None
        )
        capture_available = bool(
            runtime is not None
            and runtime.capture_started
            and not self.ui_check
            and meter_status is MeterStatus.ACTIVE
        )
        if runtime is None:
            self.manual_record_button.configure(text="録音", state="disabled")
            self.manual_recognize_button.configure(state="disabled")
            self.manual_discard_button.configure(state="disabled")
            self.manual_status_var.set("モデル読込後に手動録音できます。録音はメモリ内のみです。")
            return

        snapshot = runtime.capture.manual_snapshot
        if snapshot.state is ManualAudioState.RECORDING:
            elapsed = min(snapshot.seconds, snapshot.max_seconds)
            self.manual_status_var.set(
                f"手動録音中 {elapsed:05.1f}/{snapshot.max_seconds} 秒・"
                f"{snapshot.byte_count / 1024:.0f} KB・自動VADは一時停止中"
            )
            self.manual_record_button.configure(text="停止", state="normal")
        elif snapshot.state is ManualAudioState.READY:
            prefix = "上限で自動停止" if snapshot.limit_reached else "録音保持中"
            self.manual_status_var.set(
                f"{prefix} {snapshot.seconds:05.1f} 秒・{snapshot.byte_count / 1024:.0f} KB・"
                "自動VAD認識は再開中。認識または破棄を選んでください。"
            )
            self.manual_record_button.configure(text="録音", state="disabled")
        elif snapshot.state is ManualAudioState.PROCESSING:
            self.manual_status_var.set(
                f"{snapshot.detail}・{snapshot.seconds:05.1f} 秒・"
                f"{snapshot.byte_count / 1024:.0f} KB・自動VAD認識は再開中"
            )
            self.manual_record_button.configure(text="録音", state="disabled")
        else:
            if capture_available:
                status = "手動録音待機中。自動VAD認識とは独立しています。上限120秒。"
            elif runtime.capture_started and meter_status is MeterStatus.ERROR:
                status = "マイクエラーのため手動録音できません。入力ストリームを再適用してください。"
            elif self.ui_check:
                status = "UI確認モードです。手動録音とマイク入力は開始していません。"
            else:
                status = "入力ストリーム未起動のため、手動録音できません。"
            self.manual_status_var.set(status)
            self.manual_record_button.configure(text="録音", state="normal" if capture_available else "disabled")
        self.manual_recognize_button.configure(
            state=(
                "normal"
                if snapshot.state is ManualAudioState.READY and snapshot.samples > 0
                else "disabled"
            )
        )
        self.manual_discard_button.configure(
            state=(
                "normal"
                if snapshot.state in {ManualAudioState.RECORDING, ManualAudioState.READY}
                else "disabled"
            )
        )

    def _toggle_manual_recording(self) -> None:
        if self.runtime is None or not self.runtime.capture_started or self.ui_check:
            self._set_status("手動録音には起動中のマイクが必要です。")
            return
        capture = self.runtime.capture
        snapshot = capture.manual_snapshot
        if snapshot.state is ManualAudioState.RECORDING:
            capture.stop_manual_recording()
            self._set_status("手動録音を停止しました。『音声認識』を押すまでASRには渡しません。")
            self._update_manual_ui()
            return
        if capture.ingress.meter.read().status is not MeterStatus.ACTIVE:
            self._set_status("入力ストリームが停止中またはエラーのため、手動録音できません。")
            self._update_manual_ui()
            return
        if snapshot.state is ManualAudioState.IDLE:
            if capture.start_manual_recording():
                self._set_status(
                    "手動録音中です。VADと自動区間認識を迂回しています。停止後に音声認識を押してください。"
                )
        self._update_manual_ui()

    def _recognize_manual_recording(self) -> None:
        if self.runtime is None:
            return
        segment = self.runtime.capture.submit_manual_recording()
        if segment is None:
            self._set_status("認識する手動録音がありません。")
            return
        self._set_status("手動録音を常駐Haas ASRへ渡しました。認識完了後に確定バッファへ追加します。")
        self._update_manual_ui()

    def _discard_manual_recording(self) -> None:
        if self.runtime is None:
            return
        if self.runtime.capture.discard_manual_recording():
            self.runtime.capture.diagnostics.record_buffer_outcome(
                "手動録音データのみ破棄。確定テキストは保持"
            )
            self._set_status("手動録音データを破棄しました。確定バッファの文章は保持しています。")
        self._update_manual_ui()

    def _apply_device(self) -> None:
        self._pending_device = self._device_choices.get(self.device_var.get())
        self.settings.input_device = self._pending_device
        self._save_settings()
        if self.runtime is not None and self.runtime.capture.manual_snapshot.state is not ManualAudioState.IDLE:
            self._set_status("手動録音を認識または破棄してからマイクを切り替えてください。")
            return
        if self.runtime is None:
            self._meter_startup_error = ""
            self._set_status("選択したマイクを保存しました。")
            if self._loader is None or not self._loader.is_alive():
                self._start_loader()
            return
        if not self.runtime.capture_started:
            if self.ui_check:
                self._set_status("選択したマイクを保存しました。通常起動時に適用します。")
            else:
                self._restart_capture(self._pending_device)
            return
        if self.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
            self._restart_capture(self._pending_device)
            return
        self._meter_switching = True
        self.runtime.capture.request_fence("device-change")
        self._set_status("先行発話を確定してから入力マイクを切り替えます。")

    def _restart_capture(self, device: int | None) -> None:
        if self.runtime is None:
            return
        old = self.runtime.capture
        if old.manual_snapshot.state is not ManualAudioState.IDLE:
            self._set_status("手動録音を認識または破棄してからマイクを再起動してください。録音データは保持しています。")
            return
        old.stop()
        old.vad.reset()
        pending_segment = old.segmenter.flush("capture-restart")
        if pending_segment is not None:
            old.jobs.put(pending_segment)
        old.segmenter.reset_context()
        replacement = CaptureService(
            old.vad,
            old.jobs,
            self.events,
            app_state=self.state,
            device=device,
            foreground_window=foreground_window,
            threshold=self.settings.vad_threshold,
            end_silence_ms=self.settings.end_silence_ms,
            diagnostics=old.diagnostics,
        )
        replacement.segmenter = old.segmenter
        replacement._next_manual_segment_id = old._next_manual_segment_id
        replacement._paused = old._paused
        self.runtime.capture = replacement
        self.runtime.capture_started = False
        self._meter_switching = True
        try:
            replacement.start()
        except Exception as exc:
            self._meter_switching = False
            self._set_status(f"マイクを開けませんでした: {exc}")
            self.mode_var.set("状態: マイクを開けません")
            self._set_tray_title("VoiceBridge - マイクエラー")
            return
        self.runtime.capture_started = True
        self._meter_switching = False
        self.settings.input_device = device
        self._set_status("入力マイクを切り替えました。")

    def _wake_word_display(self) -> str:
        words = getattr(self.settings, "wake_words", ("ハース",))
        return " / ".join(words) if words else "ハース"

    def _voice_resume_hint(self) -> str:
        return (
            f"一時停止中も登録ウェイクワード（{self._wake_word_display()}）と「再開」で音声再開を受けます。"
            "完全終了でマイクを解放します。"
        )

    def _refresh_wake_word_help(self) -> None:
        if hasattr(self, "voice_resume_hint_var"):
            self.voice_resume_hint_var.set(self._voice_resume_hint())

    def _open_settings(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("VoiceBridge 設定")
        window.transient(self.root)
        window.grab_set()
        frame = ttk.Frame(window, padding=14)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="グローバルホットキー（例: Ctrl+Alt+C）").grid(row=0, column=0, columnspan=2, sticky="w")
        labels = {
            "copy": "コピー",
            "paste": "貼り付け",
            "clear": "クリア",
            "undo": "取り消し / クリア復元",
            "toggle_capture": "停止 / 再開",
            "show": "ウィンドウ表示",
        }
        fields: dict[str, tk.StringVar] = {}
        for row, action in enumerate(labels, start=1):
            ttk.Label(frame, text=labels[action]).grid(row=row, column=0, sticky="w", pady=3)
            fields[action] = tk.StringVar(value=self.settings.hotkeys[action])
            ttk.Entry(frame, textvariable=fields[action], width=24).grid(row=row, column=1, sticky="ew", pady=3)

        wake_word_primary = tk.StringVar(value=self.settings.wake_word_primary)
        ttk.Label(frame, text="ウェイクワード主名称").grid(row=7, column=0, sticky="w", pady=3)
        ttk.Entry(frame, textvariable=wake_word_primary, width=32).grid(
            row=7, column=1, sticky="ew", pady=3
        )
        ttk.Label(frame, text="別名（1行に1つ）").grid(row=8, column=0, sticky="nw", pady=3)
        wake_word_aliases = tk.Text(frame, height=3, width=32, wrap="word")
        wake_word_aliases.grid(row=8, column=1, sticky="ew", pady=3)
        wake_word_aliases.insert("1.0", "\n".join(self.settings.wake_word_aliases))
        ttk.Label(
            frame,
            text=f"照合語: {self._wake_word_display()}",
            foreground="#334155",
            wraplength=520,
            justify="left",
        ).grid(row=9, column=0, columnspan=2, sticky="w", pady=(2, 0))
        ttk.Label(
            frame,
            text="NFKCとひらがな/カタカナは同一扱い。漢字は登録した表記だけに一致します。空の別名行は無視します。",
            foreground="#475569",
            wraplength=520,
            justify="left",
        ).grid(row=10, column=0, columnspan=2, sticky="w", pady=(2, 5))
        voice_commands = tk.BooleanVar(value=self.settings.voice_commands_enabled)
        allow_voice_paste = tk.BooleanVar(value=self.settings.allow_voice_paste)
        ttk.Checkbutton(frame, text="確定発話のウェイクワード音声コマンドを有効にする", variable=voice_commands).grid(
            row=11, column=0, columnspan=2, sticky="w", pady=(6, 2)
        )
        ttk.Checkbutton(frame, text="音声コマンドの貼り付けを許可する（初期値: 無効）", variable=allow_voice_paste).grid(
            row=12, column=0, columnspan=2, sticky="w", pady=2
        )
        vad_threshold = tk.StringVar(value=f"{self.settings.vad_threshold:.2f}")
        end_silence = tk.StringVar(value=str(self.settings.end_silence_ms))
        ttk.Label(frame, text="VAD 発話閾値 (0.10〜0.90)").grid(row=13, column=0, sticky="w", pady=3)
        ttk.Spinbox(
            frame, textvariable=vad_threshold, from_=0.1, to=0.9, increment=0.05, width=10
        ).grid(row=13, column=1, sticky="w", pady=3)
        ttk.Label(frame, text="終了無音時間 (160〜3000 ms)").grid(row=14, column=0, sticky="w", pady=3)
        ttk.Spinbox(
            frame, textvariable=end_silence, from_=160, to=3000, increment=32, width=10
        ).grid(row=14, column=1, sticky="w", pady=3)
        ttk.Label(
            frame,
            text="録音・文章は保存されません。変更したVAD設定は次の音声フレームから適用します。",
            foreground="#475569",
        ).grid(row=15, column=0, columnspan=2, sticky="w", pady=(6, 10))

        def save() -> None:
            hotkeys = {action: value.get().strip() for action, value in fields.items()}
            try:
                for shortcut in hotkeys.values():
                    parse_hotkey(shortcut)
                alias_values = [
                    line.strip()
                    for line in wake_word_aliases.get("1.0", "end-1c").splitlines()
                    if line.strip()
                ]
                primary_value, aliases_value = validate_wake_words(
                    wake_word_primary.get(), alias_values
                )
                threshold_value = float(vad_threshold.get())
                silence_value = int(end_silence.get())
                if not 0.1 <= threshold_value <= 0.9:
                    raise ValueError("VAD 閾値は 0.10〜0.90 で指定してください")
                if not 160 <= silence_value <= 3000:
                    raise ValueError("終了無音時間は 160〜3000 ms で指定してください")
            except ValueError as exc:
                messagebox.showerror("設定エラー", str(exc), parent=window)
                return
            self.settings.hotkeys = hotkeys
            self.settings.voice_commands_enabled = voice_commands.get()
            self.settings.allow_voice_paste = allow_voice_paste.get()
            self.settings.wake_word_primary = primary_value
            self.settings.wake_word_aliases = aliases_value
            self.settings.vad_threshold = threshold_value
            self.settings.end_silence_ms = silence_value
            self._refresh_wake_word_help()
            self._sync_vad_sensitivity_from_threshold(threshold_value)
            if self.runtime is not None:
                if self.runtime.capture_started:
                    self.runtime.capture.update_detection_settings(
                        threshold=threshold_value,
                        end_silence_ms=silence_value,
                    )
                else:
                    self.runtime.capture.diagnostics.configure_vad(
                        threshold_value, silence_value
                    )
            self._save_settings()
            self._start_hotkeys()
            self._set_status("設定を保存しました。")
            window.destroy()

        row = ttk.Frame(frame)
        row.grid(row=16, column=0, columnspan=2, sticky="e")
        ttk.Button(row, text="保存", command=save).pack(side="left", padx=4)
        ttk.Button(row, text="閉じる", command=window.destroy).pack(side="left", padx=4)
        window.resizable(False, False)

    def _save_settings(self) -> None:
        if self._vad_save_after_id is not None:
            try:
                self.root.after_cancel(self._vad_save_after_id)
            except tk.TclError:
                pass
            self._vad_save_after_id = None
        try:
            self.settings.save(self.settings_path)
        except OSError as exc:
            self._set_status(f"設定ファイルを保存できません: {exc}")

    def _update_capture_ui(self) -> None:
        if self.state.mode is CaptureMode.PAUSED_MONITORING:
            self.mode_var.set("状態: 停止中・音声再開コマンドを待機（マイク監視中）")
            self.pause_button.configure(text="再開")
            self._set_tray_title("VoiceBridge - 停止中（音声再開待機）")
        elif self.state.mode is CaptureMode.ACTIVE:
            self.mode_var.set("状態: 録音中・VAD監視中")
            self.pause_button.configure(text="停止")
            self._set_tray_title("VoiceBridge - 録音中")
        else:
            self.mode_var.set("状態: 完全停止")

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
