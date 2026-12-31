"""Settings dialog construction and persistence for VoiceBridgeApp."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

from voicebridge.core import validate_wake_words
from voicebridge.windows import parse_hotkey

if TYPE_CHECKING:
    from voicebridge.app import VoiceBridgeApp


def wake_word_display(app: "VoiceBridgeApp") -> str:
    words = getattr(app.settings, "wake_words", ("ハース",))
    return " / ".join(words) if words else "ハース"


def voice_resume_hint(app: "VoiceBridgeApp") -> str:
    return (
        f"一時停止中も登録ウェイクワード（{app._wake_word_display()}）と「再開」で音声再開を受けます。"
        "完全終了でマイクを解放します。"
    )


def refresh_wake_word_help(app: "VoiceBridgeApp") -> None:
    if hasattr(app, "voice_resume_hint_var"):
        app.voice_resume_hint_var.set(app._voice_resume_hint())


def open_settings(app: "VoiceBridgeApp") -> None:
    window = tk.Toplevel(app.root)
    window.title("VoiceBridge 設定")
    window.transient(app.root)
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
        fields[action] = tk.StringVar(value=app.settings.hotkeys[action])
        ttk.Entry(frame, textvariable=fields[action], width=24).grid(row=row, column=1, sticky="ew", pady=3)

    wake_word_primary = tk.StringVar(value=app.settings.wake_word_primary)
    ttk.Label(frame, text="ウェイクワード主名称").grid(row=7, column=0, sticky="w", pady=3)
    ttk.Entry(frame, textvariable=wake_word_primary, width=32).grid(
        row=7, column=1, sticky="ew", pady=3
    )
    ttk.Label(frame, text="別名（1行に1つ）").grid(row=8, column=0, sticky="nw", pady=3)
    wake_word_aliases = tk.Text(frame, height=3, width=32, wrap="word")
    wake_word_aliases.grid(row=8, column=1, sticky="ew", pady=3)
    wake_word_aliases.insert("1.0", "\n".join(app.settings.wake_word_aliases))
    ttk.Label(
        frame,
        text=f"照合語: {app._wake_word_display()}",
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
    voice_commands = tk.BooleanVar(value=app.settings.voice_commands_enabled)
    allow_voice_paste = tk.BooleanVar(value=app.settings.allow_voice_paste)
    ttk.Checkbutton(frame, text="確定発話のウェイクワード音声コマンドを有効にする", variable=voice_commands).grid(
        row=11, column=0, columnspan=2, sticky="w", pady=(6, 2)
    )
    ttk.Checkbutton(frame, text="音声コマンドの貼り付けを許可する（初期値: 無効）", variable=allow_voice_paste).grid(
        row=12, column=0, columnspan=2, sticky="w", pady=2
    )
    vad_threshold = tk.StringVar(value=f"{app.settings.vad_threshold:.2f}")
    end_silence = tk.StringVar(value=str(app.settings.end_silence_ms))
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
        app.settings.hotkeys = hotkeys
        app.settings.voice_commands_enabled = voice_commands.get()
        app.settings.allow_voice_paste = allow_voice_paste.get()
        app.settings.wake_word_primary = primary_value
        app.settings.wake_word_aliases = aliases_value
        app.settings.vad_threshold = threshold_value
        app.settings.end_silence_ms = silence_value
        app._refresh_wake_word_help()
        app._sync_vad_sensitivity_from_threshold(threshold_value)
        if app.runtime is not None:
            if app.runtime.capture_started:
                app.runtime.capture.update_detection_settings(
                    threshold=threshold_value,
                    end_silence_ms=silence_value,
                )
            else:
                app.runtime.capture.diagnostics.configure_vad(
                    threshold_value, silence_value
                )
        app._save_settings()
        app._start_hotkeys()
        app._set_status("設定を保存しました。")
        window.destroy()

    row = ttk.Frame(frame)
    row.grid(row=16, column=0, columnspan=2, sticky="e")
    ttk.Button(row, text="保存", command=save).pack(side="left", padx=4)
    ttk.Button(row, text="閉じる", command=window.destroy).pack(side="left", padx=4)
    window.resizable(False, False)


def save_settings(app: "VoiceBridgeApp") -> None:
    if app._vad_save_after_id is not None:
        try:
            app.root.after_cancel(app._vad_save_after_id)
        except tk.TclError:
            pass
        app._vad_save_after_id = None
    try:
        app.settings.save(app.settings_path)
    except OSError as exc:
        app._set_status(f"設定ファイルを保存できません: {exc}")
