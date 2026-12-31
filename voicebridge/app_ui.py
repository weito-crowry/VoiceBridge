"""Tk widget construction for the main VoiceBridge window.

VoiceBridgeApp owns long-lived settings and widgets; this module builds their
view without keeping a second copy of application state.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from voicebridge.core import vad_sensitivity_from_threshold

if TYPE_CHECKING:
    from voicebridge.app import VoiceBridgeApp


def build_ui(app: "VoiceBridgeApp") -> None:
    outer = ttk.Frame(app.root, padding=(18, 14))
    outer.pack(fill="both", expand=True)
    ttk.Label(outer, text="VoiceBridge", font=("Segoe UI", 19, "bold")).pack(anchor="w")
    ttk.Label(
        outer,
        text="ローカル音声入力 • Haas-ja-v1.5-int8 • 確定バッファはメモリ内のみ",
        foreground="#475569",
    ).pack(anchor="w", pady=(2, 10))

    app.status_var = tk.StringVar(value=app._last_status)
    app.status_label = ttk.Label(
        outer, textvariable=app.status_var, wraplength=880, justify="left", foreground="#0f4c81"
    )
    app.status_label.pack(fill="x", pady=(0, 8))

    app.mode_var = tk.StringVar(value="状態: モデル読込中")
    ttk.Label(outer, textvariable=app.mode_var, font=("Segoe UI", 10, "bold")).pack(anchor="w")
    app.voice_resume_hint_var = tk.StringVar(value=app._voice_resume_hint())
    ttk.Label(
        outer,
        textvariable=app.voice_resume_hint_var,
        foreground="#7c2d12",
        wraplength=880,
        justify="left",
    ).pack(anchor="w", pady=(3, 9))

    mic_row = ttk.Frame(outer)
    mic_row.pack(fill="x", pady=(0, 8))
    ttk.Label(mic_row, text="入力マイク:").pack(side="left")
    app.device_var = tk.StringVar(value="既定のマイク")
    app.device_box = ttk.Combobox(mic_row, textvariable=app.device_var, state="readonly", width=46)
    app.device_box.pack(side="left", padx=(7, 8))
    app.device_box.bind("<<ComboboxSelected>>", app._device_selected)
    app.apply_device_button = ttk.Button(mic_row, text="マイクを適用", command=app._apply_device)
    app.apply_device_button.pack(side="left")

    meter_row = ttk.Frame(outer)
    meter_row.pack(fill="x", pady=(0, 9))
    ttk.Label(meter_row, text="入力レベル:").pack(side="left")
    app.meter_canvas = tk.Canvas(
        meter_row,
        width=260,
        height=20,
        background="#e2e8f0",
        highlightthickness=1,
        highlightbackground="#94a3b8",
    )
    app.meter_canvas.pack(side="left", padx=(8, 10))
    app._meter_bar = app.meter_canvas.create_rectangle(
        1, 1, 1, 19, fill="#16a34a", outline=""
    )
    app._meter_peak = app.meter_canvas.create_line(
        1, 1, 1, 19, fill="#c2410c", width=2, state="hidden"
    )
    app.meter_readout_var = tk.StringVar(value="マイク未起動・— dBFS")
    ttk.Label(meter_row, textvariable=app.meter_readout_var, width=36).pack(side="left")

    sensitivity_row = ttk.Frame(outer)
    sensitivity_row.pack(fill="x", pady=(0, 7))
    ttk.Label(sensitivity_row, text="VAD 発話感度:").pack(side="left")
    ttk.Label(sensitivity_row, text="低感度 0%").pack(side="left", padx=(9, 2))
    initial_sensitivity = vad_sensitivity_from_threshold(app.settings.vad_threshold)
    app.vad_sensitivity_var = tk.IntVar(value=initial_sensitivity)
    app.vad_sensitivity_scale = tk.Scale(
        sensitivity_row,
        from_=0,
        to=100,
        orient=tk.HORIZONTAL,
        resolution=1,
        showvalue=False,
        length=270,
        variable=app.vad_sensitivity_var,
        command=app._on_vad_sensitivity_changed,
        highlightthickness=0,
    )
    app.vad_sensitivity_scale.pack(side="left")
    ttk.Label(sensitivity_row, text="高感度 100%").pack(side="left", padx=(2, 9))
    app.vad_threshold_display_var = tk.StringVar(
        value=f"感度 {initial_sensitivity}%・閾値 {app.settings.vad_threshold:.3f}"
    )
    ttk.Label(
        sensitivity_row, textvariable=app.vad_threshold_display_var, width=24
    ).pack(side="left")
    ttk.Button(
        sensitivity_row,
        text="初期値に戻す",
        command=app._reset_vad_sensitivity,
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
    app.manual_record_button = ttk.Button(
        manual_row, text="録音", command=app._toggle_manual_recording
    )
    app.manual_record_button.pack(side="left", padx=(0, 6))
    app.manual_recognize_button = ttk.Button(
        manual_row, text="音声認識", command=app._recognize_manual_recording
    )
    app.manual_recognize_button.pack(side="left", padx=6)
    app.manual_discard_button = ttk.Button(
        manual_row, text="録音破棄", command=app._discard_manual_recording
    )
    app.manual_discard_button.pack(side="left", padx=6)
    app.manual_status_var = tk.StringVar(value="手動録音待機中。自動VAD認識とは独立しています。")
    ttk.Label(
        manual_row,
        textvariable=app.manual_status_var,
        wraplength=650,
        justify="left",
        foreground="#475569",
    ).pack(side="left", padx=(10, 0), fill="x", expand=True)

    diagnostics_frame = ttk.LabelFrame(outer, text="リアルタイム診断（メモリ内のみ）", padding=8)
    diagnostics_frame.pack(fill="x", pady=(0, 8))
    app.diag_capture_var = tk.StringVar(value="入力: 未起動 / VAD: —")
    ttk.Label(diagnostics_frame, textvariable=app.diag_capture_var).pack(anchor="w")
    app.vad_canvas = tk.Canvas(
        diagnostics_frame,
        width=300,
        height=16,
        background="#e2e8f0",
        highlightthickness=1,
        highlightbackground="#94a3b8",
    )
    app.vad_canvas.pack(anchor="w", pady=(3, 5))
    app._vad_probability_bar = app.vad_canvas.create_rectangle(
        1, 1, 1, 15, fill="#2563eb", outline=""
    )
    app._vad_threshold_line = app.vad_canvas.create_line(
        151, 0, 151, 16, fill="#c2410c", width=2
    )
    app.diag_queue_var = tk.StringVar(value="キュー: 確定 0 / 暫定 0・ASR 待機・完了 0")
    ttk.Label(diagnostics_frame, textvariable=app.diag_queue_var).pack(anchor="w")
    app.diag_result_var = tk.StringVar(value="最新認識: まだありません")
    ttk.Label(
        diagnostics_frame,
        textvariable=app.diag_result_var,
        wraplength=950,
        justify="left",
    ).pack(anchor="w", pady=(2, 0))
    app.diag_error_var = tk.StringVar(value="直近エラー: なし")
    ttk.Label(
        diagnostics_frame,
        textvariable=app.diag_error_var,
        foreground="#9f1239",
        wraplength=950,
        justify="left",
    ).pack(anchor="w", pady=(2, 0))

    buttons = ttk.Frame(outer)
    buttons.pack(fill="x", pady=(0, 10))
    ttk.Button(buttons, text="コピー", command=lambda: app._request_fenced("copy")).pack(side="left", padx=(0, 6))
    app.paste_button = ttk.Button(
        buttons, text="貼り付け", command=app._paste_from_gui
    )
    app.paste_button.pack(side="left", padx=6)
    app.paste_button.bind(
        "<ButtonPress-1>", app._capture_gui_paste_target, add="+"
    )
    ttk.Button(buttons, text="クリア", command=lambda: app._request_fenced("clear")).pack(side="left", padx=6)
    ttk.Button(buttons, text="最後の発話を取消", command=app._undo_last_speech).pack(side="left", padx=6)
    initial_target = (
        app._last_external_title
        or (f"HWND 0x{app._last_external_window:X}" if app._last_external_window else "未選択")
    )
    app.paste_target_var = tk.StringVar(value=f"貼付先: {initial_target}")
    ttk.Label(
        buttons,
        textvariable=app.paste_target_var,
        width=34,
        anchor="w",
    ).pack(side="left", padx=(12, 3), fill="x", expand=True)
    app.pause_button = ttk.Button(buttons, text="停止", command=app._toggle_capture)
    app.pause_button.pack(side="left", padx=6)
    ttk.Button(buttons, text="設定", command=app._open_settings).pack(side="left", padx=6)
    ttk.Button(buttons, text="トレイへ", command=app.hide_to_tray).pack(side="left", padx=6)
    ttk.Button(buttons, text="完全終了", command=app.close).pack(side="right")

    ttk.Label(outer, text="確定バッファ（編集できます）", font=("Segoe UI", 10, "bold")).pack(anchor="w")
    text_frame = ttk.Frame(outer)
    text_frame.pack(fill="both", expand=True, pady=(4, 8))
    app.editor = tk.Text(
        text_frame,
        height=14,
        wrap="word",
        undo=True,
        font=("Yu Gothic UI", 12),
        padx=9,
        pady=8,
    )
    scroll = ttk.Scrollbar(text_frame, orient="vertical", command=app.editor.yview)
    app.editor.configure(yscrollcommand=scroll.set)
    app.editor.pack(side="left", fill="both", expand=True)
    scroll.pack(side="right", fill="y")
    app.editor.bind("<<Modified>>", app._on_editor_changed)

    ttk.Label(outer, text="暫定認識（まだ確定バッファには入りません）", font=("Segoe UI", 9, "bold")).pack(anchor="w")
    app.interim_var = tk.StringVar(value="")
    app.interim_label = ttk.Label(
        outer,
        textvariable=app.interim_var,
        wraplength=880,
        justify="left",
        foreground="#64748b",
        padding=(8, 5),
        relief="groove",
    )
    app.interim_label.pack(fill="x", pady=(3, 6))
    ttk.Label(
        outer,
        text="グローバルキー: Ctrl+Alt+C コピー / V 貼付 / X クリア / Z 取消 / M 停止・再開 / B 表示。貼付は Ctrl+V のみで Enter は送りません。",
        foreground="#475569",
        wraplength=880,
        justify="left",
    ).pack(anchor="w")
