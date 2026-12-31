"""Device, manual-recording, VAD, meter, and diagnostics UI behavior."""

from __future__ import annotations

import time
import tkinter as tk
from typing import TYPE_CHECKING, Any

from voicebridge.core import (
    CaptureMode,
    MeterStatus,
    vad_sensitivity_from_threshold,
    vad_threshold_from_sensitivity,
)
from voicebridge.runtime import CaptureService, ManualAudioState
from voicebridge.windows import foreground_window

if TYPE_CHECKING:
    from voicebridge.app import VoiceBridgeApp


def refresh_device_list(app: "VoiceBridgeApp") -> None:
    try:
        import sounddevice as sd

        devices = sd.query_devices()
    except Exception as exc:
        app._set_status(f"入力デバイス一覧を取得できません: {exc}")
        return
    choices = {"既定のマイク": None}
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) > 0:
            label = f"{index}: {device['name']}"
            choices[label] = index
    app._device_choices = choices
    labels = list(choices)
    app.device_box.configure(values=labels)
    selected = next((label for label, index in choices.items() if index == app.settings.input_device), labels[0])
    app.device_var.set(selected)


def device_selected(app: "VoiceBridgeApp", _event: Any = None) -> None:
    app._pending_device = app._device_choices.get(app.device_var.get())


def update_meter_ui(app: "VoiceBridgeApp") -> None:
    if app._closing.is_set():
        return
    now = time.monotonic()
    reading = None
    label = "マイク未起動・— dBFS"
    if app.ui_check:
        label = "マイク未起動（UI確認モード）・— dBFS"
    elif app._meter_startup_error:
        label = f"マイクエラー: {app._meter_startup_error}・— dBFS"
    elif app.runtime is None:
        label = "モデル読込中・マイク未起動・— dBFS"
    elif app._meter_switching:
        label = "マイク切替中・— dBFS"
    elif app.runtime.capture_started and app.runtime.capture.device != app._pending_device:
        label = "選択変更未適用・— dBFS"
    else:
        reading = app.runtime.capture.ingress.meter.read()
        if reading.status is MeterStatus.STARTING:
            label = "マイク起動中・— dBFS"
        elif reading.status is MeterStatus.ACTIVE:
            if reading.dbfs is None:
                state = "入力待ち"
            elif reading.input_present:
                state = "入力あり"
            else:
                state = "無音"
            if app.state.mode is CaptureMode.PAUSED_MONITORING:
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
        and (reading.peak_dbfs is not None or now < app._meter_peak_until)
    )
    if reading and reading.status is MeterStatus.ACTIVE and reading.peak_dbfs is not None:
        app._meter_peak_percent = max(app._meter_peak_percent, reading.peak_percent)
        app._meter_peak_until = now + 0.8
    elif now >= app._meter_peak_until:
        app._meter_peak_percent = percent
    if not reading or reading.status is not MeterStatus.ACTIVE:
        app._meter_peak_percent = 0.0
        app._meter_peak_until = 0.0

    app.meter_readout_var.set(label)
    width = max(1, app.meter_canvas.winfo_width() - 2)
    height = max(2, app.meter_canvas.winfo_height() - 2)
    fill_width = width * percent / 100.0
    app.meter_canvas.coords(app._meter_bar, 1, 1, 1 + fill_width, 1 + height)
    app.meter_canvas.itemconfigure(
        app._meter_bar,
        fill="#16a34a" if percent < 85.0 else "#d97706",
    )
    if show_peak:
        peak_x = 1 + width * app._meter_peak_percent / 100.0
        app.meter_canvas.coords(app._meter_peak, peak_x, 1, peak_x, 1 + height)
        app.meter_canvas.itemconfigure(app._meter_peak, state="normal")
    else:
        app.meter_canvas.itemconfigure(app._meter_peak, state="hidden")
    app._update_diagnostics_ui()
    app._update_manual_ui()
    app.root.after(50, app._update_meter_ui)


def update_diagnostics_ui(app: "VoiceBridgeApp") -> None:
    runtime = app.runtime
    diagnostics = (
        runtime.diagnostics
        if runtime is not None and runtime.diagnostics is not None
        else runtime.capture.diagnostics if runtime is not None else None
    )
    if diagnostics is None:
        app.diag_capture_var.set("入力: 0 frames / VAD: —・待機・閾値 0.50・終了無音 800 ms")
        app.diag_queue_var.set("キュー: 確定 0 / 暫定 0・ASR 待機・完了 0")
        app.diag_result_var.set("最新認識: まだありません")
        error = app._meter_startup_error or "なし"
        app.diag_error_var.set(f"直近エラー: {error}")
        probability = 0.0
        threshold = app.settings.vad_threshold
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
        app.diag_capture_var.set(
            f"入力 {snapshot.input_frames:,} frames・VAD {vad_value} / 閾値 {snapshot.threshold:.2f}・"
            f"{stage}・区間 {snapshot.segment_ms:.1f} s"
        )
        jobs = runtime.inference.jobs
        preview_count = int(jobs.preview_pending)
        if snapshot.asr_in_progress:
            asr_state = f"ASR {snapshot.asr_kind} 推論中 {snapshot.asr_elapsed:.2f} s"
        else:
            asr_state = f"ASR 待機・直近 {snapshot.latest_asr_ms:.0f} ms"
        app.diag_queue_var.set(
            f"キュー: 確定 {jobs.confirmed_count} / 暫定 {preview_count}・"
            f"{asr_state}・完了 {snapshot.asr_completed}・失敗 {snapshot.asr_failed}"
        )
        if snapshot.latest_result:
            result_text = snapshot.latest_result.replace("\r", " ").replace("\n", " ").strip()
            if len(result_text) > 180:
                result_text = result_text[:177] + "…"
            app.diag_result_var.set(
                f"最新認識（{snapshot.latest_result_kind}）: {result_text}・"
                f"バッファ: {snapshot.buffer_outcome}"
            )
        else:
            app.diag_result_var.set(
                f"最新認識: まだありません・バッファ: {snapshot.buffer_outcome}"
            )
        app.diag_error_var.set(f"直近エラー: {snapshot.last_error or 'なし'}")

    width = max(1, app.vad_canvas.winfo_width() - 2)
    height = max(2, app.vad_canvas.winfo_height() - 2)
    app.vad_canvas.coords(
        app._vad_probability_bar,
        1,
        1,
        1 + width * min(1.0, max(0.0, probability)),
        1 + height,
    )
    threshold_x = 1 + width * min(1.0, max(0.0, threshold))
    app.vad_canvas.coords(
        app._vad_threshold_line, threshold_x, 0, threshold_x, height + 2
    )


def on_vad_sensitivity_changed(app: "VoiceBridgeApp", value: str | float) -> None:
    if app._syncing_vad_sensitivity:
        return
    sensitivity = min(100, max(0, int(round(float(value)))))
    threshold = vad_threshold_from_sensitivity(sensitivity)
    app.settings.vad_threshold = threshold
    app.vad_threshold_display_var.set(f"感度 {sensitivity}%・閾値 {threshold:.3f}")
    app._schedule_vad_sensitivity_apply()
    app._schedule_vad_settings_save()


def reset_vad_sensitivity(app: "VoiceBridgeApp") -> None:
    sensitivity = 50
    app._syncing_vad_sensitivity = True
    try:
        app.vad_sensitivity_var.set(sensitivity)
    finally:
        app._syncing_vad_sensitivity = False
    app._on_vad_sensitivity_changed(sensitivity)


def sync_vad_sensitivity_from_threshold(app: "VoiceBridgeApp", threshold: float) -> None:
    sensitivity = vad_sensitivity_from_threshold(threshold)
    app._syncing_vad_sensitivity = True
    try:
        app.vad_sensitivity_var.set(sensitivity)
    finally:
        app._syncing_vad_sensitivity = False
    app.vad_threshold_display_var.set(
        f"感度 {sensitivity}%・閾値 {threshold:.3f}"
    )


def schedule_vad_sensitivity_apply(app: "VoiceBridgeApp") -> None:
    if app._vad_apply_after_id is not None:
        try:
            app.root.after_cancel(app._vad_apply_after_id)
        except tk.TclError:
            pass
    app._vad_apply_after_id = app.root.after(80, app._apply_current_vad_settings)


def schedule_vad_settings_save(app: "VoiceBridgeApp") -> None:
    if app._vad_save_after_id is not None:
        try:
            app.root.after_cancel(app._vad_save_after_id)
        except tk.TclError:
            pass
    app._vad_save_after_id = app.root.after(600, app._persist_vad_settings)


def persist_vad_settings(app: "VoiceBridgeApp") -> None:
    app._vad_save_after_id = None
    app._save_settings()


def apply_current_vad_settings(app: "VoiceBridgeApp") -> None:
    app._vad_apply_after_id = None
    runtime = app.runtime
    if runtime is None:
        return
    if runtime.capture_started:
        runtime.capture.update_detection_settings(
            threshold=app.settings.vad_threshold,
            end_silence_ms=app.settings.end_silence_ms,
        )
    else:
        runtime.capture.diagnostics.configure_vad(
            app.settings.vad_threshold,
            app.settings.end_silence_ms,
        )


def update_manual_ui(app: "VoiceBridgeApp") -> None:
    runtime = app.runtime
    meter_status = (
        runtime.capture.ingress.meter.read().status if runtime is not None else None
    )
    capture_available = bool(
        runtime is not None
        and runtime.capture_started
        and not app.ui_check
        and meter_status is MeterStatus.ACTIVE
    )
    if runtime is None:
        app.manual_record_button.configure(text="録音", state="disabled")
        app.manual_recognize_button.configure(state="disabled")
        app.manual_discard_button.configure(state="disabled")
        app.manual_status_var.set("モデル読込後に手動録音できます。録音はメモリ内のみです。")
        return

    snapshot = runtime.capture.manual_snapshot
    if snapshot.state is ManualAudioState.RECORDING:
        elapsed = min(snapshot.seconds, snapshot.max_seconds)
        app.manual_status_var.set(
            f"手動録音中 {elapsed:05.1f}/{snapshot.max_seconds} 秒・"
            f"{snapshot.byte_count / 1024:.0f} KB・自動VADは一時停止中"
        )
        app.manual_record_button.configure(text="停止", state="normal")
    elif snapshot.state is ManualAudioState.READY:
        prefix = "上限で自動停止" if snapshot.limit_reached else "録音保持中"
        app.manual_status_var.set(
            f"{prefix} {snapshot.seconds:05.1f} 秒・{snapshot.byte_count / 1024:.0f} KB・"
            "自動VAD認識は再開中。認識または破棄を選んでください。"
        )
        app.manual_record_button.configure(text="録音", state="disabled")
    elif snapshot.state is ManualAudioState.PROCESSING:
        app.manual_status_var.set(
            f"{snapshot.detail}・{snapshot.seconds:05.1f} 秒・"
            f"{snapshot.byte_count / 1024:.0f} KB・自動VAD認識は再開中"
        )
        app.manual_record_button.configure(text="録音", state="disabled")
    else:
        if capture_available:
            status = "手動録音待機中。自動VAD認識とは独立しています。上限120秒。"
        elif runtime.capture_started and meter_status is MeterStatus.ERROR:
            status = "マイクエラーのため手動録音できません。入力ストリームを再適用してください。"
        elif app.ui_check:
            status = "UI確認モードです。手動録音とマイク入力は開始していません。"
        else:
            status = "入力ストリーム未起動のため、手動録音できません。"
        app.manual_status_var.set(status)
        app.manual_record_button.configure(text="録音", state="normal" if capture_available else "disabled")
    app.manual_recognize_button.configure(
        state=(
            "normal"
            if snapshot.state is ManualAudioState.READY and snapshot.samples > 0
            else "disabled"
        )
    )
    app.manual_discard_button.configure(
        state=(
            "normal"
            if snapshot.state in {ManualAudioState.RECORDING, ManualAudioState.READY}
            else "disabled"
        )
    )


def toggle_manual_recording(app: "VoiceBridgeApp") -> None:
    if app.runtime is None or not app.runtime.capture_started or app.ui_check:
        app._set_status("手動録音には起動中のマイクが必要です。")
        return
    capture = app.runtime.capture
    snapshot = capture.manual_snapshot
    if snapshot.state is ManualAudioState.RECORDING:
        capture.stop_manual_recording()
        app._set_status("手動録音を停止しました。『音声認識』を押すまでASRには渡しません。")
        app._update_manual_ui()
        return
    if capture.ingress.meter.read().status is not MeterStatus.ACTIVE:
        app._set_status("入力ストリームが停止中またはエラーのため、手動録音できません。")
        app._update_manual_ui()
        return
    if snapshot.state is ManualAudioState.IDLE:
        if capture.start_manual_recording():
            app._set_status(
                "手動録音中です。VADと自動区間認識を迂回しています。停止後に音声認識を押してください。"
            )
    app._update_manual_ui()


def recognize_manual_recording(app: "VoiceBridgeApp") -> None:
    if app.runtime is None:
        return
    segment = app.runtime.capture.submit_manual_recording()
    if segment is None:
        app._set_status("認識する手動録音がありません。")
        return
    app._set_status("手動録音を常駐Haas ASRへ渡しました。認識完了後に確定バッファへ追加します。")
    app._update_manual_ui()


def discard_manual_recording(app: "VoiceBridgeApp") -> None:
    if app.runtime is None:
        return
    if app.runtime.capture.discard_manual_recording():
        app.runtime.capture.diagnostics.record_buffer_outcome(
            "手動録音データのみ破棄。確定テキストは保持"
        )
        app._set_status("手動録音データを破棄しました。確定バッファの文章は保持しています。")
    app._update_manual_ui()


def apply_device(app: "VoiceBridgeApp") -> None:
    app._pending_device = app._device_choices.get(app.device_var.get())
    app.settings.input_device = app._pending_device
    app._save_settings()
    if app.runtime is not None and app.runtime.capture.manual_snapshot.state is not ManualAudioState.IDLE:
        app._set_status("手動録音を認識または破棄してからマイクを切り替えてください。")
        return
    if app.runtime is None:
        app._meter_startup_error = ""
        app._set_status("選択したマイクを保存しました。")
        if app._loader is None or not app._loader.is_alive():
            app._start_loader()
        return
    if not app.runtime.capture_started:
        if app.ui_check:
            app._set_status("選択したマイクを保存しました。通常起動時に適用します。")
        else:
            app._restart_capture(app._pending_device)
        return
    if app.runtime.capture.ingress.meter.read().status is MeterStatus.ERROR:
        app._restart_capture(app._pending_device)
        return
    app._meter_switching = True
    app.runtime.capture.request_fence("device-change")
    app._set_status("先行発話を確定してから入力マイクを切り替えます。")


def restart_capture(app: "VoiceBridgeApp", device: int | None) -> None:
    if app.runtime is None:
        return
    old = app.runtime.capture
    if old.manual_snapshot.state is not ManualAudioState.IDLE:
        app._set_status("手動録音を認識または破棄してからマイクを再起動してください。録音データは保持しています。")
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
        app.events,
        app_state=app.state,
        device=device,
        foreground_window=foreground_window,
        threshold=app.settings.vad_threshold,
        end_silence_ms=app.settings.end_silence_ms,
        diagnostics=old.diagnostics,
    )
    replacement.segmenter = old.segmenter
    replacement._next_manual_segment_id = old._next_manual_segment_id
    replacement._paused = old._paused
    app.runtime.capture = replacement
    app.runtime.capture_started = False
    app._meter_switching = True
    try:
        replacement.start()
    except Exception as exc:
        app._meter_switching = False
        app._set_status(f"マイクを開けませんでした: {exc}")
        app.mode_var.set("状態: マイクを開けません")
        app._set_tray_title("VoiceBridge - マイクエラー")
        return
    app.runtime.capture_started = True
    app._meter_switching = False
    app.settings.input_device = device
    app._set_status("入力マイクを切り替えました。")


def update_capture_ui(app: "VoiceBridgeApp") -> None:
    if app.state.mode is CaptureMode.PAUSED_MONITORING:
        app.mode_var.set("状態: 停止中・音声再開コマンドを待機（マイク監視中）")
        app.pause_button.configure(text="再開")
        app._set_tray_title("VoiceBridge - 停止中（音声再開待機）")
    elif app.state.mode is CaptureMode.ACTIVE:
        app.mode_var.set("状態: 録音中・VAD監視中")
        app.pause_button.configure(text="停止")
        app._set_tray_title("VoiceBridge - 録音中")
    else:
        app.mode_var.set("状態: 完全停止")
