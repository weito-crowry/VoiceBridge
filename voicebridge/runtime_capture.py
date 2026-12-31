from __future__ import annotations

import contextlib
import queue
import threading
from collections import deque
from typing import Any, Callable

import numpy as np

from voicebridge.core import (
    AudioLevelMeter,
    AppState,
    InferenceQueue,
    MeterStatus,
    QueueBarrier,
    Segment,
    Segmenter,
)
from voicebridge.runtime_diagnostics import RuntimeDiagnostics
from voicebridge.runtime_events import (
    AudioLoss,
    CaptureBlock,
    CaptureModeChanged,
    FenceRequest,
    RuntimeErrorEvent,
)
from voicebridge.runtime_recording import ManualRecordingBuffer, ManualRecordingSnapshot
from voicebridge.runtime_vad import SileroVad

class AudioIngress:
    """Nonblocking PortAudio callback queue with sample offsets and explicit loss counts."""

    def __init__(
        self,
        *,
        max_blocks: int = 128,
        diagnostics: RuntimeDiagnostics | None = None,
    ) -> None:
        self.blocks: queue.Queue[CaptureBlock] = queue.Queue(maxsize=max_blocks)
        self.meter = AudioLevelMeter()
        self.manual = ManualRecordingBuffer()
        self.diagnostics = diagnostics or RuntimeDiagnostics()
        self._lock = threading.Lock()
        self._sample_cursor = 0
        self._accepted_end = 0
        self.dropped_blocks = 0
        self.dropped_samples = 0
        self.device_overflows = 0
        self._pending_discontinuity = False

    @property
    def accepted_end(self) -> int:
        with self._lock:
            return self._accepted_end

    def callback(self, indata: np.ndarray, frames: int, _time_info: Any, status: Any) -> None:
        samples = np.asarray(indata, dtype=np.float32).reshape(-1).copy()
        manual_samples = self.manual.append_from_callback(samples)
        with self._lock:
            start = self._sample_cursor
            self._sample_cursor += samples.size
            device_overflow = bool(getattr(status, "input_overflow", False))
            if device_overflow:
                self.device_overflows += 1
                self._pending_discontinuity = True
            try:
                self.blocks.put_nowait(
                    CaptureBlock(start, samples, self._pending_discontinuity, manual_samples)
                )
            except queue.Full:
                self.dropped_blocks += 1
                self.dropped_samples += max(samples.size, int(frames))
                self._pending_discontinuity = True
            else:
                self._accepted_end = start + samples.size
                self._pending_discontinuity = False
        # Level calculation is a tiny RMS reduction over this existing callback block.
        # It neither opens another stream nor waits on the VAD/ASR workers.
        self.meter.update(samples)
        self.diagnostics.record_input(frames)

    def get(self, timeout: float) -> CaptureBlock | None:
        try:
            return self.blocks.get(timeout=timeout)
        except queue.Empty:
            return None

class CaptureService:
    """Audio callback, stateful VAD, segmentation, and ASR queue coordination."""

    def __init__(
        self,
        vad: SileroVad,
        jobs: InferenceQueue,
        events: queue.Queue[Any],
        *,
        app_state: AppState,
        device: int | None,
        foreground_window: Callable[[], int | None] | None = None,
        max_audio_blocks: int = 128,
        threshold: float = Segmenter.THRESHOLD,
        end_silence_ms: int = 800,
        diagnostics: RuntimeDiagnostics | None = None,
    ) -> None:
        self.vad = vad
        self.jobs = jobs
        self.events = events
        self.app_state = app_state
        self.device = device
        self.foreground_window = foreground_window or (lambda: None)
        self.diagnostics = diagnostics or RuntimeDiagnostics(
            threshold=threshold, end_silence_ms=end_silence_ms
        )
        self.diagnostics.configure_vad(threshold, end_silence_ms)
        self.ingress = AudioIngress(max_blocks=max_audio_blocks, diagnostics=self.diagnostics)
        self.segmenter = Segmenter(threshold=threshold, end_silence_ms=end_silence_ms)
        self._fence_queue: queue.SimpleQueue[FenceRequest] = queue.SimpleQueue()
        self._pending_fences: deque[FenceRequest] = deque()
        self._next_token = 1
        self._paused = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: Any = None
        self._expected_raw_end: int | None = None
        self._carry = np.zeros(0, dtype=np.float32)
        self._carry_start = 0
        self._observed_drops = (0, 0)
        self._settings_queue: queue.SimpleQueue[tuple[float, int]] = queue.SimpleQueue()
        self._manual_vad_suppressed = False
        self._next_manual_segment_id = -1

    @property
    def manual_snapshot(self) -> ManualRecordingSnapshot:
        return self.ingress.manual.snapshot()

    def start_manual_recording(self) -> bool:
        if self.ingress.meter.read().status is not MeterStatus.ACTIVE:
            return False
        started = self.ingress.manual.start()
        if started:
            self.diagnostics.record_manual_capture()
        return started

    def stop_manual_recording(self) -> bool:
        stopped = self.ingress.manual.stop()
        if stopped:
            self.diagnostics.record_manual_capture(active=False)
        return stopped

    def discard_manual_recording(self) -> bool:
        discarded = self.ingress.manual.discard()
        if discarded:
            self.diagnostics.record_manual_capture(active=False)
        return discarded

    def submit_manual_recording(self) -> Segment | None:
        audio = self.ingress.manual.take_audio()
        if audio is None:
            return None
        segment = Segment(
            self._next_manual_segment_id,
            1,
            audio,
            0,
            int(audio.size),
            final=True,
            reason="manual-recording",
            manual=True,
        )
        self._next_manual_segment_id -= 1
        self.jobs.put(segment)
        return segment

    def complete_manual_recording(self) -> None:
        self.ingress.manual.complete()

    def fail_manual_recording(self, detail: str) -> None:
        self.ingress.manual.fail(detail)

    def update_detection_settings(self, *, threshold: float, end_silence_ms: int) -> None:
        self._settings_queue.put((threshold, end_silence_ms))

    def _apply_detection_settings(self) -> None:
        latest: tuple[float, int] | None = None
        while True:
            try:
                latest = self._settings_queue.get_nowait()
            except queue.Empty:
                break
        if latest is None:
            return
        threshold, end_silence_ms = latest
        self.segmenter.set_detection_settings(
            threshold=threshold, end_silence_ms=end_silence_ms
        )
        self.diagnostics.configure_vad(threshold, end_silence_ms)

    def start(self) -> None:
        self.ingress.meter.set_status(MeterStatus.STARTING)
        try:
            import sounddevice as sd

            self._thread = threading.Thread(target=self._run, name="Haas VAD", daemon=True)
            self._thread.start()
            self._stream = sd.InputStream(
                device=self.device,
                samplerate=Segmenter.SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=Segmenter.FRAME_SAMPLES,
                callback=self.ingress.callback,
            )
            self._stream.start()
            self.ingress.meter.set_status(MeterStatus.ACTIVE)
        except Exception as exc:
            self._stop.set()
            if self._stream is not None:
                with contextlib.suppress(Exception):
                    self._stream.stop()
                with contextlib.suppress(Exception):
                    self._stream.close()
            if self._thread is not None and self._thread.is_alive():
                self._thread.join(1.0)
            self._thread = None
            self._stream = None
            self.ingress.meter.set_status(
                MeterStatus.ERROR, f"マイクを開始できませんでした: {exc}"
            )
            raise

    def request_fence(self, action: str, target_window: int | None = None) -> int:
        token = self._next_token
        self._next_token += 1
        self._fence_queue.put(
            FenceRequest(token, self.ingress.accepted_end, action, target_window)
        )
        return token

    def _queue_segment(self, segment: Segment | None) -> None:
        if segment is not None:
            self.jobs.put(segment)

    def _check_loss(self) -> None:
        counts = (self.ingress.dropped_blocks, self.ingress.device_overflows)
        if counts != self._observed_drops:
            self.events.put(
                AudioLoss(
                    self.ingress.dropped_blocks,
                    self.ingress.dropped_samples,
                    "音声入力キューまたは録音デバイスで入力欠落を検出しました。欠落位置で発話を分割します。",
                )
            )
            self._observed_drops = counts

    def _process_block(self, block: CaptureBlock) -> None:
        self._apply_detection_settings()
        has_gap = self._expected_raw_end is not None and block.start_sample != self._expected_raw_end
        if block.discontinuity or has_gap:
            previous_end = self._expected_raw_end or block.start_sample
            lost = max(0, block.start_sample - previous_end)
            self._queue_segment(self.segmenter.flush("audio-gap"))
            self.segmenter.reset_context()
            self.vad.reset()
            self._carry = np.zeros(0, dtype=np.float32)
            self.events.put(
                AudioLoss(
                    self.ingress.dropped_blocks,
                    max(lost, self.ingress.dropped_samples),
                    f"録音データの欠落を検出しました（約 {lost} samples）。直前の発話を確定して分割しました。",
                )
            )
        self._expected_raw_end = block.start_sample + block.samples.size
        manual_samples = min(block.manual_samples, block.samples.size)
        if manual_samples:
            if not self._manual_vad_suppressed:
                self._queue_segment(self.segmenter.flush("manual-recording-start"))
                self.segmenter.reset_context()
                self.vad.reset()
                self._carry = np.zeros(0, dtype=np.float32)
                self._manual_vad_suppressed = True
            self.diagnostics.record_manual_capture()
            if manual_samples == block.samples.size:
                self._carry = np.zeros(0, dtype=np.float32)
                self._carry_start = block.start_sample + block.samples.size
                return
            block = CaptureBlock(
                block.start_sample + manual_samples,
                block.samples[manual_samples:],
                False,
                0,
            )
            self.vad.reset()
            self._carry = np.zeros(0, dtype=np.float32)
            self._manual_vad_suppressed = False
        elif self._manual_vad_suppressed:
            self.vad.reset()
            self.segmenter.reset_context()
            self._carry = np.zeros(0, dtype=np.float32)
            self._manual_vad_suppressed = False
        if self._carry.size:
            if self._carry_start + self._carry.size != block.start_sample:
                self._carry = np.zeros(0, dtype=np.float32)
            else:
                block = CaptureBlock(self._carry_start, np.concatenate((self._carry, block.samples)))
        self._carry_start = block.start_sample
        data = block.samples
        while data.size >= Segmenter.FRAME_SAMPLES:
            frame = data[: Segmenter.FRAME_SAMPLES]
            data = data[Segmenter.FRAME_SAMPLES :]
            try:
                probability = self.vad.probability(frame)
            except Exception as exc:
                detail = f"Silero VAD エラー: {exc}"
                self.diagnostics.set_error(detail)
                self.events.put(RuntimeErrorEvent(detail))
                self._stop.set()
                return
            target = self.foreground_window()
            segments = self.segmenter.feed(
                frame,
                probability,
                voice_only=self._paused,
                target_window=target,
            )
            self.diagnostics.record_vad(probability, self.segmenter)
            for item in segments:
                self.jobs.put(item)
        self._carry = data.copy()
        self._carry_start = block.start_sample + block.samples.size - data.size

    def _drain_fences(self) -> None:
        while True:
            try:
                self._pending_fences.append(self._fence_queue.get_nowait())
            except queue.Empty:
                break
        while self._pending_fences and self._pending_fences[0].target_sample <= (
            self._expected_raw_end or 0
        ):
            request = self._pending_fences.popleft()
            self._queue_segment(self.segmenter.flush(f"hotkey-{request.action}"))
            if request.action == "toggle_capture":
                self._paused = not self._paused
                self.events.put(CaptureModeChanged(self._paused, "ホットキー"))
            elif request.action == "resume_capture":
                self._paused = False
                self.events.put(CaptureModeChanged(False, "再開"))
            elif request.action == "pause_capture":
                self._paused = True
                self.events.put(CaptureModeChanged(True, "停止"))
            self.jobs.put_barrier(
                QueueBarrier(request.token, request.action, request.target_window)
            )

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                block = self.ingress.get(0.03)
                if block is not None:
                    self._process_block(block)
                self._check_loss()
                self._drain_fences()
        except Exception as exc:
            detail = f"録音処理スレッドエラー: {exc}"
            self.diagnostics.set_error(detail)
            self.ingress.meter.set_status(MeterStatus.ERROR, detail)
            self.events.put(RuntimeErrorEvent(detail))

    def stop(self, *, join_timeout: float = 2.0) -> None:
        self._stop.set()
        self.ingress.meter.set_status(MeterStatus.STOPPED)
        if self._stream is not None:
            with contextlib.suppress(Exception):
                self._stream.stop()
            with contextlib.suppress(Exception):
                self._stream.close()
            self._stream = None
        if self._thread is not None:
            self._thread.join(join_timeout)
            self._thread = None
