from __future__ import annotations

import contextlib
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable

import numpy as np
import onnxruntime as ort

from voicebridge.core import (
    AudioLevelMeter,
    AppState,
    InferenceQueue,
    MeterStatus,
    QueueBarrier,
    Segment,
    Segmenter,
    Settings,
    reusable_preview,
)

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # Kept usable when the optional BLAS limiter is not installed yet.
    threadpool_limits = None


@dataclass(frozen=True)
class RecognitionResult:
    segment: Segment
    text: str
    reused_preview: bool = False


@dataclass(frozen=True)
class BarrierReached:
    barrier: QueueBarrier


@dataclass(frozen=True)
class AudioLoss:
    dropped_blocks: int
    dropped_samples: int
    detail: str


@dataclass(frozen=True)
class RuntimeErrorEvent:
    detail: str
    segment: Segment | None = None


@dataclass(frozen=True)
class CaptureModeChanged:
    paused: bool
    reason: str


@dataclass(frozen=True)
class CaptureBlock:
    start_sample: int
    samples: np.ndarray
    discontinuity: bool = False
    manual_samples: int = 0


@dataclass(frozen=True)
class RuntimeDiagnosticSnapshot:
    input_frames: int
    vad_frames: int
    vad_probability: float | None
    vad_state: str
    candidate_frames: int
    silence_ms: float
    segment_ms: float
    threshold: float
    end_silence_ms: int
    asr_in_progress: bool
    asr_kind: str
    asr_elapsed: float
    asr_completed: int
    asr_failed: int
    latest_result: str
    latest_result_kind: str
    latest_asr_ms: float
    buffer_outcome: str
    last_error: str


class RuntimeDiagnostics:
    """Small in-memory diagnostics shared by capture, ASR, and Tk polling."""

    def __init__(self, *, threshold: float = 0.5, end_silence_ms: int = 800) -> None:
        self._lock = threading.Lock()
        self._input_frames = 0
        self._vad_frames = 0
        self._vad_probability: float | None = None
        self._vad_state = "待機"
        self._candidate_frames = 0
        self._silence_ms = 0.0
        self._segment_ms = 0.0
        self._threshold = threshold
        self._end_silence_ms = end_silence_ms
        self._asr_in_progress = False
        self._asr_kind = ""
        self._asr_started_at: float | None = None
        self._asr_completed = 0
        self._asr_failed = 0
        self._latest_result = ""
        self._latest_result_kind = ""
        self._latest_asr_ms = 0.0
        self._buffer_outcome = "認識結果待ち"
        self._last_error = ""

    def record_input(self, frames: int) -> None:
        with self._lock:
            self._input_frames += max(0, int(frames))

    def record_vad(self, probability: float, segmenter: Segmenter) -> None:
        with self._lock:
            self._vad_frames += 1
            self._vad_probability = float(probability)
            self._threshold = segmenter.threshold
            self._end_silence_ms = segmenter.end_silence_ms
            self._candidate_frames = segmenter.candidate_frames
            self._silence_ms = segmenter.silence_elapsed_ms
            self._segment_ms = segmenter.active_samples * 1000.0 / Segmenter.SAMPLE_RATE
            if segmenter.active:
                self._vad_state = "無音経過" if segmenter.silence_elapsed_ms else "発話中"
            elif segmenter.candidate_frames:
                self._vad_state = "発話待機"
            else:
                self._vad_state = "待機"

    def record_manual_capture(self, active: bool = True) -> None:
        with self._lock:
            self._vad_probability = None
            self._vad_state = "手動録音中（VAD迂回）" if active else "待機"
            self._candidate_frames = 0
            self._silence_ms = 0.0
            self._segment_ms = 0.0

    def configure_vad(self, threshold: float, end_silence_ms: int) -> None:
        with self._lock:
            self._threshold = threshold
            self._end_silence_ms = end_silence_ms

    def asr_started(self, segment: Segment) -> None:
        with self._lock:
            self._asr_in_progress = True
            self._asr_kind = self._kind(segment)
            self._asr_started_at = time.perf_counter()

    def asr_finished(self, segment: Segment, text: str, elapsed: float) -> None:
        with self._lock:
            self._asr_in_progress = False
            self._asr_kind = ""
            self._asr_started_at = None
            self._asr_completed += 1
            self._latest_result = text
            self._latest_result_kind = self._kind(segment)
            self._latest_asr_ms = elapsed * 1000.0
            self._buffer_outcome = "GUIイベント配送待ち"

    def asr_failed(self, segment: Segment, detail: str) -> None:
        with self._lock:
            self._asr_in_progress = False
            self._asr_kind = ""
            self._asr_started_at = None
            self._asr_failed += 1
            self._last_error = detail
            self._buffer_outcome = "ASRエラー・バッファ未変更"

    def worker_failed(self, detail: str) -> None:
        """Record an exception outside an individual ASR job."""
        with self._lock:
            self._asr_in_progress = False
            self._asr_kind = ""
            self._asr_started_at = None
            self._asr_failed += 1
            self._last_error = detail
            self._buffer_outcome = "ASRワーカーエラー・バッファ未変更"

    def record_buffer_outcome(self, outcome: str) -> None:
        with self._lock:
            self._buffer_outcome = outcome

    def set_error(self, detail: str) -> None:
        with self._lock:
            self._last_error = detail

    @staticmethod
    def _kind(segment: Segment) -> str:
        if segment.manual:
            return "手動"
        return "確定" if segment.final else "暫定"

    def snapshot(self) -> RuntimeDiagnosticSnapshot:
        now = time.perf_counter()
        with self._lock:
            elapsed = (
                max(0.0, now - self._asr_started_at)
                if self._asr_in_progress and self._asr_started_at is not None
                else 0.0
            )
            return RuntimeDiagnosticSnapshot(
                self._input_frames,
                self._vad_frames,
                self._vad_probability,
                self._vad_state,
                self._candidate_frames,
                self._silence_ms,
                self._segment_ms,
                self._threshold,
                self._end_silence_ms,
                self._asr_in_progress,
                self._asr_kind,
                elapsed,
                self._asr_completed,
                self._asr_failed,
                self._latest_result,
                self._latest_result_kind,
                self._latest_asr_ms,
                self._buffer_outcome,
                self._last_error,
            )


class ManualAudioState(Enum):
    IDLE = auto()
    RECORDING = auto()
    READY = auto()
    PROCESSING = auto()


@dataclass(frozen=True)
class ManualRecordingSnapshot:
    state: ManualAudioState
    samples: int
    seconds: float
    byte_count: int
    max_seconds: int
    limit_reached: bool
    detail: str


class ManualRecordingBuffer:
    """Memory-only PCM recording filled from existing callback buffers."""

    MAX_SECONDS = 120
    SAMPLE_RATE = 16_000

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = ManualAudioState.IDLE
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._started_at: float | None = None
        self._limit_reached = False
        self._detail = ""

    @property
    def max_samples(self) -> int:
        return self.MAX_SECONDS * self.SAMPLE_RATE

    def start(self) -> bool:
        with self._lock:
            if self._state is not ManualAudioState.IDLE:
                return False
            self._chunks = []
            self._samples = 0
            self._started_at = time.monotonic()
            self._limit_reached = False
            self._detail = ""
            self._state = ManualAudioState.RECORDING
            return True

    def append_from_callback(self, samples: np.ndarray) -> int:
        with self._lock:
            if self._state is not ManualAudioState.RECORDING:
                return 0
            remaining = self.max_samples - self._samples
            accepted = min(samples.size, max(0, remaining))
            if accepted:
                self._chunks.append(samples[:accepted])
                self._samples += accepted
            if self._samples >= self.max_samples:
                self._state = ManualAudioState.READY
                self._limit_reached = True
                self._detail = (
                    f"手動録音の上限{self.MAX_SECONDS}秒で自動停止しました。"
                    "認識または破棄を選べます。"
                )
            return accepted

    def stop(self) -> bool:
        with self._lock:
            if self._state is not ManualAudioState.RECORDING:
                return False
            self._state = ManualAudioState.READY
            self._detail = "録音を停止しました。『音声認識』または『録音破棄』を選んでください。"
            return True

    def discard(self) -> bool:
        with self._lock:
            if self._state not in {ManualAudioState.RECORDING, ManualAudioState.READY}:
                return False
            self._reset_locked()
            return True

    def take_audio(self) -> np.ndarray | None:
        with self._lock:
            if self._state is not ManualAudioState.READY or self._samples == 0:
                return None
            self._state = ManualAudioState.PROCESSING
            chunks = list(self._chunks)
            expected_samples = self._samples
            self._detail = "手動録音をASRキューへ渡しました。"
        audio = np.concatenate(chunks).astype(np.float32, copy=False)
        if audio.size != expected_samples:
            self.fail("手動録音の内部サンプル数が一致しません")
            return None
        return audio

    def complete(self) -> None:
        with self._lock:
            if self._state is ManualAudioState.PROCESSING:
                self._reset_locked()

    def fail(self, detail: str) -> None:
        with self._lock:
            if self._state is ManualAudioState.PROCESSING:
                self._state = ManualAudioState.READY
                self._detail = f"手動認識に失敗しました。録音は保持中です: {detail}"

    def snapshot(self) -> ManualRecordingSnapshot:
        with self._lock:
            end = time.monotonic()
            if self._state is ManualAudioState.RECORDING and self._started_at is not None:
                seconds = max(0.0, end - self._started_at)
            else:
                seconds = self._samples / self.SAMPLE_RATE
            return ManualRecordingSnapshot(
                self._state,
                self._samples,
                seconds,
                self._samples * np.dtype(np.float32).itemsize,
                self.MAX_SECONDS,
                self._limit_reached,
                self._detail,
            )

    def _reset_locked(self) -> None:
        self._state = ManualAudioState.IDLE
        self._chunks.clear()
        self._samples = 0
        self._started_at = None
        self._limit_reached = False
        self._detail = ""


class SileroVad:
    """Stateful 16 kHz Silero VAD with its required 64-sample ONNX context."""

    FRAME_SAMPLES = 512
    CONTEXT_SAMPLES = 64
    SAMPLE_RATE = 16_000

    def __init__(self, model_path: Path) -> None:
        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Silero VAD model is missing: {path}. Run voicebridge\\setup.ps1 once."
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)
        self._input_names = {item.name for item in self.session.get_inputs()}

    def reset(self) -> None:
        self._state.fill(0)
        self._context.fill(0)

    def probability(self, samples: np.ndarray) -> float:
        frame = np.asarray(samples, dtype=np.float32).reshape(-1)
        if frame.size != self.FRAME_SAMPLES:
            raise ValueError(f"Silero VAD expects {self.FRAME_SAMPLES} samples, got {frame.size}")
        model_frame = np.concatenate((self._context, frame))
        feed: dict[str, np.ndarray] = {
            "input": model_frame[None, :],
            "state": self._state,
            "sr": np.asarray(self.SAMPLE_RATE, dtype=np.int64),
        }
        if self._input_names != set(feed):
            feed = {name: value for name, value in feed.items() if name in self._input_names}
        output, self._state = self.session.run(None, feed)
        self._context[:] = frame[-self.CONTEXT_SAMPLES :]
        return float(np.asarray(output).reshape(-1)[0])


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


@dataclass(frozen=True)
class FenceRequest:
    token: int
    target_sample: int
    action: str
    target_window: int | None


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


class InferenceWorker:
    """The only ASR thread. Confirmed FIFO work runs before the latest preview."""

    def __init__(
        self,
        jobs: InferenceQueue,
        events: queue.Queue[Any],
        transcribe: Callable[[np.ndarray], str],
        *,
        threads: int = 2,
        diagnostics: RuntimeDiagnostics | None = None,
    ) -> None:
        self.jobs = jobs
        self.events = events
        self.transcribe = transcribe
        self.threads = threads
        self.diagnostics = diagnostics or RuntimeDiagnostics()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="Haas ASR", daemon=True)
        self._previews: dict[int, tuple[Segment, str]] = {}
        self._preview_order: deque[int] = deque()

    def start(self) -> None:
        self._thread.start()

    def _read(self, segment: Segment) -> str:
        if threadpool_limits is None:
            return self.transcribe(segment.audio)
        with threadpool_limits(limits=self.threads):
            return self.transcribe(segment.audio)

    def _remember_preview(self, segment: Segment, text: str) -> None:
        if segment.segment_id not in self._previews:
            self._preview_order.append(segment.segment_id)
        self._previews[segment.segment_id] = (segment, text)
        while len(self._preview_order) > 32:
            old = self._preview_order.popleft()
            self._previews.pop(old, None)

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                item = self.jobs.get(timeout=0.1)
                if item is None:
                    continue
                if isinstance(item, QueueBarrier):
                    self.events.put(BarrierReached(item))
                    continue
                started_at = time.perf_counter()
                self.diagnostics.asr_started(item)
                try:
                    cached = self._previews.get(item.segment_id)
                    reused = (
                        reusable_preview(cached[0], item, cached[1]) is not None
                        if cached is not None
                        else False
                    )
                    text = cached[1] if reused and cached is not None else self._read(item)
                    if item.final:
                        self._previews.pop(item.segment_id, None)
                    else:
                        self._remember_preview(item, text)
                    self.diagnostics.asr_finished(item, text, time.perf_counter() - started_at)
                    self.events.put(RecognitionResult(item, text, reused))
                except Exception as exc:
                    detail = f"ONNX 認識エラー: {exc}"
                    self.diagnostics.asr_failed(item, detail)
                    self.events.put(RuntimeErrorEvent(detail, item))
        except Exception as exc:
            detail = f"ASR ワーカースレッドエラー: {exc}"
            self.diagnostics.worker_failed(detail)
            self.events.put(RuntimeErrorEvent(detail))

    def stop(self, *, join_timeout: float = 3.0) -> None:
        self._stop.set()
        self.jobs.close()
        self._thread.join(join_timeout)


@dataclass
class LoadedRuntime:
    transcriber: Any
    capture: CaptureService
    inference: InferenceWorker
    capture_started: bool = True
    diagnostics: RuntimeDiagnostics | None = None


def load_external_transcriber_class() -> Any:
    """Load the ONNX adapter from the separately maintained Haas-ASR checkout."""
    backend_root = os.environ.get("HAAS_ASR_BACKEND_PATH")
    if backend_root:
        backend_path = Path(backend_root).expanduser().resolve()
        if not backend_path.is_dir():
            raise FileNotFoundError(
                f"Haas-ASR backend path does not exist: {backend_path}"
            )
        backend_text = str(backend_path)
        if backend_text in sys.path:
            sys.path.remove(backend_text)
        sys.path.insert(0, backend_text)
    try:
        from ondevice.onnx.run import OnnxTranscriber
    except ImportError as exc:
        detail = (
            "Haas-ASR ONNX backend is unavailable. Install a compatible backend "
            "or set HAAS_ASR_BACKEND_PATH to its source checkout."
        )
        raise RuntimeError(detail) from exc
    return OnnxTranscriber


def load_runtime(
    settings: Settings,
    events: queue.Queue[Any],
    app_state: AppState,
    *,
    root: Path,
    foreground_window: Callable[[], int | None] | None = None,
    cancel: threading.Event | None = None,
    start_capture: bool = True,
) -> LoadedRuntime:
    """Load both models once, then start the mic and the single recognition worker."""
    OnnxTranscriber = load_external_transcriber_class()

    configured_model_dir = os.environ.get("HAAS_ASR_MODEL_DIR", settings.model_dir)
    model_dir = (root / configured_model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Haas ONNX モデルが見つかりません: {model_dir}")
    transcriber = OnnxTranscriber(model_dir, provider="cpu", threads=2)
    # OnnxTranscriber normally opens this session lazily; preload it for residency.
    transcriber._get_encoder()
    configured_vad_model = os.environ.get("VOICEBRIDGE_VAD_MODEL", settings.vad_model)
    vad = SileroVad((root / configured_vad_model).expanduser().resolve())
    if cancel is not None and cancel.is_set():
        raise RuntimeError("アプリ終了によりモデル読込を中止しました")
    jobs = InferenceQueue(overload_limit=4)
    diagnostics = RuntimeDiagnostics(
        threshold=settings.vad_threshold,
        end_silence_ms=settings.end_silence_ms,
    )
    inference = InferenceWorker(
        jobs,
        events,
        lambda samples: transcriber.transcribe(samples),
        threads=2,
        diagnostics=diagnostics,
    )
    capture = CaptureService(
        vad,
        jobs,
        events,
        app_state=app_state,
        device=settings.input_device,
        foreground_window=foreground_window,
        threshold=settings.vad_threshold,
        end_silence_ms=settings.end_silence_ms,
        diagnostics=diagnostics,
    )
    inference.start()
    if start_capture:
        try:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("アプリ終了により録音開始を中止しました")
            capture.start()
        except Exception:
            inference.stop()
            raise
    return LoadedRuntime(
        transcriber,
        capture,
        inference,
        capture_started=start_capture,
        diagnostics=diagnostics,
    )
