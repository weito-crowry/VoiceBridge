from __future__ import annotations

import threading
import time

from voicebridge.core import Segment, Segmenter
from voicebridge.runtime_events import RuntimeDiagnosticSnapshot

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
