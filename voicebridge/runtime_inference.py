from __future__ import annotations

import queue
import threading
import time
from collections import deque
from typing import Any, Callable

import numpy as np

from voicebridge.core import InferenceQueue, QueueBarrier, Segment, reusable_preview
from voicebridge.runtime_diagnostics import RuntimeDiagnostics
from voicebridge.runtime_events import BarrierReached, RecognitionResult, RuntimeErrorEvent

try:
    from threadpoolctl import threadpool_limits
except ImportError:  # Kept usable when the optional BLAS limiter is not installed yet.
    threadpool_limits = None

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
