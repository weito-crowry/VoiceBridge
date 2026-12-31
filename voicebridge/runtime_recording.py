from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np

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
