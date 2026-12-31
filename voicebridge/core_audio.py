"""Audio level calculations and shared meter state."""
from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from enum import Enum

import numpy as np


def vad_threshold_from_sensitivity(sensitivity: int | float) -> float:
    """Map 0..100 sensitivity to the Silero probability threshold."""
    value = float(sensitivity)
    if not math.isfinite(value) or not 0.0 <= value <= 100.0:
        raise ValueError("VAD 発話感度は 0〜100% の範囲で指定してください")
    return round(0.9 - 0.008 * value, 3)


def vad_sensitivity_from_threshold(threshold: int | float) -> int:
    """Return the nearest integer slider position for an existing threshold."""
    value = float(threshold)
    if not math.isfinite(value) or not 0.1 <= value <= 0.9:
        raise ValueError("VAD 閾値は 0.1〜0.9 の範囲で指定してください")
    position = (0.9 - value) / 0.008
    return min(100, max(0, math.floor(position + 0.5)))


class MeterStatus(Enum):
    NOT_STARTED = "not_started"
    STARTING = "starting"
    ACTIVE = "active"
    STOPPED = "stopped"
    ERROR = "error"


def dbfs_from_samples(samples: np.ndarray) -> float:
    """Return mono block RMS in dBFS, using -120 dBFS as the silence floor."""
    flat = np.asarray(samples, dtype=np.float32).reshape(-1)
    if flat.size == 0:
        return -120.0
    mean_square = float(np.dot(flat, flat)) / flat.size
    if not math.isfinite(mean_square) or mean_square <= 1e-12:
        return -120.0
    return min(0.0, max(-120.0, 10.0 * math.log10(mean_square)))


def dbfs_to_percent(dbfs: float, *, floor_dbfs: float = -60.0) -> float:
    """Map the displayed -60..0 dBFS range to a clamped 0..100 meter bar."""
    if not math.isfinite(dbfs):
        return 0.0
    return min(100.0, max(0.0, (dbfs - floor_dbfs) * 100.0 / -floor_dbfs))


@dataclass(frozen=True)
class AudioLevelReading:
    status: MeterStatus
    dbfs: float | None = None
    peak_dbfs: float | None = None
    detail: str = ""
    input_present: bool = False

    @property
    def bar_percent(self) -> float:
        return dbfs_to_percent(self.dbfs) if self.dbfs is not None else 0.0

    @property
    def peak_percent(self) -> float:
        return dbfs_to_percent(self.peak_dbfs) if self.peak_dbfs is not None else 0.0


class AudioLevelMeter:
    """Thread-safe snapshot shared by the audio callback and GUI polling timer."""

    def __init__(self, *, stale_after: float = 1.5, input_threshold_dbfs: float = -45.0) -> None:
        self.stale_after = stale_after
        self.input_threshold_dbfs = input_threshold_dbfs
        self._lock = threading.Lock()
        self._status = MeterStatus.NOT_STARTED
        self._detail = ""
        self._last_dbfs: float | None = None
        self._peak_dbfs: float | None = None
        self._last_callback_at: float | None = None
        self._started_at: float | None = None
        self._accept_callbacks = False

    def set_status(self, status: MeterStatus, detail: str = "") -> None:
        with self._lock:
            previous = self._status
            self._status = status
            self._detail = detail
            self._accept_callbacks = status in {MeterStatus.STARTING, MeterStatus.ACTIVE}
            if status not in {MeterStatus.STARTING, MeterStatus.ACTIVE}:
                self._last_dbfs = None
                self._peak_dbfs = None
                self._last_callback_at = None
                self._started_at = None
            elif previous not in {MeterStatus.STARTING, MeterStatus.ACTIVE}:
                self._last_dbfs = None
                self._peak_dbfs = None
                self._last_callback_at = None
                self._started_at = time.monotonic()

    def update(self, samples: np.ndarray, *, now: float | None = None) -> None:
        level = dbfs_from_samples(samples)
        captured_at = time.monotonic() if now is None else now
        with self._lock:
            if not self._accept_callbacks:
                return
            if self._started_at is None:
                self._started_at = captured_at
            self._status = MeterStatus.ACTIVE
            self._detail = ""
            self._last_dbfs = level
            self._peak_dbfs = level if self._peak_dbfs is None else max(self._peak_dbfs, level)
            self._last_callback_at = captured_at

    def read(self, *, now: float | None = None) -> AudioLevelReading:
        checked_at = time.monotonic() if now is None else now
        with self._lock:
            last_audio_at = self._last_callback_at
            if last_audio_at is None:
                last_audio_at = self._started_at
            if (
                self._status is MeterStatus.ACTIVE
                and last_audio_at is not None
                and checked_at - last_audio_at > self.stale_after
            ):
                self._status = MeterStatus.ERROR
                self._detail = "マイク入力が途切れました。マイクを再適用してください。"
                # Keep callback acceptance enabled so a transient stream stall recovers visibly.
                self._last_dbfs = None
                self._peak_dbfs = None
            level = self._last_dbfs if self._status is MeterStatus.ACTIVE else None
            peak = self._peak_dbfs if self._status is MeterStatus.ACTIVE else None
            reading = AudioLevelReading(
                self._status,
                level,
                peak,
                self._detail,
                level is not None and level >= self.input_threshold_dbfs,
            )
            self._peak_dbfs = None
            return reading
