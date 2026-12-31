"""VAD-driven audio segment representation and segmentation."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Segment:
    segment_id: int
    revision: int
    audio: np.ndarray
    start_sample: int
    end_sample: int
    final: bool = False
    reason: str = ""
    overlap_prefix_samples: int = 0
    voice_only: bool = False
    target_window: int | None = None
    manual: bool = False


class Segmenter:
    """Silero-probability driven 16 kHz segmentation with bounded 15 s pieces."""

    SAMPLE_RATE = 16_000
    FRAME_SAMPLES = 512
    START_FRAMES = 3
    PRE_ROLL_SAMPLES = 4_800
    POST_ROLL_SAMPLES = 3_200
    PREVIEW_SILENCE_SAMPLES = 4_800
    FINAL_SILENCE_SAMPLES = 12_800
    MAX_SEGMENT_SAMPLES = 240_000
    OVERLAP_SAMPLES = 16_000
    INTERIM_INTERVAL_SAMPLES = 32_000
    THRESHOLD = 0.5

    def __init__(self, *, threshold: float = THRESHOLD, end_silence_ms: int = 800) -> None:
        self._sample_count = 0
        self._recent: deque[tuple[int, np.ndarray]] = deque()
        self._candidate_count = 0
        self._candidate_start = 0
        self._active_start = 0
        self._audio = np.zeros(0, dtype=np.float32)
        self._active = False
        self._revision = 0
        self._next_id = 1
        self._silence_samples = 0
        self._last_speech_end = 0
        self._preview_silence_sent = False
        self._last_preview_end = 0
        self._overlap_prefix_samples = 0
        self._voice_only = False
        self._target_window: int | None = None
        self.set_detection_settings(threshold=threshold, end_silence_ms=end_silence_ms)

    def set_detection_settings(self, *, threshold: float, end_silence_ms: int) -> None:
        if not math.isfinite(threshold) or not 0.1 <= threshold <= 0.9:
            raise ValueError("VAD 閾値は 0.1〜0.9 の範囲で指定してください")
        if not 160 <= end_silence_ms <= 3000:
            raise ValueError("終了無音時間は 160〜3000 ms の範囲で指定してください")
        if not self._active:
            # A candidate started under the old threshold must not combine with
            # frames observed after this setting change.
            self._candidate_count = 0
        self.threshold = float(threshold)
        self.end_silence_ms = int(end_silence_ms)
        samples = math.ceil(end_silence_ms * self.SAMPLE_RATE / 1000)
        self.final_silence_samples = max(
            self.FRAME_SAMPLES,
            math.ceil(samples / self.FRAME_SAMPLES) * self.FRAME_SAMPLES,
        )

    @property
    def active_start_sample(self) -> int | None:
        return self._active_start if self._active else None

    @property
    def active_samples(self) -> int:
        return int(self._audio.size) if self._active else 0

    @property
    def active_audio(self) -> np.ndarray:
        return self._audio.copy()

    @property
    def active_overlap_samples(self) -> int:
        return self._overlap_prefix_samples

    @property
    def active(self) -> bool:
        return self._active

    @property
    def candidate_frames(self) -> int:
        return self._candidate_count

    @property
    def silence_elapsed_ms(self) -> float:
        return self._silence_samples * 1000.0 / self.SAMPLE_RATE

    def _remember(self, start: int, frame: np.ndarray) -> None:
        self._recent.append((start, frame.copy()))
        limit = self.PRE_ROLL_SAMPLES + self.START_FRAMES * self.FRAME_SAMPLES
        cutoff = start + frame.size - limit
        while self._recent and self._recent[0][0] + self._recent[0][1].size <= cutoff:
            self._recent.popleft()

    def _recent_slice(self, start: int, end: int) -> np.ndarray:
        pieces: list[np.ndarray] = []
        for frame_start, frame in self._recent:
            frame_end = frame_start + frame.size
            lo, hi = max(start, frame_start), min(end, frame_end)
            if lo < hi:
                pieces.append(frame[lo - frame_start : hi - frame_start])
        return np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)

    def _new_segment(self, *, voice_only: bool, target_window: int | None) -> None:
        self._active = True
        self._next_id += 1
        self._revision = 0
        self._silence_samples = 0
        self._preview_silence_sent = False
        self._voice_only = voice_only
        self._target_window = target_window
        self._last_preview_end = self._active_start + self.INTERIM_INTERVAL_SAMPLES

    def _event(self, *, final: bool, reason: str, audio: np.ndarray | None = None, end: int | None = None) -> Segment:
        self._revision += 1
        selected = self._audio if audio is None else audio
        return Segment(
            segment_id=self._next_id - 1,
            revision=self._revision,
            audio=selected.copy(),
            start_sample=self._active_start,
            end_sample=self._active_start + selected.size if end is None else end,
            final=final,
            reason=reason,
            overlap_prefix_samples=self._overlap_prefix_samples,
            voice_only=self._voice_only,
            target_window=self._target_window,
        )

    def _reset(self) -> None:
        self._active = False
        self._audio = np.zeros(0, dtype=np.float32)
        self._silence_samples = 0
        self._preview_silence_sent = False
        self._overlap_prefix_samples = 0
        self._candidate_count = 0

    def reset_context(self) -> None:
        """Forget pre-roll after a discontinuity without reusing a segment ID."""
        self._reset()
        self._recent.clear()
        self._last_speech_end = self._sample_count
        self._last_preview_end = self._sample_count

    def feed(
        self,
        frame: np.ndarray,
        probability: float,
        *,
        voice_only: bool = False,
        target_window: int | None = None,
    ) -> list[Segment]:
        samples = np.asarray(frame, dtype=np.float32).reshape(-1)
        if samples.size != self.FRAME_SAMPLES:
            raise ValueError(f"VAD frame must contain {self.FRAME_SAMPLES} samples")
        start, end = self._sample_count, self._sample_count + samples.size
        self._sample_count = end
        self._remember(start, samples)
        events: list[Segment] = []

        if not self._active:
            if probability >= self.threshold:
                if self._candidate_count == 0:
                    self._candidate_start = start
                self._candidate_count += 1
                if self._candidate_count >= self.START_FRAMES:
                    self._active_start = max(0, self._candidate_start - self.PRE_ROLL_SAMPLES)
                    self._audio = self._recent_slice(self._active_start, end)
                    self._overlap_prefix_samples = 0
                    self._new_segment(voice_only=voice_only, target_window=target_window)
                    self._last_speech_end = end
                    self._last_preview_end = end + self.INTERIM_INTERVAL_SAMPLES
            else:
                self._candidate_count = 0
            return events

        self._audio = np.concatenate((self._audio, samples))
        if probability >= self.threshold:
            self._silence_samples = 0
            self._last_speech_end = end
            self._preview_silence_sent = False
            if end >= self._last_preview_end:
                events.append(self._event(final=False, reason="speech-preview"))
                self._last_preview_end = end + self.INTERIM_INTERVAL_SAMPLES
        else:
            self._silence_samples += samples.size
            if self._silence_samples >= self.PREVIEW_SILENCE_SAMPLES and not self._preview_silence_sent:
                events.append(self._event(final=False, reason="silence-preview"))
                self._preview_silence_sent = True
                self._last_preview_end = end + self.INTERIM_INTERVAL_SAMPLES

        if self._audio.size >= self.MAX_SEGMENT_SAMPLES:
            full = self._audio[: self.MAX_SEGMENT_SAMPLES].copy()
            forced_end = self._active_start + self.MAX_SEGMENT_SAMPLES
            events.append(self._event(final=True, reason="max-duration", audio=full, end=forced_end))
            next_preview_end = self._last_preview_end
            trailing_silence = self._silence_samples
            last_speech_end = self._last_speech_end
            silence_preview_sent = self._preview_silence_sent
            tail = self._audio[self.MAX_SEGMENT_SAMPLES - self.OVERLAP_SAMPLES :].copy()
            self._active_start = forced_end - self.OVERLAP_SAMPLES
            self._audio = tail
            self._overlap_prefix_samples = self.OVERLAP_SAMPLES
            self._new_segment(voice_only=voice_only, target_window=target_window)
            self._last_preview_end = next_preview_end
            self._silence_samples = trailing_silence
            self._last_speech_end = last_speech_end
            self._preview_silence_sent = silence_preview_sent
            return events

        if self._silence_samples >= self.final_silence_samples:
            keep_end = min(self._audio.size, max(0, self._last_speech_end + self.POST_ROLL_SAMPLES - self._active_start))
            final_audio = self._audio[:keep_end].copy()
            events.append(self._event(final=True, reason="silence-final", audio=final_audio))
            self._reset()
        return events

    def flush(self, reason: str = "flush") -> Segment | None:
        if not self._active:
            self._candidate_count = 0
            return None
        event = self._event(final=True, reason=reason)
        self._reset()
        return event
