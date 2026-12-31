from __future__ import annotations

import json
import math
import os
import queue
import re
import threading
import time
import unicodedata
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Iterable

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


@dataclass(frozen=True)
class ParsedCommand:
    action: str
    content: str
    enabled: bool = True
    reading: str = ""


_COMMANDS = {
    "コピー": "copy",
    "貼り付け": "paste",
    "クリア": "clear",
    "取り消し": "undo",
    "停止": "pause",
    "再開": "resume",
    "表示": "show",
}
_DEFAULT_WAKE_WORD = "ハース"
_WAKE_WORD_SEPARATORS = "、，,。！？!?…"
_READING_CONVERTER: Any | None = None
_READING_CONVERTER_LOCK = threading.Lock()


def _reading_converter() -> Any:
    global _READING_CONVERTER
    if _READING_CONVERTER is None:
        with _READING_CONVERTER_LOCK:
            if _READING_CONVERTER is None:
                from pykakasi import kakasi

                _READING_CONVERTER = kakasi()
    return _READING_CONVERTER


def prepare_wake_word_reading() -> None:
    """Load the local reading dictionary before first command processing."""
    _reading_converter()


def _katakana_form(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value)
    converted: list[str] = []
    for character in normalized:
        codepoint = ord(character)
        if 0x3041 <= codepoint <= 0x3096:
            character = chr(codepoint + 0x60)
        elif codepoint in (0x309D, 0x309E):
            character = chr(codepoint + 0x60)
        converted.append(character)
    return "".join(converted)


def normalize_wake_word(value: str) -> str:
    """Convert Japanese text to a normalized katakana reading for comparison."""
    normalized = unicodedata.normalize("NFKC", value)
    pieces = _reading_converter().convert(normalized)
    return _katakana_form("".join(piece["kana"] for piece in pieces))


def validate_wake_words(
    primary: str, aliases: Iterable[str]
) -> tuple[str, list[str]]:
    """Validate names and reject duplicate NFKC surface spellings."""
    if not isinstance(primary, str):
        raise ValueError("ウェイクワード主名称を入力してください")
    normalized_primary = unicodedata.normalize("NFKC", primary).strip()
    if not normalized_primary:
        raise ValueError("ウェイクワード主名称は空にできません")

    normalized_aliases: list[str] = []
    seen: dict[str, str] = {}
    for label, value in [("主名称", normalized_primary), *(("別名", item) for item in aliases)]:
        if not isinstance(value, str):
            raise ValueError(f"ウェイクワード{label}は文字列で指定してください")
        cleaned = unicodedata.normalize("NFKC", value).strip()
        if not cleaned:
            raise ValueError(f"ウェイクワード{label}に空の値があります")
        if any(
            character.isspace()
            or character in _WAKE_WORD_SEPARATORS
            or unicodedata.category(character).startswith("C")
            for character in cleaned
        ):
            raise ValueError(
                f"ウェイクワード{label}には空白、区切り記号、制御文字を使えません"
            )
        # Preserve both hiragana and katakana spellings as explicit entries;
        # matching folds them later, while duplicate validation catches exact
        # names and width variants normalized by NFKC.
        key = unicodedata.normalize("NFKC", cleaned)
        if key in seen:
            raise ValueError(
                f"ウェイクワードが重複しています（{seen[key]} と {label}: {cleaned}）"
            )
        seen[key] = label
        if label == "主名称":
            normalized_primary = cleaned
        else:
            normalized_aliases.append(cleaned)
    return normalized_primary, normalized_aliases


def _source_offset_for_normalized_index(text: str, normalized_index: int) -> int:
    """Map a normalized match offset back to the original text for content removal."""
    candidates = [
        index
        for index in range(len(text) + 1)
        if len(normalize_wake_word(text[:index])) == normalized_index
    ]
    if candidates:
        return candidates[-1]
    before = [
        (len(normalize_wake_word(text[:index])), index)
        for index in range(len(text) + 1)
        if len(normalize_wake_word(text[:index])) < normalized_index
    ]
    return before[-1][1] if before else 0


def _voice_command_pattern(wake_words: Iterable[str]) -> re.Pattern[str]:
    normalized_words = {
        normalize_wake_word(word.strip())
        for word in wake_words
        if isinstance(word, str) and word.strip()
    }
    if not normalized_words:
        normalized_words = {normalize_wake_word(_DEFAULT_WAKE_WORD)}
    alternatives = "|".join(
        re.escape(word) for word in sorted(normalized_words, key=len, reverse=True)
    )
    normalized_commands = {
        normalize_wake_word(phrase) for phrase in _COMMANDS
    }
    command_alternatives = "|".join(
        re.escape(phrase)
        for phrase in sorted(normalized_commands, key=len, reverse=True)
    )
    return re.compile(
        rf"(?:^|[\s、，,。！？!?])(?P<phrase>(?:{alternatives})[、，, ]*"
        rf"(?P<verb>{command_alternatives}))"
        r"[。！？!?…\s]*$"
    )


def parse_voice_command(
    text: str,
    *,
    allow_paste: bool = False,
    wake_words: Iterable[str] | None = None,
) -> ParsedCommand | None:
    """Return a command only when its exact phrase is the utterance or its strict suffix."""
    if wake_words is None:
        wake_words = (_DEFAULT_WAKE_WORD,)
    normalized_text = normalize_wake_word(text)
    match = _voice_command_pattern(wake_words).search(normalized_text)
    if match is None:
        return None
    source_start = _source_offset_for_normalized_index(text, match.start("phrase"))
    content = text[:source_start].rstrip(" \t\u3000、，,。！？!?")
    normalized_commands = {
        normalize_wake_word(phrase): action for phrase, action in _COMMANDS.items()
    }
    action = normalized_commands[match.group("verb")]
    return ParsedCommand(
        action,
        content,
        action != "paste" or allow_paste,
        normalized_text,
    )


@dataclass
class BufferEntry:
    entry_id: str | int
    text: str
    speech: bool = True


class TranscriptBuffer:
    """In-memory editable text with a small undo stack; it never writes transcripts."""

    def __init__(self, *, undo_limit: int = 64) -> None:
        self.entries: list[BufferEntry] = []
        self._undo: deque[list[BufferEntry]] = deque(maxlen=undo_limit)

    @property
    def text(self) -> str:
        return "".join(entry.text for entry in self.entries)

    def _save(self) -> None:
        self._undo.append([BufferEntry(item.entry_id, item.text, item.speech) for item in self.entries])

    def append_speech(self, segment_id: int | str, text: str) -> None:
        if not text:
            return
        self._save()
        self.entries.append(BufferEntry(segment_id, text, True))

    def replace_all(self, text: str) -> None:
        if text == self.text:
            return
        self._save()
        self.entries = [BufferEntry("manual", text, False)] if text else []

    def clear(self) -> None:
        if not self.entries:
            return
        self._save()
        self.entries = []

    def undo(self) -> bool:
        if not self._undo:
            return False
        self.entries = self._undo.pop()
        return True

    def undo_last_speech(self) -> bool:
        index = next((i for i in range(len(self.entries) - 1, -1, -1) if self.entries[i].speech), None)
        if index is None:
            return False
        self._save()
        del self.entries[index]
        return True

    def remove_transferred_prefix(self, transferred: str) -> bool:
        if not transferred or not self.text.startswith(transferred):
            return False
        self._save()
        remaining = self.text[len(transferred) :]
        self.entries = [BufferEntry("manual", remaining, False)] if remaining else []
        return True


class CaptureMode(Enum):
    ACTIVE = auto()
    PAUSED_MONITORING = auto()
    STOPPED = auto()


class AppState:
    def __init__(self) -> None:
        self.mode = CaptureMode.ACTIVE

    @property
    def monitoring_for_voice_resume(self) -> bool:
        return self.mode is CaptureMode.PAUSED_MONITORING

    def pause(self) -> None:
        if self.mode is not CaptureMode.STOPPED:
            self.mode = CaptureMode.PAUSED_MONITORING

    def resume(self) -> None:
        if self.mode is CaptureMode.PAUSED_MONITORING:
            self.mode = CaptureMode.ACTIVE

    def stop(self) -> None:
        self.mode = CaptureMode.STOPPED


@dataclass
class Settings:
    model_dir: str = field(
        default_factory=lambda: os.environ.get(
            "HAAS_ASR_MODEL_DIR", "models/Haas-ja-v1.5-int8"
        )
    )
    vad_model: str = "models/silero_vad.onnx"
    input_device: int | None = None
    voice_commands_enabled: bool = True
    allow_voice_paste: bool = False
    wake_word_primary: str = _DEFAULT_WAKE_WORD
    wake_word_aliases: list[str] = field(default_factory=list)
    asr_threads: int = 2
    vad_threshold: float = 0.5
    end_silence_ms: int = 800
    hotkeys: dict[str, str] = field(
        default_factory=lambda: {
            "copy": "Ctrl+Alt+C",
            "paste": "Ctrl+Alt+V",
            "clear": "Ctrl+Alt+X",
            "undo": "Ctrl+Alt+Z",
            "toggle_capture": "Ctrl+Alt+M",
            "show": "Ctrl+Alt+B",
        }
    )

    @property
    def wake_words(self) -> tuple[str, ...]:
        return (self.wake_word_primary, *self.wake_word_aliases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_dir": self.model_dir,
            "vad_model": self.vad_model,
            "input_device": self.input_device,
            "voice_commands_enabled": self.voice_commands_enabled,
            "allow_voice_paste": self.allow_voice_paste,
            "wake_word_primary": self.wake_word_primary,
            "wake_word_aliases": list(self.wake_word_aliases),
            "asr_threads": self.asr_threads,
            "vad_threshold": self.vad_threshold,
            "end_silence_ms": self.end_silence_ms,
            "hotkeys": dict(self.hotkeys),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Settings:
        defaults = cls()
        hotkeys = dict(defaults.hotkeys)
        raw_hotkeys = data.get("hotkeys", {})
        if isinstance(raw_hotkeys, dict):
            for action in hotkeys:
                if isinstance(raw_hotkeys.get(action), str):
                    hotkeys[action] = raw_hotkeys[action]
        device = data.get("input_device")
        raw_threshold = data.get("vad_threshold", defaults.vad_threshold)
        threshold = (
            float(raw_threshold)
            if isinstance(raw_threshold, (int, float))
            and not isinstance(raw_threshold, bool)
            and math.isfinite(float(raw_threshold))
            and 0.1 <= float(raw_threshold) <= 0.9
            else defaults.vad_threshold
        )
        raw_silence = data.get("end_silence_ms", defaults.end_silence_ms)
        end_silence_ms = (
            int(raw_silence)
            if isinstance(raw_silence, int)
            and not isinstance(raw_silence, bool)
            and 160 <= raw_silence <= 3000
            else defaults.end_silence_ms
        )
        raw_primary = data.get("wake_word_primary", defaults.wake_word_primary)
        raw_aliases = data.get("wake_word_aliases", defaults.wake_word_aliases)
        try:
            if not isinstance(raw_aliases, list):
                raise ValueError("別名一覧は配列で指定してください")
            wake_word_primary, wake_word_aliases = validate_wake_words(
                raw_primary, raw_aliases
            )
        except ValueError:
            wake_word_primary = defaults.wake_word_primary
            wake_word_aliases = list(defaults.wake_word_aliases)
        return cls(
            model_dir=str(data.get("model_dir", defaults.model_dir)),
            vad_model=str(data.get("vad_model", defaults.vad_model)),
            input_device=device if isinstance(device, int) and not isinstance(device, bool) else None,
            voice_commands_enabled=(
                data["voice_commands_enabled"]
                if isinstance(data.get("voice_commands_enabled"), bool)
                else True
            ),
            allow_voice_paste=(
                data["allow_voice_paste"]
                if isinstance(data.get("allow_voice_paste"), bool)
                else False
            ),
            wake_word_primary=wake_word_primary,
            wake_word_aliases=wake_word_aliases,
            asr_threads=2,
            vad_threshold=threshold,
            end_silence_ms=end_silence_ms,
            hotkeys=hotkeys,
        )

    @classmethod
    def load(cls, path: Path) -> Settings:
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return cls()
        except (OSError, json.JSONDecodeError):
            return cls()
        return cls.from_dict(payload if isinstance(payload, dict) else {})

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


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


class InferenceQueue:
    """Confirmed FIFO plus one replaceable provisional item."""

    def __init__(self, *, overload_limit: int = 4) -> None:
        self.overload_limit = overload_limit
        self._confirmed: deque[Segment | QueueBarrier] = deque()
        self._preview: Segment | None = None
        self._condition = threading.Condition()
        self._closed = False

    @property
    def overloaded(self) -> bool:
        with self._condition:
            return sum(isinstance(item, Segment) for item in self._confirmed) > self.overload_limit

    @property
    def preview_pending(self) -> bool:
        with self._condition:
            return self._preview is not None

    @property
    def confirmed_count(self) -> int:
        with self._condition:
            return sum(isinstance(item, Segment) for item in self._confirmed)

    def put(self, item: Segment) -> None:
        with self._condition:
            if self._closed:
                return
            if item.final:
                self._confirmed.append(item)
                if self._preview is not None and self._preview.segment_id == item.segment_id:
                    self._preview = None
            else:
                self._preview = item
            self._condition.notify()

    def put_barrier(self, barrier: QueueBarrier) -> None:
        with self._condition:
            if self._closed:
                return
            self._confirmed.append(barrier)
            self._condition.notify()

    def get(self, *, timeout: float | None = None) -> Segment | QueueBarrier | None:
        with self._condition:
            if not self._confirmed and self._preview is None and not self._closed:
                self._condition.wait(timeout)
            if self._confirmed:
                return self._confirmed.popleft()
            if self._preview is not None:
                item, self._preview = self._preview, None
                return item
            return None

    def get_nowait(self) -> Segment | QueueBarrier:
        item = self.get(timeout=0)
        if item is None:
            raise queue.Empty
        return item

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


@dataclass(frozen=True)
class QueueBarrier:
    token: int
    action: str
    target_window: int | None = None


class RevisionGate:
    def __init__(self) -> None:
        self._latest: dict[int, int] = {}
        self._closed: set[int] = set()

    def accept(self, segment: Segment) -> bool:
        if segment.segment_id in self._closed:
            return False
        if segment.revision < self._latest.get(segment.segment_id, 0):
            return False
        self._latest[segment.segment_id] = segment.revision
        if segment.final:
            self._closed.add(segment.segment_id)
        if len(self._latest) > 256:
            oldest = sorted(self._latest)[:128]
            for item in oldest:
                self._latest.pop(item, None)
                self._closed.discard(item)
        return True


def reusable_preview(preview: Segment | None, final: Segment, text: str) -> str | None:
    if preview is None or preview.final or not final.final:
        return None
    same_range = preview.start_sample == final.start_sample and preview.end_sample == final.end_sample
    if preview.segment_id == final.segment_id and same_range:
        return text
    return None


def deduplicate_overlap(previous: str, current: str, *, minimum_chars: int = 5) -> str:
    """Remove only a literal suffix/prefix match long enough to be distinctive."""
    left, right = previous.rstrip(), current.lstrip()
    limit = min(len(left), len(right))
    for size in range(limit, minimum_chars - 1, -1):
        if left[-size:] == right[:size]:
            return current[len(current) - len(right) + size :]
    return current


def transfer_action_for_focus(action: str, target_window: int | None, current_window: int | None) -> str:
    if action == "paste" and (target_window is None or current_window != target_window):
        return "copy"
    return action
