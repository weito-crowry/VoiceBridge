"""In-memory transcript buffer and capture state."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto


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
