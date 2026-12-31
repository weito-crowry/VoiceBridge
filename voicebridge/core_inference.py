"""Inference scheduling, barriers, revisions, and overlap handling."""
from __future__ import annotations

import queue
import threading
from collections import deque
from dataclasses import dataclass

from .core_segmentation import Segment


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
