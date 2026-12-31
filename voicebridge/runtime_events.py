from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from voicebridge.core import QueueBarrier, Segment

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

@dataclass(frozen=True)
class FenceRequest:
    token: int
    target_sample: int
    action: str
    target_window: int | None
