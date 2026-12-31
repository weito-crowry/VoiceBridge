"""Compatibility exports for VoiceBridge's core public API."""
from __future__ import annotations

from .core_audio import (
    AudioLevelMeter,
    AudioLevelReading,
    MeterStatus,
    dbfs_from_samples,
    dbfs_to_percent,
    vad_sensitivity_from_threshold,
    vad_threshold_from_sensitivity,
)
from .core_commands import (
    ParsedCommand,
    normalize_wake_word,
    parse_voice_command,
    prepare_wake_word_reading,
    validate_wake_words,
)
from .core_inference import (
    InferenceQueue,
    QueueBarrier,
    RevisionGate,
    deduplicate_overlap,
    reusable_preview,
    transfer_action_for_focus,
)
from .core_segmentation import Segment, Segmenter
from .core_settings import Settings
from .core_state import AppState, BufferEntry, CaptureMode, TranscriptBuffer
