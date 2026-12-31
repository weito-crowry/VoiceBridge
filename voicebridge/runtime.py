from __future__ import annotations

import os
import queue
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from voicebridge.core import (
    AudioLevelMeter,
    AppState,
    InferenceQueue,
    MeterStatus,
    QueueBarrier,
    Segment,
    Segmenter,
    Settings,
    reusable_preview,
)
from voicebridge.runtime_capture import AudioIngress, CaptureService
from voicebridge.runtime_diagnostics import RuntimeDiagnostics
from voicebridge.runtime_events import (
    AudioLoss,
    BarrierReached,
    CaptureBlock,
    CaptureModeChanged,
    FenceRequest,
    RecognitionResult,
    RuntimeDiagnosticSnapshot,
    RuntimeErrorEvent,
)
from voicebridge.runtime_inference import InferenceWorker, threadpool_limits
from voicebridge.runtime_recording import (
    ManualAudioState,
    ManualRecordingBuffer,
    ManualRecordingSnapshot,
)
from voicebridge.runtime_vad import SileroVad

@dataclass
class LoadedRuntime:
    transcriber: Any
    capture: CaptureService
    inference: InferenceWorker
    capture_started: bool = True
    diagnostics: RuntimeDiagnostics | None = None

def load_external_transcriber_class() -> Any:
    """Load the ONNX adapter from the separately maintained Haas-ASR checkout."""
    backend_root = os.environ.get("HAAS_ASR_BACKEND_PATH")
    if backend_root:
        backend_path = Path(backend_root).expanduser().resolve()
        if not backend_path.is_dir():
            raise FileNotFoundError(
                f"Haas-ASR backend path does not exist: {backend_path}"
            )
        backend_text = str(backend_path)
        if backend_text in sys.path:
            sys.path.remove(backend_text)
        sys.path.insert(0, backend_text)
    try:
        from ondevice.onnx.run import OnnxTranscriber
    except ImportError as exc:
        detail = (
            "Haas-ASR ONNX backend is unavailable. Install a compatible backend "
            "or set HAAS_ASR_BACKEND_PATH to its source checkout."
        )
        raise RuntimeError(detail) from exc
    return OnnxTranscriber

def load_runtime(
    settings: Settings,
    events: queue.Queue[Any],
    app_state: AppState,
    *,
    root: Path,
    foreground_window: Callable[[], int | None] | None = None,
    cancel: threading.Event | None = None,
    start_capture: bool = True,
) -> LoadedRuntime:
    """Load both models once, then start the mic and the single recognition worker."""
    OnnxTranscriber = load_external_transcriber_class()

    configured_model_dir = os.environ.get("HAAS_ASR_MODEL_DIR", settings.model_dir)
    model_dir = (root / configured_model_dir).expanduser().resolve()
    if not model_dir.is_dir():
        raise FileNotFoundError(f"Haas ONNX モデルが見つかりません: {model_dir}")
    transcriber = OnnxTranscriber(model_dir, provider="cpu", threads=2)
    # OnnxTranscriber normally opens this session lazily; preload it for residency.
    transcriber._get_encoder()
    configured_vad_model = os.environ.get("VOICEBRIDGE_VAD_MODEL", settings.vad_model)
    vad = SileroVad((root / configured_vad_model).expanduser().resolve())
    if cancel is not None and cancel.is_set():
        raise RuntimeError("アプリ終了によりモデル読込を中止しました")
    jobs = InferenceQueue(overload_limit=4)
    diagnostics = RuntimeDiagnostics(
        threshold=settings.vad_threshold,
        end_silence_ms=settings.end_silence_ms,
    )
    inference = InferenceWorker(
        jobs,
        events,
        lambda samples: transcriber.transcribe(samples),
        threads=2,
        diagnostics=diagnostics,
    )
    capture = CaptureService(
        vad,
        jobs,
        events,
        app_state=app_state,
        device=settings.input_device,
        foreground_window=foreground_window,
        threshold=settings.vad_threshold,
        end_silence_ms=settings.end_silence_ms,
        diagnostics=diagnostics,
    )
    inference.start()
    if start_capture:
        try:
            if cancel is not None and cancel.is_set():
                raise RuntimeError("アプリ終了により録音開始を中止しました")
            capture.start()
        except Exception:
            inference.stop()
            raise
    return LoadedRuntime(
        transcriber,
        capture,
        inference,
        capture_started=start_capture,
        diagnostics=diagnostics,
    )
