from __future__ import annotations

import queue
import os
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicebridge.app import VoiceBridgeApp  # noqa: E402
from voicebridge.core import AppState, InferenceQueue, RevisionGate, Segmenter, TranscriptBuffer  # noqa: E402
from voicebridge.runtime import (  # noqa: E402
    CaptureService,
    InferenceWorker,
    RecognitionResult,
    RuntimeDiagnostics,
    RuntimeErrorEvent,
    SileroVad,
    load_external_transcriber_class,
)


MODEL_DIR = Path(os.environ.get(
    "HAAS_ASR_MODEL_DIR", str(ROOT / "models" / "Haas-ja-v1.5-int8")
)).expanduser()
VAD_MODEL = Path(os.environ.get(
    "VOICEBRIDGE_VAD_MODEL", str(ROOT / "models" / "silero_vad.onnx")
)).expanduser()
AUDIO_PATH = Path(os.environ.get("VOICEBRIDGE_TEST_AUDIO", str(ROOT / "audio.wav"))).expanduser()


class RecordingSileroVad(SileroVad):
    def __init__(self, model_path: Path) -> None:
        super().__init__(model_path)
        self.probabilities: list[float] = []

    def probability(self, samples: np.ndarray) -> float:
        result = super().probability(samples)
        self.probabilities.append(result)
        return result


class RealAudioPipelineIntegrationTests(unittest.TestCase):
    def test_audio_wav_flows_through_vad_segmenter_asr_event_and_buffer(self) -> None:
        if not AUDIO_PATH.is_file():
            self.skipTest("実モデル統合テスト用音声がありません: VOICEBRIDGE_TEST_AUDIO")
        if not MODEL_DIR.is_dir():
            self.skipTest("外部 Haas モデルがありません: HAAS_ASR_MODEL_DIR")
        if not VAD_MODEL.is_file():
            self.skipTest("Silero VAD モデルがありません: VOICEBRIDGE_VAD_MODEL")
        try:
            OnnxTranscriber = load_external_transcriber_class()
        except (FileNotFoundError, RuntimeError) as exc:
            self.skipTest(f"外部 Haas-ASR backend がありません: {exc}")

        audio, sample_rate = sf.read(AUDIO_PATH, dtype="float32")
        self.assertEqual(sample_rate, Segmenter.SAMPLE_RATE)
        self.assertEqual(audio.ndim, 1)
        audio = np.concatenate((audio, np.zeros(sample_rate * 2, dtype=np.float32)))

        diagnostics = RuntimeDiagnostics()
        vad = RecordingSileroVad(VAD_MODEL)
        jobs = InferenceQueue()
        events: queue.Queue[object] = queue.Queue()
        capture = CaptureService(
            vad,
            jobs,
            events,
            app_state=AppState(),
            device=None,
            diagnostics=diagnostics,
        )

        # Each callback is one real 512-sample mono microphone block. No device is opened.
        for start in range(0, audio.size, Segmenter.FRAME_SAMPLES):
            frame = audio[start : start + Segmenter.FRAME_SAMPLES]
            self.assertEqual(frame.size, Segmenter.FRAME_SAMPLES)
            capture.ingress.callback(frame[:, None], frame.size, None, None)
            block = capture.ingress.get(0)
            self.assertIsNotNone(block)
            capture._process_block(block)

        probabilities = np.asarray(vad.probabilities)
        self.assertEqual(probabilities.size, audio.size // Segmenter.FRAME_SAMPLES)
        self.assertGreaterEqual(float(probabilities.min()), 0.0)
        self.assertLessEqual(float(probabilities.max()), 1.0)
        self.assertGreater(float(probabilities.mean()), 0.05)
        self.assertLess(float(probabilities.mean()), 0.95)
        self.assertGreater(float(np.percentile(probabilities, 95)), 0.5)
        self.assertGreater(float(probabilities.max()), 0.5)
        self.assertGreater(int(np.count_nonzero(probabilities >= 0.5)), 0)
        final_count = jobs.confirmed_count
        self.assertGreater(final_count, 0)
        self.assertFalse(jobs.preview_pending)
        queued_finals = []
        while True:
            try:
                queued_finals.append(jobs.get_nowait())
            except queue.Empty:
                break
        self.assertEqual(len(queued_finals), final_count)
        self.assertTrue(all(item.final and item.audio.size > 0 for item in queued_finals))
        self.assertTrue(any(item.reason == "silence-final" for item in queued_finals))
        jobs.put(queued_finals[-1])

        transcriber = OnnxTranscriber(MODEL_DIR, provider="cpu", threads=2)
        transcriber._get_encoder()
        worker = InferenceWorker(
            jobs,
            events,
            transcriber.transcribe,
            threads=2,
            diagnostics=diagnostics,
        )
        worker.start()
        results: list[RecognitionResult] = []
        expected_results = 1
        try:
            deadline = time.monotonic() + 90.0
            while len(results) < expected_results and time.monotonic() < deadline:
                try:
                    event = events.get(
                        timeout=max(0.1, min(2.0, deadline - time.monotonic()))
                    )
                except queue.Empty:
                    continue
                if isinstance(event, RuntimeErrorEvent):
                    self.fail(event.detail)
                if isinstance(event, RecognitionResult):
                    results.append(event)
        finally:
            worker.stop()

        self.assertEqual(len(results), 1)
        self.assertTrue(any(result.text.strip() for result in results))

        app = object.__new__(VoiceBridgeApp)
        app.gate = RevisionGate()
        app.buffer = TranscriptBuffer()
        app._preview_segment = None
        app._last_final_asr_text = ""
        app.settings = SimpleNamespace(voice_commands_enabled=False, allow_voice_paste=False)
        app.runtime = SimpleNamespace(diagnostics=diagnostics, capture=capture)
        app._refresh_buffer = lambda: None
        app._set_status = lambda _text: None
        for result in results:
            VoiceBridgeApp._handle_recognition(app, result)

        self.assertTrue(app.buffer.text.strip())
        snapshot = diagnostics.snapshot()
        self.assertEqual(snapshot.input_frames, audio.size)
        self.assertEqual(snapshot.vad_frames, probabilities.size)
        self.assertEqual(snapshot.asr_completed, 1)
        self.assertNotEqual(snapshot.buffer_outcome, "GUIイベント配送待ち")


if __name__ == "__main__":
    unittest.main()
