from __future__ import annotations

import queue
import os
import sys
import threading
from types import SimpleNamespace
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicebridge.core import AppState, InferenceQueue, MeterStatus, QueueBarrier, Segment, Segmenter  # noqa: E402
from voicebridge.runtime import (  # noqa: E402
    CaptureBlock,
    AudioIngress,
    BarrierReached,
    CaptureService,
    InferenceWorker,
    ManualAudioState,
    ManualRecordingBuffer,
    RecognitionResult,
    RuntimeDiagnostics,
    RuntimeErrorEvent,
    SileroVad,
)
from voicebridge import runtime as runtime_module  # noqa: E402
from voicebridge import (  # noqa: E402
    runtime_capture,
    runtime_diagnostics,
    runtime_events,
    runtime_inference,
    runtime_recording,
    runtime_vad,
)


class FakeVad:
    def reset(self) -> None:
        pass

    def probability(self, _samples: np.ndarray) -> float:
        return 0.9


class RuntimeCompatibilityTests(unittest.TestCase):
    def test_runtime_reexports_the_original_runtime_types(self) -> None:
        moved_types = (
            ("AudioIngress", runtime_capture),
            ("CaptureService", runtime_capture),
            ("RuntimeDiagnostics", runtime_diagnostics),
            ("RecognitionResult", runtime_events),
            ("BarrierReached", runtime_events),
            ("AudioLoss", runtime_events),
            ("RuntimeErrorEvent", runtime_events),
            ("CaptureModeChanged", runtime_events),
            ("CaptureBlock", runtime_events),
            ("FenceRequest", runtime_events),
            ("RuntimeDiagnosticSnapshot", runtime_events),
            ("InferenceWorker", runtime_inference),
            ("ManualAudioState", runtime_recording),
            ("ManualRecordingSnapshot", runtime_recording),
            ("ManualRecordingBuffer", runtime_recording),
            ("SileroVad", runtime_vad),
        )
        for name, owner in moved_types:
            with self.subTest(name=name):
                self.assertIs(getattr(runtime_module, name), getattr(owner, name))


class AudioIngressTests(unittest.TestCase):
    def test_meter_reads_the_existing_callback_block_without_another_stream(self) -> None:
        ingress = AudioIngress()
        ingress.meter.set_status(MeterStatus.STARTING)
        frame = np.full((512, 1), 0.25, dtype=np.float32)
        ingress.callback(frame, 512, None, None)
        reading = ingress.meter.read()
        queued = ingress.get(0)
        self.assertEqual(reading.status, MeterStatus.ACTIVE)
        self.assertAlmostEqual(reading.dbfs or 0.0, -12.0412, places=3)
        self.assertIsNotNone(queued)
        np.testing.assert_array_equal(queued.samples, frame.reshape(-1))

    def test_manual_recording_tags_existing_blocks_and_bypasses_vad(self) -> None:
        class CountingVad(FakeVad):
            calls = 0

            def probability(self, samples: np.ndarray) -> float:
                self.calls += 1
                return super().probability(samples)

        vad = CountingVad()
        jobs = InferenceQueue()
        events: queue.Queue[object] = queue.Queue()
        service = CaptureService(vad, jobs, events, app_state=AppState(), device=None)
        service.ingress.meter.set_status(MeterStatus.ACTIVE)
        self.assertTrue(service.start_manual_recording())
        for _ in range(5):
            frame = np.full((512, 1), 0.1, dtype=np.float32)
            service.ingress.callback(frame, 512, None, None)
            block = service.ingress.get(0)
            self.assertEqual(block.manual_samples, 512)
            service._process_block(block)
        self.assertEqual(vad.calls, 0)
        self.assertEqual(jobs.confirmed_count, 0)
        self.assertTrue(service.stop_manual_recording())
        self.assertEqual(service.manual_snapshot.state, ManualAudioState.READY)

        for _ in range(3):
            frame = np.full((512, 1), 0.1, dtype=np.float32)
            service.ingress.callback(frame, 512, None, None)
            service._process_block(service.ingress.get(0))
        self.assertEqual(vad.calls, 3)
        self.assertGreater(service.segmenter.active_samples, 0)

    def test_manual_recorder_retains_audio_until_explicit_recognition_or_discard(self) -> None:
        recorder = ManualRecordingBuffer()
        recorder.MAX_SECONDS = 1
        self.assertTrue(recorder.start())
        frame = np.arange(512, dtype=np.float32)
        self.assertEqual(recorder.append_from_callback(frame), 512)
        self.assertEqual(recorder.snapshot().state, ManualAudioState.RECORDING)
        self.assertTrue(recorder.stop())
        self.assertEqual(recorder.snapshot().state, ManualAudioState.READY)
        audio = recorder.take_audio()
        self.assertIsNotNone(audio)
        np.testing.assert_array_equal(audio, frame)
        recorder.fail("test failure")
        self.assertEqual(recorder.snapshot().state, ManualAudioState.READY)
        self.assertTrue(recorder.discard())
        self.assertEqual(recorder.snapshot().state, ManualAudioState.IDLE)

    def test_manual_recording_limit_is_explicit_and_never_silently_truncated(self) -> None:
        recorder = ManualRecordingBuffer()
        recorder.MAX_SECONDS = 1
        recorder.start()
        frame = np.ones(16_128, dtype=np.float32)
        accepted = recorder.append_from_callback(frame)
        snapshot = recorder.snapshot()
        self.assertEqual(accepted, 16_000)
        self.assertEqual(snapshot.samples, 16_000)
        self.assertTrue(snapshot.limit_reached)
        self.assertIn("上限1秒", snapshot.detail)
        self.assertEqual(snapshot.state, ManualAudioState.READY)

    def test_diagnostics_track_input_vad_queue_worker_result_and_buffer_outcome(self) -> None:
        diagnostics = RuntimeDiagnostics()
        diagnostics.record_input(512)
        segmenter = Segmenter()
        frame = np.full(512, 0.1, dtype=np.float32)
        for _ in range(3):
            segmenter.feed(frame, 0.9)
        diagnostics.record_vad(0.9, segmenter)
        segment = Segment(1, 1, frame, 0, 512, final=True)
        diagnostics.asr_started(segment)
        running = diagnostics.snapshot()
        self.assertTrue(running.asr_in_progress)
        self.assertEqual(running.input_frames, 512)
        self.assertEqual(running.vad_state, "発話中")
        diagnostics.asr_finished(segment, "認識結果", 0.125)
        diagnostics.record_buffer_outcome("確定認識 4 文字をバッファへ追加")
        finished = diagnostics.snapshot()
        self.assertFalse(finished.asr_in_progress)
        self.assertEqual(finished.asr_completed, 1)
        self.assertEqual(finished.latest_result, "認識結果")
        self.assertEqual(finished.latest_asr_ms, 125.0)
        self.assertIn("追加", finished.buffer_outcome)

    def test_asr_thread_exception_is_delivered_with_retryable_manual_audio(self) -> None:
        jobs = InferenceQueue()
        events: queue.Queue[object] = queue.Queue()
        diagnostics = RuntimeDiagnostics()
        recorder = ManualRecordingBuffer()
        recorder.start()
        audio = np.ones(512, dtype=np.float32)
        recorder.append_from_callback(audio)
        recorder.stop()
        audio = recorder.take_audio()
        self.assertIsNotNone(audio)

        def fail(_audio: np.ndarray) -> str:
            raise RuntimeError("simulated decode failure")

        worker = InferenceWorker(jobs, events, fail, diagnostics=diagnostics)
        segment = Segment(
            -1, 1, audio, 0, 512,
            final=True, reason="manual-recording", manual=True,
        )
        jobs.put(segment)
        worker.start()
        event = events.get(timeout=5)
        worker.stop()
        self.assertIsInstance(event, RuntimeErrorEvent)
        self.assertIn("simulated decode failure", event.detail)
        recorder.fail(event.detail)
        self.assertEqual(recorder.snapshot().state, ManualAudioState.READY)
        self.assertEqual(recorder.snapshot().samples, 512)
        snapshot = diagnostics.snapshot()
        self.assertEqual(snapshot.asr_failed, 1)
        self.assertIn("ONNX 認識エラー", snapshot.last_error)

    def test_full_callback_queue_counts_dropped_audio_and_preserves_sample_gap(self) -> None:
        ingress = AudioIngress(max_blocks=1)
        frame = np.zeros((512, 1), dtype=np.float32)
        ingress.callback(frame, 512, None, None)
        ingress.callback(frame, 512, None, None)
        self.assertEqual(ingress.dropped_blocks, 1)
        self.assertEqual(ingress.dropped_samples, 512)
        first = ingress.get(0)
        self.assertEqual(first.start_sample, 0)
        ingress.callback(frame, 512, None, None)
        third = ingress.get(0)
        self.assertEqual(third.start_sample, 1024)
        self.assertTrue(third.discontinuity)

    def test_portaudio_overflow_marks_the_next_audio_boundary(self) -> None:
        ingress = AudioIngress(max_blocks=2)
        frame = np.zeros((512, 1), dtype=np.float32)
        ingress.callback(frame, 512, None, SimpleNamespace(input_overflow=True))
        self.assertEqual(ingress.device_overflows, 1)
        self.assertTrue(ingress.get(0).discontinuity)


class SileroVadTests(unittest.TestCase):
    @unittest.skipUnless(
        Path(os.environ.get(
            "VOICEBRIDGE_VAD_MODEL",
            str(ROOT / "models" / "silero_vad.onnx"),
        )).is_file(),
        "Silero VAD ONNX model is supplied during local setup, not tracked in Git",
    )
    def test_downloaded_silero_model_runs_one_32ms_frame(self) -> None:
        model_path = Path(os.environ.get(
            "VOICEBRIDGE_VAD_MODEL",
            str(ROOT / "models" / "silero_vad.onnx"),
        ))
        vad = SileroVad(model_path)
        result = vad.probability(np.zeros(512, dtype=np.float32))
        self.assertGreaterEqual(result, 0.0)
        self.assertLessEqual(result, 1.0)
        self.assertEqual(vad.session.get_providers(), ["CPUExecutionProvider"])
        self.assertEqual(vad._context.shape, (64,))
        np.testing.assert_array_equal(vad._context, np.zeros(64, dtype=np.float32))
        frame = np.full(512, 0.125, dtype=np.float32)
        vad.probability(frame)
        np.testing.assert_array_equal(vad._context, frame[-64:])
        vad.reset()
        np.testing.assert_array_equal(vad._context, np.zeros(64, dtype=np.float32))


class InferenceWorkerTests(unittest.TestCase):
    def test_worker_loop_exception_is_delivered_to_diagnostics_and_gui_events(self) -> None:
        class BrokenQueue(InferenceQueue):
            def get(self, *, timeout: float | None = None) -> object:
                raise RuntimeError("simulated queue failure")

        events: queue.Queue[object] = queue.Queue()
        diagnostics = RuntimeDiagnostics()
        worker = InferenceWorker(BrokenQueue(), events, lambda _audio: "", diagnostics=diagnostics)
        worker.start()
        event = events.get(timeout=2)
        worker.stop()

        self.assertIsInstance(event, RuntimeErrorEvent)
        self.assertIn("simulated queue failure", event.detail)
        snapshot = diagnostics.snapshot()
        self.assertEqual(snapshot.asr_failed, 1)
        self.assertIn("ASR ワーカースレッドエラー", snapshot.last_error)

    def test_identical_preliminary_audio_is_reused_for_confirmation(self) -> None:
        jobs = InferenceQueue()
        events: queue.Queue[object] = queue.Queue()
        calls: list[int] = []

        def transcribe(audio: np.ndarray) -> str:
            calls.append(audio.size)
            return "先行結果"

        worker = InferenceWorker(jobs, events, transcribe)
        worker.start()
        audio = np.ones(512, dtype=np.float32)
        preview = Segment(1, 1, audio, 100, 612)
        final = Segment(1, 2, audio, 100, 612, final=True)
        jobs.put(preview)
        first = events.get(timeout=2)
        self.assertIsInstance(first, RecognitionResult)
        jobs.put(final)
        barrier = QueueBarrier(1, "copy", 99)
        jobs.put_barrier(barrier)
        second = events.get(timeout=2)
        third = events.get(timeout=2)
        worker.stop()
        self.assertIsInstance(second, RecognitionResult)
        self.assertTrue(second.reused_preview)
        self.assertIsInstance(third, BarrierReached)
        self.assertEqual(len(calls), 1)

    def test_fence_flushes_preceding_speech_before_transfer_barrier(self) -> None:
        jobs = InferenceQueue()
        events: queue.Queue[object] = queue.Queue()
        service = CaptureService(
            FakeVad(),
            jobs,
            events,
            app_state=AppState(),
            device=None,
            foreground_window=lambda: 77,
        )
        audio = np.full((3 * 512, 1), 0.1, dtype=np.float32)
        service.ingress.callback(audio, audio.shape[0], None, None)
        token = service.request_fence("paste", 77)
        service._process_block(service.ingress.get(0))
        service._drain_fences()
        first = jobs.get_nowait()
        second = jobs.get_nowait()
        self.assertTrue(first.final)
        self.assertEqual(first.reason, "hotkey-paste")
        self.assertIsInstance(second, QueueBarrier)
        self.assertEqual(second.token, token)
        self.assertEqual(second.target_window, 77)

    def test_audio_gap_finalizes_current_segment_and_reports_loss(self) -> None:
        jobs = InferenceQueue()
        events: queue.Queue[object] = queue.Queue()
        service = CaptureService(FakeVad(), jobs, events, app_state=AppState(), device=None)
        speech = np.full((3 * 512, 1), 0.1, dtype=np.float32)
        service._process_block(CaptureBlock(0, speech.reshape(-1)))
        silence = np.zeros(512, dtype=np.float32)
        service._process_block(CaptureBlock(1536, silence, discontinuity=True))
        finalized = jobs.get_nowait()
        loss = events.get_nowait()
        self.assertTrue(finalized.final)
        self.assertEqual(finalized.reason, "audio-gap")
        self.assertIn("欠落", loss.detail)


if __name__ == "__main__":
    unittest.main()
