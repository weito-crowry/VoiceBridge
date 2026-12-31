from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicebridge.core import (  # noqa: E402
    AppState,
    CaptureMode,
    InferenceQueue,
    RevisionGate,
    Segment,
    Segmenter,
    Settings,
    TranscriptBuffer,
    deduplicate_overlap,
    normalize_wake_word,
    parse_voice_command,
    reusable_preview,
    transfer_action_for_focus,
    vad_sensitivity_from_threshold,
    vad_threshold_from_sensitivity,
    validate_wake_words,
)
from voicebridge import (  # noqa: E402
    core as core_api,
    core_audio,
    core_commands,
    core_inference,
    core_segmentation,
    core_settings,
    core_state,
)


def segment(
    segment_id: int,
    revision: int,
    text: str = "",
    *,
    start: int = 0,
    end: int = 512,
    final: bool = False,
) -> Segment:
    return Segment(
        segment_id=segment_id,
        revision=revision,
        audio=np.zeros(end - start, dtype=np.float32),
        start_sample=start,
        end_sample=end,
        final=final,
    )


class AppStateTests(unittest.TestCase):
    def test_pause_keeps_resume_monitoring_and_exit_releases_capture(self) -> None:
        state = AppState()
        self.assertEqual(state.mode, CaptureMode.ACTIVE)
        state.pause()
        self.assertEqual(state.mode, CaptureMode.PAUSED_MONITORING)
        self.assertTrue(state.monitoring_for_voice_resume)
        state.resume()
        self.assertEqual(state.mode, CaptureMode.ACTIVE)
        state.stop()
        self.assertEqual(state.mode, CaptureMode.STOPPED)
        self.assertFalse(state.monitoring_for_voice_resume)


class TranscriptBufferTests(unittest.TestCase):
    def test_last_speech_can_be_cancelled_without_removing_earlier_text(self) -> None:
        buffer = TranscriptBuffer()
        buffer.append_speech(1, "今日は")
        buffer.append_speech(2, "晴れです。")
        self.assertTrue(buffer.undo_last_speech())
        self.assertEqual(buffer.text, "今日は")

    def test_clear_is_recoverable_with_undo(self) -> None:
        buffer = TranscriptBuffer()
        buffer.append_speech(1, "復元する文章")
        buffer.clear()
        self.assertEqual(buffer.text, "")
        self.assertTrue(buffer.undo())
        self.assertEqual(buffer.text, "復元する文章")

    def test_paste_removes_only_transferred_prefix_and_is_undoable(self) -> None:
        buffer = TranscriptBuffer()
        buffer.append_speech(1, "転送分")
        sent = buffer.text
        buffer.append_speech(2, "後から来た発話")
        self.assertTrue(buffer.remove_transferred_prefix(sent))
        self.assertEqual(buffer.text, "後から来た発話")
        self.assertTrue(buffer.undo())
        self.assertEqual(buffer.text, "転送分後から来た発話")


class VoiceCommandTests(unittest.TestCase):
    def test_command_is_removed_only_when_it_is_a_strict_trailing_phrase(self) -> None:
        parsed = parse_voice_command("明日の予定、ハース、コピー。")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.action, "copy")
        self.assertEqual(parsed.content, "明日の予定")
        self.assertIsNone(parse_voice_command("ハース、コピーしてから出かける"))
        self.assertEqual(parse_voice_command("ハースコピー").action, "copy")
        self.assertIsNone(parse_voice_command("発話ハースコピー"))

    def test_voice_paste_is_detected_but_disabled_by_default(self) -> None:
        parsed = parse_voice_command("ハース、貼り付け")
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.action, "paste")
        self.assertFalse(parsed.enabled)
        allowed = parse_voice_command("ハース、貼り付け", allow_paste=True)
        self.assertTrue(allowed.enabled)

    def test_registered_aliases_match_nfkc_and_kana_without_changing_content(self) -> None:
        wake_words = ("大和", "ヤマト", "やまと")
        parsed = parse_voice_command("明日の予定，ﾔﾏﾄ、コピー。", wake_words=wake_words)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.action, "copy")
        self.assertEqual(parsed.content, "明日の予定")
        self.assertEqual(normalize_wake_word("やまと"), normalize_wake_word("ﾔﾏﾄ"))
        self.assertEqual(normalize_wake_word("那由多"), "ナユタ")
        self.assertEqual(normalize_wake_word("那由他"), "ナユタ")
        self.assertEqual(normalize_wake_word("なゆた"), "ナユタ")
        self.assertEqual(normalize_wake_word("ナユタ"), "ナユタ")
        chained = parse_voice_command("明日の予定、那由多コピー", wake_words=("なゆた",))
        self.assertIsNotNone(chained)
        self.assertEqual(chained.content, "明日の予定")

    def test_kanji_names_match_only_when_explicitly_registered(self) -> None:
        wake_words = ("神楽", "かぐら", "那由多", "那由他", "なゆた")
        self.assertEqual(
            parse_voice_command("神楽、表示", wake_words=wake_words).action,
            "show",
        )
        self.assertEqual(
            parse_voice_command("なゆた、コピー", wake_words=wake_words).action,
            "copy",
        )
        self.assertEqual(
            parse_voice_command("那由多コピー", wake_words=("なゆた",)).action,
            "copy",
        )
        self.assertIsNone(parse_voice_command("那由子、コピー", wake_words=wake_words))

    def test_custom_wake_words_keep_strict_command_boundaries(self) -> None:
        wake_words = ("ヤマト", "大和")
        self.assertEqual(
            parse_voice_command("ヤマトコピー", wake_words=wake_words).action,
            "copy",
        )
        self.assertIsNone(parse_voice_command("予定ヤマト、コピー", wake_words=wake_words))
        self.assertIsNone(parse_voice_command("ヤマト、コピーして", wake_words=wake_words))
        self.assertIsNone(parse_voice_command("ヤマトコピーして", wake_words=wake_words))


class SegmenterTests(unittest.TestCase):
    def test_configurable_vad_threshold_and_end_silence_keep_frame_boundary(self) -> None:
        segmenter = Segmenter(threshold=0.8, end_silence_ms=160)
        speech = np.full(512, 0.1, dtype=np.float32)
        silence = np.zeros(512, dtype=np.float32)
        for _ in range(4):
            segmenter.feed(speech, 0.7)
        self.assertFalse(segmenter.active)
        for _ in range(3):
            segmenter.feed(speech, 0.8)
        self.assertTrue(segmenter.active)
        finals = []
        for _ in range(5):
            finals.extend(segmenter.feed(silence, 0.1))
        self.assertEqual(segmenter.final_silence_samples, 5 * 512)
        self.assertTrue(any(item.final for item in finals))

    def test_threshold_change_discards_candidate_frames_from_previous_setting(self) -> None:
        segmenter = Segmenter(threshold=0.5)
        frame = np.full(512, 0.1, dtype=np.float32)
        segmenter.feed(frame, 0.8)
        segmenter.feed(frame, 0.8)
        self.assertEqual(segmenter.candidate_frames, 2)

        segmenter.set_detection_settings(threshold=0.9, end_silence_ms=800)
        self.assertEqual(segmenter.candidate_frames, 0)
        segmenter.feed(frame, 0.8)
        self.assertFalse(segmenter.active)
        for _ in range(3):
            segmenter.feed(frame, 0.9)
        self.assertTrue(segmenter.active)

    def test_start_preroll_and_silence_preview_then_final(self) -> None:
        segmenter = Segmenter()
        silence = np.zeros(512, dtype=np.float32)
        speech = np.full(512, 0.1, dtype=np.float32)
        for _ in range(10):
            self.assertEqual(segmenter.feed(silence, 0.01), [])
        segmenter.feed(speech, 0.9)
        segmenter.feed(speech, 0.9)
        segmenter.feed(speech, 0.9)
        expected_start = 10 * 512 - 4800
        self.assertEqual(segmenter.active_start_sample, expected_start)
        self.assertEqual(segmenter.active_samples, 4800 + 3 * 512)

        preview_events = []
        for _ in range(10):
            preview_events.extend(segmenter.feed(silence, 0.01))
        self.assertEqual(len(preview_events), 1)
        self.assertFalse(preview_events[0].final)
        self.assertEqual(preview_events[0].reason, "silence-preview")

        final_events = []
        for _ in range(15):
            final_events.extend(segmenter.feed(silence, 0.01))
        finals = [item for item in final_events if item.final]
        self.assertEqual(len(finals), 1)
        self.assertEqual(finals[0].reason, "silence-final")
        self.assertEqual(finals[0].audio.size, 4800 + 3 * 512 + 3200)

    def test_two_second_speech_preview_and_fifteen_second_split_overlap_one_second(self) -> None:
        segmenter = Segmenter()
        silence = np.zeros(512, dtype=np.float32)
        speech = np.full(512, 0.1, dtype=np.float32)
        for _ in range(10):
            segmenter.feed(silence, 0.01)
        segmenter.feed(speech, 0.9)
        segmenter.feed(speech, 0.9)
        segmenter.feed(speech, 0.9)
        previews = []
        for _ in range(63):
            previews.extend(segmenter.feed(speech, 0.9))
        self.assertTrue(any(not item.final and item.reason == "speech-preview" for item in previews))

        events = []
        while not any(item.final and item.reason == "max-duration" for item in events):
            events.extend(segmenter.feed(speech, 0.9))
        forced = [item for item in events if item.final and item.reason == "max-duration"]
        self.assertEqual(len(forced), 1)
        self.assertEqual(forced[0].audio.size, 15 * 16000)
        self.assertEqual(segmenter.active_overlap_samples, 16000)
        self.assertTrue(np.array_equal(segmenter.active_audio[:16000], forced[0].audio[-16000:]))

    def test_pause_silence_timer_continues_across_forced_split(self) -> None:
        segmenter = Segmenter()
        silence = np.zeros(512, dtype=np.float32)
        speech = np.full(512, 0.1, dtype=np.float32)
        for _ in range(10):
            segmenter.feed(silence, 0.01)
        for _ in range(3):
            segmenter.feed(speech, 0.9)
        while segmenter.active_samples < segmenter.MAX_SEGMENT_SAMPLES - 15 * 512:
            segmenter.feed(speech, 0.9)
        forced = []
        for _ in range(15):
            forced.extend(segmenter.feed(silence, 0.01))
        self.assertTrue(any(item.final and item.reason == "max-duration" for item in forced))
        final = []
        for _ in range(10):
            final.extend(segmenter.feed(silence, 0.01))
        self.assertTrue(any(item.final and item.reason == "silence-final" for item in final))


class InferenceQueueTests(unittest.TestCase):
    def test_confirmed_jobs_are_fifo_and_take_priority_over_latest_preview(self) -> None:
        queue = InferenceQueue(overload_limit=1)
        queue.put(segment(1, 1))
        queue.put(segment(2, 1, final=True))
        queue.put(segment(3, 1, final=True))
        self.assertTrue(queue.overloaded)
        self.assertEqual(queue.get_nowait().segment_id, 2)
        self.assertEqual(queue.get_nowait().segment_id, 3)
        self.assertEqual(queue.get_nowait().segment_id, 1)

    def test_provisional_jobs_are_latest_wins(self) -> None:
        queue = InferenceQueue()
        queue.put(segment(1, 1))
        queue.put(segment(1, 2, end=1024))
        item = queue.get_nowait()
        self.assertEqual(item.revision, 2)
        self.assertEqual(item.end_sample, 1024)


class RevisionAndReuseTests(unittest.TestCase):
    def test_old_revision_and_post_final_preview_are_rejected(self) -> None:
        gate = RevisionGate()
        self.assertTrue(gate.accept(segment(7, 2)))
        self.assertFalse(gate.accept(segment(7, 1)))
        self.assertTrue(gate.accept(segment(7, 3, final=True)))
        self.assertFalse(gate.accept(segment(7, 4)))

    def test_preview_is_reused_only_for_identical_audio_range(self) -> None:
        preview = segment(3, 4, start=100, end=900)
        same = segment(3, 5, start=100, end=900, final=True)
        extended = segment(3, 5, start=100, end=901, final=True)
        self.assertEqual(reusable_preview(preview, same, "結果"), "結果")
        self.assertIsNone(reusable_preview(preview, extended, "結果"))

    def test_overlap_removal_is_conservative_for_short_repeats(self) -> None:
        self.assertEqual(deduplicate_overlap("前の文を見てください", "を見てください。次です"), "。次です")
        self.assertEqual(deduplicate_overlap("はい", "はい、次です"), "はい、次です")


class TransferAndSettingsTests(unittest.TestCase):
    def test_focus_change_turns_paste_into_copy_only(self) -> None:
        self.assertEqual(transfer_action_for_focus("paste", 101, 101), "paste")
        self.assertEqual(transfer_action_for_focus("paste", 101, 202), "copy")
        self.assertEqual(transfer_action_for_focus("copy", 101, 202), "copy")

    def test_settings_defaults_and_serialization_contain_no_transcript(self) -> None:
        settings = Settings()
        payload = settings.to_dict()
        self.assertFalse(settings.allow_voice_paste)
        self.assertEqual(settings.asr_threads, 2)
        self.assertEqual(settings.vad_threshold, 0.5)
        self.assertEqual(settings.end_silence_ms, 800)
        self.assertEqual(payload["hotkeys"]["copy"], "Ctrl+Alt+C")
        restored = Settings.from_dict({"vad_threshold": 0.72, "end_silence_ms": 640})
        self.assertEqual(restored.vad_threshold, 0.72)
        self.assertEqual(restored.end_silence_ms, 640)
        self.assertNotIn("vad_sensitivity", payload)
        self.assertNotIn("transcript", payload)
        self.assertNotIn("history", payload)

    def test_wake_word_settings_preserve_defaults_and_legacy_config_compatibility(self) -> None:
        defaults = Settings()
        self.assertEqual(defaults.wake_word_primary, "ハース")
        self.assertEqual(defaults.wake_word_aliases, [])
        restored = Settings.from_dict({"voice_commands_enabled": True})
        self.assertEqual(restored.wake_words, ("ハース",))
        custom = Settings.from_dict(
            {"wake_word_primary": "大和", "wake_word_aliases": ["ヤマト", "やまと"]}
        )
        self.assertEqual(custom.wake_words, ("大和", "ヤマト", "やまと"))
        self.assertEqual(Settings.from_dict(custom.to_dict()).wake_words, custom.wake_words)

    def test_wake_word_validation_rejects_empty_duplicate_and_separator_names(self) -> None:
        with self.assertRaisesRegex(ValueError, "主名称"):
            validate_wake_words("  ", [])
        with self.assertRaisesRegex(ValueError, "重複"):
            validate_wake_words("ヤマト", ["ﾔﾏﾄ"])
        with self.assertRaisesRegex(ValueError, "空"):
            validate_wake_words("ハース", [""])
        with self.assertRaisesRegex(ValueError, "区切り記号"):
            validate_wake_words("ハース、コピー", [])

    def test_invalid_saved_wake_word_data_falls_back_to_legacy_default(self) -> None:
        restored = Settings.from_dict(
            {"wake_word_primary": "ヤマト", "wake_word_aliases": ["ﾔﾏﾄ"]}
        )
        self.assertEqual(restored.wake_words, ("ハース",))

    def test_vad_sensitivity_mapping_matches_threshold_endpoints_and_default(self) -> None:
        self.assertEqual(vad_threshold_from_sensitivity(0), 0.9)
        self.assertEqual(vad_threshold_from_sensitivity(50), 0.5)
        self.assertEqual(vad_threshold_from_sensitivity(100), 0.1)
        self.assertEqual(vad_sensitivity_from_threshold(0.9), 0)
        self.assertEqual(vad_sensitivity_from_threshold(0.5), 50)
        self.assertEqual(vad_sensitivity_from_threshold(0.1), 100)
        self.assertEqual(vad_sensitivity_from_threshold(0.72), 23)

    def test_vad_sensitivity_mapping_rejects_out_of_range_values(self) -> None:
        with self.assertRaises(ValueError):
            vad_threshold_from_sensitivity(101)
        with self.assertRaises(ValueError):
            vad_sensitivity_from_threshold(0.0)


class CoreCompatibilityTests(unittest.TestCase):
    def test_core_reexports_public_symbols_by_identity(self) -> None:
        modules_and_names = (
            (core_audio, (
                "AudioLevelMeter",
                "AudioLevelReading",
                "MeterStatus",
                "dbfs_from_samples",
                "dbfs_to_percent",
                "vad_sensitivity_from_threshold",
                "vad_threshold_from_sensitivity",
            )),
            (core_commands, (
                "ParsedCommand",
                "normalize_wake_word",
                "parse_voice_command",
                "prepare_wake_word_reading",
                "validate_wake_words",
            )),
            (core_inference, (
                "InferenceQueue",
                "QueueBarrier",
                "RevisionGate",
                "deduplicate_overlap",
                "reusable_preview",
                "transfer_action_for_focus",
            )),
            (core_segmentation, ("Segment", "Segmenter")),
            (core_settings, ("Settings",)),
            (core_state, ("AppState", "BufferEntry", "CaptureMode", "TranscriptBuffer")),
        )
        for module, names in modules_and_names:
            for name in names:
                with self.subTest(name=name):
                    self.assertIs(getattr(core_api, name), getattr(module, name))

    def test_segment_type_is_shared_with_inference_module(self) -> None:
        self.assertIs(core_inference.Segment, core_segmentation.Segment)

    def test_command_exports_use_one_converter_module_state(self) -> None:
        command_globals = vars(core_commands)
        self.assertIs(core_api.normalize_wake_word.__globals__, command_globals)
        self.assertIs(core_api.prepare_wake_word_reading.__globals__, command_globals)
        self.assertIs(core_commands._reading_converter.__globals__, command_globals)
        self.assertIs(command_globals["_READING_CONVERTER_LOCK"], core_commands._READING_CONVERTER_LOCK)


if __name__ == "__main__":
    unittest.main()
