from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicebridge.core import (  # noqa: E402
    AudioLevelMeter,
    MeterStatus,
    dbfs_from_samples,
    dbfs_to_percent,
)


class AudioLevelMathTests(unittest.TestCase):
    def test_rms_is_reported_in_dbfs_and_silence_has_a_finite_floor(self) -> None:
        self.assertAlmostEqual(dbfs_from_samples(np.full(512, 0.5, dtype=np.float32)), -6.0206, places=3)
        self.assertEqual(dbfs_from_samples(np.zeros(512, dtype=np.float32)), -120.0)

    def test_bar_conversion_is_clamped_to_its_visible_range(self) -> None:
        self.assertEqual(dbfs_to_percent(-90.0), 0.0)
        self.assertAlmostEqual(dbfs_to_percent(-30.0), 50.0)
        self.assertEqual(dbfs_to_percent(4.0), 100.0)


class AudioLevelMeterTests(unittest.TestCase):
    def test_not_started_and_stopped_have_no_fabricated_reading(self) -> None:
        meter = AudioLevelMeter()
        initial = meter.read(now=0.0)
        self.assertEqual(initial.status, MeterStatus.NOT_STARTED)
        self.assertIsNone(initial.dbfs)
        meter.set_status(MeterStatus.STARTING)
        meter.update(np.full(512, 0.25, dtype=np.float32), now=0.1)
        self.assertIsNotNone(meter.read(now=0.2).dbfs)
        meter.set_status(MeterStatus.STOPPED)
        stopped = meter.read(now=0.3)
        self.assertEqual(stopped.status, MeterStatus.STOPPED)
        self.assertIsNone(stopped.dbfs)
        self.assertEqual(stopped.bar_percent, 0.0)

    def test_active_silence_and_input_are_distinguishable_and_peak_is_collected(self) -> None:
        meter = AudioLevelMeter()
        meter.set_status(MeterStatus.STARTING)
        meter.update(np.zeros(512, dtype=np.float32), now=0.1)
        silent = meter.read(now=0.2)
        self.assertEqual(silent.status, MeterStatus.ACTIVE)
        self.assertFalse(silent.input_present)

        meter.update(np.full(512, 0.5, dtype=np.float32), now=0.3)
        audible = meter.read(now=0.4)
        self.assertTrue(audible.input_present)
        self.assertAlmostEqual(audible.dbfs or 0.0, -6.0206, places=3)
        self.assertAlmostEqual(audible.peak_dbfs or 0.0, -6.0206, places=3)

    def test_missing_callbacks_turn_an_active_stream_into_an_error(self) -> None:
        meter = AudioLevelMeter(stale_after=1.0)
        meter.set_status(MeterStatus.STARTING)
        meter.update(np.full(512, 0.1, dtype=np.float32), now=5.0)
        reading = meter.read(now=6.1)
        self.assertEqual(reading.status, MeterStatus.ERROR)
        self.assertIsNone(reading.dbfs)
        self.assertIn("入力", reading.detail)


if __name__ == "__main__":
    unittest.main()
