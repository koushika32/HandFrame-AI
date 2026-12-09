"""
Unit tests for gestures/cycle.py -- CycleDetector (approach-triggered filter cycling).
"""

import unittest

from gestures.cycle import CycleDetector
from config import CYCLE_APPROACH_THRESH, CYCLE_SEPARATE_THRESH, CYCLE_COOLDOWN


class TestCycleDetector(unittest.TestCase):
    def setUp(self):
        self.detector = CycleDetector(
            approach_thresh=CYCLE_APPROACH_THRESH,
            separate_thresh=CYCLE_SEPARATE_THRESH,
            cooldown=CYCLE_COOLDOWN,
        )

    def test_approach_triggers_single_cycle(self):
        """When hands approach closer than approach threshold, cycle fires exactly once."""
        t0 = 100.0
        # Hands start far apart (2.0 palm scales > 1.10) -> armed
        self.assertFalse(self.detector.update(2.0, t0))

        # Hands moving closer (0.8 palm scales > 0.55)
        self.assertFalse(self.detector.update(0.8, t0 + 0.1))

        # Hands cross approach threshold (0.4 <= 0.55) -> FIRES
        fired = self.detector.update(0.4, t0 + 0.2)
        self.assertTrue(fired, "Cycle should fire when hands approach below threshold")

        # Hands stay close (0.35 palm scales) -> does NOT fire again (disarmed)
        self.assertFalse(self.detector.update(0.35, t0 + 0.3))
        self.assertFalse(self.detector.update(0.30, t0 + 0.4))

    def test_rearm_after_separation(self):
        """Hands must separate past separate threshold to re-arm for another cycle."""
        t0 = 100.0
        # 1. First cycle
        self.assertFalse(self.detector.update(2.0, t0))
        self.assertTrue(self.detector.update(0.4, t0 + 0.1))

        # 2. Hands move apart to 0.8 (not yet past separate_thresh = 1.10)
        self.assertFalse(self.detector.update(0.8, t0 + 0.6))
        # Approaching again without separating past 1.10 should NOT fire
        self.assertFalse(self.detector.update(0.4, t0 + 0.8))

        # 3. Hands separate fully past separate_thresh (1.3 >= 1.10) -> re-arms
        self.assertFalse(self.detector.update(1.3, t0 + 1.2))

        # 4. Approaching again now fires second cycle (> cooldown 0.4s later)
        self.assertTrue(self.detector.update(0.4, t0 + 1.8), "Second cycle should fire after separation")

    def test_cooldown_enforcement(self):
        """Cycle cannot fire twice faster than cooldown even if separated rapidly."""
        t0 = 100.0
        # First cycle at t0
        self.assertFalse(self.detector.update(2.0, t0))
        self.assertTrue(self.detector.update(0.4, t0 + 0.05))

        # Rapid separation within 0.1s (< cooldown 0.4s)
        self.assertFalse(self.detector.update(2.0, t0 + 0.15))
        # Rapid approach at t0 + 0.25s (< 0.4s cooldown)
        self.assertFalse(self.detector.update(0.4, t0 + 0.25), "Must not fire within cooldown")

        # Approach after cooldown expires (> 0.4s later at t0 + 0.60s)
        self.assertTrue(self.detector.update(0.4, t0 + 0.60), "Must fire after cooldown expires")

    def test_reset_method(self):
        """reset() re-arms the detector when hands are lost."""
        t0 = 100.0
        self.assertFalse(self.detector.update(2.0, t0))
        self.assertTrue(self.detector.update(0.4, t0 + 0.1))

        # Detector is now disarmed
        self.assertFalse(self.detector._armed)

        # Reset called
        self.detector.reset()
        self.assertTrue(self.detector._armed)

    def test_debug_state(self):
        """debug_state() returns all required telemetry keys."""
        state = self.detector.debug_state(now=10.0)
        self.assertIn("armed", state)
        self.assertIn("dist", state)
        self.assertIn("cooldown_left", state)


if __name__ == "__main__":
    unittest.main()
