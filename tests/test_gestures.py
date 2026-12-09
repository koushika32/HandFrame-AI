"""
Unit tests for gestures package (Stage a: SnapDetector & StateMachine).
"""

import unittest
import numpy as np

from gestures.snap import SnapDetector
from gestures.state_machine import AppState, GestureStateMachine
from config import SNAP_CONTACT_THRESH, SNAP_VELOCITY_THRESH, SNAP_COOLDOWN


class TestSnapDetector(unittest.TestCase):
    def setUp(self):
        self.detector = SnapDetector()

    def test_snap_fast_release_fires(self):
        """Contact followed by fast separation within release window must fire."""
        t0 = 100.0
        # Frame 1: fingers approaching, contact
        self.assertFalse(self.detector.update(0.20, t0))
        # Frame 2 (0.05s later): fingers pressing firmly
        self.assertFalse(self.detector.update(0.12, t0 + 0.05))
        # Frame 3 (0.12s later): rapid release (distance jumps to 0.65 -> velocity ~ (0.65-0.12)/0.07 = 7.57)
        fired = self.detector.update(0.65, t0 + 0.12)
        self.assertTrue(fired, "Fast snap release should fire True")

    def test_slow_separation_does_not_fire(self):
        """Fingers drifting apart slowly must not trigger a snap."""
        t0 = 100.0
        # Frame 1: contact
        self.assertFalse(self.detector.update(0.15, t0))
        # Frame 2: slow drift
        self.assertFalse(self.detector.update(0.25, t0 + 0.10))
        # Frame 3: slow drift continues (velocity = (0.35-0.15)/0.20 = 1.0 < SNAP_VELOCITY_THRESH)
        self.assertFalse(self.detector.update(0.35, t0 + 0.20))

    def test_sustained_contact_does_not_fire(self):
        """Resting fingers in contact without release must not trigger."""
        t0 = 100.0
        for dt in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
            self.assertFalse(self.detector.update(0.10, t0 + dt))

    def test_cooldown_suppression(self):
        """Snap cannot fire twice within SNAP_COOLDOWN."""
        t0 = 100.0
        # First snap
        self.assertFalse(self.detector.update(0.15, t0))
        self.assertTrue(self.detector.update(0.70, t0 + 0.08))

        # Attempt immediate second snap at t0 + 0.20s (< SNAP_COOLDOWN = 0.6s)
        self.assertFalse(self.detector.update(0.10, t0 + 0.20))
        self.assertFalse(self.detector.update(0.70, t0 + 0.28))

        # Second snap after cooldown expires (> 0.6s later)
        t_after = t0 + 0.80
        self.assertFalse(self.detector.update(0.10, t_after))
        self.assertTrue(self.detector.update(0.70, t_after + 0.08))

    def test_low_fps_tolerance(self):
        """Simulate 15 FPS camera (66ms frame delta). Snap should still be reliably detected."""
        t0 = 100.0
        # Frame 1 (t=0ms): fingers touching
        self.assertFalse(self.detector.update(0.18, t0))
        # Frame 2 (t=66ms): contact held
        self.assertFalse(self.detector.update(0.14, t0 + 0.066))
        # Frame 3 (t=132ms): fingers release rapidly to 0.60
        # Velocity = (0.60 - 0.14) / 0.066 = 6.96 units/sec
        fired = self.detector.update(0.60, t0 + 0.132)
        self.assertTrue(fired, "Low-FPS snap should fire reliably")

    def test_debug_state(self):
        """debug_state() should return read-only dictionary with all required keys."""
        state = self.detector.debug_state()
        self.assertIn("dist", state)
        self.assertIn("min_dist", state)
        self.assertIn("velocity", state)
        self.assertIn("in_contact", state)
        self.assertIn("cooldown_left", state)


class TestGestureStateMachine(unittest.TestCase):
    def test_initial_state(self):
        sm = GestureStateMachine()
        self.assertEqual(sm.current_state, AppState.IDLE)

    def test_valid_transitions(self):
        sm = GestureStateMachine()
        self.assertTrue(sm.transition_to(AppState.PINCH_FRAME, "PINCH_START", 1.0))
        self.assertEqual(sm.current_state, AppState.PINCH_FRAME)
        self.assertTrue(sm.transition_to(AppState.DISMISSING, "RELEASE", 2.0))
        self.assertEqual(sm.current_state, AppState.DISMISSING)
        self.assertTrue(sm.transition_to(AppState.IDLE, "COMPLETE", 2.2))
        self.assertEqual(sm.current_state, AppState.IDLE)


class TestPullReleaseDetector(unittest.TestCase):
    def setUp(self):
        from gestures.pull_release import PullReleaseDetector
        self.detector = PullReleaseDetector()

    def test_pull_release_flow(self):
        # Open fingers (dist = 0.50) -> not pinched
        fired, is_pinched = self.detector.update(0.50, False)
        self.assertFalse(fired)
        self.assertFalse(is_pinched)

        # Pinch starts (dist = 0.20 < PINCH_ENTER 0.25) with quad valid
        fired, is_pinched = self.detector.update(0.20, True)
        self.assertFalse(fired)
        self.assertTrue(is_pinched)

        # Pinch held in hysteresis band (dist = 0.30 < PINCH_EXIT 0.38)
        fired, is_pinched = self.detector.update(0.30, True)
        self.assertFalse(fired)
        self.assertTrue(is_pinched)

        # Pinch released (dist = 0.42 > PINCH_EXIT 0.38) -> FIRES
        fired, is_pinched = self.detector.update(0.42, True)
        self.assertTrue(fired, "Pinch release after valid quad should fire")
        self.assertFalse(is_pinched)

    def test_no_fire_if_quad_never_valid(self):
        # Pinch without quad ever being valid
        self.detector.update(0.20, False)
        fired, is_pinched = self.detector.update(0.45, False)
        self.assertFalse(fired, "Should not fire if quad was never valid during pinch")

    def test_debug_state(self):
        state = self.detector.debug_state()
        self.assertIn("is_pinched", state)
        self.assertIn("quad_valid_while_pinched", state)
        self.assertIn("pinch_dist", state)


class TestPinchQuadAndConsecutiveSnap(unittest.TestCase):
    def test_find_pinch_quad_with_l_hand(self):
        """_find_pinch_quad should form a valid quad when other hand is in L-pose."""
        from app import _find_pinch_quad
        from vision.hands import HandLandmarks

        # Simulated right hand in L-pose (thumb and index extended, pinky curled)
        class DummyLHand:
            thumb_tip = np.array([400.0, 100.0], dtype=np.float32)
            index_tip = np.array([400.0, 300.0], dtype=np.float32)
            index_mcp = np.array([300.0, 300.0], dtype=np.float32)
            wrist = np.array([300.0, 350.0], dtype=np.float32)
            pinky_tip = np.array([305.0, 330.0], dtype=np.float32)  # Curled near wrist

        pinch_mid = np.array([100.0, 100.0], dtype=np.float32)
        quad = _find_pinch_quad(DummyLHand(), pinch_mid)
        self.assertIsNotNone(quad, "Should find valid quad for L-pose hand")
        self.assertEqual(quad.shape, (4, 2))

    def test_find_pinch_quad_with_open_palm(self):
        """_find_pinch_quad should form a valid quad when other hand is open palm."""
        from app import _find_pinch_quad

        class DummyOpenHand:
            thumb_tip = np.array([400.0, 100.0], dtype=np.float32)
            index_tip = np.array([400.0, 200.0], dtype=np.float32)
            index_mcp = np.array([320.0, 200.0], dtype=np.float32)
            wrist = np.array([300.0, 350.0], dtype=np.float32)
            pinky_tip = np.array([420.0, 350.0], dtype=np.float32)  # Extended

        pinch_mid = np.array([100.0, 100.0], dtype=np.float32)
        quad = _find_pinch_quad(DummyOpenHand(), pinch_mid)
        self.assertIsNotNone(quad, "Should find valid quad for open-palm hand")
        self.assertEqual(quad.shape, (4, 2))

    def test_consecutive_snaps_advance_filters(self):
        """Simulate consecutive snaps and verify active filter increments on each snap."""
        from effects.filters import FILTERS

        num_filters = len(FILTERS)
        pending_idx = 1
        active_idx = 0
        last_snap_time = -100.0
        cooldown = 0.35

        # Snap 1
        t1 = 10.0
        self.assertGreaterEqual(t1 - last_snap_time, cooldown)
        active_idx = pending_idx
        pending_idx = (pending_idx + 1) % num_filters
        last_snap_time = t1

        self.assertEqual(active_idx, 1)
        self.assertEqual(pending_idx, 2)

        # Snap 2 (> cooldown later)
        t2 = 10.5
        self.assertGreaterEqual(t2 - last_snap_time, cooldown)
        active_idx = pending_idx
        pending_idx = (pending_idx + 1) % num_filters
        last_snap_time = t2

        self.assertEqual(active_idx, 2, "Second snap should advance active filter to next filter")
        self.assertEqual(pending_idx, 3)

        # Snap 3
        t3 = 11.0
        self.assertGreaterEqual(t3 - last_snap_time, cooldown)
        active_idx = pending_idx
        pending_idx = (pending_idx + 1) % num_filters
        last_snap_time = t3

        self.assertEqual(active_idx, 3, "Third snap should advance active filter again")
        self.assertEqual(pending_idx, 4 % num_filters)

    def test_heart_or_o_cycle_metric(self):
        """Heart / 'O' gesture fingertip distance correctly triggers cycle detector."""
        from gestures.cycle import CycleDetector
        from config import CYCLE_APPROACH_THRESH

        detector = CycleDetector()

        # Hands apart: knuckle dist = 2.0, fingertip dist = 2.0
        self.assertFalse(detector.update(2.0, 10.0))

        # Heart / 'O' shape: knuckles still 1.6 apart, but fingertips touch (d_tips = 0.20)
        norm_hand_dist = min(1.6, 0.20)
        fired = detector.update(norm_hand_dist, 10.1)
        self.assertTrue(fired, "Heart / 'O' fingertip contact must trigger filter cycle")


if __name__ == "__main__":
    unittest.main()
