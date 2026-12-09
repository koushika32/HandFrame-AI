"""
Unit tests for gestures/tap.py (DoubleTapDetector) and Stage (f) Freeze pipeline.
"""

import unittest
import numpy as np

from gestures.tap import DoubleTapDetector
from effects.compositor import Compositor
from config import (
    TAP_CONTACT_THRESH,
    TAP_MAX_CONTACT_SEC,
    TAP_SYNC_WINDOW_SEC,
    TAP_COOLDOWN_SEC,
    FREEZE_ARBITRATION_SEC,
)


class TestDoubleTapDetector(unittest.TestCase):
    def setUp(self):
        self.detector = DoubleTapDetector(
            contact_thresh=TAP_CONTACT_THRESH,
            max_contact_sec=TAP_MAX_CONTACT_SEC,
            sync_window_sec=TAP_SYNC_WINDOW_SEC,
            cooldown_sec=TAP_COOLDOWN_SEC,
        )

    def test_synchronized_tap_fires(self):
        """When both hands perform quick taps within the sync window, freeze toggle fires."""
        t0 = 100.0

        # Both hands approaching, open (dist = 0.8)
        self.assertFalse(self.detector.update(0.8, 0.8, t0))

        # Both hands touch (dist = 0.15 < 0.28)
        self.assertFalse(self.detector.update(0.15, 0.15, t0 + 0.05))

        # Left hand releases quickly at +0.10s (contact duration = 0.05s < 0.25s)
        self.assertFalse(self.detector.update(0.70, 0.15, t0 + 0.10))

        # Right hand releases quickly at +0.13s (delta = 0.03s < 0.15s sync window) -> FIRES
        fired = self.detector.update(0.70, 0.70, t0 + 0.13)
        self.assertTrue(fired, "Synchronized dual-hand tap must fire FREEZE_TOGGLE")

    def test_single_hand_tap_does_not_fire(self):
        """Tap on only one hand must never trigger a freeze toggle."""
        t0 = 100.0
        # Left hand taps
        self.detector.update(0.15, 0.80, t0)
        self.detector.update(0.15, 0.80, t0 + 0.05)
        fired = self.detector.update(0.70, 0.80, t0 + 0.10)
        self.assertFalse(fired, "Single hand tap should not trigger freeze")

    def test_held_pinch_rejected(self):
        """Sustained pinch contact (> 0.25s) is rejected as a held pinch, not a tap."""
        t0 = 100.0
        # Contact starts
        self.detector.update(0.15, 0.15, t0)
        # Contact held for 0.35s (> TAP_MAX_CONTACT_SEC 0.25s)
        self.detector.update(0.15, 0.15, t0 + 0.35)
        # Release after sustained hold
        fired = self.detector.update(0.70, 0.70, t0 + 0.40)
        self.assertFalse(fired, "Held pinch must not trigger tap freeze")

    def test_asynchronous_taps_do_not_fire(self):
        """Taps separated by more than TAP_SYNC_WINDOW_SEC do not fire."""
        t0 = 100.0
        # Left hand taps at t0 + 0.08
        self.detector.update(0.15, 0.80, t0)
        self.detector.update(0.70, 0.80, t0 + 0.08)

        # Right hand taps much later at t0 + 0.40 (delta = 0.32 > 0.15s)
        self.detector.update(0.80, 0.15, t0 + 0.35)
        fired = self.detector.update(0.80, 0.70, t0 + 0.40)
        self.assertFalse(fired, "Asynchronous taps must not trigger freeze")

    def test_cooldown_suppression(self):
        """Second freeze toggle cannot fire within TAP_COOLDOWN_SEC."""
        t0 = 100.0
        # First synchronized tap
        self.detector.update(0.15, 0.15, t0)
        self.assertTrue(self.detector.update(0.70, 0.70, t0 + 0.08))

        # Attempt immediate second tap at t0 + 0.25s (< 0.60s cooldown)
        self.detector.update(0.15, 0.15, t0 + 0.20)
        self.assertFalse(self.detector.update(0.70, 0.70, t0 + 0.25), "Must not fire during cooldown")

        # Second tap after cooldown expires (> 0.60s later)
        t_after = t0 + 0.70
        self.detector.update(0.15, 0.15, t_after)
        self.assertTrue(self.detector.update(0.70, 0.70, t_after + 0.08), "Must fire after cooldown expires")

    def test_debug_state(self):
        state = self.detector.debug_state(now=10.0)
        self.assertIn("left_d", state)
        self.assertIn("right_d", state)
        self.assertIn("left_contact", state)
        self.assertIn("right_contact", state)
        self.assertIn("cooldown_left", state)


class TestFreezeCompositor(unittest.TestCase):
    def test_render_frozen_composite(self):
        """Compositor renders frozen patch inside frozen quad while base frame is unaffected outside."""
        compositor = Compositor()
        h, w = 480, 640
        base_frame = np.zeros((h, w, 3), dtype=np.uint8)  # Black background
        frozen_frame = np.full((h, w, 3), 200, dtype=np.uint8)  # Light gray filtered frame

        frozen_quad = np.array([
            [100.0, 100.0],
            [300.0, 100.0],
            [300.0, 300.0],
            [100.0, 300.0],
        ], dtype=np.float32)

        output = compositor.render_frozen(base_frame, frozen_quad, frozen_frame, badge_text="[FROZEN: TEST]")

        # Point inside quad (200, 200) must contain frozen frame pixels
        np.testing.assert_array_equal(output[200, 200], [200, 200, 200])

        # Point far outside quad (500, 400) must remain base frame (0, 0, 0)
        np.testing.assert_array_equal(output[400, 500], [0, 0, 0])

    def test_arbitration_suppresses_rapid_gestures(self):
        """Verify arbitration constant suppresses gestures within window."""
        t_toggle = 50.0
        t_rapid_snap = 50.10  # 100ms after toggle
        self.assertTrue((t_rapid_snap - t_toggle) < FREEZE_ARBITRATION_SEC)

        t_valid_snap = 50.35  # 350ms after toggle (> 250ms)
        self.assertFalse((t_valid_snap - t_toggle) < FREEZE_ARBITRATION_SEC)

    def test_key_bindings_and_smoother_clear(self):
        """Key tuples cover both lower/upper case and SmoothedDistance.clear resets history."""
        from config import CYCLE_FILTER_KEYS, ACTIVE_FILTER_KEYS, UNFREEZE_KEYS, QUIT_KEYS
        from gestures import SmoothedDistance

        self.assertIn(ord("n"), CYCLE_FILTER_KEYS)
        self.assertIn(ord("N"), CYCLE_FILTER_KEYS)
        self.assertIn(ord("a"), ACTIVE_FILTER_KEYS)
        self.assertIn(ord("A"), ACTIVE_FILTER_KEYS)
        self.assertIn(ord("f"), UNFREEZE_KEYS)
        self.assertIn(ord("c"), UNFREEZE_KEYS)
        self.assertIn(27, QUIT_KEYS)

        sd = SmoothedDistance(maxlen=3)
        sd.push(0.1)
        sd.push(0.1)
        sd.clear()
        self.assertEqual(sd.debug_state()["history_len"], 0)

    def test_n_key_changes_visible_filter_when_idle_and_pending_when_framed(self):
        """Pressing 'n' in IDLE cycles active_idx (visible screen) and keeps pending ahead;
        pressing 'n' while holding L_FRAME/PINCH_FRAME cycles only pending_idx."""
        from app import HandFrameApp
        from gestures import GestureStateMachine, AppState, DoubleTapDetector
        from effects.filters import FILTERS

        dummy = HandFrameApp.__new__(HandFrameApp)
        dummy.state_machine = GestureStateMachine()
        dummy.tap_detector = DoubleTapDetector()
        dummy.active_idx = 0
        dummy.pending_idx = 1
        dummy.is_frozen = False
        dummy.show_hud = True

        # 1. In IDLE, 'n' changes active_idx visibly and keeps pending_idx one ahead
        self.assertFalse(dummy._handle_key(ord("n"), now=1.0))
        self.assertEqual(dummy.active_idx, 1)
        self.assertEqual(dummy.pending_idx, 2)

        # Uppercase 'N' works identically
        self.assertFalse(dummy._handle_key(ord("N"), now=2.0))
        self.assertEqual(dummy.active_idx, 2)
        self.assertEqual(dummy.pending_idx, 3 % len(FILTERS))

        # 2. In L_FRAME, 'n' cycles only pending_idx without overwriting active_idx
        dummy.state_machine.transition_to(AppState.L_FRAME, "L_FRAME_HOLD", 3.0)
        prev_active = dummy.active_idx
        prev_pending = dummy.pending_idx
        self.assertFalse(dummy._handle_key(ord("n"), now=3.1))
        self.assertEqual(dummy.active_idx, prev_active)
        self.assertEqual(dummy.pending_idx, (prev_pending + 1) % len(FILTERS))

        # 3. 'f' unfreezes when frozen
        dummy.is_frozen = True
        dummy.frozen_quad = np.zeros((4, 2), dtype=np.float32)
        dummy.frozen_frame = np.zeros((10, 10, 3), dtype=np.uint8)
        dummy.frozen_filter_name = "cartoon"
        self.assertFalse(dummy._handle_key(ord("f"), now=4.0))
        self.assertFalse(dummy.is_frozen)
        self.assertIsNone(dummy.frozen_quad)


if __name__ == "__main__":
    unittest.main()
