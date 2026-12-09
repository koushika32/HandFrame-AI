"""
Integration tests driving HandFrameApp._process_frame() with mocked tracker/source
to verify end-to-end gesture priority, freeze lifecycle, arbitration, and snap advancing.
"""

import types
import unittest
from unittest.mock import patch

import numpy as np

from app import HandFrameApp
from gestures import AppState
from vision.hands import HandLandmarks, HandsResult


def _make_hand(
    side="left",
    thumb_tip=(180, 250),
    index_tip=(100, 150),
    middle_tip=(110, 260),
    middle_pip=(110, 250),
    wrist=(100, 320),
    palm_scale=80.0,
):
    base_x = wrist[0]
    return HandLandmarks(
        wrist=np.array(wrist, dtype=np.float32),
        thumb_tip=np.array(thumb_tip, dtype=np.float32),
        index_tip=np.array(index_tip, dtype=np.float32),
        middle_tip=np.array(middle_tip, dtype=np.float32),
        ring_tip=np.array([base_x + 20, 265], dtype=np.float32),
        pinky_tip=np.array([base_x + 30, 270], dtype=np.float32),
        thumb_mcp=np.array([base_x, 250], dtype=np.float32),
        index_mcp=np.array([base_x, 250], dtype=np.float32),
        middle_mcp=np.array([base_x + 10, 240], dtype=np.float32),
        ring_mcp=np.array([base_x + 20, 245], dtype=np.float32),
        pinky_mcp=np.array([base_x + 30, 250], dtype=np.float32),
        middle_pip=np.array(middle_pip, dtype=np.float32),
        ring_pip=np.array([base_x + 20, 255], dtype=np.float32),
        pinky_pip=np.array([base_x + 30, 260], dtype=np.float32),
        palm_scale=float(palm_scale),
        raw=None,
    )


def _l_hands():
    left = _make_hand(
        side="left",
        wrist=(100, 320),
        thumb_tip=(180, 250),
        index_tip=(100, 150),
    )
    right = _make_hand(
        side="right",
        wrist=(400, 320),
        thumb_tip=(320, 250),
        index_tip=(400, 150),
    )
    return HandsResult(left=left, right=right, raw_multi_hand_landmarks=None)


class _DummySource:
    has_alt = False
    def read_alt(self):
        return None
    def release(self):
        pass


class _DummyTracker:
    def __init__(self):
        self.next_result = HandsResult(left=None, right=None, raw_multi_hand_landmarks=None)
    def process(self, _frame):
        return self.next_result
    def draw_overlays(self, frame, _res):
        return frame
    def close(self):
        pass


class TestHandFrameAppIntegration(unittest.TestCase):
    def _build_app(self):
        args = types.SimpleNamespace(source="0", alt=None, headless=True, out=None, seconds=None)
        with patch("app.VideoSource", return_value=_DummySource()), \
             patch("app.HandTracker", return_value=_DummyTracker()):
            app = HandFrameApp(args)
        app.l_frame.ema_alpha = 1.0  # deterministic corners without EMA lag
        return app

    def test_freeze_requires_recent_frame_then_persists_and_unfreezes(self):
        """Synchronized tap in cold IDLE does not freeze; after an L-frame it freezes,
        allows layering a new L-frame, and unfreezes on a second synchronized tap."""
        app = self._build_app()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # 1. Cold IDLE: synchronized tap must NOT freeze anything
        t = 100.0
        tap_closed = HandsResult(
            left=_make_hand("left", wrist=(100, 320), thumb_tip=(120, 200), index_tip=(122, 200)),
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(380, 200), index_tip=(382, 200)),
            raw_multi_hand_landmarks=None,
        )
        tap_open = HandsResult(
            left=_make_hand("left", wrist=(100, 320), thumb_tip=(180, 250), index_tip=(100, 150), middle_tip=(110, 150)),
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(320, 250), index_tip=(400, 150), middle_tip=(410, 150)),
            raw_multi_hand_landmarks=None,
        )
        with patch("app.time.time", side_effect=[t, t + 0.05, t + 0.10, t + 0.14]):
            app.tracker.next_result = tap_open
            app._process_frame(frame)
            app.tracker.next_result = tap_closed
            app._process_frame(frame)
            app._process_frame(frame)
            app.tracker.next_result = HandsResult(left=None, right=None, raw_multi_hand_landmarks=None)
            _, hud = app._process_frame(frame)
        self.assertFalse(app.is_frozen)
        self.assertEqual(hud["state"], AppState.IDLE.name)

        # 2. Form an active L-frame -> transitions to L_FRAME
        with patch("app.time.time", return_value=102.0):
            app.tracker.next_result = _l_hands()
            _, hud = app._process_frame(frame)
        self.assertEqual(hud["state"], AppState.L_FRAME.name)

        # 3. Synchronized tap right after L-frame -> FREEZE_ON
        times = [102.10, 102.14, 102.18, 102.22, 102.26]
        with patch("app.time.time", side_effect=times):
            app.tracker.next_result = tap_closed
            app._process_frame(frame)
            app._process_frame(frame)
            app._process_frame(frame)
            app.tracker.next_result = HandsResult(
                left=_make_hand("left", wrist=(100, 320), thumb_tip=(180, 250), index_tip=(100, 150), middle_tip=(110, 150)),
                right=_make_hand("right", wrist=(400, 320), thumb_tip=(320, 250), index_tip=(400, 150), middle_tip=(410, 150)),
                raw_multi_hand_landmarks=None,
            )
            app._process_frame(frame)
            app._process_frame(frame)

        self.assertTrue(app.is_frozen)
        self.assertIsNotNone(app.frozen_quad)

        # 4. Drop hands completely -> still FROZEN (floating still stays)
        with patch("app.time.time", return_value=102.6):
            app.tracker.next_result = HandsResult(left=None, right=None, raw_multi_hand_landmarks=None)
            _, hud = app._process_frame(frame)
        self.assertTrue(app.is_frozen)
        self.assertEqual(hud["state"], AppState.FROZEN.name)

        # 5. Layer a new L-frame while frozen -> state enters L_FRAME while frozen still remains
        with patch("app.time.time", return_value=102.8):
            app.tracker.next_result = _l_hands()
            _, hud = app._process_frame(frame)
        self.assertTrue(app.is_frozen)
        self.assertEqual(hud["state"], AppState.L_FRAME.name)

        # 6. Second synchronized tap (> cooldown 0.6s later) -> unfreezes to IDLE
        times_unfreeze = [103.50, 103.54, 103.58, 103.62, 103.66]
        with patch("app.time.time", side_effect=times_unfreeze):
            app.tracker.next_result = tap_closed
            app._process_frame(frame)
            app._process_frame(frame)
            app._process_frame(frame)
            app.tracker.next_result = tap_open
            app._process_frame(frame)
            _, hud = app._process_frame(frame)
        self.assertFalse(app.is_frozen)
        self.assertIsNone(app.frozen_quad)
        self.assertEqual(hud["state"], AppState.IDLE.name)

    def test_seamless_l_frame_to_pinch_release_and_consecutive_snap(self):
        """Transitioning from L-frame directly into pinch-release commits pending filter,
        advances pending_idx, and subsequent snaps continue advancing filters."""
        app = self._build_app()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        initial_pending = app.pending_idx  # 1 (cartoon)

        # 1. Hold L-frame
        with patch("app.time.time", return_value=200.0):
            app.tracker.next_result = _l_hands()
            _, hud = app._process_frame(frame)
        self.assertEqual(hud["state"], AppState.L_FRAME.name)

        # 2. Pinch right hand while left hand stays in L-pose -> immediate PINCH_FRAME
        pinch_right = HandsResult(
            left=_make_hand("left", wrist=(100, 320), thumb_tip=(180, 250), index_tip=(100, 150)),
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(380, 200), index_tip=(382, 200)),
            raw_multi_hand_landmarks=None,
        )
        with patch("app.time.time", side_effect=[200.05, 200.10, 200.15]):
            app.tracker.next_result = pinch_right
            app._process_frame(frame)
            app._process_frame(frame)
            _, hud = app._process_frame(frame)
        self.assertEqual(hud["state"], AppState.PINCH_FRAME.name)

        # 3. Release right pinch (beyond PINCH_EXIT) -> PULL_RELEASE commits filter
        release_right = HandsResult(
            left=_make_hand("left", wrist=(100, 320), thumb_tip=(180, 250), index_tip=(100, 150)),
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(320, 250), index_tip=(400, 150)),
            raw_multi_hand_landmarks=None,
        )
        with patch("app.time.time", side_effect=[200.50, 200.55, 200.60]):
            app.tracker.next_result = release_right
            app._process_frame(frame)
            app._process_frame(frame)
            _, hud = app._process_frame(frame)

        self.assertEqual(app.active_idx, initial_pending)
        self.assertEqual(app.pending_idx, initial_pending + 1)

        # 4. Drop left hand long enough for L-frame grace period (6 frames) to expire,
        # then snap with single right hand -> commits next filter
        with patch("app.time.time", side_effect=[200.65 + 0.03 * i for i in range(7)]):
            app.tracker.next_result = HandsResult(left=None, right=None, raw_multi_hand_landmarks=None)
            for _ in range(7):
                app._process_frame(frame)

        snap_contact = HandsResult(
            left=None,
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(405, 245), middle_tip=(408, 245), middle_pip=(410, 250)),
            raw_multi_hand_landmarks=None,
        )
        snap_release = HandsResult(
            left=None,
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(340, 245), middle_tip=(410, 150), middle_pip=(410, 200)),
            raw_multi_hand_landmarks=None,
        )
        with patch("app.time.time", side_effect=[201.0, 201.05, 201.10]):
            app.tracker.next_result = snap_contact
            app._process_frame(frame)
            app._process_frame(frame)
            app.tracker.next_result = snap_release
            app._process_frame(frame)

        self.assertEqual(app.active_idx, initial_pending + 1)
        self.assertEqual(app.pending_idx, initial_pending + 2)

    def test_freeze_arbitration_suppresses_concurrent_snap(self):
        """A snap occurring within FREEZE_ARBITRATION_SEC of a freeze toggle is suppressed."""
        app = self._build_app()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        initial_active = app.active_idx

        # Force recent freeze toggle at t = 300.0
        app._last_freeze_toggle_time = 300.0

        # Attempt snap at t = 300.08 (< FREEZE_ARBITRATION_SEC = 0.25)
        snap_contact = HandsResult(
            left=None,
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(405, 245), middle_tip=(408, 245), middle_pip=(410, 250)),
            raw_multi_hand_landmarks=None,
        )
        snap_release = HandsResult(
            left=None,
            right=_make_hand("right", wrist=(400, 320), thumb_tip=(340, 245), middle_tip=(410, 150), middle_pip=(410, 200)),
            raw_multi_hand_landmarks=None,
        )
        with patch("app.time.time", side_effect=[300.02, 300.08]):
            app.tracker.next_result = snap_contact
            app._process_frame(frame)
            app.tracker.next_result = snap_release
            app._process_frame(frame)

        self.assertEqual(app.active_idx, initial_active, "Snap inside freeze arbitration window must be suppressed")


if __name__ == "__main__":
    unittest.main()
