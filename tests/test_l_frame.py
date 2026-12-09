"""
Unit tests for gestures/l_frame.py -- Two-hand L-frame detector and rotated poses.
"""

import unittest
import numpy as np

from gestures.l_frame import LFrameDetector
from vision.hands import HandLandmarks
from vision.geometry import order_quad_cyclic, is_valid_quad


def make_synthetic_hand(
    wrist=(200, 300),
    thumb_mcp=(180, 260),
    thumb_tip=(130, 260),    # Points left
    index_mcp=(200, 240),
    index_tip=(200, 150),    # Points up (90 deg from thumb)
    middle_mcp=(210, 240),
    middle_pip=(210, 250),
    middle_tip=(210, 260),   # Curled near MCP
    ring_mcp=(220, 245),
    ring_pip=(220, 255),
    ring_tip=(220, 265),     # Curled near MCP
    pinky_mcp=(230, 250),
    pinky_pip=(230, 260),
    pinky_tip=(230, 270),    # Curled near MCP
    palm_scale=80.0,
):
    """Builds a mock HandLandmarks object for testing."""
    return HandLandmarks(
        wrist=np.array(wrist, dtype=np.float32),
        thumb_tip=np.array(thumb_tip, dtype=np.float32),
        index_tip=np.array(index_tip, dtype=np.float32),
        middle_tip=np.array(middle_tip, dtype=np.float32),
        ring_tip=np.array(ring_tip, dtype=np.float32),
        pinky_tip=np.array(pinky_tip, dtype=np.float32),
        thumb_mcp=np.array(thumb_mcp, dtype=np.float32),
        index_mcp=np.array(index_mcp, dtype=np.float32),
        middle_mcp=np.array(middle_mcp, dtype=np.float32),
        ring_mcp=np.array(ring_mcp, dtype=np.float32),
        pinky_mcp=np.array(pinky_mcp, dtype=np.float32),
        middle_pip=np.array(middle_pip, dtype=np.float32),
        ring_pip=np.array(ring_pip, dtype=np.float32),
        pinky_pip=np.array(pinky_pip, dtype=np.float32),
        palm_scale=float(palm_scale),
        raw=None,
    )


class TestLFrameDetector(unittest.TestCase):
    def setUp(self):
        self.detector = LFrameDetector()

    def test_valid_l_pose_hand(self):
        hand = make_synthetic_hand()
        is_l, angle = self.detector.is_hand_in_l_pose(hand)
        self.assertTrue(is_l, f"Hand in standard L-pose should pass, angle={angle}")
        self.assertAlmostEqual(angle, 90.0, delta=5.0)

    def test_rejects_acute_angle(self):
        # Thumb and index parallel (0 degrees)
        hand = make_synthetic_hand(thumb_tip=(180, 150))
        is_l, angle = self.detector.is_hand_in_l_pose(hand)
        self.assertFalse(is_l, "Acute angle between thumb and index must be rejected")

    def test_rejects_uncurled_fingers(self):
        # Middle finger extended straight up (tip far from wrist)
        hand = make_synthetic_hand(middle_tip=(210, 150))
        is_l, angle = self.detector.is_hand_in_l_pose(hand)
        self.assertFalse(is_l, "Uncurled middle finger must be rejected")

    def test_two_hand_l_frame_active(self):
        left_hand = make_synthetic_hand(
            wrist=(100, 300),
            thumb_mcp=(100, 250),
            thumb_tip=(180, 250),   # Points right
            index_mcp=(100, 250),
            index_tip=(100, 150),   # Points up
        )
        right_hand = make_synthetic_hand(
            wrist=(400, 300),
            thumb_mcp=(400, 250),
            thumb_tip=(320, 250),   # Points left
            index_mcp=(400, 250),
            index_tip=(400, 150),   # Points up
        )

        active, quad = self.detector.update(left_hand, right_hand)
        self.assertTrue(active, "Both hands in L-pose must activate L-frame")
        self.assertIsNotNone(quad)
        self.assertTrue(is_valid_quad(quad))

    def test_rotated_l_to_7_poses(self):
        """Amendment 5: Rotating an L into a 7 must not produce a self-intersecting quad."""
        # Left hand: L (thumb pointing right, index pointing up)
        left_hand = make_synthetic_hand(
            wrist=(100, 300),
            thumb_mcp=(100, 200),
            thumb_tip=(180, 200),
            index_mcp=(100, 200),
            index_tip=(100, 100),
        )
        # Right hand: rotated 7 (thumb pointing left, index pointing down)
        right_hand = make_synthetic_hand(
            wrist=(400, 100),
            thumb_mcp=(400, 150),
            thumb_tip=(320, 150),
            index_mcp=(400, 150),
            index_tip=(400, 250),
            middle_mcp=(410, 150),
            middle_pip=(410, 150),
            middle_tip=(410, 120),
            ring_mcp=(420, 150),
            ring_pip=(420, 150),
            ring_tip=(420, 120),
            pinky_mcp=(430, 150),
            pinky_pip=(430, 150),
            pinky_tip=(430, 120),
        )

        active, quad = self.detector.update(left_hand, right_hand)
        self.assertTrue(active)
        self.assertIsNotNone(quad)
        self.assertEqual(self.detector.debug_state()["shape"], "quadrilateral")

    def test_quadrilateral_to_horizontal_hourglass_transition(self):
        """When one hand is twisted, the frame must transition from a quadrilateral to a horizontal hourglass."""
        left_hand = make_synthetic_hand(
            wrist=(100, 300),
            thumb_mcp=(100, 250),
            thumb_tip=(180, 250),   # Points right, at bottom
            index_mcp=(100, 250),
            index_tip=(100, 150),   # Points up, at top
        )
        right_hand_untwisted = make_synthetic_hand(
            wrist=(400, 300),
            thumb_mcp=(400, 250),
            thumb_tip=(320, 250),   # Points left, at bottom
            index_mcp=(400, 250),
            index_tip=(400, 150),   # Points up, at top
        )

        # 1. Untwisted state -> Quadrilateral
        active, quad = self.detector.update(left_hand, right_hand_untwisted)
        self.assertTrue(active)
        self.assertEqual(self.detector.debug_state()["shape"], "quadrilateral")

        # 2. Twist right hand (rotate wrist so index points down, thumb points up)
        right_hand_twisted = make_synthetic_hand(
            wrist=(400, 300),
            thumb_mcp=(400, 200),
            thumb_tip=(320, 150),   # Points left, at top
            index_mcp=(400, 200),
            index_tip=(400, 250),   # Points down, at bottom
            middle_mcp=(410, 200),
            middle_pip=(410, 200),
            middle_tip=(410, 180),
            ring_mcp=(420, 200),
            ring_pip=(420, 200),
            ring_tip=(420, 180),
            pinky_mcp=(430, 200),
            pinky_pip=(430, 200),
            pinky_tip=(430, 180),
        )

        active, quad = self.detector.update(left_hand, right_hand_twisted)
        self.assertTrue(active, "Frame must remain active when twisted")
        self.assertIsNotNone(quad)
        self.assertEqual(self.detector.debug_state()["shape"], "hourglass", "Shape must be classified as hourglass")

        # 3. Untwist right hand back to standard L-frame
        active, quad = self.detector.update(left_hand, right_hand_untwisted)
        self.assertTrue(active)
        self.assertEqual(self.detector.debug_state()["shape"], "quadrilateral", "Shape must return to quadrilateral")

    def test_momentary_tracking_drop_grace_frames(self):
        """A momentary 1-frame drop during fast hand rotation should not immediately dismiss the frame."""
        left_hand = make_synthetic_hand(wrist=(100, 300), thumb_mcp=(100, 250), thumb_tip=(180, 250), index_mcp=(100, 250), index_tip=(100, 150))
        right_hand = make_synthetic_hand(wrist=(400, 300), thumb_mcp=(400, 250), thumb_tip=(320, 250), index_mcp=(400, 250), index_tip=(400, 150))

        # Frame becomes active
        active, quad = self.detector.update(left_hand, right_hand)
        self.assertTrue(active)

        # 1-frame tracking glitch (e.g. MediaPipe momentary miss during twist)
        active, quad_held = self.detector.update(left_hand, None)
        self.assertTrue(active, "Frame must stay active across momentary tracking glitch via grace frames")
        self.assertIsNotNone(quad_held)

        # Tracking recovers
        active, quad_recovered = self.detector.update(left_hand, right_hand)
        self.assertTrue(active)

    def test_partial_pinky_occlusion_tolerance(self):
        """When pinky is off-screen/occluded, middle and ring curled fingers are sufficient."""
        # Pinky tip is far / off-screen, but middle and ring are curled
        hand = make_synthetic_hand(pinky_tip=(300, 100))
        is_l, _ = self.detector.is_hand_in_l_pose(hand)
        self.assertTrue(is_l, "Hand with occluded pinky but curled middle & ring must still pass")

    def test_debug_state(self):
        state = self.detector.debug_state()
        self.assertIn("active", state)
        self.assertIn("shape", state)
        self.assertIn("left_l", state)
        self.assertIn("right_l", state)
        self.assertIn("left_angle", state)
        self.assertIn("right_angle", state)
        self.assertIn("grace", state)


if __name__ == "__main__":
    unittest.main()
