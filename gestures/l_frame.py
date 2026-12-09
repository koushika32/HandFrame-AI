"""
gestures/l_frame.py -- Two-hand L-frame detector with angle & curl checks and light EMA smoothing.

Per-hand L-pose check:
  - Thumb and index extended, roughly perpendicular (angle in L_FRAME_MIN_ANGLE..L_FRAME_MAX_ANGLE).
  - Middle, ring, and pinky curled (tip closer to wrist than PIP joint).
When BOTH hands are in L-pose, a frame exists with 4 corners: left thumb, left index,
right thumb, right index. Corners are smoothed with light EMA (QUAD_EMA_ALPHA).
Breaking the L-pose on either hand dismisses the frame with a collapse/fade transition
and does NOT commit any filter.
"""

from typing import Optional, Tuple, Dict, Any
import numpy as np

from config import (
    L_FRAME_MIN_ANGLE,
    L_FRAME_MAX_ANGLE,
    L_FRAME_CURL_RATIO,
    L_FRAME_GRACE_FRAMES,
    QUAD_EMA_ALPHA,
    MIN_QUAD_AREA,
    PINCH_ENTER,
)
from vision.geometry import dist2d, vector_angle, order_quad_cyclic, is_valid_frame, check_frame_shape
from vision.hands import HandLandmarks


class LFrameDetector:
    def __init__(
        self,
        min_angle: float = L_FRAME_MIN_ANGLE,
        max_angle: float = L_FRAME_MAX_ANGLE,
        curl_ratio: float = L_FRAME_CURL_RATIO,
        grace_frames: int = L_FRAME_GRACE_FRAMES,
        ema_alpha: float = QUAD_EMA_ALPHA,
    ):
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.curl_ratio = curl_ratio
        self.grace_frames = grace_frames
        self.ema_alpha = ema_alpha

        self._left_l = False
        self._right_l = False
        self._left_angle = 0.0
        self._right_angle = 0.0
        self._smoothed_quad: Optional[np.ndarray] = None
        self._is_active = False
        self._grace_count = 0
        self._pairing: Optional[str] = None
        self._current_shape: str = "none"

    def is_hand_in_l_pose(self, hand: Optional[HandLandmarks]) -> Tuple[bool, float]:
        """Checks if a single hand satisfies L-pose geometry.
        Rotation-invariant: calculates angles and lengths relative to MCP knuckles."""
        if hand is None:
            return False, 0.0

        ps = max(hand.palm_scale, 1.0)

        # 1. Angle between thumb vector (tip - mcp) and index vector (tip - mcp)
        thumb_vec = hand.thumb_tip - hand.thumb_mcp
        index_vec = hand.index_tip - hand.index_mcp
        angle = vector_angle(thumb_vec, index_vec)

        if not (self.min_angle <= angle <= self.max_angle):
            return False, angle

        # 2. Check that thumb and index are extended
        # Extended index finger: tip-to-MCP length >= 0.35 of palm scale (allows 3D tilt)
        index_len = dist2d(hand.index_tip, hand.index_mcp)
        if index_len < 0.35 * ps:
            return False, angle

        # Extended thumb: tip-to-MCP length >= 0.30 of palm scale
        thumb_len = dist2d(hand.thumb_tip, hand.thumb_mcp)
        if thumb_len < 0.30 * ps:
            return False, angle

        # 3. Check that non-index fingers (middle, ring, pinky) are curled
        # Middle finger must always be curled (distinguishes L-pose from 3-finger poses)
        max_curled_dist = max(self.curl_ratio * ps, index_len * 0.75)

        mid_d = min(dist2d(hand.middle_tip, hand.middle_mcp), dist2d(hand.middle_tip, hand.middle_pip), dist2d(hand.middle_tip, hand.wrist))
        if mid_d > max_curled_dist:
            return False, angle

        # Ring and pinky fingers (tolerant to partial edge occlusion)
        ring_d = min(dist2d(hand.ring_tip, hand.ring_mcp), dist2d(hand.ring_tip, hand.ring_pip), dist2d(hand.ring_tip, hand.wrist))
        pinky_d = min(dist2d(hand.pinky_tip, hand.pinky_mcp), dist2d(hand.pinky_tip, hand.pinky_pip), dist2d(hand.pinky_tip, hand.wrist))
        if ring_d > max_curled_dist and pinky_d > max_curled_dist:
            return False, angle

        return True, angle

    def update(
        self,
        left_hand: Optional[HandLandmarks],
        right_hand: Optional[HandLandmarks],
    ) -> Tuple[bool, Optional[np.ndarray]]:
        """Updates L-frame state for the current frame.
        When hands are untwisted, forms a quadrilateral.
        When one of the hands is rotated/twisted, forms a horizontal hourglass frame.
        Maintains tracking grace period across momentary rotation drops.
        Returns (is_active: bool, quad_pts: Optional[np.ndarray])."""
        self._left_l, self._left_angle = self.is_hand_in_l_pose(left_hand)
        self._right_l, self._right_angle = self.is_hand_in_l_pose(right_hand)

        if self._left_l and self._right_l and left_hand is not None and right_hand is not None:
            # Sort hands by screen-space knuckle x-coordinate so left hand is on left side
            x_left = (left_hand.index_mcp[0] + left_hand.thumb_mcp[0]) / 2.0
            x_right = (right_hand.index_mcp[0] + right_hand.thumb_mcp[0]) / 2.0
            h_left, h_right = (left_hand, right_hand) if x_left <= x_right else (right_hand, left_hand)

            l_idx_top = (h_left.index_tip[1] <= h_left.thumb_tip[1])
            r_idx_top = (h_right.index_tip[1] <= h_right.thumb_tip[1])

            # Lock base pairing on initial gesture entry
            if self._pairing is None:
                if l_idx_top == r_idx_top:
                    self._pairing = "idx_idx"
                else:
                    self._pairing = "idx_th"

            if self._pairing == "idx_idx":
                p0 = h_left.index_tip
                p1 = h_right.index_tip
                p2 = h_right.thumb_tip
                p3 = h_left.thumb_tip
            else:
                p0 = h_left.index_tip
                p1 = h_right.thumb_tip
                p2 = h_right.index_tip
                p3 = h_left.thumb_tip

            ordered = np.array([p0, p1, p2, p3], dtype=np.float32)

            if is_valid_frame(ordered, min_area=MIN_QUAD_AREA):
                shape_type, _, _ = check_frame_shape(ordered)
                self._current_shape = shape_type
                self._grace_count = self.grace_frames

                if self._smoothed_quad is None:
                    self._smoothed_quad = ordered.copy()
                else:
                    self._smoothed_quad = (
                        self.ema_alpha * ordered + (1.0 - self.ema_alpha) * self._smoothed_quad
                    )
                self._is_active = True
                return True, self._smoothed_quad.copy()

        # Check if either hand is intentionally pinching
        # If so, do not hold L-frame via grace period, allowing instant transition to pinch-frame
        is_pinching = False
        if left_hand is not None:
            if dist2d(left_hand.thumb_tip, left_hand.index_tip) / max(left_hand.palm_scale, 1.0) < PINCH_ENTER:
                is_pinching = True
        if right_hand is not None:
            if dist2d(right_hand.thumb_tip, right_hand.index_tip) / max(right_hand.palm_scale, 1.0) < PINCH_ENTER:
                is_pinching = True

        if is_pinching:
            self._grace_count = 0

        # Handle momentary tracking drop during fast rotation via grace frames
        if self._is_active and self._grace_count > 0 and self._smoothed_quad is not None:
            self._grace_count -= 1
            return True, self._smoothed_quad.copy()

        # Genuinely lost / dismissed
        self._smoothed_quad = None
        self._is_active = False
        self._grace_count = 0
        self._pairing = None
        self._current_shape = "none"
        return False, None

    def reset(self):
        """Immediately clears active L-frame state and grace counter."""
        self._smoothed_quad = None
        self._is_active = False
        self._grace_count = 0
        self._pairing = None
        self._current_shape = "none"

    def debug_state(self) -> Dict[str, Any]:
        """Read-only inspection dictionary for tuning and HUD display."""
        return {
            "active": self._is_active,
            "shape": self._current_shape,
            "left_l": self._left_l,
            "right_l": self._right_l,
            "left_angle": round(self._left_angle, 1),
            "right_angle": round(self._right_angle, 1),
            "grace": self._grace_count,
        }
