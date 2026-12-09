"""
Pinch frame: one hand's thumb tip (4), pinky tip (20), and wrist (0) define three
corners of a quad; the other hand's thumb-index pinch midpoint is the fourth corner.
Fires on pinch RELEASE, provided a valid quad existed while the pinch was held.

Hysteresis: PINCH_EXIT is kept wider than PINCH_ENTER (both normalized by palm scale)
to prevent state flickering at boundary distances.
"""

from typing import Tuple, Dict, Any
from config import PINCH_ENTER, PINCH_EXIT


class PullReleaseDetector:
    def __init__(self):
        self.was_pinched = False
        self.quad_was_valid_while_pinched = False
        self._last_dist = 1.0

    def update(self, pinch_dist: float, quad_valid_now: bool) -> Tuple[bool, bool]:
        """Returns (fired: bool, is_pinched: bool) for this frame."""
        fired = False
        self._last_dist = pinch_dist

        is_pinched = (
            pinch_dist < PINCH_ENTER
            if not self.was_pinched
            else pinch_dist < PINCH_EXIT
        )

        if is_pinched:
            if quad_valid_now:
                self.quad_was_valid_while_pinched = True
        else:
            if self.was_pinched and self.quad_was_valid_while_pinched:
                fired = True
            self.quad_was_valid_while_pinched = False

        self.was_pinched = is_pinched
        return fired, is_pinched

    def debug_state(self) -> Dict[str, Any]:
        """Read-only inspection dictionary for tuning and HUD display."""
        return {
            "is_pinched": self.was_pinched,
            "quad_valid_while_pinched": self.quad_was_valid_while_pinched,
            "pinch_dist": round(self._last_dist, 3),
        }

