"""
gestures/cycle.py -- Approach-triggered filter cycling detector.

Tracks the normalized distance between hands (e.g. while holding an L-frame).
When the hands approach each other below CYCLE_APPROACH_THRESH, a single filter
cycle event fires. The detector disarms to prevent continuous multi-firing
and re-arms only after hands separate beyond CYCLE_SEPARATE_THRESH.
"""

from typing import Dict, Any

from config import CYCLE_APPROACH_THRESH, CYCLE_SEPARATE_THRESH, CYCLE_COOLDOWN


class CycleDetector:
    def __init__(
        self,
        approach_thresh: float = CYCLE_APPROACH_THRESH,
        separate_thresh: float = CYCLE_SEPARATE_THRESH,
        cooldown: float = CYCLE_COOLDOWN,
    ):
        self.approach_thresh = approach_thresh
        self.separate_thresh = separate_thresh
        self.cooldown = cooldown

        self._armed = True
        self._last_dist = 0.0
        self._last_fire_time = -100.0

    def update(self, dist_norm: float, now: float) -> bool:
        """Updates cycle detector with palm-normalized distance between hands.
        Returns True on the rising edge when hands approach and cycle fires."""
        self._last_dist = dist_norm

        # Re-arm when hands move apart beyond separate threshold
        if dist_norm >= self.separate_thresh:
            self._armed = True

        # Trigger cycle when armed, close enough, and cooldown expired
        if self._armed and dist_norm <= self.approach_thresh:
            if (now - self._last_fire_time) >= self.cooldown:
                self._armed = False
                self._last_fire_time = now
                return True

        return False

    def reset(self):
        """Resets arming state when hands are lost."""
        self._armed = True

    def debug_state(self, now: float = 0.0) -> Dict[str, Any]:
        """Read-only inspection dictionary for tuning and HUD display."""
        cd_left = max(0.0, self.cooldown - (now - self._last_fire_time)) if now > 0 else 0.0
        return {
            "armed": self._armed,
            "dist": round(self._last_dist, 2),
            "cooldown_left": round(cd_left, 2),
        }
