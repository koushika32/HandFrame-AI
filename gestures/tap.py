"""
gestures/tap.py -- Synchronized dual-hand double-tap detector for freeze/unfreeze toggle.

Tracks quick thumb-index taps on each hand (contact duration <= TAP_MAX_CONTACT_SEC).
When both hands register synchronized taps within a tight window (<= TAP_SYNC_WINDOW_SEC delta),
a FREEZE_TOGGLE event fires with a cooldown window (TAP_COOLDOWN_SEC) to prevent state fluttering.
"""

from typing import Dict, Any, Optional

from config import (
    TAP_CONTACT_THRESH,
    TAP_MAX_CONTACT_SEC,
    TAP_SYNC_WINDOW_SEC,
    TAP_COOLDOWN_SEC,
)


class DoubleTapDetector:
    def __init__(
        self,
        contact_thresh: float = TAP_CONTACT_THRESH,
        max_contact_sec: float = TAP_MAX_CONTACT_SEC,
        sync_window_sec: float = TAP_SYNC_WINDOW_SEC,
        cooldown_sec: float = TAP_COOLDOWN_SEC,
    ):
        self.contact_thresh = contact_thresh
        self.max_contact_sec = max_contact_sec
        self.sync_window_sec = sync_window_sec
        self.cooldown_sec = cooldown_sec

        self._left_in_contact = False
        self._left_contact_start = 0.0
        self._left_is_held = False
        self._left_last_tap = -100.0

        self._right_in_contact = False
        self._right_contact_start = 0.0
        self._right_is_held = False
        self._right_last_tap = -100.0

        self._last_fire_time = -100.0
        self._last_left_dist = 1.0
        self._last_right_dist = 1.0

    def update(
        self,
        left_dist: Optional[float],
        right_dist: Optional[float],
        now: float,
    ) -> bool:
        """Feed normalized thumb-index distances for left and right hands.
        Returns True on the frame a synchronized dual-hand tap is detected."""
        fired = False

        # 1. Update left hand contact state
        if left_dist is not None:
            self._last_left_dist = left_dist
            if left_dist < self.contact_thresh:
                if not self._left_in_contact:
                    self._left_in_contact = True
                    self._left_contact_start = now
                    self._left_is_held = False
                elif (now - self._left_contact_start) > self.max_contact_sec:
                    self._left_is_held = True  # Held too long to count as a tap
            else:
                if self._left_in_contact:
                    if not self._left_is_held and (now - self._left_contact_start) <= self.max_contact_sec:
                        self._left_last_tap = now
                    self._left_in_contact = False
                    self._left_is_held = False
        else:
            self._left_in_contact = False
            self._left_is_held = False

        # 2. Update right hand contact state
        if right_dist is not None:
            self._last_right_dist = right_dist
            if right_dist < self.contact_thresh:
                if not self._right_in_contact:
                    self._right_in_contact = True
                    self._right_contact_start = now
                    self._right_is_held = False
                elif (now - self._right_contact_start) > self.max_contact_sec:
                    self._right_is_held = True  # Held too long to count as a tap
            else:
                if self._right_in_contact:
                    if not self._right_is_held and (now - self._right_contact_start) <= self.max_contact_sec:
                        self._right_last_tap = now
                    self._right_in_contact = False
                    self._right_is_held = False
        else:
            self._right_in_contact = False
            self._right_is_held = False

        # 3. Check synchronization between left and right hand taps
        if (now - self._last_fire_time) >= self.cooldown_sec:
            dt = abs(self._left_last_tap - self._right_last_tap)
            recent_limit = self.sync_window_sec + 0.15
            if (
                dt <= self.sync_window_sec
                and (now - self._left_last_tap) <= recent_limit
                and (now - self._right_last_tap) <= recent_limit
            ):
                fired = True
                self._last_fire_time = now
                self._left_last_tap = -100.0
                self._right_last_tap = -100.0

        return fired

    def reset(self):
        """Clears contact and tap history."""
        self._left_in_contact = False
        self._left_is_held = False
        self._left_last_tap = -100.0
        self._right_in_contact = False
        self._right_is_held = False
        self._right_last_tap = -100.0

    def debug_state(self, now: float = 0.0) -> Dict[str, Any]:
        """Read-only inspection dictionary for tuning and HUD display."""
        cd_left = max(0.0, (self._last_fire_time + self.cooldown_sec) - now) if now > 0 else 0.0
        return {
            "left_d": round(self._last_left_dist, 2),
            "right_d": round(self._last_right_dist, 2),
            "left_contact": self._left_in_contact,
            "right_contact": self._right_in_contact,
            "cooldown_left": round(cd_left, 2),
        }
