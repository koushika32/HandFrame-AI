"""
A snap = thumb + middle finger come into contact, then separate fast.

Distances are normalized by the hand's palm scale (wrist to middle MCP distance).
To tolerate low or variable webcam FPS (15-20 FPS), we maintain a short history
buffer over SNAP_RELEASE_WINDOW seconds. A snap triggers when the thumb-middle
distance was below SNAP_CONTACT_THRESH recently and is now separating with a rate
exceeding SNAP_VELOCITY_THRESH.
"""

from collections import deque
from typing import Dict, Any

from config import (
    SNAP_CONTACT_THRESH,
    SNAP_VELOCITY_THRESH,
    SNAP_RELEASE_WINDOW,
    SNAP_COOLDOWN,
)


class SnapDetector:
    def __init__(self):
        self._history = deque()  # (timestamp, dist)
        self.last_fire = -1e9
        self._last_dist = 1.0
        self._last_min_dist = 1.0
        self._last_velocity = 0.0
        self._last_time = 0.0

    def update(self, dist: float, now: float) -> bool:
        """Feed the current palm-normalized thumb-middle distance and timestamp (seconds).
        Returns True on the frame a snap is detected."""
        fired = False
        self._last_dist = dist
        self._last_time = now

        # Add current sample and purge entries older than SNAP_RELEASE_WINDOW
        self._history.append((now, dist))
        while self._history and (now - self._history[0][0]) > SNAP_RELEASE_WINDOW:
            self._history.popleft()

        # Find the minimum distance recorded within the sliding release window
        min_time, min_dist = min(self._history, key=lambda entry: entry[1])
        self._last_min_dist = min_dist

        # Compute velocity relative to that recent contact point
        dt = now - min_time
        velocity = (dist - min_dist) / max(dt, 1e-3)
        self._last_velocity = velocity

        if (
            min_dist < SNAP_CONTACT_THRESH
            and (velocity > SNAP_VELOCITY_THRESH or (dist >= SNAP_CONTACT_THRESH * 1.4 and dt <= SNAP_RELEASE_WINDOW))
            and (dist - min_dist) >= 0.20
            and (now - self.last_fire) > SNAP_COOLDOWN
        ):
            fired = True
            self.last_fire = now
            self._history.clear()

        return fired

    def debug_state(self) -> Dict[str, Any]:
        """Read-only inspection dictionary for tuning and HUD display."""
        cooldown_left = max(0.0, (self.last_fire + SNAP_COOLDOWN) - self._last_time)
        return {
            "dist": round(self._last_dist, 3),
            "min_dist": round(self._last_min_dist, 3),
            "velocity": round(self._last_velocity, 2),
            "in_contact": self._last_min_dist < SNAP_CONTACT_THRESH,
            "cooldown_left": round(cooldown_left, 2),
            "last_fire": self.last_fire,
        }
