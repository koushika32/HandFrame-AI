"""
effects/transitions.py -- Manages quad collapse and fade dismissal transitions.

When a hand frame is dismissed (via pinch release or breaking pose), the quad's
corners linearly interpolate toward their centroid over ~200 ms while alpha fades
from 1.0 to 0.0. During transition, the in-place filtered region still renders
using the shrinking quad.
"""

from typing import Optional, Tuple, Dict, Any
import numpy as np

from config import TRANSITION_DURATION_SEC


class QuadTransition:
    def __init__(self, duration_sec: float = TRANSITION_DURATION_SEC):
        self.duration_sec = duration_sec
        self.active = False
        self.start_time = 0.0
        self.start_quad: Optional[np.ndarray] = None
        self.centroid: Optional[np.ndarray] = None
        self._last_progress = 0.0
        self._last_alpha = 0.0

    def start(self, quad_pts: np.ndarray, now: float):
        """Initiate the collapse/fade transition using current quad points."""
        if quad_pts is None:
            self.active = False
            return
        self.start_quad = np.array(quad_pts, dtype=np.float32).reshape((4, 2))
        self.centroid = np.mean(self.start_quad, axis=0)
        self.start_time = now
        self.active = True
        self._last_progress = 0.0
        self._last_alpha = 1.0

    def is_active(self, now: float) -> bool:
        """Checks if transition is currently running."""
        if not self.active:
            return False
        if (now - self.start_time) >= self.duration_sec:
            self.active = False
            return False
        return True

    def update(self, now: float) -> Tuple[Optional[np.ndarray], float]:
        """Calculates the interpolated quad and alpha for current timestamp.
        Returns (interpolated_quad, alpha) or (None, 0.0) if transition expired."""
        if not self.is_active(now) or self.start_quad is None:
            return None, 0.0

        elapsed = now - self.start_time
        progress = float(np.clip(elapsed / max(self.duration_sec, 1e-3), 0.0, 1.0))
        alpha = float(np.clip(1.0 - progress, 0.0, 1.0))

        self._last_progress = progress
        self._last_alpha = alpha

        # Linearly interpolate each vertex toward the centroid
        current_quad = (self.start_quad * (1.0 - progress) + self.centroid * progress).astype(np.float32)

        return current_quad, alpha

    def cancel(self):
        """Immediately stops the transition."""
        self.active = False
        self.start_quad = None
        self.centroid = None

    def debug_state(self) -> Dict[str, Any]:
        """Read-only inspection dictionary for tuning and HUD display."""
        return {
            "active": self.active,
            "progress": round(self._last_progress, 2),
            "alpha": round(self._last_alpha, 2),
            "duration": self.duration_sec,
        }
