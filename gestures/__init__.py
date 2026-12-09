"""
gestures/ -- pure gesture-recognition logic.

Every detector in this package takes plain numbers (distances, timestamps)
and returns plain bools. None of them import OpenCV or MediaPipe -- that
separation is deliberate, so the gesture logic can be unit-tested with
synthetic sequences (see tests) without a camera or a hand in sight.
"""

from collections import deque

from .snap import SnapDetector
from .pull_release import PullReleaseDetector
from .l_frame import LFrameDetector
from .cycle import CycleDetector
from .tap import DoubleTapDetector
from .state_machine import AppState, GestureStateMachine


class SmoothedDistance:
    """Small rolling-average helper shared by detectors
    to reduce landmark jitter before it reaches threshold comparisons."""

    def __init__(self, maxlen=3):
        self._hist = deque(maxlen=maxlen)

    def push(self, value: float) -> float:
        self._hist.append(value)
        return sum(self._hist) / len(self._hist)

    def clear(self):
        self._hist.clear()

    def debug_state(self) -> dict:
        return {
            "history_len": len(self._hist),
            "current_avg": round(sum(self._hist) / len(self._hist), 3) if self._hist else 0.0,
        }


__all__ = [
    "SmoothedDistance",
    "SnapDetector",
    "PullReleaseDetector",
    "LFrameDetector",
    "CycleDetector",
    "DoubleTapDetector",
    "AppState",
    "GestureStateMachine",
]
