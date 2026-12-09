"""
Explicit state machine managing application gesture and viewing modes:
  - IDLE: No active frame or frozen still.
  - L_FRAME: Two-hand L-frame active.
  - PINCH_FRAME: Pinch-frame active.
  - DISMISSING: Frame is collapsing/fading out via transition.
  - FROZEN: Floating frozen still is active.
"""

from enum import Enum, auto
from typing import Set, Dict, Any


class AppState(Enum):
    IDLE = auto()
    L_FRAME = auto()
    PINCH_FRAME = auto()
    DISMISSING = auto()
    FROZEN = auto()


# Allowed transition matrix
ALLOWED_TRANSITIONS: Dict[AppState, Set[AppState]] = {
    AppState.IDLE: {AppState.L_FRAME, AppState.PINCH_FRAME, AppState.FROZEN},
    AppState.L_FRAME: {AppState.IDLE, AppState.DISMISSING, AppState.FROZEN},
    AppState.PINCH_FRAME: {AppState.IDLE, AppState.DISMISSING, AppState.FROZEN},
    AppState.DISMISSING: {AppState.IDLE, AppState.L_FRAME, AppState.PINCH_FRAME, AppState.FROZEN},
    AppState.FROZEN: {AppState.IDLE, AppState.L_FRAME, AppState.PINCH_FRAME, AppState.DISMISSING},
}


class GestureStateMachine:
    def __init__(self):
        self._state = AppState.IDLE
        self._last_event = "INIT"
        self._last_event_time = 0.0

    @property
    def current_state(self) -> AppState:
        return self._state

    def transition_to(self, new_state: AppState, event_name: str = "", now: float = 0.0) -> bool:
        """Attempts to transition to new_state. Returns True if valid transition."""
        if new_state == self._state:
            return True
        if new_state in ALLOWED_TRANSITIONS.get(self._state, set()):
            self._state = new_state
            if event_name:
                self._last_event = event_name
                self._last_event_time = now
            return True
        return False

    def notify_event(self, event_name: str, now: float):
        """Records an event without necessarily changing state (e.g. SNAP)."""
        self._last_event = event_name
        self._last_event_time = now

    def debug_state(self) -> Dict[str, Any]:
        """Read-only inspection dictionary for tuning and HUD display."""
        return {
            "state": self._state.name,
            "last_event": self._last_event,
            "last_event_time": round(self._last_event_time, 2),
        }
