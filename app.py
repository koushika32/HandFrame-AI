"""
HandFrameApp owns the main loop and every long-lived resource (video
source, hand tracker, gesture detectors, filter/compositor state). It is
also where the exit mechanism lives, because it's the only place with
access to everything that needs to be released.

Exit paths, all routed through the same cleanup:
  1. 'q' or ESC pressed in the window
  2. Ctrl+C in the terminal (SIGINT) -- handled between frames, not mid-frame
  3. The window's own close ('X') button
  4. Any unhandled exception inside the loop
  5. --seconds elapsed (useful for headless/automated runs)
"""

import os
import signal
import sys
import time
import numpy as np

from config import (
    QUIT_KEYS,
    CYCLE_FILTER_KEYS,
    ACTIVE_FILTER_KEYS,
    UNFREEZE_KEYS,
    TOGGLE_HUD_KEYS,
    DEFAULT_PENDING_FILTER,
    DEFAULT_ACTIVE_FILTER,
    MIN_QUAD_AREA,
    SNAP_COOLDOWN,
    FREEZE_ARBITRATION_SEC,
    FREEZE_FRAME_RECENT_SEC,
)
from vision.hands import HandTracker
from gestures import (
    SnapDetector,
    PullReleaseDetector,
    LFrameDetector,
    CycleDetector,
    DoubleTapDetector,
    SmoothedDistance,
    GestureStateMachine,
    AppState,
)
from effects.filters import FILTERS, index_of
from effects.compositor import Compositor
from effects.transitions import QuadTransition
from video.source import VideoSource
from vision.geometry import dist2d, order_quad, order_quad_cyclic, is_valid_quad, is_valid_frame

WINDOW_NAME = "HandFrame AI"


def _find_pinch_quad(other_hand, pinch_mid, min_area=MIN_QUAD_AREA):
    """Finds the best valid convex quad formed between the pinching midpoint
    and the other hand (supporting both open-palm and L-pose hand shapes)."""
    if other_hand is None or pinch_mid is None:
        return None

    raw_candidates = [
        # Candidate 1: L-pose hand (thumb tip, index tip, index MCP knuckle)
        [other_hand.thumb_tip, other_hand.index_tip, other_hand.index_mcp, pinch_mid],
        # Candidate 2: L-pose / pointing hand (thumb tip, index tip, wrist)
        [other_hand.thumb_tip, other_hand.index_tip, other_hand.wrist, pinch_mid],
        # Candidate 3: Open-palm hand (thumb tip, pinky tip, wrist)
        [other_hand.thumb_tip, other_hand.pinky_tip, other_hand.wrist, pinch_mid],
    ]

    valid_quads = []
    for pts in raw_candidates:
        q_ord = order_quad(pts)
        if is_valid_quad(q_ord, min_area=min_area):
            valid_quads.append(q_ord)
        q_cyc = order_quad_cyclic(pts)
        if is_valid_quad(q_cyc, min_area=min_area):
            valid_quads.append(q_cyc)

    if not valid_quads:
        return None

    import cv2
    return max(valid_quads, key=lambda q: cv2.contourArea(q.astype(np.float32)))


class HandFrameApp:
    def __init__(self, args):
        self.args = args
        self.source = VideoSource(args.source, args.alt, args.out)
        self.tracker = HandTracker()
        self.compositor = Compositor()
        self.state_machine = GestureStateMachine()
        self.transition = QuadTransition()

        self.snap_left = SnapDetector()
        self.snap_right = SnapDetector()
        self.pull_release = PullReleaseDetector()
        self.l_frame = LFrameDetector()
        self.cycle_detector = CycleDetector()
        self.tap_detector = DoubleTapDetector()
        self.left_pinch_smoother = SmoothedDistance(maxlen=3)
        self.right_pinch_smoother = SmoothedDistance(maxlen=3)
        self._active_pinch_hand = None
        self._last_valid_quad = None
        self._was_l_frame_active = False
        self._last_l_frame_time = -100.0
        self._last_active_frame_time = -100.0
        self._last_cycle_time = -100.0
        self._last_snap_time = -100.0

        # Stage (f): Floating Still Freeze Frame state & arbitration
        self.is_frozen = False
        self.frozen_quad = None
        self.frozen_frame = None
        self.frozen_filter_name = ""
        self._last_freeze_toggle_time = -100.0

        self.pending_idx = index_of(DEFAULT_PENDING_FILTER)
        self.active_idx = index_of(DEFAULT_ACTIVE_FILTER)
        self.show_hud = True

        # Flipped to True by the SIGINT handler; checked once per loop
        # iteration so Ctrl+C exits cleanly between frames rather than
        # raising inside a partially-drawn frame.
        self._stop_requested = False
        self._prev_sigint_handler = None

    def _unfreeze(self, now: float):
        """Clears any active frozen still frame and resets stale quad state."""
        self.is_frozen = False
        self.frozen_quad = None
        self.frozen_frame = None
        self.frozen_filter_name = ""
        self._last_valid_quad = None
        self.tap_detector.reset()
        self.state_machine.transition_to(AppState.IDLE, "FREEZE_OFF", now)

    def _handle_key(self, key: int, now: float = None) -> bool:
        """Processes a single key code. Returns True if quit is requested."""
        if key < 0 or key == 255:
            return False
        if now is None:
            now = time.time()

        if key in QUIT_KEYS:
            return True
        if key in CYCLE_FILTER_KEYS:
            in_live_frame = self.state_machine.current_state in (
                AppState.L_FRAME,
                AppState.PINCH_FRAME,
            )
            if in_live_frame:
                self.pending_idx = (self.pending_idx + 1) % len(FILTERS)
            else:
                # No live frame open: cycle the visible full-screen filter immediately
                # and keep pending one filter ahead for the next hand frame.
                self.active_idx = (self.active_idx + 1) % len(FILTERS)
                self.pending_idx = (self.active_idx + 1) % len(FILTERS)
            self.state_machine.notify_event("MANUAL_CYCLE", now)
        if key in ACTIVE_FILTER_KEYS:
            self.active_idx = (self.active_idx + 1) % len(FILTERS)
            self.state_machine.notify_event("MANUAL_ACTIVE", now)
        if key in UNFREEZE_KEYS and self.is_frozen:
            self._unfreeze(now)
        if key in TOGGLE_HUD_KEYS:
            self.show_hud = not self.show_hud
        return False

    # ---- exit mechanism -----------------------------------------------

    def _install_signal_handler(self):
        def _handler(signum, frame):
            self._stop_requested = True
        self._prev_sigint_handler = signal.getsignal(signal.SIGINT)
        signal.signal(signal.SIGINT, _handler)

    def _restore_signal_handler(self):
        if self._prev_sigint_handler is not None:
            signal.signal(signal.SIGINT, self._prev_sigint_handler)

    def _window_was_closed(self):
        if self.args.headless:
            return False
        try:
            import cv2
            return cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1
        except Exception:
            # Window not created yet, or backend doesn't support the query --
            # don't treat that as "closed".
            return False

    def _cleanup(self):
        import cv2
        self.source.release()
        self.tracker.close()
        if not self.args.headless:
            cv2.destroyAllWindows()
        self._restore_signal_handler()

    # ---- main loop -------------------------------------------------------

    def run(self):
        import cv2  # local import: only needed here and in headless=False branches

        self._install_signal_handler()
        start_t = time.time()
        frame_count = 0

        if not self.args.headless:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)

        try:
            while not self._stop_requested:
                ok, frame = self.source.read_main()
                if not ok:
                    break  # source exhausted (end of file) -- clean, not an error

                output, hud_info = self._process_frame(frame)

                self.source.write(output)

                if not self.args.headless:
                    if self.show_hud:
                        self._draw_hud(output, hud_info)

                    cv2.imshow(WINDOW_NAME, output)

                    key = cv2.waitKey(1) & 0xFF
                    if self._handle_key(key):
                        break

                    # Fallback: read non-blocking console keys on Windows if terminal has focus
                    if os.name == "nt" and sys.stdin and sys.stdin.isatty():
                        try:
                            import msvcrt
                            quit_from_tty = False
                            while msvcrt.kbhit():
                                ch = msvcrt.getch()
                                if ch in (b"\x00", b"\xe0") and msvcrt.kbhit():
                                    msvcrt.getch()
                                    continue
                                if ch and self._handle_key(ch[0]):
                                    quit_from_tty = True
                                    break
                            if quit_from_tty:
                                break
                        except Exception:
                            pass

                    if self._window_was_closed():
                        break

                frame_count += 1
                if self.args.seconds and (time.time() - start_t) > self.args.seconds:
                    break

        finally:
            # Runs no matter how the loop above ended: normal quit, Ctrl+C,
            # window closed, end-of-file, or an exception propagating through.
            self._cleanup()

        print(f"Processed {frame_count} frames. Exited cleanly.")

    # ---- per-frame pipeline ------------------------------------------

    def _process_frame(self, frame):
        h, w = frame.shape[:2]
        now = time.time()

        hands_result = self.tracker.process(frame)
        left_hand, right_hand = hands_result.left, hands_result.right

        # Pre-compute smoothed thumb-index distances (shared by Tap & PullRelease)
        left_pinch_dist = None
        if left_hand is not None:
            raw_lp = dist2d(left_hand.thumb, left_hand.index) / left_hand.palm_scale
            left_pinch_dist = self.left_pinch_smoother.push(raw_lp)
        else:
            self.left_pinch_smoother.clear()

        right_pinch_dist = None
        if right_hand is not None:
            raw_rp = dist2d(right_hand.thumb, right_hand.index) / right_hand.palm_scale
            right_pinch_dist = self.right_pinch_smoother.push(raw_rp)
        else:
            self.right_pinch_smoother.clear()

        # 1. Evaluate Two-Hand L-Frame (Priority over Pinch Frame)
        l_frame_active, l_quad = self.l_frame.update(left_hand, right_hand)

        # 2. Filter cycle detection (hands approaching in L-frame, heart, or 'O' shape)
        if left_hand is not None and right_hand is not None:
            avg_palm = max((left_hand.palm_scale + right_hand.palm_scale) / 2.0, 1.0)
            left_center = (left_hand.index_mcp + left_hand.thumb_mcp) / 2.0
            right_center = (right_hand.index_mcp + right_hand.thumb_mcp) / 2.0
            d_mcp = dist2d(left_center, right_center) / avg_palm

            # Fingertip distances for Heart or 'O' shape gestures
            d_index = dist2d(left_hand.index_tip, right_hand.index_tip) / avg_palm
            d_thumb = dist2d(left_hand.thumb_tip, right_hand.thumb_tip) / avg_palm
            d_heart_o = (d_index + d_thumb) / 2.0

            norm_hand_dist = min(d_mcp, d_heart_o)
            if self.cycle_detector.update(norm_hand_dist, now):
                self._last_cycle_time = now
                self.pending_idx = (self.pending_idx + 1) % len(FILTERS)
                self.state_machine.notify_event("CYCLE_GESTURE", now)
        else:
            self.cycle_detector.reset()

        # 3. Synchronized Dual-Hand Tap (Freeze / Unfreeze Toggle)
        freeze_toggled = self.tap_detector.update(left_pinch_dist, right_pinch_dist, now)

        if freeze_toggled:
            if not self.is_frozen:
                has_recent_frame = (
                    (l_frame_active and l_quad is not None)
                    or self._was_l_frame_active
                    or (self._active_pinch_hand is not None)
                    or ((now - self._last_active_frame_time) <= FREEZE_FRAME_RECENT_SEC)
                )
                outside_cycle = (now - self._last_cycle_time) >= 0.50
                target_quad = l_quad if (l_frame_active and l_quad is not None) else self._last_valid_quad
                if has_recent_frame and outside_cycle and target_quad is not None and is_valid_frame(target_quad, min_area=MIN_QUAD_AREA):
                    self._last_freeze_toggle_time = now
                    self.is_frozen = True
                    self.frozen_quad = target_quad.copy()
                    pending_name, pending_fn = FILTERS[self.pending_idx]
                    self.frozen_frame = pending_fn(frame).copy()
                    self.frozen_filter_name = pending_name
                    self.transition.cancel()
                    self._was_l_frame_active = False
                    self.state_machine.transition_to(AppState.FROZEN, "FREEZE_ON", now)
            else:
                self._last_freeze_toggle_time = now
                self._unfreeze(now)

        in_freeze_arbitration = (now - self._last_freeze_toggle_time) < FREEZE_ARBITRATION_SEC

        render_quad = None
        render_alpha = 0.0
        is_pinched = False
        quad_pts = None

        if l_frame_active and l_quad is not None:
            self._was_l_frame_active = True
            self._last_l_frame_time = now
            self._last_active_frame_time = now
            self._last_valid_quad = l_quad.copy()
            self.state_machine.transition_to(AppState.L_FRAME, "L_FRAME_HOLD", now)
            render_quad = l_quad
            render_alpha = 1.0
            # Reset pinch detector while L-frame holds priority; if releasing directly
            # from an active pinch back into L-frame, still commit the pull-release.
            fired, _ = self.pull_release.update(1.0, False)
            self._active_pinch_hand = None
            if fired and not in_freeze_arbitration:
                self.active_idx = self.pending_idx
                self.pending_idx = (self.pending_idx + 1) % len(FILTERS)
                self.state_machine.notify_event("PULL_RELEASE", now)
        else:
            if self._was_l_frame_active:
                # L-frame broke: initiate dismissal transition without committing filter
                self._was_l_frame_active = False
                self._last_l_frame_time = now
                if self._last_valid_quad is not None:
                    self.transition.start(self._last_valid_quad, now)
                self.state_machine.transition_to(AppState.DISMISSING, "L_FRAME_BREAK", now)

            # 4. Evaluate Pinch Frame immediately without suppression lockout
            active_pinch_dist = 1.0
            candidate_pinch_hand = None

            if left_hand is not None and right_hand is not None:
                if self._active_pinch_hand == "left":
                    candidate_pinch_hand = "left"
                elif self._active_pinch_hand == "right":
                    candidate_pinch_hand = "right"
                else:
                    if left_pinch_dist < right_pinch_dist:
                        candidate_pinch_hand = "left"
                    else:
                        candidate_pinch_hand = "right"

                if candidate_pinch_hand == "left":
                    active_pinch_dist = left_pinch_dist
                    pinch_mid = (left_hand.thumb_tip + left_hand.index_tip) / 2.0
                    quad_pts = _find_pinch_quad(right_hand, pinch_mid, min_area=MIN_QUAD_AREA)
                else:
                    active_pinch_dist = right_pinch_dist
                    pinch_mid = (right_hand.thumb_tip + right_hand.index_tip) / 2.0
                    quad_pts = _find_pinch_quad(left_hand, pinch_mid, min_area=MIN_QUAD_AREA)

                if quad_pts is not None:
                    self._last_valid_quad = quad_pts.copy()

            elif left_hand is not None:
                candidate_pinch_hand = "left"
                active_pinch_dist = left_pinch_dist
            elif right_hand is not None:
                candidate_pinch_hand = "right"
                active_pinch_dist = right_pinch_dist

            fired, is_pinched = self.pull_release.update(active_pinch_dist, quad_pts is not None)
            if is_pinched:
                self._active_pinch_hand = candidate_pinch_hand
                if quad_pts is not None:
                    # Seamless transition: cancel break dismissal and render pinch frame
                    self._last_active_frame_time = now
                    self.transition.cancel()
                    self.state_machine.transition_to(AppState.PINCH_FRAME, "PINCH_HOLD", now)
                    render_quad = quad_pts
                    render_alpha = 1.0
            else:
                self._active_pinch_hand = None

            if fired and not in_freeze_arbitration:
                self.active_idx = self.pending_idx
                self.pending_idx = (self.pending_idx + 1) % len(FILTERS)
                if self._last_valid_quad is not None:
                    self.transition.start(self._last_valid_quad, now)
                self.state_machine.transition_to(AppState.DISMISSING, "PULL_RELEASE", now)

        # 5. Snap Gestures: evaluate when not actively holding any frame and outside arbitration
        if not l_frame_active and not (is_pinched and quad_pts is not None) and not in_freeze_arbitration:
            snap_fired = False
            if right_hand is not None:
                tm_dist_right = min(
                    dist2d(right_hand.thumb_tip, right_hand.middle_tip),
                    dist2d(right_hand.thumb_tip, right_hand.middle_pip),
                ) / right_hand.palm_scale
                if self.snap_right.update(tm_dist_right, now):
                    snap_fired = True
                    self.state_machine.notify_event("SNAP_RIGHT", now)

            if not snap_fired and left_hand is not None:
                tm_dist_left = min(
                    dist2d(left_hand.thumb_tip, left_hand.middle_tip),
                    dist2d(left_hand.thumb_tip, left_hand.middle_pip),
                ) / left_hand.palm_scale
                if self.snap_left.update(tm_dist_left, now):
                    snap_fired = True
                    self.state_machine.notify_event("SNAP_LEFT", now)

            if snap_fired and (now - self._last_snap_time) >= SNAP_COOLDOWN:
                self._last_snap_time = now
                self.active_idx = self.pending_idx
                self.pending_idx = (self.pending_idx + 1) % len(FILTERS)

        # Check if dismissal transition should render
        if render_quad is None and self.transition.is_active(now):
            render_quad, render_alpha = self.transition.update(now)
            self.state_machine.transition_to(AppState.DISMISSING, "TRANSITION", now)
        elif render_quad is None:
            if self.is_frozen:
                self.state_machine.transition_to(AppState.FROZEN, "FROZEN_HOLD", now)
            else:
                self.state_machine.transition_to(AppState.IDLE, "IDLE", now)

        alt_frame = self.source.read_alt() if self.source.has_alt else None
        pending_name, pending_fn = FILTERS[self.pending_idx]
        active_name, active_fn = FILTERS[self.active_idx]

        output = active_fn(frame)

        # Render floating frozen still layer if active
        if self.is_frozen and self.frozen_quad is not None and self.frozen_frame is not None:
            output = self.compositor.render_frozen(
                base_frame=output,
                frozen_quad=self.frozen_quad,
                frozen_frame=self.frozen_frame,
                badge_text=f"[FROZEN: {self.frozen_filter_name.upper()} | 'f' or tap to close]",
            )

        # Render live / transition keyframe quad
        output = self.compositor.render(
            base_frame=output,
            quad_pts=render_quad,
            pending_filter_fn=pending_fn,
            live_frame=frame,
            alt_frame=alt_frame,
            alpha=render_alpha,
        )
        output = self.tracker.draw_overlays(output, hands_result)

        hud_info = {
            "state": self.state_machine.current_state.name,
            "pending_name": pending_name,
            "active_name": active_name,
            "is_frozen": self.is_frozen,
            "frozen_filter": self.frozen_filter_name,
            "left_present": left_hand is not None,
            "right_present": right_hand is not None,
            "left_palm": round(left_hand.palm_scale, 1) if left_hand else 0.0,
            "right_palm": round(right_hand.palm_scale, 1) if right_hand else 0.0,
            "snap_left": self.snap_left.debug_state(),
            "snap_right": self.snap_right.debug_state(),
            "l_frame": self.l_frame.debug_state(),
            "cycle": self.cycle_detector.debug_state(now),
            "double_tap": self.tap_detector.debug_state(now),
            "last_event": self.state_machine.debug_state()["last_event"],
            "transition": self.transition.debug_state(),
        }

        return output, hud_info

    def _draw_hud(self, frame, info):
        """Renders telemetry and debug status overlay on the video frame."""
        import cv2

        h, w = frame.shape[:2]
        # Draw semi-transparent header bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 118), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        # Line 1: State, Filters, Freeze Indicator
        frozen_str = f"  |  FROZEN: [{info['frozen_filter'].upper()}]" if info["is_frozen"] else ""
        l1 = f"STATE: {info['state']}  |  Pending: [{info['pending_name']}]  |  Active: [{info['active_name']}]{frozen_str}"
        cv2.putText(frame, l1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        # Line 2: Left Hand Telemetry & Snap
        sl = info["snap_left"]
        l2_hand = f"L-Hand ({info['left_palm']}px): snap_d={sl['dist']} min={sl['min_dist']} vel={sl['velocity']} cd={sl['cooldown_left']}s" if info["left_present"] else "L-Hand: (not detected)"
        cv2.putText(frame, l2_hand, (10, 47), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 255, 120) if info["left_present"] else (160, 160, 160), 1, cv2.LINE_AA)

        # Line 3: Right Hand Telemetry & Snap
        sr = info["snap_right"]
        l3_hand = f"R-Hand ({info['right_palm']}px): snap_d={sr['dist']} min={sr['min_dist']} vel={sr['velocity']} cd={sr['cooldown_left']}s" if info["right_present"] else "R-Hand: (not detected)"
        cv2.putText(frame, l3_hand, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 255, 120) if info["right_present"] else (160, 160, 160), 1, cv2.LINE_AA)

        # Line 4: L-Pose, Cycle, Double-Tap, Last Event
        lf = info["l_frame"]
        cy = info["cycle"]
        dt = info["double_tap"]
        shape_str = f" [{lf.get('shape', '').upper()}]" if lf.get("active") else ""
        cycle_str = f"Cycle: {'ARMED' if cy['armed'] else 'FIRED'}(d={cy['dist']})"
        tap_str = f"Tap: L({dt['left_d']}) R({dt['right_d']}) cd={dt['cooldown_left']}s"
        l4 = f"L-Pose: L:{'Y' if lf['left_l'] else 'n'} R:{'Y' if lf['right_l'] else 'n'}{shape_str}  |  {cycle_str}  |  {tap_str}  |  {info['last_event']}  [n/a/f/h/q]"
        cv2.putText(frame, l4, (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 100), 1, cv2.LINE_AA)

