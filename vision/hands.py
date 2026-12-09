"""
The only file in the codebase that imports mediapipe directly. If MediaPipe
changes its API again (it dropped the legacy `solutions` module in newer
releases -- see requirements.txt for the pinned version this code expects),
this is the one file that needs rework.
"""

from dataclasses import dataclass
from typing import Optional

import mediapipe as mp

from config import MAX_NUM_HANDS, MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE
from vision.geometry import landmark_xy, dist2d

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


@dataclass
class HandLandmarks:
    """Pixel-coordinate landmarks for one hand, palm scale, plus the raw
    MediaPipe landmark list (kept around only for drawing overlays)."""
    wrist: "np.ndarray"
    thumb_tip: "np.ndarray"
    index_tip: "np.ndarray"
    middle_tip: "np.ndarray"
    ring_tip: "np.ndarray"
    pinky_tip: "np.ndarray"
    thumb_mcp: "np.ndarray"
    index_mcp: "np.ndarray"
    middle_mcp: "np.ndarray"
    ring_mcp: "np.ndarray"
    pinky_mcp: "np.ndarray"
    middle_pip: "np.ndarray"
    ring_pip: "np.ndarray"
    pinky_pip: "np.ndarray"
    palm_scale: float
    raw: object  # the original MediaPipe NormalizedLandmarkList, for drawing

    @property
    def thumb(self):
        return self.thumb_tip

    @property
    def index(self):
        return self.index_tip

    @property
    def middle(self):
        return self.middle_tip

    @property
    def pinky(self):
        return self.pinky_tip


@dataclass
class HandsResult:
    left: Optional[HandLandmarks]
    right: Optional[HandLandmarks]
    raw_multi_hand_landmarks: object  # for draw_overlays()


class HandTracker:
    def __init__(self):
        self._hands = mp_hands.Hands(
            max_num_hands=MAX_NUM_HANDS,
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        )

    def process(self, bgr_frame) -> HandsResult:
        import cv2  # local import keeps this module's top-level focused on mediapipe

        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        results = self._hands.process(rgb)

        left = None
        right = None
        if results.multi_hand_landmarks and results.multi_handedness:
            for lm, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                # Caller is expected to have mirrored the frame (selfie-style)
                # before calling process(), so this label matches what the
                # viewer sees as their own left/right hand on screen.
                label = handedness.classification[0].label
                wrist_pt = landmark_xy(lm.landmark[0], w, h)
                thumb_mcp_pt = landmark_xy(lm.landmark[2], w, h)
                index_mcp_pt = landmark_xy(lm.landmark[5], w, h)
                middle_mcp_pt = landmark_xy(lm.landmark[9], w, h)
                ring_mcp_pt = landmark_xy(lm.landmark[13], w, h)
                pinky_mcp_pt = landmark_xy(lm.landmark[17], w, h)

                # Robust palm scale: combines wrist-to-middle-MCP and knuckle span
                ps_wrist = dist2d(wrist_pt, middle_mcp_pt)
                ps_knuckle = dist2d(index_mcp_pt, pinky_mcp_pt) * 1.5
                palm_scale = max(ps_wrist, ps_knuckle, 15.0)

                parsed = HandLandmarks(
                    wrist=wrist_pt,
                    thumb_tip=landmark_xy(lm.landmark[4], w, h),
                    index_tip=landmark_xy(lm.landmark[8], w, h),
                    middle_tip=landmark_xy(lm.landmark[12], w, h),
                    ring_tip=landmark_xy(lm.landmark[16], w, h),
                    pinky_tip=landmark_xy(lm.landmark[20], w, h),
                    thumb_mcp=thumb_mcp_pt,
                    index_mcp=index_mcp_pt,
                    middle_mcp=middle_mcp_pt,
                    ring_mcp=ring_mcp_pt,
                    pinky_mcp=pinky_mcp_pt,
                    middle_pip=landmark_xy(lm.landmark[10], w, h),
                    ring_pip=landmark_xy(lm.landmark[14], w, h),
                    pinky_pip=landmark_xy(lm.landmark[18], w, h),
                    palm_scale=palm_scale,
                    raw=lm,
                )
                if label == "Left":
                    left = parsed
                else:
                    right = parsed

        return HandsResult(left=left, right=right,
                            raw_multi_hand_landmarks=results.multi_hand_landmarks)

    def draw_overlays(self, frame, hands_result: HandsResult):
        """Draws MediaPipe's standard landmark/connection overlay for
        whatever hands were detected this frame."""
        if hands_result.raw_multi_hand_landmarks:
            for lm in hands_result.raw_multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, lm, mp_hands.HAND_CONNECTIONS,
                    mp_styles.get_default_hand_landmarks_style(),
                    mp_styles.get_default_hand_connections_style(),
                )
        return frame

    def close(self):
        """Safe to call more than once."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
