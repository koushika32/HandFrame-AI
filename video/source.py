"""
Wraps cv2.VideoCapture for both the main feed and the optional --alt feed,
plus lazy VideoWriter creation. Owns every video-related OS resource so
app.py has exactly one thing to call release() on during shutdown.
"""

import cv2

from config import DEFAULT_WIDTH, DEFAULT_HEIGHT, DEFAULT_FPS


class VideoSource:
    def __init__(self, source, alt_source=None, out_path=None):
        resolved = int(source) if str(source).isdigit() else source
        self.cap = cv2.VideoCapture(resolved)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")

        self.alt_cap = cv2.VideoCapture(alt_source) if alt_source else None

        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or DEFAULT_WIDTH
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or DEFAULT_HEIGHT
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS

        self._out_path = out_path
        self._writer = None
        self._released = False

    @property
    def has_alt(self) -> bool:
        return self.alt_cap is not None and self.alt_cap.isOpened()

    def read_main(self):
        """Returns (ok, frame), already mirrored selfie-style."""
        ok, frame = self.cap.read()
        if not ok:
            return False, None
        return True, cv2.flip(frame, 1)

    def read_alt(self, fallback_frame=None):
        """Returns a frame from the alt source if one was given, looping back
        to the start when it runs out. Returns None or fallback_frame if no --alt."""
        if self.alt_cap is None:
            return fallback_frame.copy() if fallback_frame is not None else None

        ok, frame = self.alt_cap.read()
        if not ok:
            self.alt_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.alt_cap.read()

        if ok:
            return frame
        return fallback_frame.copy() if fallback_frame is not None else None

    def write(self, frame):
        """Lazily creates the VideoWriter on first call, once real frame
        size is known. No-op if no --out path was given."""
        if self._out_path is None:
            return
        if self._writer is None:
            h, w = frame.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(self._out_path, fourcc, self.fps, (w, h))
        self._writer.write(frame)

    def release(self):
        """Safe to call more than once (e.g. from a signal handler and then
        again from a finally block)."""
        if self._released:
            return
        self._released = True
        if self.cap is not None:
            self.cap.release()
        if self.alt_cap is not None:
            self.alt_cap.release()
        if self._writer is not None:
            self._writer.release()
