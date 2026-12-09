"""
Headless end-to-end smoke tests for HandFrameApp and clean resource release.
"""

import os
import tempfile
import types
import unittest

import cv2
import numpy as np

from app import HandFrameApp


class TestHeadlessSmoke(unittest.TestCase):
    def test_headless_video_pipeline_and_idempotent_cleanup(self):
        """Runs HandFrameApp in --headless mode on a synthetic clip, writes output,
        and confirms cleanup is safe to run multiple times."""
        with tempfile.TemporaryDirectory() as tmpdir:
            src_path = os.path.join(tmpdir, "input.avi")
            out_path = os.path.join(tmpdir, "output.mp4")

            writer = cv2.VideoWriter(
                src_path, cv2.VideoWriter_fourcc(*"MJPG"), 15, (320, 240)
            )
            self.assertTrue(writer.isOpened(), "Synthetic AVI VideoWriter failed to open")
            for i in range(10):
                frame = np.full((240, 320, 3), (i * 20) % 255, dtype=np.uint8)
                writer.write(frame)
            writer.release()

            args = types.SimpleNamespace(
                source=src_path,
                alt=None,
                headless=True,
                out=out_path,
                seconds=5.0,
            )
            app = HandFrameApp(args)
            app.run()

            # Verify output video was written cleanly
            self.assertTrue(os.path.exists(out_path))
            self.assertGreater(os.path.getsize(out_path), 0)

            cap = cv2.VideoCapture(out_path)
            self.assertTrue(cap.isOpened())
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            self.assertEqual(frame_count, 10)

            # Cleanup / release / close must be idempotent
            app._cleanup()
            app.source.release()
            app.tracker.close()


if __name__ == "__main__":
    unittest.main()
