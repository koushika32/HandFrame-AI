"""
Unit tests for effects/compositor.py.
"""

import unittest
import numpy as np
import cv2

from effects.compositor import Compositor
from effects.filters import f_invert, f_none


class TestCompositor(unittest.TestCase):
    def setUp(self):
        self.compositor = Compositor()

    def test_in_place_compositing(self):
        """In-place mode must filter only pixels inside quad without warping."""
        h, w = 200, 200
        # Solid white base frame
        base = np.full((h, w, 3), 255, dtype=np.uint8)
        # Quad centered at (50,50) to (150,150)
        quad = np.array([[50, 50], [150, 50], [150, 150], [50, 150]], dtype=np.float32)

        # Invert filter: 255 -> 0
        result = self.compositor.render(
            base_frame=base,
            quad_pts=quad,
            pending_filter_fn=f_invert,
            live_frame=base,
            alt_frame=None,
            alpha=1.0,
        )

        # Inside center (100, 100) must be black (inverted)
        self.assertEqual(int(result[100, 100, 0]), 0)
        # Outside (10, 10) must remain white (255)
        self.assertEqual(int(result[10, 10, 0]), 255)

    def test_invalid_quad_returns_base_frame_unchanged(self):
        h, w = 200, 200
        base = np.full((h, w, 3), 128, dtype=np.uint8)
        # Degenerate collinear quad
        invalid_quad = np.array([[50, 50], [100, 50], [150, 50], [200, 50]], dtype=np.float32)

        result = self.compositor.render(
            base_frame=base,
            quad_pts=invalid_quad,
            pending_filter_fn=f_invert,
        )
        self.assertTrue(np.array_equal(result, base))

    def test_hourglass_compositing(self):
        """Compositor must support in-place filtering inside horizontal hourglass frames."""
        h, w = 400, 600
        base = np.full((h, w, 3), 255, dtype=np.uint8)
        # Horizontal hourglass: p0=(100,100), p1=(500,300), p2=(500,100), p3=(100,300)
        hg = np.array([[100, 100], [500, 300], [500, 100], [100, 300]], dtype=np.float32)

        result = self.compositor.render(
            base_frame=base,
            quad_pts=hg,
            pending_filter_fn=f_invert,
            live_frame=base,
            alt_frame=None,
            alpha=1.0,
        )

        # Inside left triangular lobe at (150, 200) should be inverted (black=0)
        self.assertEqual(int(result[200, 150, 0]), 0)
        # Inside right triangular lobe at (450, 200) should be inverted (black=0)
        self.assertEqual(int(result[200, 450, 0]), 0)
        # Outside top-center (300, 50) must remain white (255)
        self.assertEqual(int(result[50, 300, 0]), 255)
        # Outside bottom-center (300, 350) must remain white (255)
        self.assertEqual(int(result[350, 300, 0]), 255)

    def test_none_quad_returns_base_frame_unchanged(self):
        base = np.zeros((100, 100, 3), dtype=np.uint8)
        result = self.compositor.render(base_frame=base, quad_pts=None, pending_filter_fn=f_none)
        self.assertTrue(np.array_equal(result, base))

    def test_alt_frame_perspective_warp_compositing(self):
        """Legacy --alt mode warps filtered alt_frame into the quad without modifying outside."""
        h, w = 240, 320
        base = np.zeros((h, w, 3), dtype=np.uint8)
        # Distinct green alt_frame -> after f_none remains green (0, 255, 0)
        alt = np.zeros((h, w, 3), dtype=np.uint8)
        alt[:, :] = (0, 255, 0)

        quad = np.array([[80, 60], [240, 60], [240, 180], [80, 180]], dtype=np.float32)
        result = self.compositor.render(
            base_frame=base,
            quad_pts=quad,
            pending_filter_fn=f_none,
            live_frame=base,
            alt_frame=alt,
            alpha=1.0,
        )

        # Inside quad center (160, 120) must show warped alt_frame color
        self.assertEqual(tuple(int(c) for c in result[120, 160]), (0, 255, 0))
        # Outside quad (20, 20) must remain base_frame (black)
        self.assertEqual(tuple(int(c) for c in result[20, 20]), (0, 0, 0))

    def test_render_frozen_rejects_invalid_or_none_inputs(self):
        base = np.full((120, 160, 3), 42, dtype=np.uint8)
        self.assertTrue(np.array_equal(self.compositor.render_frozen(base, None, base), base))
        quad = np.array([[20, 20], [100, 20], [100, 100], [20, 100]], dtype=np.float32)
        self.assertTrue(np.array_equal(self.compositor.render_frozen(base, quad, None), base))


if __name__ == "__main__":
    unittest.main()
