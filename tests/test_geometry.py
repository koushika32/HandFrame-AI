"""
Unit tests for vision/geometry.py.
"""

import unittest
import numpy as np

from vision.geometry import (
    landmark_xy,
    dist2d,
    order_quad,
    is_valid_quad,
    vector_angle,
    warp_into_quad,
)


class TestGeometry(unittest.TestCase):
    def test_dist2d(self):
        a = np.array([0.0, 0.0])
        b = np.array([3.0, 4.0])
        self.assertAlmostEqual(dist2d(a, b), 5.0)

    def test_vector_angle(self):
        v1 = np.array([1.0, 0.0])
        v2 = np.array([0.0, 1.0])
        self.assertAlmostEqual(vector_angle(v1, v2), 90.0)

        v3 = np.array([1.0, 1.0])
        self.assertAlmostEqual(vector_angle(v1, v3), 45.0)

        # Zero length safety
        self.assertEqual(vector_angle(np.array([0.0, 0.0]), v1), 0.0)

    def test_order_quad_deterministic(self):
        # Base rectangle
        base = np.array([[100, 100], [300, 100], [300, 200], [100, 200]], dtype=np.float32)
        # Any permutation must order consistently as [TL, TR, BR, BL]
        for perm in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1], [1, 3, 0, 2]]:
            ordered = order_quad(base[perm])
            self.assertTrue(np.allclose(ordered, base), f"Failed for perm {perm}")

    def test_is_valid_quad_convex(self):
        # Normal convex quad (area = 200 * 100 = 20000 > 1200)
        convex_quad = np.array([[100, 100], [300, 100], [300, 200], [100, 200]], dtype=np.float32)
        self.assertTrue(is_valid_quad(convex_quad, min_area=1200.0))

    def test_is_valid_quad_rejects_self_intersecting(self):
        # Bow-tie / crossed quad
        bowtie = np.array([[100, 100], [300, 200], [300, 100], [100, 200]], dtype=np.float32)
        self.assertFalse(is_valid_quad(bowtie, min_area=1200.0))

    def test_is_valid_quad_rejects_tiny_area(self):
        # Tiny quad with area = 400 < 1200
        tiny_quad = np.array([[100, 100], [120, 100], [120, 120], [100, 120]], dtype=np.float32)
        self.assertFalse(is_valid_quad(tiny_quad, min_area=1200.0))

    def test_is_valid_quad_rejects_collinear(self):
        # Collinear points (zero area)
        collinear = np.array([[100, 100], [150, 100], [200, 100], [250, 100]], dtype=np.float32)
        self.assertFalse(is_valid_quad(collinear, min_area=1200.0))

    def test_is_valid_quad_rejects_none_or_malformed(self):
        self.assertFalse(is_valid_quad(None))
        self.assertFalse(is_valid_quad([]))
        self.assertFalse(is_valid_quad([[1, 2], [3, 4]]))

    def test_check_frame_shape_quadrilateral(self):
        from vision.geometry import check_frame_shape, is_valid_frame
        quad = np.array([[100, 100], [500, 100], [500, 300], [100, 300]], dtype=np.float32)
        shape_type, inter_pt, area = check_frame_shape(quad)
        self.assertEqual(shape_type, "quadrilateral")
        self.assertIsNone(inter_pt)
        self.assertAlmostEqual(area, 80000.0)
        self.assertTrue(is_valid_frame(quad, min_area=1200.0))

    def test_check_frame_shape_horizontal_hourglass(self):
        from vision.geometry import check_frame_shape, is_valid_frame, compute_hourglass_intersection
        hg = np.array([[100, 100], [500, 300], [500, 100], [100, 300]], dtype=np.float32)
        shape_type, inter_pt, area = check_frame_shape(hg)
        self.assertEqual(shape_type, "hourglass")
        self.assertIsNotNone(inter_pt)
        self.assertTrue(np.allclose(inter_pt, [300.0, 200.0]))
        self.assertAlmostEqual(area, 40000.0)
        self.assertTrue(is_valid_frame(hg, min_area=1200.0))

        # Explicit intersection check
        is_hg, pt = compute_hourglass_intersection(hg[0], hg[1], hg[2], hg[3])
        self.assertTrue(is_hg)
        self.assertTrue(np.allclose(pt, [300.0, 200.0]))


if __name__ == "__main__":
    unittest.main()
