"""
Unit tests for effects/filters.py -- exercises EVERY filter in FILTERS.
"""

import unittest
import numpy as np

from effects.filters import FILTERS, get_filter, index_of


class TestFilters(unittest.TestCase):
    def setUp(self):
        # Create a synthetic color frame with gradients and shapes
        h, w = 240, 320
        self.frame = np.zeros((h, w, 3), dtype=np.uint8)
        self.frame[:, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)
        self.frame[:, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
        self.frame[:, :, 2] = 128

    def test_all_filters_produce_valid_3channel_bgr(self):
        """Every filter in the FILTERS registry must return a 3-channel uint8 image
        of identical dimensions to the input frame."""
        for name, filter_fn in FILTERS:
            out = filter_fn(self.frame)
            self.assertEqual(out.shape, self.frame.shape, f"Filter '{name}' changed frame shape")
            self.assertEqual(out.dtype, np.uint8, f"Filter '{name}' returned wrong dtype {out.dtype}")
            self.assertEqual(out.shape[2], 3, f"Filter '{name}' did not return a 3-channel BGR image")

    def test_get_filter_and_index_of(self):
        for name, fn in FILTERS:
            idx = index_of(name)
            self.assertEqual(FILTERS[idx][0], name)
            retrieved_fn = get_filter(name)
            self.assertEqual(retrieved_fn, fn)

    def test_spiderverse_cmyk_multi_frame_and_copy_safety(self):
        """f_spiderverse_cmyk handles hold-twos, ghost echoes, and returns a copy
        so in-place HUD overlays never mutate cached frames."""
        fn = get_filter("spiderverse")
        out1 = fn(self.frame)
        out1[0, 0] = (0, 255, 0)  # simulate HUD overlay mutation
        out2 = fn(self.frame)
        out3 = fn(self.frame)
        for out in (out1, out2, out3):
            self.assertEqual(out.shape, self.frame.shape)
            self.assertEqual(out.dtype, np.uint8)
        self.assertFalse(np.array_equal(out2[0, 0], np.array([0, 255, 0], dtype=np.uint8)))


if __name__ == "__main__":
    unittest.main()
