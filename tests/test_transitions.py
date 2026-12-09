"""
Unit tests for effects/transitions.py.
"""

import unittest
import numpy as np

from effects.transitions import QuadTransition


class TestTransitions(unittest.TestCase):
    def setUp(self):
        self.transition = QuadTransition(duration_sec=0.20)

    def test_transition_lifecycle(self):
        quad = np.array([[100, 100], [300, 100], [300, 200], [100, 200]], dtype=np.float32)
        centroid = np.mean(quad, axis=0)  # [200, 150]

        t0 = 50.0
        self.assertFalse(self.transition.is_active(t0))

        # Start transition
        self.transition.start(quad, t0)
        self.assertTrue(self.transition.is_active(t0))

        # At t0 (progress = 0)
        q_start, alpha_start = self.transition.update(t0)
        self.assertTrue(np.allclose(q_start, quad))
        self.assertAlmostEqual(alpha_start, 1.0)

        # At t0 + 0.10s (50% progress)
        t_mid = t0 + 0.10
        self.assertTrue(self.transition.is_active(t_mid))
        q_mid, alpha_mid = self.transition.update(t_mid)
        expected_mid = quad * 0.5 + centroid * 0.5
        self.assertTrue(np.allclose(q_mid, expected_mid))
        self.assertAlmostEqual(alpha_mid, 0.5)

        # At t0 + 0.20s (100% progress / completion)
        t_end = t0 + 0.20
        self.assertFalse(self.transition.is_active(t_end))
        q_end, alpha_end = self.transition.update(t_end)
        self.assertIsNone(q_end)
        self.assertEqual(alpha_end, 0.0)

    def test_debug_state(self):
        state = self.transition.debug_state()
        self.assertIn("active", state)
        self.assertIn("progress", state)
        self.assertIn("alpha", state)
        self.assertIn("duration", state)


if __name__ == "__main__":
    unittest.main()
