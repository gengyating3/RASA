"""Unit tests for the released method / ablation / evaluation modules.

No GPU or model download required. Run from the repository root:

    python -m unittest tests.test_methods -v
"""
import os, sys, unittest
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "methods"))
sys.path.insert(0, os.path.join(ROOT, "src", "evaluation"))

import rasa_sampler as R
import ablations as P


class TestWeightSchedules(unittest.TestCase):
    def setUp(self):
        R.configure(ra_warmup_iterations=3, sampling_iterations=10,
                    ra_uncertainty_start=0.25, ra_uncertainty_end=0.55)
        P.RA_WARMUP_ITERATIONS = 3
        P.SAMPLING_ITERATIONS = 10

    def _stage(self, t):
        return P._stage(t)

    def test_rasa_alpha_schedule(self):
        seq = [P._alpha(self._stage(t), "rasa") for t in range(3, 10)]
        np.testing.assert_allclose(seq, [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55], atol=1e-12)
        self.assertAlmostEqual(float(np.mean(seq)), 0.40, places=12)

    def test_reverse_alpha_schedule(self):
        seq = [P._alpha(self._stage(t), "reverse") for t in range(3, 10)]
        np.testing.assert_allclose(seq, [0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25], atol=1e-12)
        self.assertAlmostEqual(float(np.mean(seq)), 0.40, places=12)

    def test_fixed_alpha_schedule(self):
        seq = [P._alpha(0.0, "fixed") for _ in range(7)]
        np.testing.assert_allclose(seq, [0.40] * 7)

    def test_reverse_is_mirror_of_rasa(self):
        rasa = [P._alpha(self._stage(t), "rasa") for t in range(3, 10)]
        rev = [P._alpha(self._stage(t), "reverse") for t in range(3, 10)]
        np.testing.assert_allclose([a + b for a, b in zip(rasa, rev)], [0.80] * 7)


class TestUncertaintyFallback(unittest.TestCase):
    def setUp(self):
        P.RA_VALID_SCORE_EPS = 1e-8

    def test_invalid_rows_detected(self):
        rng = np.random.default_rng(0)
        raw = rng.random((100, 4)); raw[0] = 0.0; raw[1] = 0.0
        u_zero, valid = P._uncertainty(raw, 100, "zero")
        self.assertEqual(int(valid.sum()), 98)

    def test_low_entropy_fallback(self):
        """Maximum-score fallback: invalid rows get MINIMUM uncertainty (~0)."""
        rng = np.random.default_rng(0)
        raw = rng.random((100, 4)); raw[0] = 0.0; raw[1] = 0.0
        u_max, _ = P._uncertainty(raw, 100, "maxscore")
        self.assertLess(u_max[0], 1e-9)
        self.assertLess(u_max[1], 1e-9)

    def test_entropy_delta_clamp(self):
        p = np.array([[0.7, 0.2, 0.1], [1.0, 0.0, 0.0]])
        e = P._entropy_from_probs(p)
        self.assertTrue(np.isfinite(e).all())
        self.assertGreater(e[0], e[1])


class TestAULC(unittest.TestCase):
    def test_flat_curve(self):
        import aulc as E
        flat = [50.0] * 10
        self.assertAlmostEqual(E.aulc_40_100(flat), 50.0, places=9)
        self.assertAlmostEqual(E.aulc_30_100(flat), 50.0, places=9)
        self.assertAlmostEqual(E.aulc_full_legacy(flat), 50.0, places=9)

    def test_mean_sd_ddof1(self):
        import aulc as E
        m, s = E.mean_sd([1, 2, 3, 4, 5])
        self.assertAlmostEqual(m, 3.0)
        self.assertAlmostEqual(s, float(np.std([1, 2, 3, 4, 5], ddof=1)))

    def test_five_seed_protocol(self):
        import aulc as E
        self.assertEqual(E.SEEDS, [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main(verbosity=2)
