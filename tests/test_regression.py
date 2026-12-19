"""Regression tests for acquisition and runner behavior."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.methods import registry  # noqa: E402
from src.methods import rasa_sampler as R  # noqa: E402
from src.methods import promptal_adapted as PA  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.evaluation import aulc as E  # noqa: E402


class TestMethodRoutingRegression(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(0)
        self.n = 40
        self.scores = self.rng.dirichlet(np.ones(4), size=self.n)
        self.encoder = self.rng.normal(size=(self.n, 6))
        self.ids = list(range(self.n))

    def test_rep_rep_uses_encoder_not_scores(self):
        """Rep(En)-Rep(En) must cluster encoder vectors (6-d), not scores (4-d)."""
        seen = {}
        original = R.sample_kmeans_representative

        def spy(X, y, emb, *a, **kw):
            seen["dim"] = np.asarray(emb).shape[1]
            return original(X, y, emb, *a, **kw)

        R.sample_kmeans_representative = spy
        try:
            registry.get_entry("rep_rep")(
                self.ids, self.ids, self.scores, self.encoder, self.ids, 10,
                seed=1, iteration=5)
        finally:
            R.sample_kmeans_representative = original
        self.assertEqual(seen["dim"], 6)

    def test_cfp_default_entry_is_disjoint(self):
        """The default CFP-AL entry must build a disjoint labelled set itself."""
        out = registry.get_entry("cfp_al")(
            self.ids, self.ids, self.scores, self.encoder, self.ids, 10,
            seed=1, iteration=5)
        self.assertEqual(len(out), 10)
        self.assertEqual(len(set(out)), 10)

    def test_promptal_has_no_warmup(self):
        """Paper Sec. 5.3: from t=1 the joint rule runs; no ClUn delegation."""
        seen = {}
        original = PA.sample_promptal_adapted

        def spy(X, y, emb, m, **kw):
            seen["kw"] = dict(kw)
            return original(X, y, emb, m, **kw)

        PA.sample_promptal_adapted = spy
        try:
            registry.get_entry("promptal")(
                self.ids, self.ids, self.scores, self.encoder, self.ids, 10,
                seed=1, iteration=1)
        finally:
            PA.sample_promptal_adapted = original
        self.assertNotIn("warmup_iterations", seen["kw"])
        self.assertNotIn("clun_fn", seen["kw"])

    def test_promptal_legacy_warmup_kwargs_ignored(self):
        """Legacy warm-up keywords are accepted but never switch algorithms."""
        rng = np.random.RandomState(11)
        scores = rng.dirichlet(np.ones(4), size=30)
        enc = rng.randn(30, 5)
        ids = list(range(30))
        a = PA.sample_promptal_adapted(ids, ids, (scores, enc), 10, seed=3,
                                       iteration=2)
        b = PA.sample_promptal_adapted(ids, ids, (scores, enc), 10, seed=3,
                                       iteration=2, warmup_iterations=3,
                                       clun_fn=lambda *x: None)
        self.assertEqual(a[0], b[0])


class TestSamplerRobustness(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.RandomState(2)

    def test_sample_entropy_default_scalar(self):
        """Default number_of_samples must be a scalar, never a list slice index."""
        X = list(range(20))
        y = list(range(20))
        emb = self.rng.dirichlet(np.ones(3), size=20)
        sx, sy, rx, ry = R.sample_entropy(X, y, emb)
        self.assertEqual(len(sx), 10)
        self.assertEqual(len(rx), 10)

    def test_sample_entropy_accepts_list(self):
        """A notebook-style list default must also be normalised to a scalar."""
        X = list(range(20))
        y = list(range(20))
        emb = self.rng.dirichlet(np.ones(3), size=20)
        sx, _, _, _ = R.sample_entropy(X, y, emb, number_of_samples=[10])
        self.assertEqual(len(sx), 10)

    def test_empty_cluster_does_not_crash(self):
        """Fewer occupied clusters than m must not raise on empty argmax."""
        scores = self.rng.dirichlet(np.ones(3), size=20)
        emb = np.zeros((20, 4))
        emb[:5] = 1.0  # only 2 distinct points -> 2 occupied clusters
        X = list(range(20))
        sx, sy, rx, ry = R.sample_rasa(X, X, (scores, emb), 10, seed=0, iteration=5)
        self.assertEqual(len(sx) + len(rx), 20)
        self.assertFalse(set(sx) & set(rx))


class TestIntensityStrictness(unittest.TestCase):
    def test_known_vectors_unchanged(self):
        self.assertEqual(M.get_intensity_id([1, 0, 0]), 0)
        self.assertEqual(M.get_intensity_id([0, 0, 1]), 4)

    def test_unknown_default_matches_legacy(self):
        """Default still maps unknown vectors to low-medium (archived behaviour)."""
        self.assertEqual(M.get_intensity_id([0, 0, 0]), 1)
        self.assertEqual(M.get_intensity_id([1, 1, 1]), 1)

    def test_strict_mode_rejects_unknown(self):
        with self.assertRaises(ValueError):
            M.get_intensity_id([0, 0, 0], strict=True)
        with self.assertRaises(ValueError):
            M.get_intensity_id([1, 1, 1], strict=True)


class TestAulcBudgetProvenance(unittest.TestCase):
    def _curves(self):
        return {s: [50.0] * 10 for s in range(5)}

    def test_duplicate_budgets_flagged(self):
        obs = {s: list(E.BUDGETS) for s in range(5)}
        obs[0][3] = obs[0][2]
        status, reasons = E.check_completeness(self._curves(), observed_budgets=obs)
        self.assertEqual(status, "INVALID")
        self.assertTrue(any("duplicate budgets" in r for r in reasons))

    def test_unordered_budgets_flagged(self):
        obs = {s: list(E.BUDGETS) for s in range(5)}
        obs[0][2], obs[0][3] = obs[0][3], obs[0][2]
        status, reasons = E.check_completeness(self._curves(), observed_budgets=obs)
        self.assertEqual(status, "INVALID")
        self.assertTrue(any("unordered budgets" in r for r in reasons))

    def test_absent_observed_budgets_is_complete(self):
        status, reasons = E.check_completeness(self._curves())
        self.assertEqual(status, "COMPLETE")
        self.assertEqual(reasons, [])


class TestPromptALStartsAtSecondBatch(unittest.TestCase):
    """Paper Sec. 5.3: t=0 cold start; joint PromptAL rule from t=1 onward."""

    def setUp(self):
        rng = np.random.RandomState(7)
        self.ids = list(range(40))
        self.scores = rng.rand(40, 5)
        self.scores /= self.scores.sum(axis=1, keepdims=True)
        self.encoder = rng.rand(40, 8)

    def _entry(self):
        return registry.get_entry("promptal")

    def test_joint_rule_from_first_query(self):
        """t=1,2,3 all use the joint rule with the same 0.9/0.1 mixture."""
        from src.methods import selection as SC
        seen = []
        original = SC.promptal_select

        def spy(*a, **kw):
            seen.append(kw.get("lam", SC.PROMPTAL_LAM))
            return original(*a, **kw)

        SC.promptal_select = spy
        try:
            entry = self._entry()
            for t in (1, 2, 3, 4):
                entry(self.ids, self.ids, self.scores, self.encoder, self.ids, 10,
                      seed=0, iteration=t)
        finally:
            SC.promptal_select = original
        self.assertEqual(seen, [0.9, 0.9, 0.9, 0.9])


if __name__ == "__main__":
    unittest.main(verbosity=2)
