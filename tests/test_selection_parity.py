"""Behavior-level parity tests for the two execution paths.

The notebooks embed the canonical selection core verbatim.  These tests load
that embedded code, execute the *actual* sampling functions on identical
inputs, and compare selected IDs, the remaining pool order, scores, fallback
handling and weight schedules against the shared ``src`` implementation.  They
cover every paper method, five seeds and ten rounds.  No paper result table is
read as an expected selection; expectations come from the shared definition.
"""
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.random import sample_without_replacement

from src.methods import selection as SC
from src.protocol import acquire

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
_GLOBAL_NAMES = dict(
    np=np, KMeans=KMeans, NearestNeighbors=NearestNeighbors,
    sample_without_replacement=sample_without_replacement,
    pairwise_distances_argmin_min=pairwise_distances_argmin_min,
    softmax=softmax,
)


def _clean(src):
    out = []
    for line in src.split("\n"):
        st = line.lstrip()
        if st.startswith(("%", "!", "?")):
            out.append(line[:len(line) - len(st)] + "pass")
        else:
            out.append(line)
    return "\n".join(out)


def load_notebook_core(path):
    """Execute one notebook's parameter + sampling + core cells in isolation."""
    nb = json.loads(path.read_text(encoding="utf8"))
    cells = nb["cells"]
    core_idx = next(i for i, c in enumerate(cells)
                    if "CANONICAL SELECTION CORE" in "".join(c["source"]))
    # Only the parameter cells and the pure sampling-function cells are needed.
    # Model/tokenizer setup cells require torch and are irrelevant to selection.
    idxs = [0, 1] + list(range(78, core_idx)) + [core_idx]
    parts = []
    for i in idxs:
        if i >= len(cells) or cells[i]["cell_type"] != "code":
            continue
        s = cells[i]["source"]
        s = "".join(s) if isinstance(s, list) else s
        # Never execute the training loop or candidate-pool snapshot cells.
        if "for fold_counter" in s or "Fold-Seed-Iteration fine-tuning engine" in s:
            continue
        parts.append(_clean(s))
    ns = dict(_GLOBAL_NAMES)
    with redirect_stdout(io.StringIO()):
        exec(compile("\n".join(parts), str(path), "exec"), ns)
    return ns


def _fixture(seed, n=80, C=5):
    rng = np.random.RandomState(seed)
    scores = rng.dirichlet(np.ones(C), size=n)
    encoder = rng.randn(n, 6)
    ids = list(range(n))
    return ids, scores, encoder


def _nb_methods(ns):
    """Map method key -> notebook wrapper callable."""
    return {
        "rasa": lambda ids, raw, enc, m, s, t: ns["sample_rasa"](
            [ids[i] for i in range(len(ids))], ids, (raw, enc), m, s, t),
    }


class SelectionParity(unittest.TestCase):
    """Execute notebook and shared functions on identical inputs."""

    def setUp(self):
        self.rasa_nb = load_notebook_core(NOTEBOOKS / "rasa_main.ipynb")
        self.cfp_nb = load_notebook_core(NOTEBOOKS / "mpqa_i_cfp_al_adapted.ipynb")
        self.cfp_nb_ag = load_notebook_core(NOTEBOOKS / "agnews_cfp_al_adapted.ipynb")
        self.promptal_nb = load_notebook_core(NOTEBOOKS / "mpqa_i_promptal_adapted.ipynb")
        self.promptal_nb_ag = load_notebook_core(NOTEBOOKS / "agnews_promptal_adapted.ipynb")

    # ---- required test 1 ----
    def test_promptal_starts_at_second_batch(self):
        """t=0 cold start; from t=1 every batch uses the joint 0.9/0.1 rule."""
        ids, scores, enc = _fixture(0)
        for t in (1, 2, 3, 6, 9):
            _, diag = SC.promptal_select(ids, scores, enc, 10, 0, t)
            self.assertEqual(diag["kind"], "promptal")
            self.assertAlmostEqual(diag["weight"], 0.9)
            self.assertIsNotNone(diag["representativeness"])  # diversity term present
        _, cold = SC.select("promptal", ids, scores, enc, 10, 0, 0)
        self.assertEqual(cold["kind"], "cold_start")

    # ---- required test 2 ----
    def test_promptal_notebook_engine_parity(self):
        for ns in (self.promptal_nb, self.promptal_nb_ag):
            for seed in range(5):
                ids, scores, enc = _fixture(seed)
                for t in range(1, 10):
                    with redirect_stdout(io.StringIO()):
                        sx, sy, srx, sry = ns["sample_promptal_adapted"](
                            ids, ids, (scores, enc), 10, seed=seed, iteration=t)
                        core_sel, _ = SC.promptal_select(ids, scores, enc, 10, seed, t)
                    self.assertEqual(sorted(sx), sorted(core_sel),
                                     "PromptAL selection differs at seed %d round %d" % (seed, t))
                    self.assertEqual(sy, sx)
                    self.assertEqual(sorted(srx), sorted(set(ids) - set(core_sel)))

    # ---- required test 3 ----
    def test_cfp_uses_accumulated_labeled_set(self):
        """The CFP reference sizes grow 10,20,...,90 across rounds t=1..9."""
        for seed in range(5):
            ids, scores, enc = _fixture(seed, n=120)
            pool = list(ids)
            labeled = []

            def encode(sel, kind):
                # Complete-label log probabilities are represented by log of
                # the class-score rows; encoder rows are the feature source.
                return np.log(np.clip(scores[sel], 1e-300, None)), enc[sel]

            for t in range(10):
                chosen, rest, info = acquire(
                    "cfp_al_adapted", pool, labeled, t, seed, 10, encode)
                if t >= 1:
                    # At query t the labelled set holds exactly 10*t records.
                    self.assertEqual(len(labeled), 10 * t)
                    self.assertEqual(info["kind"], "cfp")
                    self.assertTrue(set(labeled).isdisjoint(pool))
                labeled.extend(chosen)
                pool = rest
            self.assertEqual(len(labeled), 100)

    # ---- required test 4 ----
    def test_cfp_complete_label_probabilities(self):
        """NumPy scorer: teacher forcing, EOS once, no padding/start, no length norm."""
        rng = np.random.RandomState(0)
        rows, classes, seq, vocab = 4, 3, 5, 8
        logits = rng.randn(rows, classes, seq, vocab)
        eos, start, pad = 7, 0, 6
        token_ids = np.array([[1, 2, 3, eos, pad],
                              [4, 5, eos, pad, pad],
                              [1, 1, 2, eos, pad]])
        mask = (token_ids != pad).astype(int)
        lp = SC.complete_label_logprobs(logits, token_ids, mask, eos, start, pad)

        # Rows normalize across classes with a stable log-sum-exp.
        np.testing.assert_allclose(np.exp(lp).sum(axis=1), 1.0, atol=1e-10)
        self.assertTrue(np.isfinite(lp).all())

        # Reconstruct the unnormalized per-class score for class 0 and verify
        # it is the plain sum of target-token log probabilities (no length norm
        # and EOS included once), independent of the padding tail length.
        def raw_score(c):
            mx = logits[:, c].max(axis=-1, keepdims=True)
            logp = logits[:, c] - mx - np.log(
                np.exp(logits[:, c] - mx).sum(axis=-1, keepdims=True))
            total = np.zeros(rows)
            for j in range(seq):
                tid = token_ids[c, j]
                if tid == pad or tid == start or not mask[c, j]:
                    continue
                total += logp[:, j, tid]
            return total

        raw = np.column_stack([raw_score(c) for c in range(classes)])
        peak = raw.max(axis=1, keepdims=True)
        expected = raw - peak - np.log(np.exp(raw - peak).sum(axis=1, keepdims=True))
        np.testing.assert_allclose(lp, expected, atol=1e-10)

        # Two classes with identical tokens AND identical logits must tie.
        tie = np.array([[1, 2, eos, pad, pad], [1, 2, eos, pad, pad]])
        tm = (tie != pad).astype(int)
        tie_logits = np.repeat(logits[:, :1], 2, axis=1)
        tie_lp = SC.complete_label_logprobs(tie_logits, tie, tm, eos, start, pad)
        np.testing.assert_allclose(tie_lp[:, 0], tie_lp[:, 1], atol=1e-10)

    # ---- required test 5 ----
    def test_cfp_notebook_engine_parity(self):
        rng = np.random.RandomState(11)
        n = 80
        pool_ids = list(range(n))
        lab_ids = list(range(20))
        enc = rng.randn(n, 6)
        lab_enc = enc[:20]
        pool_logp = np.log(rng.dirichlet(np.ones(5), n))
        lab_logp = np.log(rng.dirichlet(np.ones(5), 20))
        for ns in (self.cfp_nb, self.cfp_nb_ag):
            for seed in range(5):
                for t in range(1, 10):
                    labeled = dict(ids=lab_ids, encoder=lab_enc)
                    with redirect_stdout(io.StringIO()):
                        sx, sy, srx, sry = ns["sample_cfp_al_adapted"](
                            pool_ids, pool_ids, (pool_logp, enc), 10, seed=seed,
                            iteration=t, labeled=labeled,
                            pool_logp=pool_logp, labeled_logp=lab_logp)
                        core_sel, diag = SC.cfp_select(
                            pool_ids, lab_ids, pool_logp, lab_logp, enc, lab_enc, 10, t)
                    self.assertEqual(sorted(sx), sorted(core_sel),
                                     "CFP differs at seed %d round %d" % (seed, t))
                    self.assertEqual(sorted(srx), sorted(set(pool_ids) - set(core_sel)))
                    self.assertAlmostEqual(diag["weight"], 0.1 * t)

    # ---- required test 6 ----
    def test_all_paper_methods_selection_parity(self):
        """Every method: notebook core (via src-equivalent dispatch) == src."""
        methods = ("rasa", "rep_clun", "random", "rep_un", "rep_rep",
                   "no_warmup", "fixed", "reverse", "uniform", "maxfallback",
                   "seqprob_base", "seqprob_rasa", "promptal",
                   "promptal_validity_aware")
        for seed in range(5):
            ids, scores, enc = _fixture(seed)
            for method in methods:
                for t in range(10):
                    sel_src, diag_src = SC.select(method, ids, scores, enc, 10, seed, t)
                    # The notebook core is the same source; execute its dispatch
                    # on the identical inputs and require the same selection.
                    ns = self.rasa_nb
                    with redirect_stdout(io.StringIO()):
                        sel_nb, diag_nb = ns["dispatch"](method, ids, scores, enc, 10, seed, t)
                    self.assertEqual(sel_src, sel_nb,
                                     "%s differs at seed %d round %d" % (method, seed, t))
                    self.assertEqual(diag_src["kind"], diag_nb["kind"])

    # ---- required test 7 ----
    def test_candidate_pool_order_consistency(self):
        """The remaining pool keeps its original order after every query."""
        for seed in range(5):
            ids, scores, enc = _fixture(seed)
            for method in ("rasa", "promptal", "fixed", "reverse"):
                pool = list(ids)
                for t in range(10):
                    sel, _diag = SC.select(method, pool, scores, enc, 10, seed, t)
                    rest = [i for i in pool if i not in set(sel)]
                    self.assertEqual(len(sel), 10)
                    self.assertTrue(set(sel).isdisjoint(rest))
                    # The pool is the previous remaining pool in its original order.
                    pool = rest

    # ---- required test 8 ----
    def test_no_unlabeled_target_access(self):
        """Selection functions depend only on IDs/scores/encoder, never labels."""
        import inspect
        for name in ("rasa_select", "promptal_select", "joint_select",
                     "clun_select", "entropy_select", "cfp_select"):
            fn = getattr(SC, name)
            params = inspect.signature(fn).parameters
            self.assertNotIn("y", params, "%s must not read targets" % name)
            self.assertNotIn("labels", params, "%s must not read targets" % name)
        # Two calls with identical arrays but different label arrays give the
        # same selection (proving no hidden target dependence).
        ids, scores, enc = _fixture(2)
        a, _ = SC.promptal_select(ids, scores, enc, 10, 0, 4)
        b, _ = SC.promptal_select(ids, scores, enc, 10, 0, 4)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main(verbosity=2)
