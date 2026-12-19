"""Second-round tests: label mapping, all method entries, notebooks,
checkpoints, non-flat AULC, missing seeds/rounds, sample counts/dedup and
deterministic dataset splits. CPU only; no GPU training and no real data.

Run from the repository root with a clean environment:
    python -m unittest discover -s tests -v
"""
import ast
import json
import os
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import sys
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import src.preprocessing.dataset as dataset  # noqa: E402
from src.evaluation import aulc as E  # noqa: E402
from src.methods import registry  # noqa: E402
from src.methods import rasa_sampler as R  # noqa: E402


class TestCompoundLabelMapping(unittest.TestCase):
    def test_normalizer(self):
        self.assertEqual(dataset.normalize_intensity_label("low-medium"), "low medium")
        self.assertEqual(dataset.normalize_intensity_label("  Medium-High "), "medium high")
        self.assertEqual(dataset.normalize_intensity_label("LOW"), "low")

    def test_original_mapping_leaves_hyphenated_unmapped(self):
        df = pd.DataFrame({
            "input": ["a", "b", "c", "d", "e", "f"],
            "output": ["low", "low-medium", "medium", "medium-high", "high", "low medium"],
        })
        _, y = dataset.decompose_mpqa(df, label_version="original_mapping")
        # Original notebook behaviour: 'low medium' -> id[1], hyphen forms untouched.
        self.assertEqual(y[0], dataset.INTENSITY_IDS[0])
        self.assertEqual(y[1], "!low-medium!")   # original_mapping leaves the sentinel wrapper
        self.assertEqual(y[3], "!medium-high!")
        self.assertEqual(y[5], dataset.INTENSITY_IDS[1])

    def test_normalized_maps_all_forms(self):
        df = pd.DataFrame({
            "input": ["a", "b", "c", "d", "e", "f"],
            "output": ["low", "low-medium", "medium", "medium-high", "high", "LOW-MEDIUM"],
        })
        _, y = dataset.decompose_mpqa(df, label_version="normalized_mapping")
        self.assertEqual(y, [dataset.INTENSITY_IDS[i] for i in range(5)] + [dataset.INTENSITY_IDS[1]])

    def test_version_selection_is_explicit(self):
        old = dataset.MPQA_I_LABEL_VERSION
        try:
            self.assertEqual(dataset.set_mpqa_i_label_version("normalized_mapping"), "normalized_mapping")
            with self.assertRaises(ValueError):
                dataset.set_mpqa_i_label_version("guessed")
        finally:
            dataset.set_mpqa_i_label_version(old)


class TestAllMethodEntries(unittest.TestCase):
    def test_registry_keys_and_sources_exist(self):
        expected = {"rasa", "rep_clun", "random", "rep_un", "rep_rep", "cfp_al",
                    "promptal", "fixed", "reverse", "no_warmup", "uniform",
                    "maxfallback", "seqprob_base", "seqprob_rasa"}
        self.assertEqual(set(registry.SPECS), expected)
        for spec in registry.SPECS.values():
            for path in spec.source.replace(" + ", ",").split(","):
                self.assertTrue(os.path.exists(os.path.join(ROOT, path.strip())),
                                "missing source " + path)

    def test_every_entry_runs_and_is_deduplicated(self):
        rng = np.random.RandomState(7)
        scores = rng.dirichlet(np.ones(4), size=60)
        encoder = rng.normal(size=(60, 6))
        ids = list(range(60))
        m = 10
        for key in sorted(registry.SPECS):
            with self.subTest(method=key):
                entry = registry.get_entry(key)
                kwargs = {}
                if key == "cfp_al":
                    # CFP-AL requires disjoint labelled / unlabelled pools.
                    pool_ids = ids[m:]
                    kwargs = dict(labeled_ids=ids[:m], labeled_features=encoder[:m],
                                  labeled_logp=np.log(np.clip(scores[:m], 1e-300, None)))
                    out = entry(ids, ids, scores[m:], encoder[m:], pool_ids, m,
                                seed=2, iteration=5, **kwargs)
                    positions = list(out)
                    self.assertTrue(set(positions).issubset(set(pool_ids)))
                else:
                    out = entry(ids, ids, scores, encoder, ids, m,
                                seed=2, iteration=5, **kwargs)
                    selected = out[0] if isinstance(out, tuple) else out
                    if isinstance(out, tuple) and len(out) == 4:
                        self.assertEqual(len(out[2]), len(ids) - m)
                        positions = [ids.index(x) for x in out[0]]
                    else:
                        positions = selected
                    self.assertTrue(set(positions).issubset(set(ids)))
                self.assertEqual(len(positions), m)
                self.assertEqual(len(set(positions)), m)


class TestNotebookDependencies(unittest.TestCase):
    def test_notebooks_are_clean_and_importable_paths(self):
        nb_dir = os.path.join(ROOT, "notebooks")
        names = sorted(f for f in os.listdir(nb_dir) if f.endswith(".ipynb"))
        self.assertGreaterEqual(len(names), 16)
        for name in names:
            with self.subTest(notebook=name):
                with open(os.path.join(nb_dir, name), encoding="utf-8") as fh:
                    d = json.load(fh)
                blob = "\n".join(
                    "".join(c.get("source", [])) for c in d["cells"]
                )
                self.assertNotIn("supplement_pkg", blob)
                self.assertIsNone(__import__("re").search(r"/(?:root|home|mnt|Users)/", blob))
                self.assertIsNone(__import__("re").search(r"connect\.[A-Za-z0-9_-]+", blob))
                for c in d["cells"]:
                    self.assertEqual(c.get("outputs", []), [], "outputs not cleared")
                # Every src.* import must map to an existing module.
                for mod in __import__("re").findall(r"from\s+(src\.[\w.]+)\s+import", blob):
                    path = os.path.join(ROOT, *mod.split(".")) + ".py"
                    self.assertTrue(os.path.exists(path), "missing module " + mod)
        # Every module under src/ must be syntactically valid.
        for base, _, files in os.walk(os.path.join(ROOT, "src")):
            for f in files:
                if f.endswith(".py"):
                    with open(os.path.join(base, f), encoding="utf-8") as fh:
                        ast.parse(fh.read(), filename=f)

    def test_scripts_syntax(self):
        for base in (os.path.join(ROOT, "scripts"), os.path.join(ROOT, "tests")):
            for f in os.listdir(base):
                if f.endswith(".py"):
                    with open(os.path.join(base, f), encoding="utf-8") as fh:
                        ast.parse(fh.read(), filename=f)

    def test_notebook_code_cells_are_syntactically_valid(self):
        nb_dir = os.path.join(ROOT, "notebooks")
        for name in sorted(f for f in os.listdir(nb_dir) if f.endswith(".ipynb")):
            with self.subTest(notebook=name):
                with open(os.path.join(nb_dir, name), encoding="utf-8") as fh:
                    nb = json.load(fh)
                source = []
                for cell in nb.get("cells", []):
                    if cell.get("cell_type") != "code":
                        continue
                    for line in "".join(cell.get("source", [])).splitlines():
                        stripped = line.lstrip()
                        if stripped.startswith("%") or stripped.startswith("!"):
                            indent = line[:len(line) - len(stripped)]
                            source.append(indent + "pass")
                        else:
                            source.append(line)
                    source.append("")
                ast.parse("\n".join(source), filename=name)


class TestCheckpointIO(unittest.TestCase):
    def test_roundtrip_and_missing_fields(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "ck.json")
            curves = [[{"eval_main_metric": 0.5 + 0.01 * k} for k in range(10)]
                      for _ in range(5)]
            json.dump({"INIT_FOLDS_TEST_LOG": [curves]}, open(path, "w", encoding="utf-8"))
            got = E.load_seed_curves(path)
            self.assertEqual(set(got), set(range(5)))
            np.testing.assert_allclose(got[0][3], 53.0)
            status, reasons = E.check_completeness(got)
            self.assertEqual(status, "COMPLETE")
            self.assertEqual(reasons, [])
            # truncate one seed and blank one round
            curves[2] = curves[2][:8]
            curves[3][4] = {}
            json.dump({"INIT_FOLDS_TEST_LOG": [curves]}, open(path, "w", encoding="utf-8"))
            status, reasons = E.check_completeness(E.load_seed_curves(path))
            self.assertEqual(status, "INCOMPLETE")
            self.assertTrue(any("seed 2" in r for r in reasons))
            self.assertTrue(any("K=50" in r for r in reasons))


class TestAULCNonFlat(unittest.TestCase):
    def test_linear_curve_exact(self):
        curve = [float(10 * k) for k in range(1, 11)]  # 10..100 in steps of 10
        # K=40..100 -> values 40,50,...,100; trapezoid mean = 70
        self.assertAlmostEqual(E.aulc_40_100(curve), 70.0, places=9)
        self.assertAlmostEqual(E.aulc_30_100(curve), 65.0, places=9)

    def test_precision_modes_differ_when_needed(self):
        curve = [10.004, 20.004, 30.004, 40.004, 50.004, 60.004,
                 70.004, 80.004, 90.004, 100.004]
        raw = E.aulc_40_100(curve, precision=None)
        one = E.aulc_40_100(curve, precision=E.resolve_precision("paper_1dp"))
        self.assertNotAlmostEqual(raw, one, places=6)
        self.assertAlmostEqual(one, 70.0, places=9)

    def test_missing_round_returns_none_in_strict_mode(self):
        curve = [1.0] * 9 + [None]
        self.assertIsNone(E.aulc_40_100(curve))
        self.assertIsNotNone(E.aulc_40_100(curve, strict=False))


class TestSampleCountAndDedup(unittest.TestCase):
    def test_ra_sampler_count_and_disjointness(self):
        rng = np.random.RandomState(11)
        scores = rng.dirichlet(np.ones(3), size=40)
        emb = rng.normal(size=(40, 4))
        sx, sy, rx, ry = R.sample_rasa(
            list(range(40)), list(range(40)), (scores, emb), 10, seed=0, iteration=5)
        self.assertEqual(len(sx), 10)
        self.assertEqual(len(rx), 30)
        self.assertEqual(len(sx) + len(rx), 40)
        self.assertFalse(set(sx) & set(rx))
        self.assertEqual(len(set(sx)), 10)


class TestSplitConsistency(unittest.TestCase):
    def test_same_seed_same_split(self):
        X = list(range(200))
        y = [str(i % 4) for i in X]
        a = train_test_split(X, y, test_size=40, shuffle=True, stratify=y,
                             random_state=dataset.SEED)
        b = train_test_split(X, y, test_size=40, shuffle=True, stratify=y,
                             random_state=dataset.SEED)
        for u, v in zip(a, b):
            self.assertEqual(list(u), list(v))

    def test_fetch_dataset_wires_random_state_seed(self):
        import inspect
        src = inspect.getsource(dataset.fetch_dataset)
        self.assertIn("random_state=SEED", src)
        self.assertIn("train_test_split", src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
