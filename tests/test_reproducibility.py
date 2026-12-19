"""Reproducibility tests: CPU only, no real data and no GPU training.

Covers naming, routing, uniqueness, runner/summariser consistency, label-
preprocessing isolation, AULC arithmetic, and completeness anomaly detection.

Run from the repository root:  python -m unittest discover -s tests -v
"""
import json
import os
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from src.experiments import (  # noqa: E402
    EXPERIMENTS, SEEDS, build_name, exp_name, promptal_route, resolve,
)
from src.evaluation import aulc as E  # noqa: E402
import run_variant as RV  # noqa: E402
import summarize as SU  # noqa: E402


def _checkpoint(n_seeds, n_rounds, start=0.40):
    """Minimal synthetic checkpoint; values are NOT paper results."""
    logs = [[{"eval_main_metric": start + 0.01 * k + 0.001 * s}
             for k in range(n_rounds)] for s in range(n_seeds)]
    return {"INIT_FOLDS_TEST_LOG": [logs]}


class TestNaming(unittest.TestCase):
    def test_default_protocol_is_five_seeds(self):
        self.assertEqual(tuple(SEEDS), (0, 1, 2, 3, 4))

    def test_no_historical_seed_metadata_is_fabricated(self):
        for spec in EXPERIMENTS.values():
            self.assertFalse(hasattr(spec, "historical_seeds"))

    def test_name_format(self):
        self.assertEqual(build_name("MPQA-I", "rasa", 5, "original_mapping"),
                         "mpqa_i_rasa_original_mapping_5seeds")
        self.assertEqual(build_name("AGNEWS", "rasa", 5),
                         "agnews_rasa_5seeds")
        self.assertEqual(build_name("MPQA-I", "uniform_treatment", 5, "original_mapping"),
                         "mpqa_i_uniform_treatment_original_mapping_5seeds")
        self.assertIn("smoke", build_name("MPQA-I", "rasa", 1, "original_mapping", smoke=True))

    def test_preprocessing_only_for_mpqai(self):
        self.assertIn("original_mapping", build_name("MPQA-I", "rasa", 5, "original_mapping"))
        self.assertNotIn("mapping", build_name("AGNEWS", "rasa", 5, "original_mapping"))

    def test_distinct_method_configurations_unique(self):
        # A sampler alias (e.g. "rasa") and its main-table entry ("rasa_mpqai")
        # are the SAME experiment and may share a name. Distinct (dataset,
        # method, preprocessing) triples must never collide.
        configs = set()
        for s in EXPERIMENTS.values():
            if not s.trainer:
                continue
            configs.add((s.dataset, s.method, s.preprocessing))
        names = [build_name(c[0], c[1], 5, c[2]) for c in configs]
        self.assertEqual(len(names), len(set(names)))

    def test_registry_keys_unique(self):
        self.assertEqual(len(EXPERIMENTS), len(set(EXPERIMENTS)))


class TestRouting(unittest.TestCase):
    def test_promptal_route_map(self):
        self.assertEqual(promptal_route("mpqa_i_promptal_validity_aware"), "PROMPTAL_VALIDITY_AWARE")
        self.assertEqual(promptal_route("mpqa_i_promptal_adapted"), "PROMPTAL_ADAPTED")
        self.assertEqual(promptal_route("agnews_promptal_adapted"), "PROMPTAL_ADAPTED")

    def test_params_select_promptal_branch(self):
        for key in ("mpqa_i_promptal_validity_aware", "mpqa_i_promptal_adapted",
                    "agnews_promptal_adapted"):
            spec = resolve(key)
            params = RV.build_params(spec, spec.dataset, "full", 5)
            self.assertTrue(params["AFL_METHOD"].startswith("PROMPTAL_"))
            self.assertNotEqual(params["AFL_METHOD"], "RASA")

    def test_cfp_al_branch_and_notebook(self):
        spec = resolve("mpqa_i_cfp_al_adapted")
        self.assertEqual(spec.afl_method, "CFP_AL_ADAPTED")
        self.assertTrue(spec.trainer)
        params = RV.build_params(spec, "MPQA-I", "full", 5)
        self.assertEqual(params["AFL_METHOD"], "CFP_AL_ADAPTED")
        self.assertTrue(os.path.exists(os.path.join(ROOT, "notebooks", spec.notebook + ".ipynb")))

    def test_notebook_defaults_match_route(self):
        for fn, route in (("mpqa_i_promptal_validity_aware", "PROMPTAL_VALIDITY_AWARE"),
                          ("mpqa_i_promptal_adapted", "PROMPTAL_ADAPTED"),
                          ("agnews_promptal_adapted", "PROMPTAL_ADAPTED"),
                          ("mpqa_i_cfp_al_adapted", "CFP_AL_ADAPTED")):
            with open(os.path.join(ROOT, "notebooks", fn + ".ipynb"), encoding="utf-8") as fh:
                nb = json.load(fh)
            cell0 = "".join(nb["cells"][0].get("source", []))
            self.assertIn('AFL_METHOD = "%s"' % route, cell0)
            src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
            self.assertIn("AFL_METHOD == '%s'" % route, src)


class TestLabelIsolation(unittest.TestCase):
    def test_label_version_values(self):
        for s in EXPERIMENTS.values():
            if s.trainer:
                self.assertIn(s.preprocessing, ("original_mapping", "normalized_mapping", "n/a"))

    def test_mpqai_preprocessing_changes_name(self):
        a = build_name("MPQA-I", "rasa", 5, "original_mapping")
        b = build_name("MPQA-I", "rasa", 5, "normalized_mapping")
        self.assertNotEqual(a, b)

    def test_uniform_uses_original_mapping(self):
        # Author decision: RASA, Uniform treatment and zero-entropy fallback
        # all use original_mapping; normalized_mapping is not a reported result.
        self.assertEqual(resolve("mpqa_i_uniform_treatment").preprocessing,
                         "original_mapping")
        self.assertEqual(resolve("uniform").preprocessing, "n/a")
        self.assertEqual(resolve("mpqa_i_fixed_weight").preprocessing,
                         "original_mapping")


class TestRunnerSummarizeConsistency(unittest.TestCase):
    def test_runner_name_matches_registry_checkpoint_stem(self):
        for k in ("mpqa_i_fixed_weight", "agnews_without_warmup", "random", "rep_un",
                  "mpqa_i_cfp_al_adapted"):
            spec = resolve(k)
            params = RV.build_params(spec, spec.dataset, "full", 5)
            self.assertEqual(params["EXPERIMENT_NAME"] + "_checkpoint", spec.checkpoint_names[0])

    def test_find_checkpoint_marks_missing(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(SU.find_checkpoint(resolve("mpqa_i_fixed_weight"), d))

    def test_summarize_complete_and_missing(self):
        with tempfile.TemporaryDirectory() as d:
            stem = resolve("mpqa_i_fixed_weight").checkpoint_names[0]
            with open(os.path.join(d, stem + ".json"), "w") as fh:
                json.dump(_checkpoint(5, 10), fh)
            row = SU.summarize_one(resolve("mpqa_i_fixed_weight"), d, "raw", None, None, 2)
            self.assertEqual(row[1], "COMPLETE")
            row2 = SU.summarize_one(resolve("mpqa_i_reverse_schedule"), d, "raw", None, None, 2)
            self.assertEqual(row2[1], "MISSING")


class TestArchivedAblationNotebooks(unittest.TestCase):
    NEW_KEYS = ("mpqa_p_fixed_weight", "mpqa_p_without_warmup",
                "mpqa_i_uniform_treatment")

    def test_entries_are_trainers_with_notebooks(self):
        for key in self.NEW_KEYS:
            spec = resolve(key)
            self.assertTrue(spec.trainer)
            self.assertTrue(os.path.exists(
                os.path.join(ROOT, "notebooks", spec.notebook + ".ipynb")))

    def test_ablation_variant_is_injected(self):
        expected = {"mpqa_p_fixed_weight": "fixed",
                    "mpqa_p_without_warmup": "no_warm",
                    "mpqa_i_uniform_treatment": "uniform_invalid"}
        for key, variant in expected.items():
            spec = resolve(key)
            params = RV.build_params(spec, spec.dataset, "full", 5)
            self.assertEqual(params["ABL_VARIANT"], variant)
            self.assertEqual(params["AFL_METHOD"], "RASA")

    def test_notebook_parameter_cell_declares_same_variant(self):
        for key in self.NEW_KEYS:
            spec = resolve(key)
            with open(os.path.join(ROOT, "notebooks", spec.notebook + ".ipynb"),
                      encoding="utf-8") as fh:
                nb = json.load(fh)
            cell0 = "".join(nb["cells"][0].get("source", []))
            self.assertIn("ABL_VARIANT = '%s'" % spec.abl_variant, cell0)
            self.assertIn('DATASET_NAME = "%s"' % spec.dataset, cell0)
            if spec.preprocessing != "n/a":
                self.assertIn('MPQA_I_LABEL_VERSION = "%s"' % spec.preprocessing, cell0)

    def test_checkpoint_names_use_registry(self):
        for key in self.NEW_KEYS:
            spec = resolve(key)
            params = RV.build_params(spec, spec.dataset, "full", 5)
            self.assertEqual(spec.checkpoint_names[0],
                             params["EXPERIMENT_NAME"] + "_checkpoint")


class TestAULC(unittest.TestCase):
    def test_non_flat_value(self):
        curve = [40 + 2 * k for k in range(10)]
        self.assertAlmostEqual(E.aulc_40_100(curve), 52.0, places=5)

    def test_raw_vs_table_rounding_order(self):
        curves = {s: [round((0.40 + 0.0003 * s + 0.004 * k) * 100, 4) for k in range(10)]
                  for s in range(5)}
        raw = E.mean_sd([E.aulc_40_100(curves[s]) for s in range(5)])[0]
        table = E.table_aulc(curves, start_budget=40, precision=1)
        self.assertIsNotNone(raw)
        self.assertIsInstance(table, float)
        self.assertEqual(round(table, 2), table)

    def test_table_missing_budget_none(self):
        curves = {s: [40 + k for k in range(10)] for s in range(5)}
        curves[2][5] = None
        self.assertIsNone(E.table_aulc(curves, 40, 1))

    def test_nan_rejected(self):
        curve = [40.0] * 10
        curve[4] = float("nan")
        status, reasons = E.check_completeness({0: curve})
        self.assertIn(status, ("INVALID", "INCOMPLETE"))

    def test_inf_rejected(self):
        curve = [40.0] * 10
        curve[3] = float("inf")
        status, _ = E.check_completeness({0: curve})
        self.assertEqual(status, "INVALID")

    def test_out_of_range_rejected(self):
        curve = [40.0] * 10
        curve[2] = 140.0
        status, _ = E.check_completeness({0: curve})
        self.assertEqual(status, "INVALID")

    def test_missing_seed_incomplete(self):
        curves = {s: [40 + k for k in range(10)] for s in range(4)}
        status, reasons = E.check_completeness(curves)
        self.assertEqual(status, "MISSING")
        self.assertTrue(any("seed 4" in r for r in reasons))

    def test_missing_rounds_incomplete(self):
        curves = {s: [40 + k for k in range(9)] for s in range(5)}
        status, reasons = E.check_completeness(curves)
        self.assertEqual(status, "INCOMPLETE")

    def test_duplicate_seed_ids_invalid(self):
        curves = {s: [40 + k for k in range(10)] for s in range(5)}
        status, _ = E.check_completeness(curves, seed_ids=[0, 0, 1, 2, 3])
        self.assertEqual(status, "INVALID")

    def test_seed_id_mismatch_reports_config_mismatch(self):
        curves = {s: [40 + k for k in range(10)] for s in range(5)}
        status, _ = E.check_completeness(curves, seed_ids=[0, 1, 2, 3, 9])
        self.assertEqual(status, "CONFIG_MISMATCH")

    def test_config_field_mismatch_reports_config_mismatch(self):
        curves = {s: [40 + k for k in range(10)] for s in range(5)}
        expected = {"dataset": "MPQA-I", "method": "rasa",
                    "label_preprocessing": "original_mapping"}
        observed_ok = dict(expected)
        status, _ = E.check_completeness(curves, config=observed_ok,
                                         expected_config=expected)
        self.assertEqual(status, "COMPLETE")
        observed_bad = dict(expected, method="fixed_weight")
        status, reasons = E.check_completeness(curves, config=observed_bad,
                                               expected_config=expected)
        self.assertEqual(status, "CONFIG_MISMATCH")
        self.assertTrue(any("method" in r for r in reasons))


if __name__ == "__main__":
    unittest.main()
