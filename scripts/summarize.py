#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarise checkpoints into aggregated AULC statistics (5-seed protocol).

Reads checkpoints from ``results/`` - the SAME directory the experiment
notebooks write to. No per-round / per-seed table is printed. The run list,
group and checkpoint filenames all come from the ONE central registry
``src.experiments`` so the runner and the summariser cannot drift.

Strict completeness rule
------------------------
A run is reported only if all five seeds 0-4 and all 10 rounds are present.
Otherwise the status is ``INCOMPLETE`` / ``MISSING`` and NO AULC number is shown.
Missing files are never silently skipped-with-zero or estimated.

Reporting modes (two EXPLICITLY different families)
  --mode raw         per-seed unrounded AULC -> mean+-SD  (FORMAL result)
  --mode paper_1dp   per-seed AULC rounded to 1dp -> mean+-SD (rounded per-seed summary)
  --mode paper_2dp   per-seed AULC rounded to 2dp -> mean+-SD (rounded per-seed summary)
  --mode table_1dp   budget-means rounded to 1dp, THEN integrate -> 2dp (cross-check)
  --mode table_2dp   budget-means rounded to 2dp, THEN integrate -> 2dp (cross-check)

Usage:
    python scripts/summarize.py
    python scripts/summarize.py --mode table_2dp --group ablations
"""
import argparse
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "src", "evaluation"))

from aulc import (  # noqa: E402
    SEEDS, check_completeness, load_seed_curves, aulc_40_100,
    aulc_30_100, aulc_full_legacy, mean_sd, fmt_pm, resolve_precision,
    is_table_mode, table_aulc,
)
from src.experiments import PAPER as EXPERIMENTS  # noqa: E402


def group_of(key):
    if key.startswith("rasa_") or key.startswith("baseline_"):
        return "main"
    if key.startswith("promptal") or "promptal" in key:
        return "promptal"
    if key.startswith("cfp_al") or "cfp_al" in key:
        return "cfp_al"
    if "_fixed" in key or "_reverse" in key or "_without_warmup" in key or \
       "_fallback" in key or "_seqprob" in key or "_uniform" in key or key in ("uniform",):
        return "ablations"
    return "baselines"


def find_checkpoint(spec, results_dir):
    """Return the first existing checkpoint path from the registry list.

    Order is authoritative: canonical released name first, archived historical
    name second. Returns None when none exists (-> MISSING, never guessed).
    """
    for stem in spec.checkpoint_names:
        path = os.path.join(results_dir, stem + ".json")
        if os.path.exists(path):
            return path
    return None


def summarize_one(spec, results_dir, mode, precision, table_precision, nd):
    """Return a display row for one ExperimentSpec. Pure over its inputs."""
    label = spec.paper_name
    path = find_checkpoint(spec, results_dir)
    if path is None:
        return (label, "MISSING", "-", "-", "-", None)
    curves = load_seed_curves(path, seeds=SEEDS)
    # Provenance: pass explicit seed IDs and the registry's expected config.
    # Observed config is read from the checkpoint when present; when absent no
    # additional fields are inferred.
    expected_config = {
        "dataset": spec.dataset,
        "method": spec.method,
        "label_preprocessing": spec.preprocessing,
    }
    observed_config = None
    observed_budgets = None
    try:
        with open(path, encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict):
            observed_config = payload.get("config")
            seen = payload.get("observed_budgets")
            if isinstance(seen, dict):
                observed_budgets = seen
    except (OSError, ValueError):
        pass
    status, reasons = check_completeness(
        curves, seeds=SEEDS, seed_ids=SEEDS,
        config=observed_config, expected_config=expected_config,
        observed_budgets=observed_budgets,
    )
    if status != "COMPLETE":
        print("%s %s: %s" % (status, label, "; ".join(reasons)), file=sys.stderr)
        return (label, status, "-", "-", "-", reasons)
    if is_table_mode(mode):
        a40 = table_aulc(curves, start_budget=40, precision=table_precision)
        a30 = table_aulc(curves, start_budget=30, precision=table_precision)
        afu = table_aulc(curves, start_budget=10, precision=table_precision)
        return (label, status,
                ("%.*f" % (2, a40)) if a40 is not None else "NA",
                ("%.*f" % (2, a30)) if a30 is not None else "NA",
                ("%.*f" % (2, afu)) if afu is not None else "NA", None)
    v40 = [aulc_40_100(curves[s], precision=precision) for s in SEEDS]
    v30 = [aulc_30_100(curves[s], precision=precision) for s in SEEDS]
    vfu = [aulc_full_legacy(curves[s], precision=precision) for s in SEEDS]
    return (label, status, fmt_pm(mean_sd(v40), nd),
            fmt_pm(mean_sd(v30), nd), fmt_pm(mean_sd(vfu), nd), None)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("raw", "paper_1dp", "paper_2dp",
                                       "table_1dp", "table_2dp"), default="raw")
    ap.add_argument("--nd", type=int, default=2, help="decimal places for mean+-SD display")
    ap.add_argument("--group", choices=("all", "main", "baselines", "ablations", "promptal", "cfp_al"), default="all")
    ap.add_argument("--results-dir", default=os.path.join(BASE, "results"))
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any run is MISSING / INCOMPLETE / INVALID / CONFIG_MISMATCH")
    args = ap.parse_args(argv)

    precision = resolve_precision(args.mode)
    table_precision = resolve_precision(args.mode)  # 1 or 2 for table_* modes
    bad_status = ("MISSING", "INCOMPLETE", "INVALID", "CONFIG_MISMATCH")
    specs = [s for k, s in EXPERIMENTS.items()
             if s.trainer
             and (args.group == "all" or group_of(k) == args.group)]
    rows = [("Method", "Status", "AULC_40_100", "AULC_30_100", "AULC_full")]
    bad = 0
    for spec in specs:
        row = summarize_one(spec, args.results_dir, args.mode, precision, table_precision, args.nd)
        if row[1] in bad_status:
            bad += 1
        rows.append(row[:5])

    w = [max(len(r[i]) for r in rows) for i in range(5)]
    for r in rows:
        print(" | ".join(r[i].ljust(w[i]) for i in range(5)))
    print("\nAULC_40_100 = trapz(K=40..100, dx=10)/60 ; AULC_30_100 = trapz(K=30..100, dx=10)/70")
    print("AULC_full = K=10..100 (Eq. 27). SD = sample (ddof=1) over seeds 0-4.")
    if is_table_mode(args.mode):
        print("Mode=%s (budget-means rounded to %d dp, THEN integrated, final 2 dp; displayed means)."
              % (args.mode, table_precision))
    else:
        print("Mode=%s (per-seed rounding: %s). INCOMPLETE/MISSING runs are excluded."
              % (args.mode, "none" if precision is None else "%d decimals" % precision))
    if args.strict and bad:
        print("STRICT: %d run(s) MISSING/INCOMPLETE" % bad, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
