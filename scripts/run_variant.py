#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run one experiment through the shared training loop. Use --list for experiment keys."""
import argparse
import os
import sys
import time

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
NB = os.path.join(BASE, "notebooks")
OUT = os.path.join(BASE, "outputs")
RESULTS = os.path.join(BASE, "results")
for _d in (OUT, RESULTS):
    os.makedirs(_d, exist_ok=True)

from src.experiments import (  # noqa: E402
    exp_name, promptal_route, resolve, list_experiments,
)

os.environ.setdefault("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
os.environ.setdefault("TRANSFORMERS_OFFLINE", os.environ.get("TRANSFORMERS_OFFLINE", "0"))

DATASET_DIRS = {
    "MPQA-T": "MPQA-T", "MPQA-P": "MPQA-P", "MPQA-I": "MPQA-I",
    "AGNEWS": "AGNEWS", "AMZN-EN": "AMAZON_REVIEWS",
}

# Backward-compatible short aliases -> canonical ExperimentSpec keys.
# The canonical key still owns all routing/naming (no logic duplicated here).
ALIASES = {
    "mpqa_i_rasa": "rasa_mpqai",
    "fixed": "mpqa_i_fixed_weight",
    "reverse": "mpqa_i_reverse_schedule",
    "no_warmup": "mpqa_i_without_warmup",
    "maxfallback": "mpqa_i_fallback",
    "seqprob_base": "mpqa_i_seqprob_baseline",
    "seqprob_rasa": "mpqa_i_seqprob_rasa",
    "promptal": "mpqa_i_promptal_adapted",
    "cfp_al": "mpqa_i_cfp_al_adapted",
    "mpqa_p_fixed": "mpqa_p_fixed_weight",
    "mpqa_p_no_warmup": "mpqa_p_without_warmup",
    "uniform_treatment": "mpqa_i_uniform_treatment",
}


def data_params(dataset):
    if dataset not in DATASET_DIRS:
        raise SystemExit("Unsupported dataset: %s" % dataset)
    d = os.path.join(BASE, "data", DATASET_DIRS[dataset])
    p = {}
    if dataset == "AGNEWS":
        p["agnews_trainval_link"] = os.path.join(d, "train.csv")
        p["agnews_test_link"] = os.path.join(d, "test.csv")
    elif dataset == "AMZN-EN":
        p.update(amzn_train_link=os.path.join(d, "train.csv"),
                 amzn_val_link=os.path.join(d, "val.csv"),
                 amzn_test_link=os.path.join(d, "test.csv"))
    else:
        key = {"MPQA-T": "mpqa_t", "MPQA-P": "mpqa_p", "MPQA-I": "mpqa_i"}[dataset]
        p.update({
            f"{key}_train_link": os.path.join(d, "train.csv"),
            f"{key}_val_link": os.path.join(d, "val.csv"),
            f"{key}_test_link": os.path.join(d, "test.csv"),
        })
    return p


def build_params(spec, dataset, mode, seeds, label_version=None):
    """Pure function: parameter dict injected into the notebook.

    Exposed for tests that verify the SELECTED BRANCH (AFL_METHOD) rather than
    just the notebook filename.
    """
    if dataset != spec.dataset and spec.key not in ("rasa","rep_clun","random","rep_un","rep_rep"):
        raise ValueError("Select the experiment key for " + dataset)
    if label_version and dataset != "MPQA-I":
        raise ValueError("Label versions apply to MPQA-I only.")
    if seeds < 1:
        raise ValueError("A positive number of seeds is required.")
    if seeds < 1 or mode not in ("smoke","full"):
        raise ValueError("Use a positive seed count and smoke or full mode.")
    if label_version=="n/a":
        label_version=None
    smoke = mode == "smoke"
    lv = (label_version or "original_mapping") if dataset=="MPQA-I" else "n/a"
    name = exp_name(dataset, spec.method, seeds, smoke=smoke, preprocessing=lv)
    afl = spec.afl_method
    if spec.notebook in ("mpqa_i_promptal_validity_aware", "mpqa_i_promptal_adapted",
                         "agnews_promptal_adapted"):
        afl = promptal_route(spec.notebook)
    params = dict(
        METHOD_KEY=spec.method,
        EXPERIMENT_NAME=name,
        DATASET_NAME=dataset,
        BASE_MODEL="FLAN-T5",
        AFL_METHOD=afl,
        SAMPLING_ITERATIONS=(2 if smoke else 10),
        NUMBER_OF_SAMPLES_PER_ITERATION=(3 if smoke else 10),
        REPEAT_SAMPLING=(1 if smoke else seeds),
        STORE_RESULTS=["eval_main_metric"],
        RA_WARMUP_ITERATIONS=3,
        MPQA_I_LABEL_VERSION=("n/a" if lv == "n/a" else lv),
    )
    if spec.abl_variant:
        params["ABL_VARIANT"] = spec.abl_variant
    params.update(data_params(dataset))
    return params


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name", nargs="?", help="experiment key from the registry")
    ap.add_argument("dataset", nargs="?", help="MPQA-T/MPQA-P/MPQA-I/AGNEWS/AMZN-EN")
    ap.add_argument("mode", nargs="?", default="full", choices=("smoke", "full"))
    ap.add_argument("seeds", nargs="?", type=int, default=5)
    ap.add_argument("--label-version", choices=("original_mapping", "normalized_mapping"), default=None,
                    help="MPQA-I label preprocessing; defaults to the registry value")
    ap.add_argument("--dry-run", action="store_true",
                    help="print params without launching training (used by tests)")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    if args.list:
        print(list_experiments())
        return
    if not args.name or not args.dataset:
        ap.error("name and dataset are required (or use --list)")

    key = ALIASES.get(args.name, args.name)
    if args.dataset=="AGNEWS" and args.name in ("fixed","reverse","no_warmup","promptal","cfp_al","random","rep_un","rep_rep"):
        key="agnews_"+key.removeprefix("mpqa_i_")
    if args.dataset=="MPQA-P" and args.name in ("fixed","reverse","no_warmup"):
        key="mpqa_p_"+key.removeprefix("mpqa_i_")
    spec = resolve(key)
    if not spec.trainer:
        raise SystemExit("%s is SAMPLER-ONLY (no full training entry). "
                         "Use scripts/run_method.py for the sampler." % args.name)
    if args.seeds != 5:
        print("WARNING: %d seeds requested; five-seed protocol is 5 (0-4)." % args.seeds)
    params = build_params(spec, args.dataset, args.mode, args.seeds, args.label_version)
    name = params["EXPERIMENT_NAME"]
    if args.dry_run:
        print("DRYRUN %s | AFL_METHOD=%s | ABL_VARIANT=%s | LABEL=%s | notebook=%s"
              % (name, params["AFL_METHOD"], params.get("ABL_VARIANT", "-"),
                 params["MPQA_I_LABEL_VERSION"], spec.notebook))
        return

    from src.training import run
    print(run(params))


if __name__ == "__main__":
    main()
