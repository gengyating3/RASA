#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Formal Runner entry point for every method with a released source.

This CLI validates a method's real implementation on deterministic CPU-only
mock data. It does NOT train a model, does NOT write per-seed / per-round
results, and does NOT modify any experiment checkpoint.

Examples
--------
    python scripts/run_method.py --list
    python scripts/run_method.py --method rasa --dataset MPQA-I
    python scripts/run_method.py --method cfp_al --dataset AGNEWS --seeds 0,1,2,3,4

For full GPU training with the five-seed protocol use ``scripts/run_variant.py``.
"""
import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.methods.registry import DATASETS, SEEDS, SPECS, get_entry, list_methods  # noqa: E402

M = 10  # paper query batch size per round


def mock_batch(seed, n=60, dim=6, n_classes=4):
    """Deterministic, fully valid CPU mock batch; never touches real data."""
    rng = np.random.RandomState(seed)
    scores = rng.dirichlet(np.ones(n_classes), size=n)
    encoder = rng.normal(size=(n, dim))
    ids = list(range(n))
    return scores, encoder, ids


def check_selection(selected, pool_ids, expected=M):
    if len(selected) != expected:
        raise AssertionError("selected %d items, expected %d" % (len(selected), expected))
    if len(set(selected)) != len(selected):
        raise AssertionError("duplicate IDs in selection")
    if not set(selected).issubset(set(pool_ids)):
        raise AssertionError("selected IDs outside the unlabeled pool")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="list registered methods")
    ap.add_argument("--method", choices=sorted(SPECS))
    ap.add_argument("--dataset", choices=DATASETS, default="MPQA-I")
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--rounds", type=int, default=3,
                    help="CPU mock rounds (default 3; no GPU training is performed)")
    args = ap.parse_args(argv)

    if args.list:
        print(list_methods())
        return 0
    if not args.method:
        ap.error("--method is required unless --list is given")

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if any(s not in SEEDS for s in seeds):
        raise SystemExit("seeds must be a subset of 0,1,2,3,4")

    spec = SPECS[args.method]
    entry = get_entry(args.method)
    print("RUN %s [%s] dataset=%s seeds=%s source=%s" % (
        spec.paper_name, args.method, args.dataset, seeds, spec.source))
    for seed in seeds:
        for t in range(args.rounds):
            scores, encoder, ids = mock_batch(seed * 100 + t)
            iteration = t + 3  # adaptive stage (K=40 onward) for sampler variants
            if spec.kind == "sampler":
                out = entry(ids, ids, scores, encoder, ids, M,
                            seed=seed, iteration=iteration)
                if len(out) != 4:
                    raise AssertionError("sampler must return 4 lists")
                sx, sy, rx, ry = out
                if len(sx) != M or len(rx) != len(ids) - M or len(sy) != len(sx) or len(ry) != len(rx):
                    raise AssertionError("%s split size mismatch" % args.method)
                # Samplers select by pool index; verify via reconstructed indices.
                selected_positions = [ids.index(x) for x in sx]
                check_selection(selected_positions, ids)
            else:
                kwargs = {}
                if args.method == "cfp_al":
                    pool_ids = ids[M:]
                    kwargs = dict(labeled_ids=ids[:M],
                                  labeled_features=encoder[:M],
                                  labeled_logp=np.log(np.clip(scores[:M], 1e-300, None)))
                    result = entry(None, None, scores[M:], encoder[M:], pool_ids, M,
                                   seed=seed, iteration=iteration, **kwargs)
                    check_selection(list(result), pool_ids)
                else:
                    result = entry(None, None, scores, encoder, ids, M,
                                   seed=seed, iteration=iteration, **kwargs)
                    selected = result[0] if isinstance(result, tuple) else result
                    check_selection(selected, ids)
    print("PASS %s: %d seed(s) x %d round(s), CPU mock only; "
          "no results written, no experiment touched." % (args.method, len(seeds), args.rounds))
    if spec.trainer_notebook is None:
        print("NOTE: no end-to-end training notebook is packaged for %s "
              "(sampler entry only)." % spec.paper_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
