#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Wire the CFP-AL notebooks to the real accumulated labelled set.

The two CFP-AL-style notebooks previously drew a synthetic labelled set with
``rng.choice`` inside the sampler.  This patch changes them so that, from the
second batch onward, both the labelled set and the unlabelled pool are encoded
with the previous validation-selected model using complete-label conditional
log probabilities, and passed to the shared CFP selection rule.  It is idempotent.
"""
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
NOTEBOOKS = [BASE / "notebooks" / "mpqa_i_cfp_al_adapted.ipynb",
             BASE / "notebooks" / "agnews_cfp_al_adapted.ipynb"]
MARK = "# CFP accumulated-labelled patch"


def _src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def _set(cell, text):
    cell["source"] = text.splitlines(keepends=True)


def patch_dispatcher(cell):
    src = _src(cell)
    if MARK in src:
        return False
    src = src.replace(
        "def sample(X, y, emb=None, sampling_method=SAMPLING_METHOD_FIRST_ITERATION, "
        "number_of_samples=NUMBER_OF_SAMPLES_PER_ITERATION[0], seed=0, iteration=0):",
        "def sample(X, y, emb=None, sampling_method=SAMPLING_METHOD_FIRST_ITERATION, "
        "number_of_samples=NUMBER_OF_SAMPLES_PER_ITERATION[0], seed=0, iteration=0, "
        "cfp_state=None):  " + MARK,
        1)
    src = src.replace(
        "        return sample_cfp_al_adapted(X, y, emb, number_of_samples, seed, iteration)",
        "        if cfp_state is None:\n"
        "            raise ValueError('CFP requires the accumulated labelled set (cfp_state)')\n"
        "        return sample_cfp_al_adapted(X, y, emb, number_of_samples, seed, iteration,\n"
        "                                    labeled=cfp_state['labeled'],\n"
        "                                    pool_logp=cfp_state['pool_logp'],\n"
        "                                    labeled_logp=cfp_state['labeled_logp'])",
        1)
    _set(cell, src)
    return True


def patch_mainloop(cell):
    src = _src(cell)
    if MARK in src:
        return False
    old = ("            X_train_sampled, y_train_sampled, X_train_rest, y_train_rest = "
           "sample(X_train_rest, y_train_rest, emb_train, sampling_method=sampling_method, "
           "number_of_samples=NUMBER_OF_SAMPLES_PER_ITERATION[sampling_iteration], "
           "seed=seed_counter, iteration=sampling_iteration)")
    new = ("            # " + MARK + "\n"
           "            cfp_state = None\n"
           "            if sampling_method == 'CFP_AL_ADAPTED' and sampling_iteration >= 1:\n"
           "                # Recompute both sets with the previous validation-selected model.\n"
           "                pool_logp, pool_enc = cfp_sequence_embedding(\n"
           "                    model, tokenizer, X_train_rest, y_train_rest, CLASS_IDS)\n"
           "                labeled_logp, labeled_enc = cfp_sequence_embedding(\n"
           "                    model, tokenizer, X_train, y_train, CLASS_IDS)\n"
           "                emb_train = (pool_logp, pool_enc)\n"
           "                cfp_state = dict(\n"
           "                    labeled=dict(ids=list(range(len(X_train))), encoder=labeled_enc),\n"
           "                    pool_logp=pool_logp, labeled_logp=labeled_logp)\n"
           "            X_train_sampled, y_train_sampled, X_train_rest, y_train_rest = "
           "sample(X_train_rest, y_train_rest, emb_train, sampling_method=sampling_method, "
           "number_of_samples=NUMBER_OF_SAMPLES_PER_ITERATION[sampling_iteration], "
           "seed=seed_counter, iteration=sampling_iteration, cfp_state=cfp_state)")
    if old not in src:
        raise RuntimeError("main-loop sample call not found")
    src = src.replace(old, new, 1)
    _set(cell, src)
    return True


def main():
    for path in NOTEBOOKS:
        nb = json.loads(path.read_text(encoding="utf8"))
        changed = False
        for c in nb["cells"]:
            s = _src(c)
            if "def sample(" in s and "sampling_method" in s:
                changed |= patch_dispatcher(c)
            elif "Stage A: extract unlabeled-pool features" in s:
                changed |= patch_mainloop(c)
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf8")
        print(("patched " if changed else "unchanged ") + path.name)


if __name__ == "__main__":
    main()
