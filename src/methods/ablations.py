"""
Control-variable ablation strategies of RASA.

Every strategy is a variant of the SAME RASA acquisition rule; exactly ONE factor changes:
  - REVERSE   : uncertainty weight direction 0.55 -> 0.25 (instead of 0.25 -> 0.55)
  - FIXED     : uncertainty weight pinned to 0.40 across adaptive rounds
  - NO_WARMUP : rounds 1-2 use the initial joint weights (stage=0) instead of ClUn warm-up
  - MAXFALLBACK: invalid (all-zero) rows get uniform (max) entropy instead of U=0
  - SEQPROB_* : probability estimator replaced by complete-label-sequence likelihood
                (SeqProb variants use either the base ClUn rule or the RASA joint score)

Injected into the notebook as a code cell. Expects host globals:
  RA_WARMUP_ITERATIONS  (=3), RA_VALID_SCORE_EPS (=1e-8), SAMPLING_ITERATIONS (=10),
  KMEANS_INIT, KMEANS_CENTROID_SEEDS, KMEANS_ALGORITHM
and host functions:
  sample_kmeans_representative(X, y, emb, n, seed)
  sample_kmeans_representative_then_entropy(X, y, emb, n, seed)

Contract:
  - Cold start (iteration 0) unchanged: KMeans representative.
  - Only the named factor changes; all else identical to sample_rasa.
  - Per-cluster argmax of the score; selection returned in pool order.
  - No seed selection and no fabricated values.
  - Invalid-score counts are printed to stdout only. This CPU sampler never
    writes files; per-event ``sampling_diagnostics.jsonl`` logs are produced
    exclusively by the end-to-end archival notebooks, not by this module.

For seqprob variants the caller injects an embedding method that returns
(softmax probabilities over complete-label-sequence log-probs, encoder) as emb.
Those probabilities sum to 1 for every row, so all rows are valid by construction.
"""

import numpy as np
from sklearn.cluster import KMeans

try:  # package import
    from .rasa_sampler import (
        sample_kmeans_representative,
        sample_kmeans_representative_then_entropy,
    )
except ImportError:  # standalone import from src/methods on sys.path
    from rasa_sampler import (
        sample_kmeans_representative,
        sample_kmeans_representative_then_entropy,
    )

# Notebook-injected host globals have real module defaults here so the released
# module works outside papermill without changing notebook behaviour.
RA_WARMUP_ITERATIONS = 3
SAMPLING_ITERATIONS = 10
RA_VALID_SCORE_EPS = 1e-8
KMEANS_INIT = "random"
KMEANS_CENTROID_SEEDS = 10
KMEANS_ALGORITHM = "lloyd"

_DELTA = 1e-12


def _minmax(values, mask=None):
    values = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(values)
    active = np.ones(len(values), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not np.any(active):
        return out
    lo, hi = values[active].min(), values[active].max()
    if hi - lo >= 1e-12:
        out[active] = (values[active] - lo) / (hi - lo)
    return out


def _entropy_from_probs(probs):
    """Shannon entropy with log(max(p, delta)); delta=1e-12, same as the reference implementation."""
    return -np.sum(probs * np.log(np.clip(probs, _DELTA, None)), axis=1)


def _uncertainty(raw_scores, n, fallback):
    """Min-max normalized uncertainty from (n, C) class-score matrix.

    fallback='zero'     -> invalid rows assigned zero uncertainty, min-max over
                           VALID rows only (RASA / fixed / reverse / no_warmup).
    fallback='uniform'  -> uniform treatment: invalid rows are given
                           entropy log(C) and min-max is taken over ALL rows.
                           This is the uniform-invalid ablation variant.
    fallback='maxscore' -> maximum-score fallback (low-entropy fallback):
                           an invalid all-zero score vector is treated as a
                           near one-hot distribution (its maximum class score
                           dominates), i.e. minimum entropy ~= 0, and min-max
                           normalization is applied over ALL rows. This is the
                           opposite of the uniform/max-entropy treatment and is
                           distinct from RASA by the normalization range.
    """
    C = raw_scores.shape[1] if raw_scores.ndim == 2 else 1
    row_sum = raw_scores.sum(axis=1)
    valid = np.isfinite(raw_scores).all(axis=1) & (row_sum > RA_VALID_SCORE_EPS)
    probs = np.zeros_like(raw_scores, dtype=np.float64)
    probs[valid] = raw_scores[valid] / row_sum[valid, None]
    entropy = np.zeros(n, dtype=np.float64)
    entropy[valid] = _entropy_from_probs(probs[valid])
    if fallback == "uniform":
        # Uniform treatment (authors' uniform-invalid variant):
        # an invalid all-zero vector is interpreted as a uniform distribution,
        # hence entropy log(C); normalise over ALL rows.
        entropy[~valid] = np.log(C) if C > 0 else 0.0
        return _minmax(entropy), valid
    if fallback == "maxscore":
        # Invalid rows: maximum-score / near one-hot => minimum entropy (~0),
        # kept at the default 0.0. Normalize over ALL rows so that the emin is
        # pulled to 0 by these rows, which raises low-entropy VALID candidates
        # relative to RASA -- this is the mechanism that distinguishes the maximum-score fallback.
        entropy[~valid] = 0.0
        return _minmax(entropy), valid       # normalize over ALL rows
    if fallback == "zero":
        return _minmax(entropy, valid), valid
    raise ValueError(f"Unknown fallback: {fallback}")


def _alpha(stage, schedule):
    if schedule == "rasa":
        return 0.25 + 0.30 * stage
    if schedule == "reverse":
        return 0.55 - 0.30 * stage
    if schedule == "fixed":
        return 0.40
    raise ValueError(f"Unknown schedule: {schedule}")


def _select_by_score(encoder, m, seed, score):
    km = KMeans(n_clusters=m, init=KMEANS_INIT, n_init=KMEANS_CENTROID_SEEDS,
                max_iter=300, random_state=seed, algorithm=KMEANS_ALGORITHM).fit(encoder)
    centre_distance = np.linalg.norm(encoder - km.cluster_centers_[km.labels_], axis=1)
    rep = 1.0 - _minmax(centre_distance)
    selected = []
    for cid in np.unique(km.labels_):
        members = np.flatnonzero(km.labels_ == cid)
        if len(members) == 0:
            continue  # empty cluster: skip (no argmax on an empty array)
        selected.append(int(members[np.argmax(score[members])]))
    return selected, rep


def _pack(X, y, n, selected):
    sset = set(selected)
    return ([X[i] for i in selected], [y[i] for i in selected],
            [X[i] for i in range(n) if i not in sset],
            [y[i] for i in range(n) if i not in sset])


def _stage(iteration):
    span = max(SAMPLING_ITERATIONS - RA_WARMUP_ITERATIONS - 1, 1)
    return float(np.clip((iteration - RA_WARMUP_ITERATIONS) / span, 0.0, 1.0))


def sample_ablation_variant(X, y, emb, number_of_samples, seed=0, iteration=1, variant="rasa"):
    """Unified RASA-family sampler. variant in:
       rasa | reverse | fixed | no_warmup | maxfallback | uniform | uniform_fixed
       | seqprob_baseline | seqprob_rasa

    ``uniform`` / ``uniform_fixed`` are the uniform-invalid and
    uniform-invalid-fixed ablation variants.
    """
    if not isinstance(emb, tuple) or len(emb) != 2:
        raise ValueError("Ablation expects (class_scores, encoder_embeddings).")

    n = len(X)
    m = min(number_of_samples, n)

    # ---- cold start: unchanged ----
    if iteration == 0:
        return sample_kmeans_representative(X, y, emb, number_of_samples, seed)

    raw = np.asarray(emb[0], dtype=np.float64)
    encoder = np.asarray(emb[1], dtype=np.float64)

    # ================= SeqProb variants =================
    if variant in ("seqprob_baseline", "seqprob_rasa"):
        # emb[0] = softmax probabilities from complete-label-sequence log-probs.
        probs = raw / np.clip(raw.sum(axis=1, keepdims=True), 1e-300, None)
        entropy = _entropy_from_probs(probs)
        uncertainty = _minmax(entropy)
        if variant == "seqprob_baseline":
            # SeqProb + base: every round >=1 = ClUn rule (per-cluster max entropy).
            selected, _ = _select_by_score(encoder, m, seed, uncertainty)
        else:  # seqprob_rasa
            if iteration < RA_WARMUP_ITERATIONS:
                # SeqProb + RASA rounds 1-2: identical to SeqProb + base (SeqProb + ClUn).
                selected, _ = _select_by_score(encoder, m, seed, uncertainty)
            else:
                # SeqProb + RASA rounds >=3: SeqProb entropy + RASA joint score, forward schedule.
                a = _alpha(_stage(iteration), "rasa")
                b = 1.0 - a
                km = KMeans(n_clusters=m, init=KMEANS_INIT, n_init=KMEANS_CENTROID_SEEDS,
                            max_iter=300, random_state=seed, algorithm=KMEANS_ALGORITHM).fit(encoder)
                cd = np.linalg.norm(encoder - km.cluster_centers_[km.labels_], axis=1)
                rep = 1.0 - _minmax(cd)
                score = b * rep + a * uncertainty
                selected = []
                for cid in np.unique(km.labels_):
                    members = np.flatnonzero(km.labels_ == cid)
                    if len(members) == 0:
                        continue
                    selected.append(int(members[np.argmax(score[members])]))
        print(f"{variant}: iter={iteration} (seqprob, delta={_DELTA})")
        return _pack(X, y, n, selected)

    # ================= Non-seq variants =================
    # no_warmup: NO ClUn warm-up; rounds 1-2 use initial joint weights (stage=0).
    if variant != "no_warmup" and iteration < RA_WARMUP_ITERATIONS:
        return sample_kmeans_representative_then_entropy(X, y, emb, number_of_samples, seed)

    if variant in ("uniform", "uniform_fixed"):
        fallback = "uniform"
    elif variant == "maxfallback":
        fallback = "maxscore"
    else:
        fallback = "zero"
    uncertainty, valid = _uncertainty(raw, n, fallback)

    if variant == "no_warmup":
        stage = 0.0 if iteration < RA_WARMUP_ITERATIONS else _stage(iteration)
        a = _alpha(stage, "rasa")
    elif variant == "uniform_fixed":
        a = 0.40
    elif variant == "reverse":
        a = _alpha(_stage(iteration), "reverse")
    elif variant == "fixed":
        a = _alpha(0.0, "fixed")
    else:  # rasa
        a = _alpha(_stage(iteration), "rasa")
    b = 1.0 - a

    km_needed = True
    if km_needed:
        km = KMeans(n_clusters=m, init=KMEANS_INIT, n_init=KMEANS_CENTROID_SEEDS,
                    max_iter=300, random_state=seed, algorithm=KMEANS_ALGORITHM).fit(encoder)
        cd = np.linalg.norm(encoder - km.cluster_centers_[km.labels_], axis=1)
        rep = 1.0 - _minmax(cd)
        score = b * rep + a * uncertainty
        selected = []
        for cid in np.unique(km.labels_):
            members = np.flatnonzero(km.labels_ == cid)
            if len(members) == 0:
                continue
            selected.append(int(members[np.argmax(score[members])]))

    print(f"{variant}: iter={iteration} alpha={a:.3f} beta={1-a:.3f} "
          f"valid={valid.sum()}/{n}")
    return _pack(X, y, n, selected)
