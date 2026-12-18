"""
PromptAL (adapted) acquisition function adapted to FLAN-T5 generative classifier.
Formula (PromptAL, KBS 2025, Eq.9):
    S(x) = lambda * U(x) + (1-lambda) * D(x),  lambda = 0.9

Adaptation notes:
- U(x): Shannon entropy of the (optionally validity-filtered) class-score vector.
        The existing extractor emits an ALL-ZERO row when FLAN-T5 fails to
        generate a valid class token => invalid score.
- D(x): local diversity = mean Euclidean distance to the k' nearest LABELED
        samples in the encoder feature space (PromptAL k' = 10).
- Global diversity: K-means clustering into m clusters; within each cluster the
        sample with max S(x) is selected (matches PromptAL's "one per cluster").

Two variants:
- variant="adapted" (default main comparison): invalid (all-zero) rows are
        treated as UNIFORM distribution => maximum entropy, so they can be
        selected. This mirrors a plain entropy-based method with no validity
        handling and is the faithful "PromptAL (adapted)" baseline.
- variant="validity_aware": invalid rows get U=0 (excluded from uncertainty-driven
        selection), matching RASA's validity-aware filtering. Fairness control.

Warm-up: first RA_WARMUP_ITERATIONS rounds delegate to ClUn (paper baseline),
consistent with RASA so the ONLY difference between methods is the acquisition
rule from iteration >= warmup onward.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def _knn_mean_dist(enc, k, chunk=2000):
    """Mean Euclidean distance to k nearest neighbours, memory-safe.
    For n>>d this is O(n*d) workspace via NearestNeighbors (ball/kd tree or
    chunked brute force), avoiding the n*n*d pairwise matrix entirely.
    Falls back to explicit chunked computation if NearestNeighbors fails.
    """
    n = enc.shape[0]
    kk = min(int(k), max(1, n - 1))  # exclude self
    try:
        nn = NearestNeighbors(n_neighbors=kk + 1, algorithm="auto").fit(enc)
        dist, _ = nn.kneighbors(enc, n_neighbors=kk + 1)
        # dist[:,0] is self (~0); average the k real neighbours
        return dist[:, 1:kk + 1].mean(axis=1)
    except Exception:
        # Pure-numpy chunked brute force: build n x chunk blocks only.
        out = np.empty(n, dtype=np.float64)
        for s in range(0, n, chunk):
            e = min(s + chunk, n)
            blk = enc[s:e]
            d2 = ((blk[:, None, :] - enc[None, :, :]) ** 2).sum(axis=2)
            np.fill_diagonal(d2, np.inf)
            part = np.partition(d2, kk - 1, axis=1)[:, :kk]
            out[s:e] = np.sqrt(part).mean(axis=1)
        return out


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


def sample_promptal_adapted(
    X, y, emb, number_of_samples, seed=0, iteration=1,
    lam=0.9, k_prime=10, variant="adapted", valid_eps=1e-8,
    warmup_iterations=3,
    kmeans_init="random", kmeans_n_init=10, kmeans_algorithm="lloyd",
    clun_fn=None,
):
    """
    emb = (class_scores, encoder_embeddings)
      class_scores: (n, C) with all-zero rows for invalid generations
      encoder_embeddings: (n, d)
    clun_fn: callable (X,y,emb,number_of_samples,seed) -> (sx,sy,rx,ry)
             used for warm-up rounds; if None, falls back to pure KMeans-rep.
    """
    if not isinstance(emb, tuple) or len(emb) != 2:
        raise ValueError("PROMPTAL expects (class_scores, encoder_embeddings).")

    # Warm-up keeps the reference baseline, identical to RASA, to isolate acquisition.
    if iteration < warmup_iterations and clun_fn is not None:
        print(f"PromptAL (adapted) warm-up: ClUn (iteration={iteration})")
        return clun_fn(X, y, emb, number_of_samples, seed)

    raw = np.asarray(emb[0], dtype=np.float64)
    enc = np.asarray(emb[1], dtype=np.float64)
    n = len(X)
    m = min(number_of_samples, n)

    row_sum = raw.sum(axis=1)
    valid = np.isfinite(raw).all(axis=1) & (row_sum > valid_eps)
    C = raw.shape[1] if raw.ndim == 2 else 1
    probs = np.zeros_like(raw)

    if variant == "validity_aware":
        # Validity-aware: only valid rows form a distribution; invalid U=0.
        probs[valid] = raw[valid] / row_sum[valid, None]
        entropy = np.zeros(n, dtype=np.float64)
        entropy[valid] = -np.sum(
            probs[valid] * np.log(np.clip(probs[valid], 1e-12, None)), axis=1
        )
        u = _minmax(entropy, valid)                      # invalid -> 0
    elif variant == "adapted":
        # No validity handling: invalid all-zero row -> uniform -> max entropy.
        probs[valid] = raw[valid] / row_sum[valid, None]
        probs[~valid] = 1.0 / C if C > 0 else 1.0        # uniform over classes
        entropy = -np.sum(probs * np.log(np.clip(probs, 1e-12, None)), axis=1)
        u = _minmax(entropy)                             # invalid can be max
    else:
        raise ValueError(f"Unknown variant: {variant}")

    # Local diversity D(x): mean distance to k' nearest neighbours in encoder
    # space (outlierness proxy). Computed in CHUNKS so memory is O(chunk*n)
    # instead of O(n^2*d) -- a full pairwise matrix on AG News (~117k x 768)
    # would need ~77 TiB. Mathematically identical to the full-matrix version.
    d_raw = _knn_mean_dist(enc, k_prime)
    d = _minmax(d_raw)

    score = lam * u + (1.0 - lam) * d

    # Global diversity: K-means into m clusters, pick argmax S per cluster.
    km = KMeans(n_clusters=m, init=kmeans_init, n_init=kmeans_n_init,
                max_iter=300, random_state=seed, algorithm=kmeans_algorithm).fit(enc)
    selected = []
    for cid in range(m):
        members = np.flatnonzero(km.labels_ == cid)
        if len(members) == 0:
            continue
        selected.append(int(members[np.argmax(score[members])]))

    selected_set = set(selected)
    sampled_X = [X[i] for i in selected]
    sampled_y = [y[i] for i in selected]
    rest_X = [X[i] for i in range(n) if i not in selected_set]
    rest_y = [y[i] for i in range(n) if i not in selected_set]
    print(f"PromptAL (adapted)[{variant}]: iter={iteration}, lam={lam}, "
          f"valid={valid.sum()}/{n}, selected_invalid={sum(not valid[i] for i in selected)}")
    return sampled_X, sampled_y, rest_X, rest_y
