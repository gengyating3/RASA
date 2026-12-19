"""PromptAL-style ranking using the ten nearest remaining pool neighbors and cluster quotas."""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors


def _knn_mean_dist(enc, k, chunk=2000):
    """Drop the first distance and average the next k in bounded blocks."""
    kk = min(k, len(enc)-1)
    if kk<1:
        return np.zeros(len(enc))
    model = NearestNeighbors(n_neighbors=kk+1).fit(enc)
    return np.concatenate([model.kneighbors(enc[j:j+chunk])[0][:,1:].mean(axis=1)
                           for j in range(0,len(enc),chunk)])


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
