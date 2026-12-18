"""Query-only prototypes. No labels, models, training, or file writes.

Rep-Un B uses strict invalid-row rejection until a real-score audit approves
an explicit fallback. This module is NOT a long-run experiment runner.
"""
import numpy as np


class ScoreError(ValueError):
    pass


def ids_checked(ids, n, batch_size):
    ids = np.asarray(ids)
    if ids.shape != (n,) or ids.dtype.kind not in 'iu':
        raise ValueError('IDs must be one-dimensional integer original-row IDs')
    if len(np.unique(ids)) != n or not 0 < batch_size <= n:
        raise ValueError('Duplicate IDs or invalid query size')
    return ids


def top_batch(scores, ids, batch_size):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ScoreError('Query scores must be finite and one-dimensional')
    ids = ids_checked(ids, len(scores), batch_size)
    ranked = np.lexsort((ids, -scores))[:batch_size]
    # Return selection in incoming pool order, not descending score order.
    selected = np.sort(ranked)
    return ids[selected].tolist()


def entropy_query(raw_scores, ids, batch_size=10):
    a = np.asarray(raw_scores, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 2:
        raise ValueError('Expected candidate-by-class scores')
    ids = ids_checked(ids, len(a), batch_size)
    finite = np.isfinite(a).all(axis=1)
    nonnegative = (a >= 0).all(axis=1)
    zero = finite & (a == 0).all(axis=1)
    invalid = ~finite | ~nonnegative | zero
    diagnostics = dict(pool_size=len(a), nonfinite_rows=int((~finite).sum()),
                       negative_rows=int((~nonnegative).sum()),
                       all_zero_rows=int(zero.sum()),
                       invalid_ids=ids[invalid].tolist(), fallback_count=0)
    if invalid.any():
        raise ScoreError(str(diagnostics))
    # Rescale first to prevent overflow in a finite but large row sum.
    scaled = a / a.max(axis=1, keepdims=True)
    p = scaled / scaled.sum(axis=1, keepdims=True)
    logp = np.zeros_like(p)
    np.log(p, out=logp, where=p > 0)
    entropy = -(p * logp).sum(axis=1)
    return top_batch(entropy, ids, batch_size), entropy, diagnostics


def random_query(pool_ids, permutation, batch_size=10):
    pool_ids = ids_checked(pool_ids, len(pool_ids), batch_size)
    permutation = ids_checked(permutation, len(permutation), 1)
    if not set(pool_ids).issubset(set(permutation)):
        raise ValueError('Fixed permutation does not cover remaining pool')
    pool = set(pool_ids)
    chosen = [int(i) for i in permutation if i in pool][:batch_size]
    chosen_set = set(chosen)
    return [int(i) for i in pool_ids if i in chosen_set]


def representative_query(features, ids, seed, batch_size=10):
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    features = np.asarray(features)
    ids = ids_checked(ids, len(features), batch_size)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ScoreError('Invalid features')
    km = KMeans(n_clusters=batch_size, init='random', n_init=10,
                max_iter=300, random_state=seed, algorithm='lloyd').fit(features)
    clusters = np.unique(km.labels_)
    if len(clusters) != batch_size:
        raise ScoreError('Fewer occupied clusters than query size; no silent refill')
    selected, rest = [], []
    for cluster in clusters:
        positions = np.flatnonzero(km.labels_ == cluster)
        nearest, _ = pairwise_distances_argmin_min(
            km.cluster_centers_[cluster:cluster+1], features[positions])
        position = positions[nearest[0]]
        selected.append(int(ids[position]))
        rest.extend(int(ids[j]) for j in positions if j != position)
    # Preserve the original cluster-order behavior explicitly, including pool order.
    return selected, rest


def minmax(values):
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ScoreError('Nonfinite raw score')
    width = values.max() - values.min()
    if width == 0:
        return np.zeros_like(values), True
    return (values - values.min()) / width, False


def cfp_query(pool_features, labeled_features, pool_logp, labeled_logp,
              pool_ids, labeled_ids, iteration, batch_size=10, k=10):
    """Equations 1-3 and Algorithm 2; c=t (1..9), strict cosine guard.

    log probabilities must already come from the same conditional-label
    sequence-scoring interface. No free-generation zero-row fallback.
    """
    x = np.asarray(pool_features, dtype=np.float64)
    l = np.asarray(labeled_features, dtype=np.float64)
    xp = np.asarray(pool_logp, dtype=np.float64)
    lp = np.asarray(labeled_logp, dtype=np.float64)
    pool_ids = ids_checked(pool_ids, len(x), batch_size)
    labeled_ids = ids_checked(labeled_ids, len(l), 1)
    if set(pool_ids) & set(labeled_ids):
        raise ValueError('Labeled and unlabeled IDs overlap')
    if not 1 <= iteration <= 9 or k < 1:
        raise ValueError('Expected t=1..9 and positive k')
    if x.ndim != 2 or l.ndim != 2 or x.shape[1] != l.shape[1]:
        raise ValueError('Feature shape mismatch')
    if xp.ndim != 2 or lp.ndim != 2 or xp.shape != (len(x), lp.shape[1]) or len(lp) != len(l):
        raise ValueError('Probability shape mismatch')
    for a in (x, l, xp, lp):
        if not np.isfinite(a).all():
            raise ScoreError('Nonfinite CFP input')
    for a in (xp, lp):
        if not np.allclose(np.exp(a).sum(axis=1), 1, atol=1e-10, rtol=1e-8):
            raise ScoreError('Log probabilities are not normalized')
    xn, ln = np.linalg.norm(x, axis=1), np.linalg.norm(l, axis=1)
    if (xn == 0).any() or (ln == 0).any():
        raise ScoreError('Zero-norm feature')
    keff = min(k, len(l))
    sf, sp, neighbors = [], [], []
    negative_cosines = 0
    for j in range(len(x)):
        distances = np.linalg.norm(l - x[j], axis=1)
        near = np.lexsort((labeled_ids, distances))[:keff]
        cosine = (l[near] @ x[j]) / (ln[near] * xn[j])
        if (np.abs(cosine) <= 1e-12).any():
            raise ScoreError('Near-zero cosine denominator; candidate ID=' + str(pool_ids[j]))
        negative_cosines += int((cosine < 0).sum())
        sf.append(np.sum(distances[near] / cosine))
        kl = np.sum(np.exp(lp[near]) * (lp[near] - xp[j]), axis=1)
        if (kl < -1e-10).any():
            raise ScoreError('Unexpected negative KL')
        sp.append(kl.sum())
        neighbors.append(labeled_ids[near].tolist())
    sf, sp = np.asarray(sf), np.asarray(sp)
    fs, fc = minmax(sf)
    ps, pc = minmax(sp)
    alpha = 0.1 * iteration
    combined = (1-alpha)*fs + alpha*ps
    return top_batch(combined, pool_ids, batch_size), dict(
        feature_scores=sf, prediction_scores=sp, combined_scores=combined,
        neighbors=neighbors, alpha=alpha, k_effective=keff,
        constant_feature_score=fc, constant_prediction_score=pc,
        negative_cosines=negative_cosines)
