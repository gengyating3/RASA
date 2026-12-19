"""CFP-AL-style acquisition adapted to the FLAN-T5 active-learning loop.

The sampler is exposed at the same level as the other methods.  Its arithmetic
is defined once in :mod:`selection` so that the shared engine and the
self-contained notebooks execute identical rules.  The end-to-end training
entry (:func:`src.protocol.acquire`) supplies the real accumulated labelled set
and complete-label conditional log probabilities; no synthetic labelled subset
is drawn during training.
"""
import numpy as np

from . import selection as SC


def _log_probs(scores):
    """Convert non-negative class scores to row-normalised log probabilities."""
    scores = np.asarray(scores, dtype=np.float64)
    if (scores < 0).any() or not np.isfinite(scores).all():
        raise ValueError("Invalid CFP class scores")
    rows = scores.sum(axis=1, keepdims=True)
    if (rows <= 0).any():
        raise ValueError("Non-positive CFP score row")
    return np.log(np.clip(scores / rows, 1e-300, None))


def sample_cfp_al_adapted(X, y, emb, m, seed=0, iteration=1,
                          labeled_ids=None, labeled_features=None,
                          labeled_logp=None, pool_logp=None, pool_ids=None):
    """Select ``m`` pool items with the CFP-AL-style criterion.

    ``emb = (scores, encoder_features)``.  ``labeled_ids`` are the identifiers
    of the real accumulated labelled set, disjoint from ``pool_ids``; the
    training entry passes them explicitly.  The single-batch sampler entry,
    which has no accumulated set, reserves a deterministic disjoint prefix of
    the pool as a stand-in so the criterion can still be exercised offline.
    Returns ``(selected_ids, diagnostics)`` in the ``pool_ids`` ID space.
    """
    scores, encoder = emb
    encoder = np.asarray(encoder, dtype=np.float64)
    n = len(encoder)
    if pool_ids is None:
        pool_ids = list(range(n))
    pool_ids = list(pool_ids)
    if pool_logp is None:
        pool_logp = _log_probs(scores)
    pool_logp = np.asarray(pool_logp, dtype=np.float64)

    if labeled_ids is None:
        m_int = max(1, int(m))
        k = min(m_int, max(1, n - m_int))
        if k < 1 or (n - k) < 1:
            raise ValueError("Pool too small for a disjoint CFP-AL labelled set")
        labeled_ids = pool_ids[:k]
        if labeled_features is None:
            labeled_features = encoder[:k]
        if labeled_logp is None:
            labeled_logp = pool_logp[:k]
        pool_ids = pool_ids[k:]
        encoder = encoder[k:]
        pool_logp = pool_logp[k:]
    else:
        labeled_ids = [int(i) for i in labeled_ids]
        if labeled_features is None:
            labeled_features = encoder[:len(labeled_ids)]
        if labeled_logp is None:
            labeled_logp = pool_logp[:len(labeled_ids)]

    selected, diag = SC.cfp_select(
        pool_ids, labeled_ids, pool_logp, labeled_logp,
        encoder, labeled_features, m, iteration)
    return selected, diag


def conditional_label_logprobs(*args, **kwargs):
    """Expose the complete-label-sequence scorer through one module."""
    from .selection import conditional_label_logprobs as _impl
    return _impl(*args, **kwargs)
