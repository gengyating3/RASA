"""CFP-AL acquisition adapted to the FLAN-T5 active-learning loop.

This module exposes CFP-AL through the same sampler interface as the other
methods, so it is packaged at the same level as ``promptal_adapted``. The
underlying criterion is the authors' own implementation of conditional label
probability (CFP) scoring in :mod:`query_core` and
:mod:`conditional_probability`; no code from the original CFP-AL authors is
redistributed here.

CFP-AL ranks unlabelled items by a coverage-and-fraction criterion computed
from conditional label-sequence log probabilities and encoder features. It
requires disjoint labelled/unlabelled sets and finite, normalised log
probabilities; invalid inputs are rejected rather than silently replaced.
"""
import numpy as np

from . import query_core as QC


def _log_probs(scores):
    """Convert non-negative class scores to row-normalised log probabilities."""
    scores = np.asarray(scores, dtype=np.float64)
    if (scores < 0).any() or not np.isfinite(scores).all():
        raise QC.ScoreError("Invalid CFP class scores")
    rows = scores.sum(axis=1, keepdims=True)
    if (rows <= 0).any():
        raise QC.ScoreError("Non-positive CFP score row")
    probs = scores / rows
    return np.log(np.clip(probs, 1e-300, None))


def sample_cfp_al_adapted(X, y, emb, m, seed=0, iteration=1,
                          labeled_ids=None, labeled_features=None,
                          labeled_logp=None, pool_logp=None, pool_ids=None):
    """Select ``m`` pool items with the CFP-AL criterion.

    ``emb`` is ``(scores, encoder_features)``: per-label class scores used to
    derive conditional log probabilities, and pooled encoder vectors used for
    the coverage term. ``pool_ids`` are the identifiers of the unlabelled pool;
    ``labeled_ids`` are identifiers of the labelled set (disjoint from the
    pool). Both are passed through to :func:`query_core.cfp_query`, which
    enforces disjointness and finiteness. Defaults use pool-local indices.

    Returns ``(selected_ids, diagnostics)`` in the same ID space as ``pool_ids``.
    """
    scores, encoder = emb
    encoder = np.asarray(encoder, dtype=np.float64)
    n = len(encoder)
    if pool_ids is None:
        pool_ids = list(range(n))
    pool_ids = list(pool_ids)
    if labeled_ids is None:
        rng = np.random.RandomState(int(seed))
        labeled_ids = [pool_ids[i] for i in
                       sorted(rng.choice(n, size=min(max(1, m), n), replace=False).tolist())]
    labeled_ids = [int(i) for i in labeled_ids]

    if pool_logp is None:
        pool_logp = _log_probs(scores)
    if labeled_features is None:
        # labelled features may be supplied explicitly; otherwise derive from
        # positional alignment with the first len(labeled_ids) pool rows.
        labeled_features = encoder[:len(labeled_ids)]
    if labeled_logp is None:
        labeled_logp = np.asarray(pool_logp, dtype=np.float64)[:len(labeled_ids)]

    return QC.cfp_query(
        encoder, labeled_features, pool_logp, labeled_logp,
        pool_ids, labeled_ids, max(1, min(int(iteration), 9)), batch_size=int(m),
    )


def conditional_label_logprobs(*args, **kwargs):
    """Expose the CFP label-sequence scorer from ``conditional_probability``.

    Kept as a thin re-export so a notebook can obtain CFP scores through one
    module while the implementation stays in a single place.
    """
    from .conditional_probability import conditional_label_logprobs as _impl
    return _impl(*args, **kwargs)
