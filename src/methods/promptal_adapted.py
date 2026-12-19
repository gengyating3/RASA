"""PromptAL-style sampling (paper Sec. 5.3).

The representative cold start is t=0; from t=1 onward every batch uses the
joint score S = 0.9 U + 0.1 D with K-means quotas.  There is no ClUn warm-up:
the acquisition rule is identical from the second batch to the tenth.  The
arithmetic lives in :mod:`selection` so the shared engine and the self-contained
notebooks execute the same definition.
"""
import numpy as np

from . import selection as SC


def sample_promptal_adapted(X, y, emb, number_of_samples, seed=0, iteration=1,
                            lam=SC.PROMPTAL_LAM, k_prime=SC.PROMPTAL_KPRIME,
                            variant="adapted", **kwargs):
    """Select one candidate per cluster by 0.9 * U + 0.1 * D.

    ``emb = (class_scores, encoder_embeddings)``.  Failed score rows receive a
    uniform class distribution (``adapted``) or are excluded from the entropy
    range (``validity_aware``).  Legacy keyword arguments ``warmup_iterations``
    and ``clun_fn`` are accepted and ignored: the paper specifies no warm-up.
    """
    if not isinstance(emb, tuple) or len(emb) != 2:
        raise ValueError("PromptAL-style expects (class_scores, encoder_embeddings).")
    raw = np.asarray(emb[0], dtype=np.float64)
    enc = np.asarray(emb[1], dtype=np.float64)
    n = len(X)
    ids = list(range(n))
    kind = "adapted" if variant in ("adapted", None) else variant
    selected, diag = SC.promptal_select(
        ids, raw, enc, number_of_samples, seed, iteration,
        variant=kind, lam=lam, k_prime=k_prime)
    chosen = set(selected)
    sampled_X = [X[i] for i in selected]
    sampled_y = [y[i] for i in selected]
    rest_X = [X[i] for i in ids if i not in chosen]
    rest_y = [y[i] for i in ids if i not in chosen]
    print(f"PromptAL-style[{kind}]: iter={iteration}, lam={lam}, "
          f"valid={int(diag['valid'].sum())}/{n}")
    return sampled_X, sampled_y, rest_X, rest_y
