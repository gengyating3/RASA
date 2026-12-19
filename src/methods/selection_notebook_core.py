"""Notebook-embedded copy of the canonical selection rules.

This file is injected verbatim into a dedicated cell of every self-contained
notebook by ``scripts/generate_notebook_core.py``.  It is derived from
:mod:`selection` and is the reason the two execution paths select identical
records: the arithmetic is literally the same source.  It is kept in the
repository as the generation source of truth; notebooks do not import it.
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.random import sample_without_replacement

VALID_EPS = 1e-8
DELTA = 1e-12
COSINE_FLOOR = 1e-12
WARMUP_ITERATIONS = 3
SAMPLING_ITERATIONS = 10
KMEANS_INIT = "random"
KMEANS_N_INIT = 10
KMEANS_ALGORITHM = "lloyd"
PROMPTAL_LAM = 0.9
PROMPTAL_KPRIME = 10


def _valid_mask(scores, eps=VALID_EPS):
    s = np.asarray(scores, dtype=np.float64)
    return np.isfinite(s).all(axis=1) & (s.sum(axis=1) > eps)


def _probs(scores, valid, uniform_invalid=False):
    s = np.asarray(scores, dtype=np.float64)
    p = np.zeros_like(s)
    if valid.any():
        p[valid] = s[valid] / s[valid].sum(axis=1, keepdims=True)
    if uniform_invalid and s.ndim == 2 and s.shape[1] > 0:
        p[~valid] = 1.0 / s.shape[1]
    return p


def _entropy_from_probs(p):
    return -np.sum(p * np.log(np.clip(p, DELTA, None)), axis=1)


def _minmax(values, mask=None):
    values = np.asarray(values, dtype=np.float64)
    out = np.zeros_like(values)
    active = np.ones(len(values), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not np.any(active):
        return out
    lo, hi = values[active].min(), values[active].max()
    if hi - lo >= DELTA:
        out[active] = (values[active] - lo) / (hi - lo)
    return out


def _kmeans(features, m, seed):
    return KMeans(n_clusters=m, init=KMEANS_INIT, n_init=KMEANS_N_INIT,
                  max_iter=300, random_state=seed, algorithm=KMEANS_ALGORITHM).fit(
        np.asarray(features, dtype=np.float64))


def _winners(labels, score):
    one = []
    for cid in np.unique(labels):
        members = np.flatnonzero(labels == cid)
        if len(members) == 0:
            continue
        one.append(int(members[np.argmax(score[members])]))
    return one


def _pack(ids, selected):
    ids = list(ids)
    chosen = set(int(i) for i in selected)
    return [int(i) for i in selected], [int(i) for i in ids if int(i) not in chosen]


def _cold_start(ids, encoder, m, seed):
    ids = list(ids)
    enc = np.asarray(encoder, dtype=np.float64)
    km = _kmeans(enc, m, seed)
    selected = []
    for cid in np.unique(km.labels_):
        members = np.flatnonzero(km.labels_ == cid)
        if len(members) == 0:
            continue
        nearest, _ = pairwise_distances_argmin_min(
            km.cluster_centers_[cid:cid + 1], enc[members])
        selected.append(int(ids[members[nearest[0]]]))
    return selected


def _stage(iteration):
    span = max(SAMPLING_ITERATIONS - WARMUP_ITERATIONS - 1, 1)
    return float(np.clip((iteration - WARMUP_ITERATIONS) / span, 0.0, 1.0))


def _schedule(weight, iteration):
    if weight == "forward":
        return 0.25 + 0.30 * _stage(iteration)
    if weight == "reverse":
        return 0.55 - 0.30 * _stage(iteration)
    if weight == "fixed":
        return 0.40
    raise ValueError("Unknown schedule: %s" % weight)


def clun_select(ids, scores, encoder, m, seed):
    enc = np.asarray(encoder, dtype=np.float64)
    raw = np.asarray(scores, dtype=np.float64)
    valid = _valid_mask(raw)
    p = _probs(raw, valid)
    uncertainty = _minmax(_entropy_from_probs(p), valid)
    km = _kmeans(enc, m, seed)
    selected = _winners(km.labels_, uncertainty)
    return selected, dict(kind="clun", uncertainty=uncertainty,
                          representativeness=None, combined=uncertainty,
                          weight=None, valid=valid)


def entropy_select(ids, scores, m, seed):
    raw = np.asarray(scores, dtype=np.float64)
    valid = _valid_mask(raw)
    p = _probs(raw, valid)
    uncertainty = _minmax(_entropy_from_probs(p), valid)
    ranked = np.lexsort((np.asarray(ids), -uncertainty))[:m]
    selected = [int(ids[i]) for i in ranked]
    return selected, dict(kind="entropy", uncertainty=uncertainty,
                          representativeness=None, combined=uncertainty,
                          weight=None, valid=valid)


def random_select(ids, m, seed, iteration):
    ids = list(ids)
    take = set(sample_without_replacement(len(ids), m,
                                          random_state=np.random.RandomState([seed, iteration])))
    selected = [int(ids[i]) for i in range(len(ids)) if i in take]
    return selected, dict(kind="random", uncertainty=None,
                          representativeness=None, combined=None, weight=None, valid=None)


def joint_select(ids, scores, encoder, m, seed, iteration, weight="forward",
                 uniform_invalid=False, full_pool=False, no_warmup=False):
    enc = np.asarray(encoder, dtype=np.float64)
    raw = np.asarray(scores, dtype=np.float64)
    valid = _valid_mask(raw)
    p = _probs(raw, valid, uniform_invalid=uniform_invalid)
    entropy = _entropy_from_probs(p)
    if uniform_invalid:
        uncertainty = _minmax(entropy)
    elif full_pool:
        uncertainty = _minmax(np.where(valid, entropy, 0.0))
    else:
        uncertainty = _minmax(entropy, valid)
    km = _kmeans(enc, m, seed)
    centre_distance = np.linalg.norm(enc - km.cluster_centers_[km.labels_], axis=1)
    representativeness = 1.0 - _minmax(centre_distance)
    if no_warmup and iteration < WARMUP_ITERATIONS:
        alpha = 0.25
    else:
        alpha = _schedule(weight, iteration)
    combined = (1.0 - alpha) * representativeness + alpha * uncertainty
    selected = _winners(km.labels_, combined)
    return selected, dict(kind="joint", uncertainty=uncertainty,
                          representativeness=representativeness, combined=combined,
                          weight=alpha, valid=valid)


def promptal_select(ids, scores, encoder, m, seed, iteration, variant="adapted",
                    lam=PROMPTAL_LAM, k_prime=PROMPTAL_KPRIME):
    ids = list(ids)
    enc = np.asarray(encoder, dtype=np.float64)
    raw = np.asarray(scores, dtype=np.float64)
    n = len(ids)
    valid = _valid_mask(raw)
    C = raw.shape[1] if raw.ndim == 2 else 1
    p = _probs(raw, valid)
    if variant == "validity_aware":
        entropy = np.zeros(n, dtype=np.float64)
        entropy[valid] = _entropy_from_probs(p[valid])
        uncertainty = _minmax(entropy, valid)
    else:
        p[~valid] = 1.0 / C if C > 0 else 1.0
        entropy = _entropy_from_probs(p)
        uncertainty = _minmax(entropy)
    kk = min(int(k_prime), max(1, n - 1))
    if kk < 1:
        diversity = np.zeros(n, dtype=np.float64)
    else:
        nn = NearestNeighbors(n_neighbors=kk + 1).fit(enc)
        diversity = np.concatenate([
            nn.kneighbors(enc[j:j + 2000])[0][:, 1:].mean(axis=1)
            for j in range(0, n, 2000)
        ])
    d_scaled = _minmax(diversity)
    combined = lam * uncertainty + (1.0 - lam) * d_scaled
    km = _kmeans(enc, m, seed)
    selected = _winners(km.labels_, combined)
    return selected, dict(kind="promptal", uncertainty=uncertainty,
                          representativeness=d_scaled, combined=combined,
                          weight=lam, valid=valid, variant=variant)


def cfp_select(pool_ids, labeled_ids, pool_logp, labeled_logp,
               pool_encoder, labeled_encoder, m, iteration, k=10):
    pool_ids = list(pool_ids)
    labeled_ids = list(labeled_ids)
    x = np.asarray(pool_encoder, dtype=np.float64)
    l = np.asarray(labeled_encoder, dtype=np.float64)
    xp = np.asarray(pool_logp, dtype=np.float64)
    lp = np.asarray(labeled_logp, dtype=np.float64)
    if not 1 <= iteration <= 9:
        raise ValueError("CFP round index must be in 1..9")
    keff = min(int(k), len(labeled_ids))
    xn = np.linalg.norm(x, axis=1)
    ln = np.linalg.norm(l, axis=1)
    feature, prediction = [], []
    for j in range(len(pool_ids)):
        distances = np.linalg.norm(l - x[j], axis=1)
        near = np.lexsort((np.asarray(labeled_ids), distances))[:keff]
        cosine = (l[near] @ x[j]) / (ln[near] * xn[j])
        feature.append(np.sum(distances[near] / np.maximum(cosine, COSINE_FLOOR)))
        kl = np.sum(np.exp(lp[near]) * (lp[near] - xp[j]), axis=1)
        prediction.append(float(np.sum(kl)))
    f_scaled = _minmax(np.asarray(feature, dtype=np.float64))
    p_scaled = _minmax(np.asarray(prediction, dtype=np.float64))
    alpha = 0.1 * iteration
    combined = (1.0 - alpha) * f_scaled + alpha * p_scaled
    ranked = np.lexsort((np.asarray(pool_ids), -combined))[:m]
    selected = [int(pool_ids[i]) for i in ranked]
    return selected, dict(kind="cfp", uncertainty=p_scaled,
                          representativeness=f_scaled, combined=combined,
                          weight=alpha, valid=None, alpha=alpha)


def dispatch(method, ids, scores, encoder, m, seed, iteration,
             labeled=None, pool_logp=None, labeled_logp=None):
    if iteration == 0 or method == "rep_rep":
        return _cold_start(ids, encoder, m, seed), dict(kind="cold_start")
    if method == "random":
        return random_select(ids, m, seed, iteration)
    if method == "cfp":
        if labeled is None or pool_logp is None or labeled_logp is None:
            raise ValueError("CFP requires the accumulated labelled set and log probabilities")
        return cfp_select(ids, labeled["ids"], pool_logp, labeled_logp,
                          encoder, labeled["encoder"], m, iteration)
    if method == "rep_clun":
        return clun_select(ids, scores, encoder, m, seed)
    if method == "rep_un":
        return entropy_select(ids, scores, m, seed)
    if method in ("promptal", "promptal_validity_aware"):
        variant = "validity_aware" if method == "promptal_validity_aware" else "adapted"
        return promptal_select(ids, scores, encoder, m, seed, iteration, variant=variant)
    if method == "seqprob_base":
        return clun_select(ids, scores, encoder, m, seed)
    if method == "seqprob_rasa":
        if iteration < WARMUP_ITERATIONS:
            return clun_select(ids, scores, encoder, m, seed)
        return joint_select(ids, scores, encoder, m, seed, iteration, weight="forward")
    if method == "no_warmup":
        return joint_select(ids, scores, encoder, m, seed, iteration,
                            weight="forward", no_warmup=True)
    if method in ("uniform", "maxfallback"):
        if iteration < WARMUP_ITERATIONS:
            return clun_select(ids, scores, encoder, m, seed)
        return joint_select(ids, scores, encoder, m, seed, iteration,
                            weight="forward", uniform_invalid=(method == "uniform"),
                            full_pool=(method == "maxfallback"))
    if method in ("fixed", "reverse", "rasa"):
        if iteration < WARMUP_ITERATIONS:
            return clun_select(ids, scores, encoder, m, seed)
        weight = {"fixed": "fixed", "reverse": "reverse", "rasa": "forward"}[method]
        return joint_select(ids, scores, encoder, m, seed, iteration, weight=weight)
    raise ValueError("Unknown method: %s" % method)


def core_to_xy(X, y, selected, ids):
    chosen = set(int(i) for i in selected)
    sampled_X = [X[i] for i in selected]
    sampled_y = [y[i] for i in selected]
    rest_X = [X[i] for i in ids if int(i) not in chosen]
    rest_y = [y[i] for i in ids if int(i) not in chosen]
    return sampled_X, sampled_y, rest_X, rest_y


def _as_pair(emb):
    """Return (scores, encoder) from either the tuple or encoder-only form."""
    if isinstance(emb, tuple) and len(emb) == 2:
        return np.asarray(emb[0], dtype=np.float64), np.asarray(emb[1], dtype=np.float64)
    arr = np.asarray(emb, dtype=np.float64)
    return arr, arr


def _conditional_label_logprobs(model, tokenizer, texts, label_texts, text_batch_size=8):
    """Complete-label conditional log probabilities with teacher forcing."""
    import torch
    texts, label_texts = list(texts), list(label_texts)
    device = next(model.parameters()).device
    tok = tokenizer(text_target=label_texts, padding=True, truncation=False,
                    return_tensors='pt')
    ids = tok['input_ids'].to(device)
    mask = tok['attention_mask'].to(device).bool()
    seqs = [ids[i][mask[i]].tolist() for i in range(len(label_texts))]
    if any(not s or s[-1] != tokenizer.eos_token_id for s in seqs):
        raise ValueError('Each target must end with EOS')
    flags = [(m, m.training) for m in model.modules()]
    chunks = []
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(texts), text_batch_size):
                batch = texts[start:start + text_batch_size]
                repeated = [t for t in batch for _ in label_texts]
                inputs = tokenizer(repeated, padding=True, truncation=True,
                                   return_tensors='pt').to(device)
                bid = ids.repeat(len(batch), 1)
                bm = mask.repeat(len(batch), 1)
                labels = bid.masked_fill(~bm, -100)
                out = model(**inputs, labels=labels)
                lp = torch.log_softmax(out.logits.float(), dim=-1)
                token_lp = lp.gather(-1, bid.unsqueeze(-1)).squeeze(-1)
                token_lp = token_lp.masked_fill(~bm, 0)
                score = token_lp.double().sum(-1).reshape(len(batch), len(label_texts))
                norm = score - torch.logsumexp(score, dim=1, keepdim=True)
                chunks.append(norm.cpu().numpy())
    finally:
        for module, training in flags:
            module.training = training
    return np.concatenate(chunks)


def cfp_sequence_embedding(model, tokenizer, texts, labels, label_texts):
    """Return (logp, encoder) using the previous-round validation-selected model.

    ``logp`` is the complete-label conditional log probability matrix and
    ``encoder`` is the mean-pooled encoder state; both are recomputed with the
    current model for the labelled and unlabelled sets separately.  The query
    never reads the unlabelled set's true labels (``labels`` are used only by
    the tokenizer's padding path and are not consumed by the sampler).
    """
    import torch
    logp = _conditional_label_logprobs(model, tokenizer, texts, label_texts)
    device = next(model.parameters()).device
    vectors = []
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            batch = texts[start:start + 64]
            enc = tokenizer(batch, padding=True, truncation=True,
                            return_tensors='pt').to(device)
            out = model.encoder(**enc, return_dict=True).last_hidden_state
            vectors.append((out.sum(1) / enc['attention_mask'].sum(1, keepdim=True)).cpu().numpy())
    return logp, np.concatenate(vectors)


# ---- Notebook-interface wrappers (same names as the original sample_* cells) ----
# These are defined after the dispatcher cell so they override the earlier
# definitions; the dispatcher resolves them from the global namespace at call
# time.  This keeps one arithmetic definition across both execution paths.

def sample_promptal_adapted(X, y, emb, number_of_samples, seed=0, iteration=1,
                            variant="adapted", **kwargs):
    ids = list(range(len(X)))
    raw, enc = _as_pair(emb)
    method = "promptal_validity_aware" if variant == "validity_aware" else "promptal"
    selected, diag = dispatch(method, ids, raw, enc, number_of_samples, seed, iteration)
    print("PromptAL-style[%s]: iter=%d, valid=%d/%d" %
          (variant, iteration, int(diag["valid"].sum()), len(ids)))
    return core_to_xy(X, y, selected, ids)


def sample_cfp_al_adapted(X, y, emb, number_of_samples, seed=0, iteration=1,
                          labeled=None, pool_logp=None, labeled_logp=None, **kwargs):
    ids = list(range(len(X)))
    _, enc = _as_pair(emb)
    if labeled is None:
        # Disjoint prefix stand-in for the single-batch entry point.  The
        # end-to-end notebook passes the real accumulated labelled set.
        k = min(int(number_of_samples), max(1, len(ids) - int(number_of_samples)))
        labeled = {"ids": ids[:k], "encoder": enc[:k]}
        if pool_logp is None:
            pool_logp = np.log(np.clip(
                np.asarray(emb[0]) / np.clip(np.asarray(emb[0]).sum(axis=1, keepdims=True), 1e-300, None),
                1e-300, None)) if isinstance(emb, tuple) else np.zeros((len(ids), 2))
        if labeled_logp is None:
            labeled_logp = pool_logp[:k]
    selected, diag = dispatch("cfp", ids, None, enc, number_of_samples, seed, iteration,
                              labeled=labeled, pool_logp=pool_logp, labeled_logp=labeled_logp)
    return core_to_xy(X, y, selected, ids)


def sample_rasa(X, y, emb, number_of_samples, seed=0, iteration=1, trace=None):
    ids = list(range(len(X)))
    raw, enc = _as_pair(emb)
    selected, diag = dispatch("rasa", ids, raw, enc, number_of_samples, seed, iteration)
    if trace is not None:
        trace.update(diag)
    return core_to_xy(X, y, selected, ids)


def sample_kmeans_representative(X, y, emb, number_of_samples, seed=0):
    ids = list(range(len(X)))
    _, enc = _as_pair(emb)
    selected, _ = dispatch("cold_start", ids, None, enc, number_of_samples, seed, 0)
    return core_to_xy(X, y, selected, ids)


def sample_kmeans_representative_then_entropy(X, y, emb, number_of_samples, seed=0):
    ids = list(range(len(X)))
    raw, enc = _as_pair(emb)
    selected, _ = clun_select(ids, raw, enc, number_of_samples, seed)
    return core_to_xy(X, y, selected, ids)


def sample_entropy(X, y, emb, number_of_samples, seed=0, encoder_emb=None):
    ids = list(range(len(X)))
    raw, enc = _as_pair(emb)
    selected, _ = entropy_select(ids, raw, number_of_samples, seed)
    out = list(core_to_xy(X, y, selected, ids))
    if encoder_emb is not None:
        out.append(np.array([encoder_emb[i] for i in selected]))
    return tuple(out)


def sample_random(X, y, number_of_samples, seed=0, iteration=1):
    ids = list(range(len(X)))
    selected, _ = random_select(ids, number_of_samples, seed, iteration)
    return core_to_xy(X, y, selected, ids)
