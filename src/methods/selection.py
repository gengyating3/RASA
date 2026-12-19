"""Canonical selection rules for the paper's acquisition methods.

This module is the single source of truth for the sampling arithmetic.  Every
function takes candidate IDs and precomputed arrays (never the targets of the
unlabeled pool) and returns ``(selected_ids, rest_ids, diagnostics)``.  The
notebooks embed the same source verbatim in one generated cell, so the shared
engine and the self-contained notebooks execute identical definitions.

Protocol constants follow Section 5.2 and Section 5.4 of the paper.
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
            continue  # empty cluster: skip (no argmax on an empty array)
        one.append(int(members[np.argmax(score[members])]))
    return one


def _pack(ids, selected):
    ids = list(ids)
    chosen = set(int(i) for i in selected)
    return [int(i) for i in selected], [int(i) for i in ids if int(i) not in chosen]


def _cold_start(ids, encoder, m, seed):
    """Section 3.2: K-means representatives nearest each centroid."""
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


def replay(labels, proximity, entropy, valid, weight, n_classes):
    """Count cluster winners that change under zero/uniform fallback rules."""
    def winners(u):
        score = (1.0 - weight) * proximity + weight * u
        return np.array([i[np.argmax(score[i])] for i in
                         [np.flatnonzero(labels == g) for g in np.unique(labels)]])
    original = winners(_minmax(entropy, valid))
    zero = winners(_minmax(np.where(valid, entropy, 0.0)))
    uniform = winners(_minmax(np.where(valid, entropy, np.log(n_classes))))
    return dict(zero_changes=int(np.sum(zero != original)),
                valid_pair_changes=int(np.sum((zero != original) & valid[zero] & valid[original])),
                uniform_changes=int(np.sum(uniform != original)))


def rasa_select(ids, scores, encoder, m, seed, iteration, trace=None):
    """RASA: cold start, two ClUn warm-up rounds, then joint forward ranking."""
    if trace is None:
        trace = {}
    if iteration == 0:
        sel = _cold_start(ids, encoder, m, seed)
        trace.update(kind="cold_start", uncertainty=None, representativeness=None,
                     combined=None, weight=None, valid=None)
        return sel, trace
    if iteration < WARMUP_ITERATIONS:
        sel, diag = clun_select(ids, scores, encoder, m, seed)
        trace.update(diag)
        return sel, trace
    sel, diag = joint_select(ids, scores, encoder, m, seed, iteration,
                             weight="forward")
    trace.update(diag)
    raw = np.asarray(scores, dtype=np.float64)
    valid = _valid_mask(raw)
    p = _probs(raw, valid)
    entropy = _entropy_from_probs(p)
    km = _kmeans(np.asarray(encoder, dtype=np.float64), m, seed)
    trace.update(replay(km.labels_, diag["representativeness"], entropy,
                        valid, diag["weight"], raw.shape[1]))
    return sel, trace


def clun_select(ids, scores, encoder, m, seed):
    """Rep(En)-ClUn(En): highest entropy inside each encoder cluster."""
    ids = list(ids)
    enc = np.asarray(encoder, dtype=np.float64)
    raw = np.asarray(scores, dtype=np.float64)
    valid = _valid_mask(raw)
    p = _probs(raw, valid)
    entropy = _entropy_from_probs(p)
    uncertainty = _minmax(entropy, valid)
    km = _kmeans(enc, m, seed)
    selected = _winners(km.labels_, uncertainty)
    return selected, dict(kind="clun", uncertainty=uncertainty,
                          representativeness=None, combined=uncertainty,
                          weight=None, valid=valid)


def entropy_select(ids, scores, m, seed):
    """Rep(En)-Un: pool-wide predictive entropy ranking."""
    ids = list(ids)
    raw = np.asarray(scores, dtype=np.float64)
    valid = _valid_mask(raw)
    p = _probs(raw, valid)
    entropy = _entropy_from_probs(p)
    uncertainty = _minmax(entropy, valid)
    ranked = np.lexsort((np.asarray(ids), -uncertainty))[:m]
    selected = [int(ids[i]) for i in ranked]
    return selected, dict(kind="entropy", uncertainty=uncertainty,
                          representativeness=None, combined=uncertainty,
                          weight=None, valid=valid)


def random_select(ids, m, seed, iteration):
    """Random: uniform without replacement from the remaining pool."""
    ids = list(ids)
    take = set(sample_without_replacement(len(ids), m,
                                          random_state=np.random.RandomState([seed, iteration])))
    selected = [int(ids[i]) for i in range(len(ids)) if i in take]
    return selected, dict(kind="random", uncertainty=None,
                          representativeness=None, combined=None, weight=None, valid=None)


def rep_rep_select(ids, encoder, m, seed):
    """Rep(En)-Rep(En): recluster encoder each round, nearest centroid."""
    return _cold_start(ids, encoder, m, seed), dict(
        kind="rep_rep", uncertainty=None, representativeness=None,
        combined=None, weight=None, valid=None)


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


def joint_select(ids, scores, encoder, m, seed, iteration, weight="forward",
                 uniform_invalid=False, full_pool=False, no_warmup=False):
    """RASA-family joint ranking: (1-a) representativeness + a uncertainty.

    ``uniform_invalid`` gives failed rows maximum entropy and includes them in
    the scaling range; ``full_pool`` scales uncertainty over all rows (used by
    the invalid-score ablations).  ``no_warmup`` starts joint ranking at t=1.
    """
    ids = list(ids)
    enc = np.asarray(encoder, dtype=np.float64)
    raw = np.asarray(scores, dtype=np.float64)
    valid = _valid_mask(raw)
    p = _probs(raw, valid, uniform_invalid=uniform_invalid)
    entropy = _entropy_from_probs(p)
    if uniform_invalid:
        uncertainty = _minmax(entropy)                 # scale over all rows
    elif full_pool:
        uncertainty = _minmax(np.where(valid, entropy, 0.0))  # invalid -> 0, all rows
    else:
        uncertainty = _minmax(entropy, valid)          # valid-only range

    km = _kmeans(enc, m, seed)
    centre_distance = np.linalg.norm(enc - km.cluster_centers_[km.labels_], axis=1)
    representativeness = 1.0 - _minmax(centre_distance)

    if no_warmup and iteration < WARMUP_ITERATIONS:
        alpha = 0.25                                   # no-warm-up: 0.25 at K=20,30
    else:
        alpha = _schedule(weight, iteration)
    combined = (1.0 - alpha) * representativeness + alpha * uncertainty
    selected = _winners(km.labels_, combined)
    return selected, dict(kind="joint", uncertainty=uncertainty,
                          representativeness=representativeness, combined=combined,
                          weight=alpha, valid=valid)


def promptal_select(ids, scores, encoder, m, seed, iteration, variant="adapted",
                    lam=PROMPTAL_LAM, k_prime=PROMPTAL_KPRIME):
    """PromptAL-style: S = lam * U + (1 - lam) * D, from t=1 onward.

    There is no ClUn warm-up: the shared representative cold start is t=0 and
    every later round uses this joint rule.  Failed rows receive a uniform
    class distribution.  D is the mean distance to the k' nearest OTHER
    candidates (eleven retrieved, the first zero-distance match discarded),
    computed in bounded blocks.  U and D are scaled separately over the pool.
    """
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
        uncertainty = _minmax(entropy, valid)          # invalid -> 0
    else:  # adapted: uniform probabilities for invalid rows -> maximum entropy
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
    """CFP-AL-style from t=1: feature + prediction score over the whole pool.

    ``*_logp`` are complete-label-sequence log probabilities produced by the
    teacher-forcing scorer (EOS included once, no length normalization).  The
    ten nearest labeled neighbours use Euclidean distance in encoder space;
    the feature term floors cosine at 1e-12 and the prediction term sums
    KL(neighbour || candidate).  Both terms are min-max scaled separately and
    combined at round t as (1 - 0.1 t) F + 0.1 t P.  No targets of the
    unlabeled pool are read; the labelled set is the real accumulated set.
    """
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


def complete_label_logprobs(logits, token_ids, attention_mask, eos_id,
                            start_id, pad_id):
    """Complete-label conditional log probabilities in NumPy.

    ``logits`` has shape (rows, classes, seq_len, vocab) and ``token_ids`` has
    shape (classes, seq_len).  For each class we sum the log probability of the
    target tokens under teacher forcing, include EOS once, exclude padding and
    the decoder start token, apply no length normalization, and normalize
    across classes with a numerically stable log-sum-exp.
    """
    logits = np.asarray(logits, dtype=np.float64)
    token_ids = np.asarray(token_ids, dtype=np.int64)
    mask = np.asarray(attention_mask, dtype=bool)
    rows, classes, _, vocab = logits.shape
    seq = token_ids.shape[1]
    out = np.full((rows, classes), -np.inf, dtype=np.float64)
    for c in range(classes):
        max_logit = logits[:, c].max(axis=-1, keepdims=True)
        log_p = logits[:, c] - max_logit - np.log(
            np.exp(logits[:, c] - max_logit).sum(axis=-1, keepdims=True))
        total = np.zeros(rows, dtype=np.float64)
        for j in range(seq):
            tid = token_ids[c, j]
            if tid == pad_id or tid == start_id:
                continue
            if not mask[c, j]:
                continue
            total += log_p[:, j, tid]
        out[:, c] = total
    peak = out.max(axis=1, keepdims=True)
    return out - peak - np.log(np.exp(out - peak).sum(axis=1, keepdims=True))


def conditional_label_logprobs(model, tokenizer, texts, label_texts,
                               text_batch_size=8):
    """Complete-label conditional log probabilities with teacher forcing.

    Sums the log probability of each nonpadding target token, includes EOS once,
    excludes padding and the decoder start token, applies no length
    normalization, and normalizes across labels with a stable log-sum-exp.
    Torch is imported lazily so this module stays importable on CPU test hosts.
    """
    import torch
    texts, label_texts = list(texts), list(label_texts)
    device = next(model.parameters()).device
    targets = tokenizer(text_target=label_texts, padding=True,
                        truncation=False, return_tensors='pt')
    target_ids = targets['input_ids'].to(device)
    mask = targets['attention_mask'].to(device).bool()
    sequences = [target_ids[i][mask[i]].tolist() for i in range(len(label_texts))]
    if any(not seq or seq[-1] != tokenizer.eos_token_id for seq in sequences):
        raise ValueError('Each target must end with EOS')
    if len({tuple(seq) for seq in sequences}) != len(label_texts):
        raise ValueError('Two class labels share a token sequence')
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
                ids = target_ids.repeat(len(batch), 1)
                bm = mask.repeat(len(batch), 1)
                labels = ids.masked_fill(~bm, -100)
                out = model(**inputs, labels=labels)
                log_p = torch.log_softmax(out.logits.float(), dim=-1)
                token_lp = log_p.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                token_lp = token_lp.masked_fill(~bm, 0)
                seq_score = token_lp.double().sum(-1).reshape(len(batch), len(label_texts))
                norm = seq_score - torch.logsumexp(seq_score, dim=1, keepdim=True)
                chunks.append(norm.cpu().numpy())
    finally:
        for module, training in flags:
            module.training = training
    return np.concatenate(chunks)


METHODS = ("rasa", "rep_clun", "random", "rep_un", "rep_rep", "no_warmup",
           "fixed", "reverse", "uniform", "maxfallback", "seqprob_base",
           "seqprob_rasa", "promptal", "promptal_validity_aware", "cfp")


def select(method, ids, scores, encoder, m, seed, iteration,
           labeled=None, pool_logp=None, labeled_logp=None):
    """Dispatch one acquisition round.  ``labeled`` is a dict with keys
    ``ids``, ``encoder`` and is only used by the CFP method."""
    if iteration == 0 or method == "rep_rep":
        sel = _cold_start(ids, encoder, m, seed)
        return sel, dict(kind="cold_start", uncertainty=None,
                         representativeness=None, combined=None,
                         weight=None, valid=None)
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
    if method == "promptal":
        return promptal_select(ids, scores, encoder, m, seed, iteration, variant="adapted")
    if method == "promptal_validity_aware":
        return promptal_select(ids, scores, encoder, m, seed, iteration,
                               variant="validity_aware")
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
