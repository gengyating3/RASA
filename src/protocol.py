"""Acquisition and parsed task metrics for the manuscript protocol."""
import re
import numpy as np
from sklearn.metrics import f1_score
from sklearn.utils.random import sample_without_replacement
from .methods import rasa_sampler as R, ablations as A, promptal_adapted as PA, query_core as Q, selection as SC

VOCAB = {'MPQA-I': ['slight','low','medium','high','extreme'],
         'MPQA-P': ['negative','positive'],
         'MPQA-T': ['agreement','argue','intention','sentiment'],
         'AGNEWS': ['world','sports','business','science'],
         'AMZN-EN': list('12345')}
VARIANTS = {'uniform_treatment':'uniform','fallback':'maxfallback',
            'without_warmup':'no_warmup','reverse_schedule':'reverse',
            'fixed_weight':'fixed','seqprob_rasa':'seqprob_rasa',
            'seqprob_baseline':'seqprob_baseline'}


def parse(task, text):
    words = re.sub(r'[^\w\s]', '', text.lower().strip()).split(' ')
    labels = VOCAB[task]
    if task in ('AGNEWS','AMZN-EN'):
        words = words[:1]
    bits = [int(label in words) for label in labels]
    if task == 'MPQA-T':
        return bits
    if task == 'MPQA-I':
        patterns = (1,3,2,6,4)
        mask = 0
        for active, value in zip(bits, patterns):
            if active:
                mask |= value
        return patterns.index(mask) if mask in patterns else 1
    return int(np.argmax(bits))


def metric(task, predictions, references):
    p, y = [np.asarray([parse(task, s) for s in group])
            for group in (predictions, references)]
    if task == 'MPQA-T':
        return float(f1_score(y, p, average='micro', zero_division=0))
    return float(np.mean(y == p))


def class_scores(steps, sequences, tokens):
    """Equations 4 and 5. Sequences include the initial decoder token."""
    from scipy.special import softmax
    out = np.zeros((len(sequences), len(tokens)), dtype=float)
    for j, step in enumerate(steps[:-1]):
        matched = np.isin(sequences[:, j+1], tokens)
        if np.any(matched):
            prob = softmax(np.asarray(step[matched], dtype=float), axis=1)
            out[matched] = np.maximum(out[matched], prob)
    return out


def acquire(method, pool, labeled, t, seed, size, encode):
    """The scoring callback receives row IDs and a scoring mode, never targets."""
    pool = list(pool)
    labels = list(labeled)
    info = {}
    if t == 0 or method == 'rep_rep':
        _, h = encode(pool, 'encoder')
        chosen, _, rest, _ = R.sample_kmeans_representative(pool, pool, h, size, seed)
    elif method == 'random':
        take = set(sample_without_replacement(len(pool), size, random_state=np.random.RandomState([seed,t])))
        chosen = [x for i,x in enumerate(pool) if i in take]
        rest = [x for i,x in enumerate(pool) if i not in take]
    elif method == 'cfp_al_adapted':
        # Paper Sec. 5.3: recompute both sets with the previous validation-
        # selected model, using complete-label conditional log probabilities.
        # The labelled set is the real accumulated pool (t=0 is the cold start).
        lp,h = encode(pool, 'sequence')
        ll,g = encode(labels, 'sequence')
        chosen, diag = SC.cfp_select(pool, labels, lp, ll, h, g, size, t, k=10)
        info.update(diag)
        take = set(chosen)
        rest = [x for x in pool if x not in take]
    else:
        sequence = method.startswith('seqprob_')
        s,h = encode(pool, 'sequence' if sequence else 'token')
        if sequence:
            s = np.exp(s)
        args = (pool, pool, (s,h), size, seed)
        if method == 'rasa':
            batch = R.sample_rasa(*args, iteration=t, trace=info)
        elif method == 'rep_clun':
            batch = R.sample_kmeans_representative_then_entropy(*args)
        elif method == 'rep_un':
            batch = R.sample_entropy(pool,pool,s,size,seed)
        elif method in ('promptal_adapted','promptal_validity_aware'):
            # Paper Sec. 5.3: t=0 is the shared representative cold start;
            # from t=1 every batch uses the joint 0.9 U + 0.1 D rule.
            batch = PA.sample_promptal_adapted(*args[:4],seed=seed,iteration=t,
                variant=method[len('promptal_'):])
        else:
            batch = A.sample_ablation_variant(*args,iteration=t,variant=VARIANTS[method])
        chosen, _, rest, _ = batch
        valid = np.isfinite(s).all(1) & (s.sum(1)>1e-8)
        bad = set(np.asarray(pool)[~valid].tolist())
        info.update(invalid_count=len(bad), selected_invalid=len(bad.intersection(chosen)))
    if len(set(chosen))!=size or set(chosen).intersection(rest) or len(rest)!=len(pool)-size or set(chosen).union(rest)!=set(pool):
        raise ValueError('The query must partition the incoming pool.')
    return list(map(int,chosen)),list(map(int,rest)),info

