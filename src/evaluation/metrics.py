"""Dataset metric functions (from the notebook).

Exact-match / micro-F1 / weighted-F1 / ordered-intensity metrics used by the
HuggingFace ``compute_metrics`` callback. Kept identical to the notebook so
evaluation is reproducible.
"""
import statistics

import numpy as np
from sklearn.metrics import f1_score


# ---- helpers extracted verbatim from the real notebook cells 43-51 ----
def calculate_polarity_f1_measure(extracted_polarity_preds, extracted_polarity_targets):
    extracted_polarity_targets = np.argmax(extracted_polarity_targets, axis=-1)
    extracted_polarity_preds = np.argmax(extracted_polarity_preds, axis=-1)
    return f1_score(extracted_polarity_targets, extracted_polarity_preds, average='weighted')


def calculate_agnews_f1_measure(extracted_preds, extracted_targets, average='weighted'):
    extracted_targets = np.argmax(extracted_targets, axis=-1)
    extracted_preds = np.argmax(extracted_preds, axis=-1)
    return f1_score(extracted_targets, extracted_preds, average=average)


# The five ordered intensity levels defined by the study (paper Sec. 4.1):
# low, low-medium, medium, medium-high, high.
INTENSITY_VECTORS = {
    (1, 0, 0): 0, (1, 1, 0): 1, (0, 1, 0): 2,
    (0, 1, 1): 3, (0, 0, 1): 4,
}
UNKNOWN_INTENSITY_ID = 1  # legacy default (low-medium) used by archived results


def get_intensity_id(vec, strict=False):
    """Map a one-hot intensity vector to its ordered class index.

    The five vectors below are the only labels defined by the study. Any other
    vector is out of the method's definition. For backward compatibility with
    archived results the default still maps unknown vectors to
    ``UNKNOWN_INTENSITY_ID`` (low-medium), matching the verbatim notebook
    behaviour; pass ``strict=True`` to raise instead of silently defaulting.
    """
    v = vec.tolist() if hasattr(vec, 'tolist') else list(vec)
    key = tuple(v)
    if key in INTENSITY_VECTORS:
        return INTENSITY_VECTORS[key]
    if strict:
        raise ValueError("Unrecognised intensity vector: %r" % (v,))
    return UNKNOWN_INTENSITY_ID


def calculate_intensity_d_correctness_score(preds, targets, d=1):
    return sum(
        1 for p, t in zip(preds, targets)
        if abs(get_intensity_id(t) - get_intensity_id(p)) <= d
    )


def calculate_intensity_custom_weighted_f1_measure(preds, targets):
    """Legacy ordered-intensity weighted F1, verbatim notebook logic."""
    whole, with_penalty, half_false = 1.0, 0, 1
    trues = {k: 0 for k in ('medium', 'medium-high', 'low', 'high', 'low-medium')}
    cnt = dict(trues)
    falses = dict(trues)
    preds_indices = np.argmax(preds, axis=-1)
    for i in range(len(preds_indices)):
        t = targets[i]
        p = preds_indices[i]
        if p == 0:
            if list(t) == [0, 0, 1]: falses['low'] += 1
            if list(t) in ([0, 1, 0], [0, 1, 1]): falses['low'] += half_false
        if p == 1:
            if list(t) == [0, 0, 1]: falses['medium'] += half_false
            if list(t) == [1, 0, 0]: falses['medium'] += half_false
        if p == 2:
            if list(t) in ([1, 0, 0], [1, 1, 0]): falses['high'] += 1
            if list(t) in ([0, 1, 1], [0, 1, 0]): falses['high'] += half_false
        key = {
            (1, 0, 0): 'low', (0, 1, 0): 'medium', (0, 0, 1): 'high',
            (1, 1, 0): 'low-medium', (0, 1, 1): 'medium-high',
        }.get(tuple(t))
        if key is None:
            continue
        cnt[key] += 1
        good = {
            'low': p == 0, 'medium': p == 1, 'high': p == 2,
            'low-medium': p in (0, 1), 'medium-high': p in (1, 2),
        }[key]
        if good:
            trues[key] += whole
    weighted, weights = 0.0, 0
    for k in trues:
        precision = trues[k] / (trues[k] + falses[k]) if (trues[k] + falses[k]) else 1
        recall = trues[k] / cnt[k] if cnt[k] else 1
        weighted += statistics.harmonic_mean([precision, recall]) * cnt[k]
        weights += cnt[k]
    return weighted / weights if weights else 0.0


def calculate_polarity_correctness_score(extracted_polarity_preds, extracted_polarity_targets):
    extracted_polarity_targets = np.argmax(extracted_polarity_targets, axis=-1)
    extracted_polarity_preds   = np.argmax(extracted_polarity_preds,   axis=-1)
    polarity_score = np.sum(extracted_polarity_preds == extracted_polarity_targets)
    return polarity_score

def calculate_polarity_metrics(preds, targets, decimals=6):
    batch_size = len(preds)

    extracted_polarity_targets = targets
    extracted_polarity_preds   = preds

    number_of_samples = batch_size

    polarity_acc = calculate_polarity_correctness_score(extracted_polarity_preds, extracted_polarity_targets) / number_of_samples
    polarity_weighted_f1 = calculate_polarity_f1_measure(extracted_polarity_preds, extracted_polarity_targets)

    return {
        'polarity_accuracy': np.round(polarity_acc, decimals),
        'polarity_weighted_f1': np.round(polarity_weighted_f1, decimals),
    }

def calculate_intensity_custom_correctness_score(extracted_intensity_preds, extracted_intensity_targets):
    extracted_intensity_preds_argmax = np.argmax(extracted_intensity_preds, axis=-1)
    intensity_custom_score = 0
    for i in range(len(extracted_intensity_preds_argmax)):
        if (extracted_intensity_targets[i, extracted_intensity_preds_argmax[i]] == 1):
            intensity_custom_score += 1
    return intensity_custom_score

def calculate_intensity_metrics(preds, targets, decimals=6):
    batch_size = len(preds)

    extracted_intensity_targets = targets
    extracted_intensity_preds = preds

    number_of_samples = batch_size

    intensity_acc    = calculate_intensity_d_correctness_score(extracted_intensity_preds, extracted_intensity_targets, d=0) / number_of_samples
    intensity_d1_acc = calculate_intensity_d_correctness_score(extracted_intensity_preds, extracted_intensity_targets, d=1) / number_of_samples
    intensity_d2_acc = calculate_intensity_d_correctness_score(extracted_intensity_preds, extracted_intensity_targets, d=2) / number_of_samples
    intensity_d3_acc = calculate_intensity_d_correctness_score(extracted_intensity_preds, extracted_intensity_targets, d=3) / number_of_samples
    intensity_d4_acc = calculate_intensity_d_correctness_score(extracted_intensity_preds, extracted_intensity_targets, d=4) / number_of_samples
    intensity_custom_acc = calculate_intensity_custom_correctness_score(extracted_intensity_preds, extracted_intensity_targets) / number_of_samples
    intensity_custom_weighted_f1 = calculate_intensity_custom_weighted_f1_measure(extracted_intensity_preds, extracted_intensity_targets)

    return {
        'intensity_accuracy': np.round(intensity_acc, decimals),
        'intensity_d1_accuracy': np.round(intensity_d1_acc, decimals),
        'intensity_d2_accuracy': np.round(intensity_d2_acc, decimals),
        'intensity_d3_accuracy': np.round(intensity_d3_acc, decimals),
        'intensity_d4_accuracy': np.round(intensity_d4_acc, decimals),
        'intensity_custom_accuracy': np.round(intensity_custom_acc, decimals),
        'intensity_custom_weighted_f1': np.round(intensity_custom_weighted_f1, decimals),
    }

def calculate_agnews_correctness_score(extracted_preds, extracted_targets):
    extracted_targets = np.argmax(extracted_targets, axis=-1)
    extracted_preds   = np.argmax(extracted_preds,   axis=-1)
    score = np.sum(extracted_preds == extracted_targets)
    return score

def calculate_agnews_metrics(preds, targets, decimals=6):
    batch_size = len(preds)

    extracted_targets = targets
    extracted_preds   = preds

    number_of_samples = batch_size

    acc = calculate_agnews_correctness_score(extracted_preds, extracted_targets) / number_of_samples
    weighted_f1 = calculate_agnews_f1_measure(extracted_preds, extracted_targets, average='weighted')
    macro_f1 = calculate_agnews_f1_measure(extracted_preds, extracted_targets, average='macro')

    return {
        'agnews_accuracy': np.round(acc, decimals),
        'agnews_weighted_f1': np.round(weighted_f1, decimals),
        'agnews_macro_f1': np.round(macro_f1, decimals),
    }
