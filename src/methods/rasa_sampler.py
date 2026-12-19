"""RASA acquisition function (the proposed method).

Validity-aware uncertainty + K-means representativeness, with a ClUn warm-up
and a stage-adaptive uncertainty weight scheduled 0.25 -> 0.55.

Extracted verbatim from the experiment notebook's sampling cells, so the
released code is identical to the code that produced the reported results.
The module-level constants below mirror the notebook's parameters; override
them directly (or via ``configure``) before use.

Data loading, model training and evaluation are in ``notebooks/`` (the
end-to-end reproduction entry point).
"""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min

# ---- notebook-equivalent parameters (defaults = reported settings) ----
NUMBER_OF_SAMPLES_PER_ITERATION = 10   # scalar batch size; notebook may expand it to a per-iteration list
RA_WARMUP_ITERATIONS = 3
RA_VALID_SCORE_EPS = 1e-8
SAMPLING_ITERATIONS = 10
RA_UNCERTAINTY_START = 0.25
RA_UNCERTAINTY_END = 0.55
KMEANS_INIT = "random"
KMEANS_CENTROID_SEEDS = 10
KMEANS_ALGORITHM = "lloyd"

_CONFIG_KEYS = {
    "number_of_samples_per_iteration": "NUMBER_OF_SAMPLES_PER_ITERATION",
    "ra_warmup_iterations": "RA_WARMUP_ITERATIONS",
    "ra_valid_score_eps": "RA_VALID_SCORE_EPS",
    "sampling_iterations": "SAMPLING_ITERATIONS",
    "ra_uncertainty_start": "RA_UNCERTAINTY_START",
    "ra_uncertainty_end": "RA_UNCERTAINTY_END",
    "kmeans_init": "KMEANS_INIT",
    "kmeans_centroid_seeds": "KMEANS_CENTROID_SEEDS",
    "kmeans_algorithm": "KMEANS_ALGORITHM",
}

def configure(**kwargs):
    """Override notebook parameters by keyword (keys mirror notebook names)."""
    g = globals()
    for key, value in kwargs.items():
        if key not in _CONFIG_KEYS:
            raise KeyError("Unknown parameter: %s" % key)
        g[_CONFIG_KEYS[key]] = value


def _as_count(value):
    """Normalise a batch-size argument to a positive int.

    The notebook stores a per-iteration list, while the released module uses a
    scalar. Both are accepted so a direct default call never fails on slicing.
    """
    if isinstance(value, (list, tuple, np.ndarray)):
        value = value[0]
    return int(value)


def sample_entropy(X, y, emb, number_of_samples=NUMBER_OF_SAMPLES_PER_ITERATION, seed=0, encoder_emb=None):
    number_of_samples = _as_count(number_of_samples)
    entropies = - np.sum(emb * np.log(emb), axis=1)
    sorted_ids = np.argsort(entropies)
    sampled_ids = sorted_ids[-number_of_samples:]  # highest-entropy (most uncertain) M candidates

    sampled_encoder_emb = []
    sampled_X = []
    sampled_y = []
    rest_X = []
    rest_y = []

    for id in range(len(X)):
        if id in sampled_ids:
            if encoder_emb is not None:
                sampled_encoder_emb.append(encoder_emb[id])
            sampled_X.append(X[id])
            sampled_y.append(y[id])
        else:
            rest_X.append(X[id])
            rest_y.append(y[id])

    if encoder_emb is not None:
        return sampled_X, sampled_y, rest_X, rest_y, np.array(sampled_encoder_emb)

    return sampled_X, sampled_y, rest_X, rest_y

def sample_kmeans_representative(X, y, emb, number_of_samples=NUMBER_OF_SAMPLES_PER_ITERATION, seed=0):
    number_of_samples = _as_count(number_of_samples)
    km = KMeans(n_clusters=number_of_samples, init=KMEANS_INIT, n_init=KMEANS_CENTROID_SEEDS, max_iter=300, random_state=seed, algorithm=KMEANS_ALGORITHM)
    km.fit(emb)
    centers = np.array(km.cluster_centers_)
    cluster_ids, cluster_sizes = np.unique(km.labels_, return_counts=True)
    print(f"Number of elements assigned to each cluster: {cluster_sizes}")

    sampled_X = []
    sampled_y = []
    rest_X = []
    rest_y = []

    for cluster_id in cluster_ids:
        cluster_emb = emb[km.labels_ == cluster_id]
        selected_ids = np.arange(len(emb))[km.labels_ == cluster_id]
        closests, distances = pairwise_distances_argmin_min(centers[cluster_id:cluster_id+1], cluster_emb)
        closest = closests[0]
        sampled_X.append(X[selected_ids[closest]])   # representative nearest the centroid
        sampled_y.append(y[selected_ids[closest]])
        for i, id in enumerate(selected_ids):
            if i != closest:
                rest_X.append(X[id])
                rest_y.append(y[id])

    return sampled_X, sampled_y, rest_X, rest_y

def sample_kmeans_representative_then_entropy(X, y, emb, number_of_samples=NUMBER_OF_SAMPLES_PER_ITERATION, seed=0):
    number_of_samples = _as_count(number_of_samples)

    if type(emb).__name__ == 'tuple':
        kmeans_emb = emb[1] # Encoder
        entropy_emb = emb[0] # Scores
    else:
        kmeans_emb = emb # Scores
        entropy_emb = emb # Scores
    km = KMeans(n_clusters=number_of_samples, init=KMEANS_INIT, n_init=KMEANS_CENTROID_SEEDS, max_iter=300, random_state=seed, algorithm=KMEANS_ALGORITHM)
    km.fit(kmeans_emb)
    centers = np.array(km.cluster_centers_)
    cluster_ids, cluster_sizes = np.unique(km.labels_, return_counts=True)
    print(f"Number of elements assigned to each cluster: {cluster_sizes}")

    sampled_X = []
    sampled_y = []
    rest_X = []
    rest_y = []
    for cluster_id in cluster_ids:

        cluster_entropy_emb = entropy_emb[km.labels_ == cluster_id]
        selected_ids = np.arange(len(entropy_emb))[km.labels_ == cluster_id]
        cluster_X = []
        cluster_y = []
        for id in selected_ids:
            cluster_X.append(X[id])
            cluster_y.append(y[id])
        one_sampled_X, one_sampled_y, rest_cluster_X, rest_cluster_y = sample_entropy(cluster_X, cluster_y, cluster_entropy_emb, 1, seed)

        sampled_X += one_sampled_X
        sampled_y += one_sampled_y
        rest_X += rest_cluster_X
        rest_y += rest_cluster_y

    return sampled_X, sampled_y, rest_X, rest_y

def _ra_minmax(values, mask=None):
    values = np.asarray(values, dtype=np.float64)
    result = np.zeros_like(values)
    active = np.ones(len(values), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if not np.any(active):
        return result
    lo, hi = values[active].min(), values[active].max()
    if hi - lo >= 1e-12:
        result[active] = (values[active] - lo) / (hi - lo)
    return result

def replay(labels, proximity, entropy, valid, weight, n_classes):
    """Count cluster winners that change with the same scores, groups and tie order."""
    def winners(u):
        score=(1-weight)*proximity+weight*u
        groups=[np.flatnonzero(labels==g) for g in np.unique(labels)]
        return np.array([i[np.argmax(score[i])] for i in groups])
    original=winners(_ra_minmax(entropy,valid))
    zero=winners(_ra_minmax(np.where(valid,entropy,0.)))
    uniform=winners(_ra_minmax(np.where(valid,entropy,np.log(n_classes))))
    return dict(zero_changes=int(np.sum(zero!=original)),
                valid_pair_changes=int(np.sum((zero!=original)&valid[zero]&valid[original])),
                uniform_changes=int(np.sum(uniform!=original)))


def sample_rasa(X, y, emb, number_of_samples, seed=0, iteration=1, trace=None):
    if not isinstance(emb, tuple) or len(emb) != 2:
        raise ValueError('RASA expects (class_scores, encoder_embeddings).')

    if iteration < RA_WARMUP_ITERATIONS:
        print(f'RASA warm-up: ClUn policy (iteration={iteration})')
        return sample_kmeans_representative_then_entropy(
            X, y, emb, number_of_samples, seed
        )

    raw_scores = np.asarray(emb[0], dtype=np.float64)
    encoder = np.asarray(emb[1], dtype=np.float64)
    n = len(X)
    m = min(number_of_samples, n)

    row_sum = raw_scores.sum(axis=1)
    valid = np.isfinite(raw_scores).all(axis=1) & (row_sum > RA_VALID_SCORE_EPS)
    probabilities = np.zeros_like(raw_scores)
    probabilities[valid] = raw_scores[valid] / row_sum[valid, None]
    entropy = np.zeros(n, dtype=np.float64)
    entropy[valid] = -np.sum(
        probabilities[valid] * np.log(np.clip(probabilities[valid], 1e-12, None)),
        axis=1,
    )
    uncertainty = _ra_minmax(entropy, valid)

    km = KMeans(
        n_clusters=m, init=KMEANS_INIT, n_init=KMEANS_CENTROID_SEEDS,
        max_iter=300, random_state=seed, algorithm=KMEANS_ALGORITHM
    ).fit(encoder)
    centre_distance = np.linalg.norm(encoder - km.cluster_centers_[km.labels_], axis=1)
    representativeness = 1.0 - _ra_minmax(centre_distance)

    adaptive_span = max(SAMPLING_ITERATIONS - RA_WARMUP_ITERATIONS - 1, 1)
    stage = np.clip((iteration - RA_WARMUP_ITERATIONS) / adaptive_span, 0.0, 1.0)
    w_uncertainty = RA_UNCERTAINTY_START + stage * (
        RA_UNCERTAINTY_END - RA_UNCERTAINTY_START
    )
    w_representative = 1.0 - w_uncertainty
    hybrid = w_representative * representativeness + w_uncertainty * uncertainty
    if trace is not None:
        trace.update(replay(km.labels_,representativeness,entropy,valid,
                            w_uncertainty,raw_scores.shape[1]))

    selected = []
    for cluster_id in np.unique(km.labels_):
        members = np.flatnonzero(km.labels_ == cluster_id)
        if len(members) == 0:
            continue  # empty cluster (fewer occupied clusters than m): skip
        selected.append(int(members[np.argmax(hybrid[members])]))

    selected_set = set(selected)
    sampled_X = [X[i] for i in selected]
    sampled_y = [y[i] for i in selected]
    rest_X = [X[i] for i in range(n) if i not in selected_set]
    rest_y = [y[i] for i in range(n) if i not in selected_set]
    print(
        f'RASA: iteration={iteration}, valid_scores={valid.sum()}/{n}, '
        f'uncertainty_weight={w_uncertainty:.3f}, '
        f'representativeness_weight={w_representative:.3f}'
    )
    return sampled_X, sampled_y, rest_X, rest_y
