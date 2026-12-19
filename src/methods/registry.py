"""Method registry for the released RASA implementations.

Every entry points to a real implementation in this repository. Methods whose
original source could not be confirmed are listed in ``UNAVAILABLE_SOURCES``
instead of being invented. ``scripts/run_method.py`` imports this registry so
method names cannot drift from the sampler implementations.

Usage (from the repository root):
    python -c "from src.methods.registry import list_methods; print(list_methods())"
    python scripts/run_method.py --list
    python scripts/run_method.py --method rasa --dataset MPQA-I --seeds 0,1,2,3,4

For full GPU training use ``scripts/run_variant.py``; its method table shares
the same vocabulary as this registry.
"""
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from . import ablations as A
from . import cfp_al_adapted as CFP
from . import promptal_adapted as PA
from . import query_core as QC
from . import rasa_sampler as R
# conditional_label_logprobs lives in src/methods/conditional_probability.py and
# requires torch; it is intentionally not imported at registry load time so the
# CPU-only method registry stays importable without a torch installation.

DATASETS = ("MPQA-T", "MPQA-P", "MPQA-I", "AGNEWS", "AMZN-EN")
SEEDS = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class MethodSpec:
    key: str
    display_name: str
    kind: str                 # 'sampler' or 'query'
    source: str               # repository path of the real implementation
    upstream: str             # provenance description
    entry: str                # callable name
    trainer_notebook: Optional[str] = None
    note: str = ""

    @property
    def paper_name(self) -> str:
        return self.display_name


def _specs() -> Tuple[MethodSpec, ...]:
    return (
        MethodSpec("rasa", "RASA", "sampler", "src/methods/rasa_sampler.py",
                   "released implementation",
                   "sample_rasa", "notebooks/rasa_main.ipynb",
                   "Proposed method; forward weight schedule 0.25 to 0.55."),
        MethodSpec("rep_clun", "Rep(En)-ClUn(En)", "sampler",
                   "src/methods/rasa_sampler.py", "released implementation",
                   "sample_kmeans_representative_then_entropy",
                   "notebooks/rasa_baselines_main.ipynb",
                   "Highest entropy inside each encoder cluster."),
        MethodSpec("random", "Random", "query", "src/methods/query_core.py",
                   "released implementation", "random_query",
                   "notebooks/rasa_baselines_main.ipynb",
                   "Fixed permutation; returns pool-order IDs."),
        MethodSpec("rep_un", "Rep(En)-Un", "query", "src/methods/query_core.py",
                   "released implementation", "entropy_query",
                   "notebooks/rasa_baselines_main.ipynb",
                   "Pool-wide entropy ranking with strict invalid-score rejection."),
        MethodSpec("rep_rep", "Rep(En)-Rep(En)", "sampler",
                   "src/methods/rasa_sampler.py", "released implementation",
                   "sample_kmeans_representative",
                   "notebooks/rasa_baselines_main.ipynb",
                   "Nearest-centroid sample per encoder cluster."),
        MethodSpec("cfp_al", "CFP-AL (adapted)", "query",
                   "src/methods/cfp_al_adapted.py", "authors' own adaptation",
                   "cfp_query", "notebooks/mpqa_i_cfp_al_adapted.ipynb",
                   "Adapted to FLAN-T5; end-to-end training entry is packaged."),
        MethodSpec("promptal", "PromptAL (adapted)", "sampler",
                   "src/methods/promptal_adapted.py", "authors' own adaptation",
                   "sample_promptal_adapted", "notebooks/mpqa_i_promptal_adapted.ipynb",
                   "Adapted to FLAN-T5; comparable to, not identical to, the original."),
        MethodSpec("fixed", "Fixed weight", "sampler", "src/methods/ablations.py",
                   "released implementation", "sample_ablation_variant[fixed]",
                   "notebooks/mpqa_i_fixed_weight.ipynb", ""),
        MethodSpec("reverse", "Reverse schedule", "sampler", "src/methods/ablations.py",
                   "released implementation", "sample_ablation_variant[reverse]",
                   "notebooks/mpqa_i_reverse_schedule.ipynb", ""),
        MethodSpec("no_warmup", "Without warm-up", "sampler", "src/methods/ablations.py",
                   "released implementation", "sample_ablation_variant[no_warmup]",
                   "notebooks/mpqa_i_without_warmup.ipynb", ""),
        MethodSpec("uniform", "Uniform treatment", "sampler", "src/methods/ablations.py",
                   "released implementation", "sample_ablation_variant[uniform]",
                   "notebooks/mpqa_i_uniform_treatment.ipynb",
                   "CPU sampler entry; end-to-end trainer is registered as mpqa_i_uniform_treatment."),
        MethodSpec("maxfallback", "Maximum-score fallback", "sampler",
                   "src/methods/ablations.py", "released implementation",
                   "sample_ablation_variant[maxfallback]",
                   "notebooks/mpqa_i_fallback.ipynb", ""),
        MethodSpec("seqprob_base", "SeqProb + base", "sampler",
                   "src/methods/ablations.py + src/methods/seqprob_embedding.py",
                   "released implementation", "sample_ablation_variant[seqprob_baseline]",
                   "notebooks/mpqa_i_seqprob_baseline.ipynb", ""),
        MethodSpec("seqprob_rasa", "SeqProb + RASA", "sampler",
                   "src/methods/ablations.py + src/methods/seqprob_embedding.py",
                   "released implementation", "sample_ablation_variant[seqprob_rasa]",
                   "notebooks/mpqa_i_seqprob_rasa.ipynb", ""),
    )


SPECS: Dict[str, MethodSpec] = {s.key: s for s in _specs()}

# Sources that could not be confirmed; no implementation is invented for them.
UNAVAILABLE_SOURCES = (
    "Per-dataset checkpoint-level raw traces (intentionally not shipped).",
)


def list_methods() -> str:
    lines = ["key | display name | kind | source | trainer notebook"]
    for s in SPECS.values():
        lines.append(" | ".join((s.key, s.display_name, s.kind, s.source,
                                 s.trainer_notebook or "-")))
    return "\n".join(lines)


def get_entry(key: str) -> Callable:
    """Return a callable ``(X, y, scores, encoder, ids, m, seed, iteration)``.

    Samplers return ``(sampled_X, sampled_y, rest_X, rest_y)``; query methods
    return selected IDs. The runner adapter normalises both forms.
    """
    if key not in SPECS:
        raise KeyError("Unknown method %r; see --list" % key)
    spec = SPECS[key]
    if spec.kind == "sampler" and "[" in spec.entry:
        variant = spec.entry.split("[", 1)[1].rstrip("]")
        def entry(X, y, scores, encoder, ids, m, seed=0, iteration=1, _v=variant):
            return A.sample_ablation_variant(X, y, (scores, encoder), m,
                                             seed=seed, iteration=iteration, variant=_v)
        return entry
    if key == "rasa":
        return lambda X, y, scores, encoder, ids, m, seed=0, iteration=1: \
            R.sample_rasa(X, y, (scores, encoder), m, seed=seed, iteration=iteration)
    if key == "rep_clun":
        return lambda X, y, scores, encoder, ids, m, seed=0, iteration=1: \
            R.sample_kmeans_representative_then_entropy(X, y, (scores, encoder), m, seed)
    if key == "rep_rep":
        # Rep(En)-Rep(En) clusters the ENCODER representations and selects the
        # record nearest each centroid (paper Sec. 3.2 / baseline description).
        return lambda X, y, scores, encoder, ids, m, seed=0, iteration=1: \
            R.sample_kmeans_representative(X, y, encoder, m, seed)
    if key == "promptal":
        # The adapted entry shares RASA's ClUn warm-up so the ONLY difference
        # from RASA is the acquisition rule from iteration >= warmup onward.
        return lambda X, y, scores, encoder, ids, m, seed=0, iteration=1: \
            PA.sample_promptal_adapted(
                X, y, (scores, encoder), m, seed=seed, iteration=iteration,
                clun_fn=R.sample_kmeans_representative_then_entropy)
    if key == "cfp_al":
        def cfp_entry(X, y, scores, encoder, ids, m, seed=0, iteration=1,
                      labeled_ids=None, labeled_features=None, labeled_logp=None):
            ids_out, _diagnostics = CFP.sample_cfp_al_adapted(
                X, y, (scores, encoder), m, seed=seed, iteration=iteration,
                labeled_ids=labeled_ids, labeled_features=labeled_features,
                labeled_logp=labeled_logp, pool_ids=ids)
            return ids_out
        return cfp_entry
    if key == "random":
        return lambda X, y, scores, encoder, ids, m, seed=0, iteration=1: \
            QC.random_query(ids, np.random.RandomState(seed).permutation(ids), m)
    if key == "rep_un":
        return lambda X, y, scores, encoder, ids, m, seed=0, iteration=1: \
            QC.entropy_query(scores, ids, m)[0]
    raise KeyError(spec.entry)
