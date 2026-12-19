"""Central registry for experiments, method routing and artifact naming.

``scripts/run_variant.py``, ``scripts/summarize.py``, ``scripts/run_all.sh``
and the test suite all import this module. A single registry keeps method
routing, output names and seed/preprocessing metadata consistent, so a training
run and its summary can never drift apart.

Naming convention
-----------------
Every released artifact is named

    {dataset}_{method}_{preprocessing}_{seed_config}

where ``preprocessing`` is omitted for datasets without compound-label
ambiguity (i.e. every dataset except MPQA-I). For example::

    mpqa_i_rasa_original_mapping_5seeds
    mpqa_i_uniform_treatment_original_mapping_5seeds
    agnews_rasa_5seeds
    agnews_promptal_adapted_5seeds

The default protocol uses five seeds ``(0, 1, 2, 3, 4)``. """
from dataclasses import dataclass
from typing import Dict

SEEDS = (0, 1, 2, 3, 4)
DEFAULT_PREPROCESSING = "original_mapping"   # configuration used by the study
MPQA_I_PREPROCESSINGS = ("original_mapping", "normalized_mapping")


@dataclass(frozen=True)
class ExperimentSpec:
    key: str
    display_name: str
    method: str
    notebook: str          # notebook basename WITHOUT .ipynb
    afl_method: str        # AFL_METHOD selecting the intended branch
    dataset: str
    trainer: bool = True
    preprocessing: str = "n/a"
    note: str = ""
    abl_variant: str = ""   # server-side ABL_VARIANT for archived ablation notebooks

    # Backward-compatible derived attributes. They are computed from the single
    # source of truth above so callers (runner, summariser, tests) cannot drift.
    @property
    def paper_name(self) -> str:
        return self.display_name

    @property
    def label_version(self) -> str:
        return self.preprocessing

    @property
    def checkpoint_names(self):
        return (build_name(self.dataset, self.method, 5, self.preprocessing) + "_checkpoint",)

    @property
    def source(self) -> str:
        return self.notebook or "src/methods/registry.py"


def build_name(dataset: str, method: str, seeds: int = 5,
               preprocessing: str = "n/a", smoke: bool = False) -> str:
    """Canonical artifact name: {dataset}_{method}_{preprocessing}_{seed_config}.

    ``preprocessing`` is included only for MPQA-I (the only dataset with a
    compound-label ambiguity); other datasets use no preprocessing field.
    """
    ds = dataset.lower().replace("-", "_")
    m = method.lower().replace("-", "_").replace("(", "").replace(")", "")
    parts = [ds, m]
    if dataset == "MPQA-I" and preprocessing not in ("n/a", "", None):
        parts.append(str(preprocessing).lower())
    parts.append("smoke" if smoke else "%dseeds" % seeds)
    return "_".join(parts)


def exp_name(dataset: str, method: str, seeds: int = 5, smoke: bool = False,
             preprocessing: str = "n/a") -> str:
    """EXPERIMENT_NAME injected into the notebook (identical to build_name)."""
    return build_name(dataset, method, seeds, preprocessing, smoke)


# (key, display, method, dataset, afl_method, notebook, preprocessing)
_MAIN = (
    ("rasa_mpqat",      "MPQA-T / RASA",             "rasa",     "MPQA-T",  "RASA",             "rasa_main",           "n/a"),
    ("baseline_mpqat",  "MPQA-T / Rep(En)-ClUn(En)", "rep_clun", "MPQA-T",  "Rep(En)-ClUn(En)",  "rasa_baselines_main", "n/a"),
    ("rasa_mpqap",      "MPQA-P / RASA",             "rasa",     "MPQA-P",  "RASA",             "rasa_main",           "n/a"),
    ("baseline_mpqap",  "MPQA-P / Rep(En)-ClUn(En)", "rep_clun", "MPQA-P",  "Rep(En)-ClUn(En)",  "rasa_baselines_main", "n/a"),
    ("rasa_mpqai",      "MPQA-I / RASA",             "rasa",     "MPQA-I",  "RASA",             "rasa_main",           DEFAULT_PREPROCESSING),
    ("baseline_mpqai",  "MPQA-I / Rep(En)-ClUn(En)", "rep_clun", "MPQA-I",  "Rep(En)-ClUn(En)",  "rasa_baselines_main", DEFAULT_PREPROCESSING),
    ("rasa_agnews",     "AGNEWS / RASA",             "rasa",     "AGNEWS",  "RASA",             "rasa_main",           "n/a"),
    ("baseline_agnews", "AGNEWS / Rep(En)-ClUn(En)", "rep_clun", "AGNEWS",  "Rep(En)-ClUn(En)",  "rasa_baselines_main", "n/a"),
    ("rasa_amzn",       "AMZN-EN / RASA",            "rasa",     "AMZN-EN", "RASA",             "rasa_amzn",       "n/a"),
    ("baseline_amzn",   "AMZN-EN / Rep(En)-ClUn(En)","rep_clun", "AMZN-EN", "Rep(En)-ClUn(En)",  "rasa_baselines_main", "n/a"),
)

# Algorithmically meaningful ablation names.
_ABLATIONS = (
    ("mpqa_i_fixed_weight",     "MPQA-I / Fixed weight",           "fixed_weight",     "MPQA-I", "FIXED_WEIGHT",       "mpqa_i_fixed_weight",     DEFAULT_PREPROCESSING),
    ("mpqa_i_reverse_schedule", "MPQA-I / Reverse schedule",       "reverse_schedule", "MPQA-I", "REVERSE_SCHEDULE",   "mpqa_i_reverse_schedule", DEFAULT_PREPROCESSING),
    ("mpqa_i_without_warmup",   "MPQA-I / Without warm-up",        "without_warmup",   "MPQA-I", "NO_WARMUP",          "mpqa_i_without_warmup",   DEFAULT_PREPROCESSING),
    ("mpqa_i_fallback",         "MPQA-I / Zero-entropy fallback", "fallback",         "MPQA-I", "MAX_SCORE_FALLBACK", "mpqa_i_fallback",         DEFAULT_PREPROCESSING),
    ("mpqa_i_seqprob_baseline", "MPQA-I / SeqProb + base",         "seqprob_baseline", "MPQA-I", "SEQPROB_BASELINE",   "mpqa_i_seqprob_baseline", DEFAULT_PREPROCESSING),
    ("mpqa_i_seqprob_rasa",     "MPQA-I / SeqProb + RASA",         "seqprob_rasa",     "MPQA-I", "SEQPROB_RASA",       "mpqa_i_seqprob_rasa",     DEFAULT_PREPROCESSING),
    ("mpqa_p_reverse_schedule", "MPQA-P / Reverse schedule",       "reverse_schedule", "MPQA-P", "REVERSE_SCHEDULE",   "mpqa_p_reverse_schedule", "n/a"),
    ("agnews_fixed_weight",     "AGNEWS / Fixed weight",           "fixed_weight",     "AGNEWS", "FIXED_WEIGHT",       "agnews_fixed_weight",     "n/a"),
    ("agnews_reverse_schedule", "AGNEWS / Reverse schedule",       "reverse_schedule", "AGNEWS", "REVERSE_SCHEDULE",   "agnews_reverse_schedule", "n/a"),
    ("agnews_without_warmup",   "AGNEWS / Without warm-up",        "without_warmup",   "AGNEWS", "NO_WARMUP",          "agnews_without_warmup",   "n/a"),
)

_PROMPTAL = (
    ("mpqa_i_promptal_adapted",        "MPQA-I / PromptAL (adapted)",      "promptal_adapted",        "MPQA-I", "PROMPTAL_ADAPTED",        "mpqa_i_promptal_adapted",        DEFAULT_PREPROCESSING),
    ("mpqa_i_promptal_validity_aware", "MPQA-I / PromptAL validity-aware", "promptal_validity_aware", "MPQA-I", "PROMPTAL_VALIDITY_AWARE", "mpqa_i_promptal_validity_aware", DEFAULT_PREPROCESSING),
    ("agnews_promptal_adapted",        "AGNEWS / PromptAL (adapted)",      "promptal_adapted",        "AGNEWS", "PROMPTAL_ADAPTED",        "agnews_promptal_adapted",        "n/a"),
)

# CFP-AL adaptation: packaged at the same level as PromptAL (adapted), with an
# end-to-end training notebook reconstructed from the authors' own query code.
_CFP = (
    ("mpqa_i_cfp_al_adapted", "MPQA-I / CFP-AL (adapted)", "cfp_al_adapted", "MPQA-I", "CFP_AL_ADAPTED", "mpqa_i_cfp_al_adapted", DEFAULT_PREPROCESSING),
    ("agnews_cfp_al_adapted", "AGNEWS / CFP-AL (adapted)", "cfp_al_adapted", "AGNEWS", "CFP_AL_ADAPTED", "agnews_cfp_al_adapted", "n/a"),
)

# Archived server ablation notebooks whose variant is selected by ABL_VARIANT
# rather than by a dedicated AFL_METHOD branch. Their notebooks are copied from
# the authors' read-only experiment outputs and cleaned for release.
_ABLATIONS_SERVER = (
    ("mpqa_p_fixed_weight",    "MPQA-P / Fixed weight",      "fixed_weight",     "MPQA-P", "RASA", "mpqa_p_fixed_weight",    "n/a",                   "fixed"),
    ("mpqa_p_without_warmup",  "MPQA-P / Without warm-up",   "without_warmup",   "MPQA-P", "RASA", "mpqa_p_without_warmup",  "n/a",                   "no_warm"),
    ("mpqa_i_uniform_treatment", "MPQA-I / Uniform treatment", "uniform_treatment", "MPQA-I", "RASA", "mpqa_i_uniform_treatment", "original_mapping", "uniform_invalid"),
)

_SAMPLERS = (
    ("rasa",     "RASA",             "rasa",     "MPQA-I", "RASA",             "rasa_main",          DEFAULT_PREPROCESSING),
    ("rep_clun", "Rep(En)-ClUn(En)", "rep_clun", "MPQA-I", "Rep(En)-ClUn(En)", "rasa_baselines_main", DEFAULT_PREPROCESSING),
    ("random",   "Random",           "random",   "MPQA-I", "Random",           "rasa_baselines_main", DEFAULT_PREPROCESSING),
    ("rep_un",   "Rep(En)-Un",       "rep_un",   "MPQA-I", "Rep(En)-Un",       "rasa_baselines_main", DEFAULT_PREPROCESSING),
    ("rep_rep",  "Rep(En)-Rep(En)",  "rep_rep",  "MPQA-I", "Rep(En)-Rep(En)",  "rasa_baselines_main", DEFAULT_PREPROCESSING),
)

_SAMPLER_ONLY = (
    ("uniform", "Uniform treatment", "uniform", "MPQA-I", "UNIFORM_TREATMENT", "n/a"),
)


def _add(out, rows):
    for row in rows:
        key, display, method, ds, afl, nb, pre = row[:7]
        variant = row[7] if len(row) > 7 else ""
        out[key] = ExperimentSpec(key, display, method, nb, afl, ds, True, pre,
                                  "", variant)


def _build() -> Dict[str, ExperimentSpec]:
    out: Dict[str, ExperimentSpec] = {}
    _add(out, _MAIN)
    _add(out, _ABLATIONS)
    _add(out, _ABLATIONS_SERVER)
    _add(out, _PROMPTAL)
    _add(out, _CFP)
    _add(out, _SAMPLERS)
    for key in ("random","rep_un","rep_rep"):
        ref=out[key]
        name="agnews_"+key
        out[name]=ExperimentSpec(name,"AGNEWS / "+ref.display_name,ref.method,
                                 ref.notebook,ref.afl_method,"AGNEWS")
    for key, display, method, ds, afl, pre in _SAMPLER_ONLY:
        out[key] = ExperimentSpec(key, display, method, "", afl, ds, False, pre,
                                  "Sampler entry only; no end-to-end trainer is packaged.")
    return out


EXPERIMENTS: Dict[str, ExperimentSpec] = _build()


def resolve(key: str) -> ExperimentSpec:
    if key not in EXPERIMENTS:
        raise KeyError("Unknown experiment %r; see --list" % key)
    return EXPERIMENTS[key]


def promptal_route(notebook_basename: str) -> str:
    mapping = {
        "mpqa_i_promptal_adapted": "PROMPTAL_ADAPTED",
        "mpqa_i_promptal_validity_aware": "PROMPTAL_VALIDITY_AWARE",
        "agnews_promptal_adapted": "PROMPTAL_ADAPTED",
    }
    if notebook_basename not in mapping:
        raise KeyError("No PromptAL route for %r" % notebook_basename)
    return mapping[notebook_basename]


def list_experiments() -> str:
    head = "key | dataset | method | AFL_METHOD | ABL_VARIANT | preprocessing | trainer | notebook"
    lines = [head]
    for s in EXPERIMENTS.values():
        lines.append(" | ".join((s.key, s.dataset, s.method, s.afl_method or "-",
                                 s.abl_variant or "-", s.preprocessing,
                                 "yes" if s.trainer else "sampler-only",
                                 s.notebook or "-")))
    return "\n".join(lines)

PAPER = {k:v for k,v in EXPERIMENTS.items()
         if v.trainer and k not in ('rasa','rep_clun','mpqa_i_promptal_validity_aware')}
