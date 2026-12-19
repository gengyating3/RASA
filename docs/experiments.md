# Experiments

This document describes the experiment families, their registry keys, the
notebooks that execute them and the artifact names they produce. It is a
description of the released code, not a table of results: no numerical outcome,
per-seed curve or checkpoint is shipped with this repository.

All names, dataset routes, method routes and seed/preprocessing metadata are
defined in one place, `src/experiments.py`. The training runner
(`scripts/run_variant.py`), the batch driver (`scripts/run_all.sh`) and the
summariser (`scripts/summarize.py`) import that registry; there is no second
method table elsewhere in the repository.

## 1. Naming convention

Released artifacts are named

```
{dataset}_{method}_{preprocessing}_{seed_config}
```

* `dataset` is normalised to lower case with hyphens replaced by underscores
  (`MPQA-I` becomes `mpqa_i`).
* `method` is the algorithmically meaningful method name from the registry.
* `preprocessing` appears only for MPQA-I, the only dataset with a compound
  label ambiguity. It is either `original_mapping` or `normalized_mapping`.
* `seed_config` is `5seeds` for the default protocol and `smoke` for a
  two-iteration smoke test.

Examples:

```
mpqa_i_rasa_original_mapping_5seeds
mpqa_i_uniform_treatment_original_mapping_5seeds
agnews_rasa_5seeds
agnews_promptal_adapted_5seeds
mpqa_i_cfp_al_adapted_original_mapping_5seeds
```

The checkpoint written by a notebook is `<experiment_name>_checkpoint.json` in
`results/`. `scripts/summarize.py` resolves the same path through the registry,
so training and evaluation cannot drift to different filenames.

## 2. Default protocol

The released default uses five seeds, `SEEDS = (0, 1, 2, 3, 4)`, ten annotation
budgets per seed (`K = 10, 20, ..., 100`) and one representative batch per
budget. A run is complete only when all five seeds and all ten budgets are
present. The runner warns if a non-default seed count is requested; the
summariser refuses to report a partial run as a full result.

The number of seeds used by any archived run is historical metadata. It is not
encoded in the public defaults and is not reported in this repository.

## 3. Experiment families

Use `python scripts/run_variant.py --list` for the authoritative, machine-readable
table. The families are:

### 3.1 Main method and baseline

| Registry keys | Dataset | Method | Notebook |
|---|---|---|---|
| `rasa_mpqat`, `rasa_mpqap`, `rasa_mpqai`, `rasa_agnews`, `rasa_amzn` | MPQA-T, MPQA-P, MPQA-I, AGNEWS, AMZN-EN | `rasa` | `rasa_main.ipynb` / `rasa_amzn.ipynb` |
| `baseline_mpqat`, `baseline_mpqap`, `baseline_mpqai`, `baseline_agnews`, `baseline_amzn` | same five datasets | `rep_clun` | `rasa_baselines_main.ipynb` |

`Rep(En)-ClUn(En)` selects the highest-entropy item inside each encoder
cluster; it is the strongest packaged baseline and is the comparator used in
the primary tables.

### 3.2 Controlled ablations

| Registry key | Dataset | Sampling variant |
|---|---|---|
| `mpqa_i_fixed_weight` | MPQA-I | constant stage weight 0.40 |
| `mpqa_i_reverse_schedule` | MPQA-I | weight decreases from 0.55 to 0.25 |
| `mpqa_i_without_warmup` | MPQA-I | RASA schedule without the warm-up phase |
| `mpqa_i_fallback` | MPQA-I | maximum-score fallback when validity filtering empties the pool |
| `mpqa_i_seqprob_baseline` | MPQA-I | sequence-probability uncertainty, base weighting |
| `mpqa_i_seqprob_rasa` | MPQA-I | sequence-probability uncertainty, RASA weighting |
| `mpqa_p_reverse_schedule` | MPQA-P | decreasing weight schedule |
| `agnews_fixed_weight` | AGNEWS | constant stage weight 0.40 |
| `agnews_reverse_schedule` | AGNEWS | decreasing weight schedule |
| `agnews_without_warmup` | AGNEWS | RASA schedule without warm-up |
| `mpqa_p_fixed_weight` | MPQA-P | constant stage weight 0.40 |
| `mpqa_p_without_warmup` | MPQA-P | RASA schedule without the warm-up phase |
| `mpqa_i_uniform_treatment` | MPQA-I | uniform-entropy treatment of invalid class scores |

Each key has an end-to-end training notebook of the same basename in
`notebooks/`. The first ten variants use dedicated `AFL_METHOD` branches; the
last three use the archived `ABL_VARIANT` parameter (`fixed`, `no_warm` and
`uniform_invalid`). The archived MPQA-I uniform-treatment notebook uses the
same `original_mapping` preprocessing as the reported RASA and zero-entropy
fallback results. The implementations live in `src/methods/ablations.py`,
`src/methods/seqprob_embedding.py` and in the released notebooks; the notebook
supplies the training loop.

### 3.3 Adapted comparators

| Registry key | Method label | Notebook |
|---|---|---|
| `mpqa_i_promptal_adapted` | PromptAL (adapted) | `mpqa_i_promptal_adapted.ipynb` |
| `mpqa_i_promptal_validity_aware` | PromptAL validity-aware variant | `mpqa_i_promptal_validity_aware.ipynb` |
| `agnews_promptal_adapted` | PromptAL (adapted) | `agnews_promptal_adapted.ipynb` |
| `mpqa_i_cfp_al_adapted` | CFP-AL (adapted) | `mpqa_i_cfp_al_adapted.ipynb` |
| `agnews_cfp_al_adapted` | CFP-AL (adapted) | `agnews_cfp_al_adapted.ipynb` |

The two comparators are adaptations for FLAN-T5, not redistributions of the
original authors' software. PromptAL (adapted) implements the published
acquisition formula and the joint sampling mechanism but not the original
dynamic soft-prompt module. CFP-AL (adapted) implements the conditional-label-
probability criterion using `src/methods/cfp_al_adapted.py` and
`src/methods/query_core.py`. Both CFP-AL notebooks sit at the same directory
level as their PromptAL counterparts and are selected through the same
`AFL_METHOD` branch in the registry.

### 3.4 Sampler-only entries

`src/methods/registry.py` additionally exposes `random`, `rep_un`, `rep_rep`,
`uniform` and the ablation variants as samplers for CPU-level tests through
`scripts/run_method.py`. The `uniform` sampler entry is retained for CPU tests
and has no label preprocessing; the corresponding end-to-end experiment is
registered separately as `mpqa_i_uniform_treatment` with `original_mapping`.
`scripts/summarize.py` reports only entries with `trainer=True`.

## 4. Running one experiment

```bash
python scripts/run_variant.py --list
python scripts/run_variant.py rasa_mpqai MPQA-I full 5 --dry-run
python scripts/run_variant.py rasa_mpqai MPQA-I full 5
python scripts/run_variant.py cfp_al MPQA-I full 5 --label-version original_mapping
```

`--dry-run` prints the injected parameters, the selected `AFL_METHOD` and the
label version without launching a notebook. `cfp_al`, `promptal`, `fixed`,
`reverse`, `no_warmup`, `maxfallback`, `seqprob_base`, `seqprob_rasa`,
`mpqa_p_fixed`, `mpqa_p_no_warmup` and `uniform_treatment` are accepted as
short aliases; the registry key in the first column of `--list` is always
authoritative.

The notebook is executed with papermill into `outputs/`, and its checkpoint is
expected in `results/<experiment_name>_checkpoint.json`. Full runs require a
CUDA-capable environment and the datasets described in `data/README.md`.

## 5. Running all experiment groups

```bash
bash scripts/run_all.sh full 5 all
bash scripts/run_all.sh full 5 ablations
bash scripts/run_all.sh full 5 promptal dry-run
bash scripts/run_all.sh full 5 cfp_al
```

The scope (`all`, `main`, `ablations`, `promptal`, `cfp_al`) is applied to the
registry export, and sampler-only entries are skipped. The batch driver is a
convenience wrapper: it does not add any method or change any name.

## 6. Summarising results

```bash
python scripts/summarize.py --mode raw --group all
python scripts/summarize.py --mode raw --group cfp_al --strict
python scripts/summarize.py --mode table_2dp --group ablations
```

The summariser reads only from `results/`. It reports status first and numbers
second; a run without a complete checkpoint set appears as `MISSING`,
`INCOMPLETE`, `INVALID` or `CONFIG_MISMATCH` and is never zero-filled. See
`docs/reproducibility.md` for the metric definitions, the difference between
`raw` and table-recompute modes and the validation rules.
