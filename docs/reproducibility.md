# Reproducibility

This document specifies the behaviour that the released code is expected to
have, the checks that verify it and the limitations that remain. It describes
the code and the protocol; it does not publish experimental results.

## 1. Single source of truth

`src/experiments.py` is the only registry for experiment keys, dataset names,
method names, AFL branch identifiers, notebook basenames, preprocessing modes
and checkpoint names. `src/methods/registry.py` is the only registry for
callable sampler/query entries used by CPU-level tests. The runner, batch
driver, summariser and tests all import those modules. Adding a method to a
script without adding it to a registry is a code-review error, not a supported
extension path.

Every released artifact follows `{dataset}_{method}_{preprocessing}_{seed_config}`
and every checkpoint is `<experiment_name>_checkpoint.json` in `results/`.
`scripts/run_variant.py` computes the name from the registry; the notebook
writes to that name; `scripts/summarize.py` resolves the same name from the
same registry. There is no second filename constant.

## 2. Default protocol

| Setting | Released default |
|---|---|
| Seeds | `0, 1, 2, 3, 4` (five) |
| Annotation budgets | `K = 10, 20, ..., 100` (ten) |
| Batch size | 10 labelled items per budget |
| Warm-up | first three iterations for RASA |
| RASA weight schedule | 0.25 to 0.55 over the adaptive stage (mean 0.40) |
| Base model | FLAN-T5-base |
| Main metric field | `eval_main_metric` (micro-F1 in the released configuration) |
| MPQA-I label version | `original_mapping` |
| Output directory | `results/` for checkpoints, `outputs/` for executed notebooks |

Historical runs may have used a different number of seeds. That is a property
of an archived checkpoint, not of this release. The public code never changes
a historical run into a five-seed result and never presents a non-five-seed
run as if it satisfied the default protocol.

## 3. Evaluation metrics

### 3.1 Per-budget metric

The primary value is `eval_main_metric` at each budget K. In the released
configuration this field stores micro-F1 as a fraction in `[0, 1]`; the loading
function multiplies by 100 for reporting, so all curves and AULCs are on a
0-100 scale.

### 3.2 Adaptive-stage AULC

The formal auxiliary metric is the trapezoidal area under the learning curve
over the adaptive stage `K = 40..100`, normalised by the number of intervals:

```
AULC_40_100 = trapz(K=40..100) / 6
```

With a step of 10 there are seven budget points and six intervals, which is
the same as dividing the raw trapezoid sum by 60.

Two additional integrals are reported for sensitivity checks:

* `AULC_30_100 = trapz(K=30..100) / 7` (eight points, seven intervals);
* `AULC_full = trapz(K=10..100) / 9` (ten points, nine intervals) — legacy
  provenance only, not the formal metric.

The interval is fixed. The code never widens or narrows the adaptive stage to
fit whatever budgets happen to be present in a file.

### 3.3 Reporting modes

| Mode | Procedure | Use |
|---|---|---|
| `raw` | integrate each unrounded seed curve first, then mean and sample SD across seeds | **formal statistic; code default** |
| `paper_1dp` | round each seed's curve to 1 dp, then integrate, then mean/SD | cross-check of a reported value |
| `paper_2dp` | round each seed's curve to 2 dp, then integrate, then mean/SD | cross-check of a reported value |
| `table_1dp` | average seeds at each budget, round each budget mean to 1 dp, then integrate and round the AULC to 2 dp | cross-check computed from displayed table numbers |
| `table_2dp` | same as `table_1dp` with 2 dp budget means | cross-check computed from displayed table numbers |

The `paper_*` and `table_*` modes are not statistical alternatives. They exist
to explain a small gap between a reported table and a re-integration of the
underlying curves. `raw` is the only mode used for reported means and SDs.

SD is the sample standard deviation (`ddof = 1`) over complete seeds. A run
with a single seed has no SD and is printed as `NA` rather than `0.00`.

## 4. Completeness validation

`src/evaluation/aulc.py::check_completeness` returns one of five statuses:

| Status | Meaning |
|---|---|
| `COMPLETE` | every expected seed appears exactly once, every budget is present, every value is finite and in range |
| `MISSING` | the checkpoint file or a requested seed is absent |
| `INCOMPLETE` | a seed has fewer than ten rounds or one or more budget values are `None` |
| `INVALID` | NaN, Inf, non-numeric value, out-of-range metric, duplicate or unordered budget points |
| `CONFIG_MISMATCH` | explicit seed IDs or checkpoint configuration disagree with the registry |

The validation checks the following, in order:

1. duplicate seed IDs in the request;
2. duplicate seed IDs in the checkpoint and mismatch against the expected IDs;
3. dataset / method / label-preprocessing fields against the expected values
   when provenance is supplied;
4. missing seeds;
5. round count per seed;
6. missing budget values;
7. NaN, Inf, non-numeric values and values outside `[0, 100]`.

Nothing is interpolated, zero-filled or estimated. `scripts/summarize.py`
prints the reasons to standard error and withholds all AULC numbers for any
run whose status is not `COMPLETE`. With `--strict`, any non-complete run makes
the command exit non-zero.

## 5. MPQA-I label isolation

MPQA-I raw labels include the compound forms `low-medium` and `medium-high`.
Two preprocessing versions are defined:

* `original_mapping` — the original notebook mapping. Hyphenated forms are not
  merged into the spaced class names. This is the released default.
* `normalized_mapping` — `normalize_intensity_label` canonicalises hyphens and
  whitespace before mapping. This is a new preprocessing version, not a
  re-run of the default.

The version is a notebook parameter (`MPQA_I_LABEL_VERSION`), an
`ExperimentSpec` field and a component of the artifact name. It is also passed
to the AULC configuration check. Checkpoints, notebooks and summary rows from
different versions must not be merged, continued into one another or compared
as replications of each other. The two versions have separate registry entries
and separate artifact names by construction.

## 6. Verification performed on this repository

The repository ships `tests/test_reproducibility.py` together with the
pre-existing method and comprehensive test modules. The checks cover:

* naming format, five-seed default and uniqueness of artifact names;
* equivalence of `build_name` / `exp_name` and the runner's injected name;
* PromptAL and CFP-AL routing through `AFL_METHOD`;
* sampler-only entries appearing in the method registry but not in the
  summariser;
* MPQA-I label-version isolation and isolation of checkpoint names;
* AULC arithmetic, table-recompute behaviour and SD convention;
* completeness detection for missing seeds, short curves, NaN, Inf,
  out-of-range values, duplicate budgets and configuration mismatch.

Run them from the repository root with an environment containing numpy and
scipy:

```bash
python -m pytest -q tests
python scripts/run_method.py --list
python scripts/run_variant.py --list
python scripts/run_all.sh full 5 all dry-run
```

The CPU sampler checks and dry runs require no GPU and write no results. Full
training requires a CUDA-capable PyTorch installation and the datasets.

## 7. Known limitations

1. **No data or checkpoints are shipped.** Results cannot be regenerated
   without the processed datasets. Dataset provenance and licence terms are the
   authors' responsibility; see `DATA.md` and `THIRD_PARTY_NOTICES.md`.
2. **No GPU re-execution is included in the repository tests.** The numerical
   identity of archived runs is not established by ship-time tests; only code
   paths, names, routing and metric arithmetic are verified here.
3. **Checkpoint provenance fields are optional in older files.** When a
   checkpoint has no explicit seed IDs or configuration block, the code does
   not fabricate them; `CONFIG_MISMATCH` is available for callers that require
   provenance.
4. **PromptAL (adapted) and CFP-AL (adapted) are FLAN-T5 adaptations.** They
   implement published acquisition criteria but are not the original software
   distributions and should be cited accordingly.
5. **The repository is released under the MIT License.** `LICENSE` contains the
   full MIT text; third-party assets and datasets are listed in
   `THIRD_PARTY_NOTICES.md`.
