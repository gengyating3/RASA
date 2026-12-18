# RASA

RASA is an active few-shot text classification method that combines validity-aware
uncertainty estimation with representativeness-aware batch selection and a
stage-adaptive weighting schedule. It is implemented on top of FLAN-T5-base and
selects diverse batches with clustering-based sampling.

## 1. Overview

Active learning for text classification must cope with unreliable model scores
early in the loop and redundant selections within a batch. RASA addresses both
by (i) estimating uncertainty only over valid score rows, (ii) selecting one
representative item per encoder cluster, and (iii) gradually shifting the
sampling emphasis from representativeness to uncertainty across rounds. The
repository provides the method, comparator baselines, ablations and the
evaluation code needed to reproduce the reported experiments.

## 2. Method

RASA uses FLAN-T5-base as both classifier and sentence encoder. At each
annotation budget a candidate batch is chosen by a weighted combination of:

- **validity-aware uncertainty**: entropy from row-normalised class
  probabilities, with invalid or all-zero score rows excluded rather than
  treated as maximum entropy;
- **representativeness**: distance to the nearest cluster centre in encoder
  space, computed with k-means;
- **stage-adaptive weighting**: a forward schedule in which the weight on
  uncertainty rises from 0.25 to 0.55 while the weight on representativeness
  falls from 0.75 to 0.45 over the adaptive stage (mean uncertainty weight
  0.40), with a warm-up phase that uses the clustering-then-entropy policy.

Two adapted comparators are provided. **PromptAL (adapted)** implements the
published acquisition formula for FLAN-T5, preserves the joint sampling
mechanism and cold-start setting, and applies the same invalid-score rule; it
is comparable to but not identical to the original PromptAL and does not
implement the original dynamic soft-prompt module. **CFP-AL (adapted)**
implements the conditional-label-probability criterion with the same FLAN-T5
adaptation. Both ship with end-to-end training notebooks at the same level as
RASA.

## 3. Repository Structure

```
RASA/
├── README.md
├── LICENSE
├── requirements.txt
├── requirements-lock.txt
├── .gitignore
├── data/README.md
├── docs/experiments.md
├── docs/reproducibility.md
├── src/
│   ├── experiments.py
│   ├── methods/
│   │   ├── rasa_sampler.py
│   │   ├── ablations.py
│   │   ├── baselines.py
│   │   ├── promptal_adapted.py
│   │   ├── cfp_al_adapted.py
│   │   ├── conditional_probability.py
│   │   └── seqprob_embedding.py
│   ├── preprocessing/dataset.py
│   └── evaluation/{aulc.py,metrics.py}
├── notebooks/
├── scripts/{run_variant.py,run_method.py,run_all.sh,summarize.py}
└── tests/
```

All routing, artifact names and seed/preprocessing metadata come from the
single registry `src/experiments.py`. Artifacts are named
`{dataset}_{method}_{preprocessing}_{seed_config}`; the preprocessing field is
used only for MPQA-I.

## 4. Installation

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m ipykernel install --user --name python3
```

The experiments were run with Python 3.10, PyTorch 2.2.1, Transformers 4.33.3
and scikit-learn 1.3.0. Exact versions are in `requirements-lock.txt`. GPU
training additionally requires a CUDA-compatible PyTorch build.

## 5. Dataset Preparation

Place each dataset under `data/<DATASET>/` as `train.csv`, `val.csv` and
`test.csv` (AG News uses `train.csv` / `test.csv`; Amazon Reviews uses
`train.csv` / `val.csv` / `test.csv`). See `data/README.md` for formats.
MPQA-I intensity labels can be preprocessed with `original_mapping` (default)
or `normalized_mapping`; the choice is recorded in every artifact name and
must not be mixed across checkpoints.

## 6. Running Experiments

```bash
python scripts/run_variant.py --list
python scripts/run_variant.py mpqa_i_rasa MPQA-I full 5 --dry-run
python scripts/run_variant.py mpqa_i_rasa MPQA-I full 5
bash scripts/run_all.sh full 5 all
```

The default protocol is five seeds (0-4). `run_method.py` exercises sampler
entries on CPU mock data without writing results. Checkpoints are written to
`results/` and consumed by `summarize.py` from the same directory.

## 7. Baselines and Ablation Studies

Baselines include Random, Rep(En)-Un, Rep(En)-Rep(En) and Rep(En)-ClUn(En).
Controlled ablations of RASA cover fixed weight, reverse schedule, without
warm-up, maximum-score fallback, and sequence-probability variants. PromptAL
(adapted), its validity-aware variant, and CFP-AL (adapted) are packaged as
full training entries. Uniform treatment is available both as a sampler entry
(`uniform`) and as the end-to-end notebook `mpqa_i_uniform_treatment`.

## 8. Evaluation Metrics

The primary metric is micro-F1 at each annotation budget
K = 10, 20, ..., 100. The auxiliary metric is the adaptive-stage AULC over
K = 40-100 computed by trapezoidal integration and divided by 60. The formal
statistic (`raw`) integrates each seed's unrounded curve first, then reports
the mean and sample standard deviation (ddof=1) across seeds. Table-recompute
modes (`table_1dp`, `table_2dp`) round budget means before integration and are
cross-checks only. See `docs/reproducibility.md`.

## 9. Reproducibility

Default outputs are Micro-F1 mean ± SD, adaptive-stage AULC mean ± SD, the
completed seed count, and the experiment status. Incomplete or invalid runs
are reported as `MISSING`, `INCOMPLETE`, `INVALID` or `CONFIG_MISMATCH`; no
values are zero-filled or interpolated. See `docs/reproducibility.md` for the
validation procedure and known limitations.

## 10. Citation

A citation entry will be added once the accompanying paper is published.

## 11. License

Released under the MIT License. See `LICENSE` for the full text and copyright
notice. See `THIRD_PARTY_NOTICES.md` for dependency, model and dataset notices;
those apply independently of this repository's licence.

## 12. Data and Code Availability

**Code availability.** The source code for RASA, including the implementation
of the proposed method, baseline methods, ablation studies, and evaluation
scripts, is publicly available at https://github.com/gengyating3/RASA.

**Data availability.** The experiments use three publicly available source
corpora. This repository does not redistribute any corpus or processed split;
the processed CSV splits must be obtained or reconstructed by the user as
described in `DATA.md` and `data/README.md`.

| Corpus | Used for | Reference / DOI | Homepage |
|---|---|---|---|
| MPQA Opinion Corpus 3.0 | MPQA Type / Polarity / Intensity | Deng & Wiebe (2015), doi:10.3115/v1/N15-1146; annotation scheme: Wiebe, Wilson & Cardie (2005), doi:10.1007/s10579-005-7880-9 | https://mpqa.cs.pitt.edu/ |
| AG News | AG News topic classification | Zhang, Zhao & LeCun (2015), NeurIPS 28 | https://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html |
| Multilingual Amazon Reviews Corpus (English subset) | Amazon Reviews star rating | Keung, Lu, Szarvas & Smith (2020), doi:10.18653/v1/2020.emnlp-main.369 | https://registry.opendata.aws/amazon-reviews-ml/ |

The exact processed splits, including the document-level MPQA partition search
and the Amazon cleaning step, are not redistributed here. Split indices or a
reconstruction script may be added in a future release.
