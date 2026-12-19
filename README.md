# RASA

RASA stands for **Reliability-aware stage-adaptive querying** for active few-shot
text classification with FLAN-T5-base. In the paper, *reliability* means the decoder
supplies a normalizable class-score vector; the implementation tests this by validity
filtering. After a representative initial batch and two cluster-entropy queries, RASA
assigns one query to each cluster. The entropy weight rises from 0.25 to 0.55. Only
valid vectors set the entropy range. All candidates compete on centroid proximity.

## Learning curves

Run `python scripts/paper_areas.py` from the repository root with Python 3.10. This
standard-library command reads the published one-decimal means in
[Tables 2, 4 and 5](docs/budget_means.csv) and prints normalized areas, paired primary
contrasts and task subsets. The training loop operates independently of this file.

## Train a model

Create a Python 3.10 environment. Install the PyTorch build appropriate for your
device. The study used an RTX 3090 with 24 GB. The first model load requires access to
[FLAN-T5-base](https://huggingface.co/google/flan-t5-base) or a populated Hugging Face
cache.

```bash
python -m pip install -r requirements.txt
python scripts/run_variant.py --list
python scripts/run_variant.py rasa_mpqai MPQA-I full 5 --dry-run
```

Place prepared CSV splits as specified in [DATA.md](DATA.md). The short smoke run uses
two batches of three, one seed and one epoch per fit. A full run uses the five sampling
seeds and ten rounds described in Section 5.2.

```bash
python scripts/run_variant.py rasa_mpqai MPQA-I smoke 5
python scripts/run_variant.py rasa_mpqai MPQA-I full 5
python scripts/run_variant.py baseline_mpqai MPQA-I full 5
python scripts/run_variant.py agnews_promptal_adapted AGNEWS full 5
python scripts/run_variant.py mpqa_i_cfp_al_adapted MPQA-I full 5
```

## Run the paper experiments

The batch runner uses 33 unique task and method combinations. Choose one of `all`,
`main`, `baselines`, `ablations`, `promptal` or `cfp_al`.

```bash
bash scripts/run_all.sh full 5 all dry-run
bash scripts/run_all.sh full 5 all
python scripts/curves.py
python scripts/summarize.py --mode raw
python scripts/summarize.py --mode table_1dp
python -m unittest discover -s tests -v
```

The comparison methods are named **PromptAL (adapted)** and **CFP-AL (adapted)** in
this repository: they are FLAN-T5-base adaptations of the original PromptAL-style
and CFP-AL-style acquisition rules, comparable to but not identical to the published
implementations. Both share the representative cold start at K=10 and then use
their joint rule from the batch ending at K=20 onward (no ClUn warm-up). PromptAL
combines entropy and local diversity as 0.9 U + 0.1 D; CFP-AL combines a
feature term and a prediction term as (1 - 0.1t) F + 0.1t P over the real
accumulated labelled set.

A full run uses five sampling seeds (0-4), one training seed (0), and ten
queries of ten records. The `smoke` mode is a two-batch, three-record, one-epoch
sanity check and does not reproduce any reported figure. Primary results use
AULC over K=40-100; K=30-100 and K=10-100 are also exported as sensitivity and
legacy intervals. See `src/evaluation/aulc.py` and the protocol page.

See the [experiment index](docs/experiments.md) for individual commands and the
[protocol](docs/reproducibility.md) for scoring, outputs and resuming.

## Two execution paths

This repository ships two equivalent ways to run an experiment; both implement the
same acquisition rules and five-seed, ten-round protocol:

* **Shared engine** (`scripts/run_variant.py` → `src/protocol.py`, `src/training.py`):
  a modular, testable Python path. This is what `run_all.sh` and the commands above
  use. Install `requirements.txt`.
* **Self-contained notebooks** (`notebooks/*.ipynb`): each notebook embeds the full
  sampling and training loop in ~120 cells and runs end to end on its own. Open the
  notebook matching the experiment key in `docs/experiments.md` and run all cells.
  For notebook execution install `requirements-lock.txt` and select its Python
  kernel; it adds `matplotlib`, `seaborn`, `datasets`, `ipykernel` and `nbformat`.

The acquisition arithmetic is defined once in `src/methods/selection.py` and
used by the shared engine. The self-contained notebooks embed the same source
verbatim through `src/methods/selection_notebook_core.py` and the generator
`scripts/generate_notebook_core.py`, so they run without importing the package
while executing literally the same functions. After changing a rule, run the
generator, then `python -m unittest discover -s tests`.

`tests/test_selection_parity.py` executes the notebook-embedded functions and
the shared module on identical inputs and compares the selected IDs, remaining
pool order, uncertainty / representativeness / joint scores, invalid-score
handling and weight schedules for every paper method across five seeds and ten
rounds. PromptAL-style and CFP-AL-style use the shared representative cold start
at K=10 and then apply their joint rule from the batch ending at K=20 onward;
neither has a ClUn warm-up. CFP-AL-style uses the real accumulated labelled set
and complete-label conditional probabilities.

Train/validation/test acquisition is identical in both paths: MPQA uses the
prepared document partitions, AG News and Amazon draw a stratified 1,200-row
validation set with `random_state=SEED`, and all inputs come from the CSV layout
in `data/README.md`. See `DATA.md` for sources and split provenance.

Code is distributed under the [MIT License](LICENSE). See
[third-party notices](THIRD_PARTY_NOTICES.md) for dependency, model and dataset notices;
those apply independently of this repository's licence.

## 12. Data and Code Availability

**Code availability.** The source code for RASA, including the implementation of the
proposed method, baseline methods, ablation studies, evaluation scripts, shared
training engine and experiment notebooks, is publicly available at
https://github.com/gengyating3/RASA.

**Data availability.** The experiments use three publicly available source corpora.
This repository does not redistribute any corpus or processed split; the processed
CSV splits must be obtained or reconstructed by the user as described in `DATA.md`
and `data/README.md`.

| Corpus | Used for | Reference / DOI | Homepage |
|---|---|---|---|
| MPQA Opinion Corpus 3.0 | MPQA Type / Polarity / Intensity | Deng & Wiebe (2015), doi:10.3115/v1/N15-1146; annotation scheme: Wiebe, Wilson & Cardie (2005), doi:10.1007/s10579-005-7880-9 | https://mpqa.cs.pitt.edu/ |
| AG News | AG News topic classification | Zhang, Zhao & LeCun (2015), NeurIPS 28 | https://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html |
| Multilingual Amazon Reviews Corpus (English subset) | Amazon Reviews star rating | Keung, Lu, Szarvas & Smith (2020), doi:10.18653/v1/2020.emnlp-main.369 | https://registry.opendata.aws/amazon-reviews-ml/ |

The exact processed splits, including the document-level MPQA partition search and
the Amazon cleaning step, are not redistributed here. Split indices or a
reconstruction script may be added in a future release.
