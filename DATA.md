# Datasets

This repository ships **code only**. No CSV, checkpoint, prediction file,
training log or per-seed result is distributed here.

## 1. Tasks covered

| Task | Folder expected by the notebooks | Class space | Main metric field |
|---|---|---|---|
| MPQA-Type | `data/MPQA-T/` | agreement, arguing, intention, sentiment | `eval_main_metric` |
| MPQA-Polarity | `data/MPQA-P/` | negative, positive | `eval_main_metric` |
| MPQA-Intensity | `data/MPQA-I/` | low, low medium, medium, medium high, high | `eval_main_metric` |
| AG News | `data/AGNEWS/` | four topic classes | `eval_main_metric` |
| Amazon Reviews (English) | `data/AMAZON_REVIEWS/` | 1 to 5 stars | `eval_main_metric` |

Expected file names are `train.csv`, `val.csv`, `test.csv` for the MPQA tasks
and Amazon Reviews, and `train.csv`, `test.csv` for AG News. AG News derives
its validation split from training data with `test_size=1200` and
`random_state=0`. See `data/README.md` for column formats.

## 2. MPQA-I label preprocessing

The source labels contain compound forms such as `low-medium` and
`medium-high`. Two preprocessing versions are defined and must be kept apart.

| Version | Notebook parameter / CLI value | Behaviour | Status |
|---|---|---|---|
| `original_mapping` | `MPQA_I_LABEL_VERSION = "original_mapping"` (default); `--label-version original_mapping` | original class mapping; hyphenated compound labels are not merged into the spaced names | default configuration of this release |
| `normalized_mapping` | `MPQA_I_LABEL_VERSION = "normalized_mapping"`; `--label-version normalized_mapping` | `normalize_intensity_label` canonicalises hyphens, case and whitespace before mapping | new preprocessing configuration |

`original_mapping` and `normalized_mapping` are different preprocessing
configurations. A run using one must never be reported as a replication of a
run using the other. The selected version is part of every artifact name and
is checked by the completeness validator when provenance is supplied.

## 3. Source corpora

| Task family | Source corpus | Citation |
|---|---|---|
| MPQA-T / MPQA-P / MPQA-I | MPQA Opinion Corpus 3.0 | Deng & Wiebe (2015), doi:10.3115/v1/N15-1146; annotation scheme Wiebe, Wilson & Cardie (2005), doi:10.1007/s10579-005-7880-9 |
| AG News | AG's corpus of news articles | Zhang, Zhao & LeCun (2015), NeurIPS 28 |
| Amazon Reviews | English subset of the Multilingual Amazon Reviews Corpus | Keung, Lu, Szarvas & Smith (2020), doi:10.18653/v1/2020.emnlp-main.369 |

## 4. What authors must provide to rerun the experiments

1. The processed CSV splits, placed under `data/` in the layout above.
2. The split sizes and the indices or script used to create them (the
   document-level MPQA partition search and the Amazon cleaning step).
3. Confirmation of the preprocessing version associated with any archived
   checkpoint they intend to compare against.
4. Licence and redistribution terms for the processed splits.

No dataset file is included, and no dataset licence is asserted in this
repository. The upstream corpora and their citations are listed above and in
`README.md` Section 12.
