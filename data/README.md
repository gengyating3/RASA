# Datasets (code-only repository)

No CSV, checkpoint, prediction or log file is shipped. Obtain the datasets and
place them as below. Provenance and preprocessing details are in `../DATA.md`.

## Expected layout

```
data/
├── MPQA-T/            train.csv, val.csv, test.csv
├── MPQA-P/            train.csv, val.csv, test.csv
├── MPQA-I/            train.csv, val.csv, test.csv
├── AGNEWS/            train.csv, test.csv     # val split from train (1200, seed 0)
└── AMAZON_REVIEWS/    train.csv, val.csv, test.csv
```

## CSV formats

| Dataset | Columns | Notes |
|---|---|---|
| MPQA-T / MPQA-P / MPQA-I | `input`, `output` | MPQA-I raw labels include `low-medium` and `medium-high`; see below |
| AGNEWS | `Title`, `Description`, `Class Index` | class index 1 to 4 |
| Amazon Reviews | `review_title`, `review_body`, `language`, `stars` | filters `language == 'en'`, truncates text to 900 characters |

## Label versions (MPQA-I)

* `original_mapping` (default): exact original class mapping. Hyphenated
  compound labels are not merged into the spaced class names. This is the
  configuration used by this release.
* `normalized_mapping`: `set_mpqa_i_label_version("normalized_mapping")`
  canonicalises hyphens, case and whitespace before mapping. This is a new
  preprocessing configuration, not a re-run of the default.

A `normalized_mapping` run must never be described as a reproduction of an
`original_mapping` run. The version is part of the artifact name and is
validated against the checkpoint configuration when provenance is supplied.

## Sources

| Dataset | Description | Source corpus and citation |
|---|---|---|
| AG News | four-class news topic classification | AG's corpus of news articles (http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html); benchmark split from Zhang, Zhao & LeCun, NeurIPS 2015 |
| MPQA-T / MPQA-P / MPQA-I | opinion type, polarity and intensity | MPQA Opinion Corpus 3.0, Deng & Wiebe (2015), doi:10.3115/v1/N15-1146 (https://mpqa.cs.pitt.edu/); annotation scheme Wiebe, Wilson & Cardie (2005), doi:10.1007/s10579-005-7880-9 |
| Amazon Reviews (English) | one- to five-star review classification | English subset of the Multilingual Amazon Reviews Corpus, Keung, Lu, Szarvas & Smith (2020), doi:10.18653/v1/2020.emnlp-main.369 (https://registry.opendata.aws/amazon-reviews-ml/) |

These are the upstream source corpora. The processed CSV splits used in the
experiments are not distributed here. The exact split indices and the
document-level partition / cleaning steps remain to be supplied by the authors;
no redistribution of the corpora is asserted by this repository.
