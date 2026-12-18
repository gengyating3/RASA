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

## Sources — verification pending

| Dataset | Description | Information authors must confirm |
|---|---|---|
| AG News | four-class news topic classification | exact processed-split URL or DOI |
| MPQA-T / MPQA-P / MPQA-I | opinion type, polarity and intensity from MPQA 3.0 | exact split URL or DOI |
| Amazon Reviews (English) | one- to five-star review classification | source corpus and processed-split URL or DOI |

No dataset licence or availability URL is asserted here until the authors
verify the sources.
