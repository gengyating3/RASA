# Inputs and splits

Use the study's prepared splits with their original row order. For the split identifiers described in the Data availability statement, contact the corresponding author. Source access is subject to the terms of each corpus.

| Dataset | Description | Source corpus and citation |
|---|---|---|
| AG News | four-class news topic classification | AG's corpus of news articles (http://groups.di.unipi.it/~gulli/AG_corpus_of_news_articles.html); benchmark split from Zhang, Zhao & LeCun, NeurIPS 2015 |
| MPQA-T / MPQA-P / MPQA-I | opinion type, polarity and intensity | MPQA Opinion Corpus 3.0, Deng & Wiebe (2015), doi:10.3115/v1/N15-1146 (https://mpqa.cs.pitt.edu/); annotation scheme Wiebe, Wilson & Cardie (2005), doi:10.1007/s10579-005-7880-9 |
| Amazon Reviews (English) | one- to five-star review classification | English subset of the Multilingual Amazon Reviews Corpus, Keung, Lu, Szarvas & Smith (2020), doi:10.18653/v1/2020.emnlp-main.369 (https://registry.opendata.aws/amazon-reviews-ml/) |


## Obtaining the evaluation splits

The processed CSV splits are not redistributed in this repository. Download the
source corpora from the links above and place the prepared files in the
[input layout](data/README.md), or request the split identifiers from the
corresponding author as stated in the Data availability statement. The shared
engine and the self-contained notebooks read the same file names and derive the
same train/validation/test partition: MPQA uses the prepared document
partitions, while AG News and Amazon draw a stratified 1,200-row validation set
with `random_state = SEED`. Both execution paths therefore acquire records from
an identical pool order for a given seed.

## Preparation boundary

The training entry point reads prepared CSV files in the [input layout](data/README.md). It operates after corpus annotation extraction, duplicate filtering and document partitioning.

* MPQA Type uses one indexed text and type pair per row. Use the existing Type partitions. The reader converts agree to agreement and arguing to argue.
* MPQA Polarity and Intensity use the shared document partitions of Section 5.1. Construct inputs from the attitude type, sentence and expression span. Retain one example per consistent input after removing conflicting groups. Merge extreme and high-extreme into high before writing the intensity CSV. The study selected a document split among 20,000 candidates with seed 2025, target proportions 64/16/20 and label-distribution weight 0.15.
* AG News uses the prepared 118,800 training records. The loader draws a stratified validation sample of 1,200 with random state 0, leaving 117,600 records. Keep the original test partition.
* Amazon uses the cleaned English training split after removing cross-split duplicates, conflicting labels and repeated pairs. The reader joins the title and body, truncates to 900 characters and draws a stratified validation sample of 1,200 from 5,000 with random state 0. A prepared 1,200-row validation subset is also accepted.

## Intensity labels

The default `original_mapping` uses exact matches for low, low medium, medium, medium high and high. The respective target words are slight, low, medium, high and extreme. Hyphenated compounds retain their exclamation delimiters. The parser uses index 1 for unrecognized patterns as described in Section 5.5. The optional `--label-version normalized_mapping` canonicalizes separators before mapping and uses a separate output name.
