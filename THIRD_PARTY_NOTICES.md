# Third-party notices

This file records the dependency and asset situation of the released code. The
repository itself is distributed under the MIT License; see `LICENSE`. The
notices below are independent of that licence.

## 1. Python dependencies

The environment used during development is recorded in
`requirements-lock.txt`. The declared runtime requirements are in
`requirements.txt`.

| Package | Version in the development environment | License reported by package metadata |
|---|---:|---|
| Python | 3.10 | PSF License (interpreter, not redistributed here) |
| torch | 2.2.1 | BSD-3-Clause |
| transformers | 4.33.3 | Apache-2.0 |
| scikit-learn | 1.3.0 | BSD-3-Clause |
| numpy | 1.26.4 | BSD-3-Clause |
| scipy | 1.11.3 | BSD-3-Clause |
| pandas | 2.1.1 | BSD-3-Clause |
| datasets | 2.19.1 | Apache-2.0 |
| accelerate | 0.29.1 | Apache-2.0 |
| papermill | 2.6.0 | BSD-3-Clause |
| ipykernel | 6.29.3 | BSD-3-Clause |
| nbformat | 5.10.4 | BSD-3-Clause |

Authors must confirm these notices against the package metadata in their own
installation before redistribution.

## 2. Model

`google/flan-t5-base` is referenced by name and downloaded by the user. No
model weights are included in this repository. The upstream model card and its
licence must be checked by the authors before public release.

## 3. Code included in this repository

| Released path | Provenance |
|---|---|
| `src/methods/rasa_sampler.py` | extracted from the authors' experiment notebook |
| `src/methods/ablations.py` | adapted from the authors' ablation implementations |
| `src/methods/promptal_adapted.py` | adaptation written by the authors for FLAN-T5 |
| `src/methods/cfp_al_adapted.py` | adaptation written by the authors for FLAN-T5 |
| `src/methods/query_core.py` | authors' query utilities |
| `src/methods/conditional_probability.py` | authors' conditional-probability utilities |
| `src/methods/seqprob_embedding.py` | authors' sequence-probability utilities |
| `notebooks/*.ipynb` | authors' experiment notebooks with outputs cleared |

These are the authors' own research code, distributed under the repository's
MIT License. Provenance is recorded for attribution; no third-party licence is
assumed for these files.

## 4. Methods cited but not redistributed

* **PromptAL**: only the published acquisition formula is implemented for
  FLAN-T5, under the name PromptAL (adapted). No source code from the original
  paper is redistributed. This adaptation is comparable to, but not identical
  to, the original method and does not implement its dynamic soft-prompt
  module.
* **CFP-AL**: the released code is an adaptation written by the authors; no
  code from the original authors is redistributed here.
* **Rep(En)-ClUn(En)**: implemented from the authors' experiment notebook; the
  original baseline repository's licence was not verified.

## 5. Datasets

AG News, MPQA 3.0 (type, polarity, intensity) and Amazon Reviews are
third-party corpora. No dataset file is included. Redistribution terms and the
licence of any processed split must be verified by the authors before a data
availability statement is made.

## 6. Items still required from the authors

1. Confirm whether the adapted baseline code may be redistributed.
2. Supply dataset DOI or URL and confirm the licence of processed splits.
3. Confirm the FLAN-T5 model licence shown on the model card at release time.

The repository licence is MIT; see `LICENSE`.
