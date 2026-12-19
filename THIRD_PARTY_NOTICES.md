# Third-party notices

This file records the dependency and asset situation of the released code. The
repository itself is distributed under the MIT License; see `LICENSE`. The
notices below are independent of that licence.

## 1. Runtime

See requirements.txt for training dependencies and requirements-lock.txt for notebook tools. Third-party packages remain subject to their respective licenses.

## 2. Model

[FLAN-T5-base](https://huggingface.co/google/flan-t5-base) is loaded from the model hub or the local cache. Weights are distributed separately by the model provider.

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

## 5. Corpora

The corpora remain subject to their respective terms. See [DATA.md](DATA.md) for citations and access links. The accompanying learning-curve table contains aggregate means.
