"""
Sequence-probability embedding for the SeqProb ablation variants.

Provenance
----------
Wraps ``conditional_label_logprobs`` from the repository's own
``src/methods/conditional_probability.py`` (copied from an earlier notebook file
``scripts/query_comparison_v1/conditional_probability.py``). No CFP-AL neighbour
scoring is imported or used here: only the complete-label-sequence likelihood
estimator is reused.

Encoder embeddings use the same mean-pooling of the final encoder hidden states
as the notebook's ``get_embedding_t5_scores(get_encoder=True)`` so that
representativeness is computed in an identical representation space.

Locked specification satisfied
------------------------------
  - teacher forcing; include EOS once; exclude padding; decoder-start not scored
  - no length normalisation; full-vocabulary log_softmax
  - softmax across predefined complete class labels (logsumexp normalised)
  - delta=1e-12 is applied only in the entropy step (see ablations)
  - the hidden label ``y`` is never used to build candidate labels

Import note
-----------
Importable both as a package module and as a standalone file on ``sys.path``.
It is self-contained and uses only in-repository imports.
"""
import numpy as np
import torch

try:  # package import (preferred)
    from .conditional_probability import conditional_label_logprobs
except ImportError:  # standalone import from src/methods on sys.path
    from conditional_probability import conditional_label_logprobs


def get_embedding_seqprob(
    X, y, model, tokenizer=None, class_ids=None,
    batch_size=None, exclude_self_label=True,
):
    """Return ``(class_probabilities, encoder_embeddings)``.

    ``y`` is accepted for interface compatibility and is never used to build
    the candidate-label set. Tokenizer / label texts / batch size may be passed
    explicitly; otherwise the notebook globals ``tokenizer``, ``CLASS_IDS`` and
    ``SEQPROB_BATCH_SIZE`` are used (backward-compatible notebook behaviour).
    """
    tok = tokenizer if tokenizer is not None else globals().get("tokenizer")
    if tok is None:
        raise ValueError("SeqProb requires a tokenizer (pass tokenizer=...).")
    labels = class_ids if class_ids is not None else globals().get("CLASS_IDS")
    if labels is None:
        raise ValueError("SeqProb requires class_ids (e.g. dataset.CLASS_IDS).")
    label_texts = list(labels)
    bs = int(batch_size if batch_size is not None else globals().get("SEQPROB_BATCH_SIZE", 8))
    if bs < 1:
        raise ValueError("SEQPROB batch_size must be >= 1")
    if len(label_texts) < 2:
        raise ValueError("SEQPROB needs >=2 predefined class labels.")

    device = next(model.parameters()).device
    encoder_parts = []
    with torch.no_grad():
        for start in range(0, len(X), 64):
            batch = X[start:start + 64]
            encoder_parts.append(_encode_mean_pool(batch, model, tok, device).cpu().numpy())
    encoder = np.concatenate(encoder_parts, axis=0) if encoder_parts else np.empty((0, 0))

    logp, info = conditional_label_logprobs(
        model, tok, list(X), label_texts, text_batch_size=bs
    )
    probs = np.exp(logp)  # (n, C), row-normalised inside conditional_label_logprobs
    if len(X) and not np.allclose(probs.sum(axis=1), 1.0, atol=1e-9):
        raise FloatingPointError("SeqProb class probabilities failed to normalise.")

    print(
        f"SEQPROB: n={len(X)} C={len(label_texts)} "
        f"underflow={info['probability_underflow_count']} "
        f"nonfinite={info['nonfinite_log_probability_count']} "
        f"elapsed={info['elapsed_seconds']:.1f}s"
    )
    return probs, encoder


def _encode_mean_pool(texts, model, tok, device):
    """Mean-pool final encoder hidden state over the padded width with the non-pad count as divisor."""
    inputs = tok(list(texts), padding=True, truncation=True, return_tensors="pt").to(device)
    attn = inputs["attention_mask"]
    out = model.encoder(input_ids=inputs["input_ids"], attention_mask=attn, return_dict=True)
    hidden = out.last_hidden_state
    mask = attn.unsqueeze(-1).expand(hidden.size()).float()
    summed = torch.sum(hidden, dim=1)
    counts = torch.clamp(mask.sum(dim=1), min=1e-9)
    return summed / counts
