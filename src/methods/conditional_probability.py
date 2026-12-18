"""CFP-AL adaptation: predefined-label sequence probabilities.

No candidate labels, file I/O, model loading, training, or seed changes.
Preserves caller device placement and per-module training flags. The caller
must pass its own previous-round selected model and frozen tokenizer.
"""
import time
import numpy as np
import torch


def conditional_label_logprobs(model, tokenizer, texts, label_texts,
                               text_batch_size=2, verify_loss=False):
    """Sum token log likelihoods including EOS, excluding padding.

    No length normalization. Softmax across predefined labels, not vocabulary.
    Encoder computation is deliberately not cached in this initial adapter:
    each text is repeated for all labels, matching the checked reference.
    text_batch_size counts texts, so actual model batch = texts * classes.
    """
    texts, label_texts = list(texts), list(label_texts)
    if not texts or not all(isinstance(t, str) for t in texts):
        raise ValueError('Expected nonempty sequence of text strings')
    if (len(label_texts) < 2 or len(set(label_texts)) != len(label_texts)
            or not all(isinstance(t, str) and t for t in label_texts)):
        raise ValueError('Expected distinct predefined class-label strings')
    if not isinstance(text_batch_size, int) or text_batch_size < 1:
        raise ValueError('text_batch_size must be a positive integer')
    device = next(model.parameters()).device
    targets = tokenizer(text_target=label_texts, padding=True,
                        truncation=False, return_tensors='pt')
    target_ids = targets['input_ids'].to(device)
    mask = targets['attention_mask'].to(device).bool()
    token_sequences = [target_ids[i][mask[i]].tolist()
                       for i in range(len(label_texts))]
    if any(not seq or seq[-1] != tokenizer.eos_token_id
           for seq in token_sequences):
        raise ValueError('Each target must end with EOS')
    if len({tuple(seq) for seq in token_sequences}) != len(label_texts):
        raise ValueError('Two class labels have identical token sequences')
    training_flags = [(module, module.training) for module in model.modules()]
    chunks = []
    started = time.perf_counter()
    try:
        model.eval()
        with torch.inference_mode():
            for start in range(0, len(texts), text_batch_size):
                batch = texts[start:start+text_batch_size]
                repeated = [text for text in batch for _ in label_texts]
                inputs = tokenizer(repeated, padding=True, truncation=True,
                                   return_tensors='pt').to(device)
                batch_mask = mask.repeat(len(batch), 1)
                ids = target_ids.repeat(len(batch), 1)
                labels = ids.masked_fill(~batch_mask, -100)
                output = model(**inputs, labels=labels)
                if not torch.isfinite(output.logits).all():
                    raise FloatingPointError(f'Nonfinite logits in batch at {start}')
                lp = torch.log_softmax(output.logits.float(), dim=-1)
                token_lp = lp.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
                token_lp = token_lp.masked_fill(~batch_mask, 0)
                if verify_loss:
                    manual = -token_lp.sum() / batch_mask.sum()
                    torch.testing.assert_close(manual, output.loss,
                                               rtol=1e-5, atol=1e-5)
                sequence_scores = token_lp.double().sum(-1).reshape(
                    len(batch), len(label_texts))
                normalized = sequence_scores - torch.logsumexp(
                    sequence_scores, dim=1, keepdim=True)
                if not torch.isfinite(normalized).all():
                    raise FloatingPointError(f'Nonfinite log probability at {start}')
                chunks.append(normalized.cpu().numpy())
    finally:
        for module, training in training_flags:
            module.training = training
    result = np.concatenate(chunks)
    if not np.allclose(np.exp(result).sum(axis=1), 1, atol=1e-10, rtol=1e-10):
        raise FloatingPointError('Class probability normalization failed')
    return result, {
        'interface': 'conditional_label_sequence_sum_with_eos_v1',
        'n_texts': len(texts), 'n_classes': len(label_texts),
        'text_batch_size': text_batch_size,
        'target_token_ids': token_sequences,
        'nonfinite_log_probability_count': int((~np.isfinite(result)).sum()),
        'probability_underflow_count': int((np.exp(result) == 0).sum()),
        'fallback_count': 0,
        'elapsed_seconds': time.perf_counter() - started,
    }
