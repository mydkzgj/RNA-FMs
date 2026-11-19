# encoding: utf-8
"""Scoring -- the first step of the CTL loop
(**prediction** -> attribution -> optimization).

Run a built model's head over a batch of already-tokenised sequences. This is the hot
path: the attention-guided search in :mod:`.optimization` calls it once per round, so it
deliberately knows nothing about files or sequence strings.

For the convenient form that takes sequence strings and tokenises them for you, use the
model's own method instead::

    model, _ = build_model("cds-fm", heads="mRNA-Expression-Ranker")
    score = model.predict(cds)
"""
import numpy as np
import torch

__all__ = ["score_sequences"]


def score_sequences(model, target, tokens, *, name="seq", device=None, batch_size=16,
                    with_attention=False):
    """Run the head over a batch of token rows. Returns ``(scores, attenweight)`` with
    ``scores`` ``(N,)`` and ``attenweight`` ``(N, L)`` (mean over heads, cls-query row)
    or ``None`` when ``with_attention`` is False."""
    tokens = np.atleast_2d(np.asarray(tokens))
    device = device or next(model.parameters()).device
    scores, aws = [], []
    for i in range(0, len(tokens), batch_size):
        chunk = tokens[i:i + batch_size]
        inputs = {"description": [name] * len(chunk),
                  "token": torch.as_tensor(chunk, dtype=torch.int64, device=device)}
        with torch.no_grad():
            out = model(inputs)
        scores.append(out[target].reshape(len(chunk), -1)[:, 0].float().cpu().numpy())
        if with_attention:
            aw = out[f"{target}/attenweight"].mean(dim=1)[:, 0, :]
            aws.append(aw.float().cpu().numpy())
    return np.concatenate(scores), (np.concatenate(aws) if with_attention else None)
