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


def _broadcast(features, n, device):
    """Repeat each sample-level feature row to cover a batch of ``n`` candidates.

    These features describe the *sample* (which species, which assay), not the sequence,
    so every candidate in a round shares one row.
    """
    out = {}
    for key, value in features.items():
        value = value.to(device) if torch.is_tensor(value) else torch.as_tensor(value, device=device)
        if value.dim() == 1:
            value = value[None]
        if value.shape[0] == n:
            out[key] = value
        elif value.shape[0] == 1:
            out[key] = value.expand(n, *value.shape[1:]).contiguous()
        else:
            raise ValueError(f"feature {key!r} has {value.shape[0]} rows; "
                             f"expected 1 (shared) or {n} (one per candidate)")
    return out


def score_sequences(model, target, tokens, *, name="seq", device=None, batch_size=16,
                    with_attention=False, features=None, precision="fp32"):
    """Run the head over a batch of token rows. Returns ``(scores, attenweight)`` with
    ``scores`` ``(N,)`` and ``attenweight`` ``(N, L)`` (mean over heads, cls-query row)
    or ``None`` when ``with_attention`` is False.

    ``features`` is a dict of sample-level inputs, for the heads that consume them
    (iCodon wants ``species`` / ``cell_type`` / ``datatype`` / ``utrlenlog`` /
    ``cdslenlog``, and raises if they are missing). One row is broadcast to the whole
    batch, since the sample context is the same for every candidate.

    ``precision`` is ``"fp32"`` (the default) or ``"fp16"``, which runs the forward pass
    under ``torch.amp.autocast``. It matters more than it looks: when a batch of
    candidates is scored to pick the best one, the winner is often decided in the fourth
    decimal, and fp16 and fp32 then disagree about which candidate wins. The published
    ESM-GeneralSeq design runs used ``OPT_LEVEL: "O1"``, i.e. autocast on, so reproducing
    them needs ``"fp16"`` here. Note fp16 results also depend on ``batch_size``, since the
    reduction order inside a batched matmul does.
    """
    if precision not in ("fp32", "fp16"):
        raise ValueError(f'precision must be "fp32" or "fp16", got {precision!r}')
    tokens = np.atleast_2d(np.asarray(tokens))
    device = device or next(model.parameters()).device
    use_amp = precision == "fp16" and torch.device(device).type == "cuda"
    scores, aws = [], []
    for i in range(0, len(tokens), batch_size):
        chunk = tokens[i:i + batch_size]
        inputs = {"description": [name] * len(chunk),
                  "token": torch.as_tensor(chunk, dtype=torch.int64, device=device)}
        if features:
            inputs.update(_broadcast(features, len(chunk), device))
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16,
                                                  enabled=use_amp):
            out = model(inputs)
        scores.append(out[target].reshape(len(chunk), -1)[:, 0].float().cpu().numpy())
        if with_attention:
            aw = out[f"{target}/attenweight"].mean(dim=1)[:, 0, :]
            aws.append(aw.float().cpu().numpy())
    return np.concatenate(scores), (np.concatenate(aws) if with_attention else None)
