# encoding: utf-8
"""HuggingFace token lookup for the checkpoint loaders.

``mydkzgj/RNA-FMs`` is public, so **no token is required** to download anything: every
caller here works fine with ``None``, which is what this returns when it finds nothing.
A token only raises the Hub's rate limits.

It is still looked up by hand rather than left to ``get_token()`` alone, because
``rnafm.models.backbones.base`` may redirect ``XDG_CACHE_HOME`` at import. That moves
huggingface_hub's ``HF_HOME``, and with it the token path, away from where
``huggingface-cli login`` wrote the token -- so ``get_token()`` can return None for a
user who is in fact logged in, and they would silently fall back to anonymous
(rate-limited) downloads.
"""
import os


def resolve_hf_token(token=None):
    """Resolve an HF token robustly: explicit arg -> ``get_token()`` ->
    ``HF_TOKEN`` env -> the standard ``~/.cache/huggingface/token`` login path."""
    if token is not None:
        return token
    try:
        from huggingface_hub import get_token
        resolved = get_token()
        if resolved:
            return resolved
    except Exception:
        pass
    env_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if env_token:
        return env_token
    for path in (os.environ.get("HF_TOKEN_PATH"),
                 os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "token")):
        if path and os.path.isfile(path):
            try:
                file_token = open(path).read().strip()
            except OSError:
                continue
            if file_token:
                return file_token
    return None
