# encoding: utf-8
"""HuggingFace helpers for loading checkpoints from the (currently private) repo.

The one function here, ``resolve_hf_token``, exists only because the checkpoint repo
``mydkzgj/RNA-FMs`` is **private** and rnafm overrides ``XDG_CACHE_HOME`` at import
(which moves huggingface_hub's ``HF_HOME`` -- hence its token path -- away from where
``huggingface-cli login`` wrote the token, so ``get_token()`` can return None even when
the user is logged in).

>>> Once the checkpoint repo is made PUBLIC, this whole module can be deleted and the
>>> ``token=`` plumbing dropped from the loaders -- ``hf_hub_download(repo, path)`` needs
>>> no token for a public repo.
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
