# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

import os
from argparse import ArgumentParser, Namespace
from torch import nn

# A shared cache on one lab machine, used when it is actually mounted. This used to be
# set unconditionally, which pointed every download -- huggingface_hub's cache and
# torch.hub's alike -- at a path that exists nowhere else: off that machine the first
# fetch died inside os.makedirs with "[Errno 30] Read-only file system: '/mnt'", saying
# nothing about weights. Guarded, everyone else keeps the ordinary defaults
# (~/.cache/huggingface, ~/.cache/torch). ENV_XDG_CACHE_HOME went with it -- nothing
# reads that name.
_SHARED_CACHE = "/mnt/nas/chenjiayang/.cache"
if os.path.isdir(_SHARED_CACHE) and os.access(_SHARED_CACHE, os.W_OK):
    os.environ['TORCH_HOME'] = _SHARED_CACHE
    os.environ['XDG_CACHE_HOME'] = _SHARED_CACHE


def ensure_backbone_args(model):
    """Ensure a backbone exposes the args fields used by downstream code."""
    args = getattr(model, "args", None)
    if args is None:
        args = Namespace()
        model.args = args

    if not hasattr(args, "layers"):
        if hasattr(args, "num_layers"):
            args.layers = args.num_layers
        elif hasattr(model, "num_layers"):
            args.layers = model.num_layers
    if not hasattr(args, "embed_dim") and hasattr(model, "embed_dim"):
        args.embed_dim = model.embed_dim
    if not hasattr(args, "attention_heads") and hasattr(model, "attention_heads"):
        args.attention_heads = model.attention_heads

    if not hasattr(args, "embedding_dim_scale"):
        args.embedding_dim_scale = 1
    if not hasattr(args, "attention_dim_scale"):
        args.attention_dim_scale = 1
    return args

class BaseBackbone(nn.Module):
    """
    Base class for all registered backbones.

    Registered backbone classes are the objects stored inside
    Combined_Backbone.module_dict. New backbones should inherit this class
    directly instead of storing the real network under another ``.model`` layer.
    """
    names: list = []

    def __init__(self, model=None, alphabet=None, inputs=None):
        super().__init__()
        self.alphabet = alphabet
        self.inputs = inputs

        # Transitional support for older wrapper-style backbones. New code
        # should not pass a nested model here.
        if model is not None:
            self.model = model
            self.args = ensure_backbone_args(model)
        else:
            self.args = ensure_backbone_args(self)

    @classmethod
    def acquire_default_args(cls, parser=None, arch_config=None):
        """Build default args from ``add_args`` and optional architecture config."""

        if parser is None:
            parser = ArgumentParser(add_help=False, conflict_handler="resolve")
        add_args = getattr(cls, "add_args", None)
        if add_args is not None:
            add_args(parser)
        args = parser.parse_args([])
        if arch_config is not None:
            arch_config(args)
        return args

    @classmethod
    def build_backbone(cls, args, task=None):
        """Build a registered backbone from architecture args."""
        raise NotImplementedError(f"{cls.__name__}.build_backbone() is not implemented")

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError as exc:
            modules = self.__dict__.get("_modules", {})
            model = modules.get("model")
            if model is not None and hasattr(model, name):
                return getattr(model, name)
            raise exc

    @classmethod
    def load_model_and_alphabet(cls, backbone_name: str, backbone_inputs=None, **kwargs):
        """Load a registered backbone and its alphabet/tokenizer metadata."""
        raise NotImplementedError(f"{cls.__name__}.load_model_and_alphabet() is not implemented")

    def forward(self, input_token, **kwargs):
        raise NotImplementedError(f"{cls.__name__}.forward() is not implemented")

