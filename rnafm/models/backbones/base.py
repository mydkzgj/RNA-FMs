# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

import os
from argparse import ArgumentParser, Namespace
from torch import nn

new_model_address = "/mnt/nas/chenjiayang/.cache"
os.environ['TORCH_HOME'] = new_model_address
os.environ['ENV_XDG_CACHE_HOME'] = new_model_address
os.environ['XDG_CACHE_HOME'] = new_model_address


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

