# Copyright (c) Facebook, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

#from .version import version as __version__  # noqa

from argparse import ArgumentParser, Namespace
from rnafm.data import Alphabet, BatchConverter, FastaBatchedDataset  # noqa
from .base import BaseBackbone
from .combined import CombinedBackbone
from .esm import ESM2, MSATransformer, ProteinBertModel  # noqa

BACKBONE_REGISTRY = {}
BACKBONE_ARCHITECTURE_REGISTRY = {}
ARCH_BACKBONE_NAME_REGISTRY = {}
ARCH_CONFIG_REGISTRY = {}


def _find_pattern(registry, name):
    if name in registry:
        return registry[name]
    matches = []
    for key, value in registry.items():
        if key.endswith("*") and name.startswith(key[:-1]):
            matches.append((len(key) - 1, value))
        elif key.startswith("*") and name.endswith(key[1:]):
            matches.append((len(key) - 1, value))
    if not matches:
        return None
    return max(matches, key=lambda item: item[0])[1]


def register_backbone(*names):
    """Register a BaseBackbone subclass under one or more backbone names."""

    def register_backbone_cls(cls):
        if not issubclass(cls, BaseBackbone):
            raise TypeError(f"{cls.__name__} must inherit from BaseBackbone")
        for name in names:
            BACKBONE_REGISTRY[name] = cls
        cls.names = list(names)
        return cls

    return register_backbone_cls


def register_backbone_architecture(backbone_name, *arch_names):
    """Register architecture defaults for a backbone."""

    def register_backbone_arch_fn(fn):
        if not callable(fn):
            raise TypeError(f"Backbone architecture must be callable: {arch_names}")
        for arch_name in arch_names:
            BACKBONE_ARCHITECTURE_REGISTRY[arch_name] = fn
            ARCH_BACKBONE_NAME_REGISTRY[arch_name] = backbone_name
            ARCH_CONFIG_REGISTRY[arch_name] = fn
        return fn

    return register_backbone_arch_fn


def _find_backbone_cls(backbone_name):
    return _find_pattern(BACKBONE_REGISTRY, backbone_name)


def _find_backbone_architecture(arch_name):
    return _find_pattern(ARCH_CONFIG_REGISTRY, arch_name)


def _resolve_backbone_cls_and_arch(backbone_name):
    """Resolve a user supplied name to (class, architecture config or None)."""

    cls = _find_backbone_cls(backbone_name)
    arch_config = _find_backbone_architecture(backbone_name)
    if cls is not None:
        return cls, arch_config

    backbone_cls_name = _find_pattern(ARCH_BACKBONE_NAME_REGISTRY, backbone_name)
    if backbone_cls_name is None:
        return None, arch_config
    return _find_backbone_cls(backbone_cls_name), arch_config


def build_backbone(backbone_name, backbone_inputs=None, **kwargs):
    """Build a registered backbone instance by name."""
    cls, arch_config = _resolve_backbone_cls_and_arch(backbone_name)
    if cls is None:
        raise ValueError(f"Unknown backbone: {backbone_name}")

    parser = ArgumentParser(add_help=False, conflict_handler="resolve")
    parser.set_defaults(
        backbone_name=backbone_name,
        arch=backbone_name,
        backbone_inputs=backbone_inputs,
    )
    args = cls.acquire_default_args(parser, arch_config=arch_config)

    args.backbone_name = backbone_name
    args.arch = backbone_name
    args.backbone_inputs = backbone_inputs
    for key, value in kwargs.items():
        setattr(args, key, value)
    backbone = cls.build_backbone(args)
    if getattr(backbone, "inputs", None) is None:
        backbone.inputs = backbone_inputs or [backbone.alphabet.theme]
    return backbone


def parse_backbone_name(backbone_name):
    """Split 'Backbone:input_a,input_b' into name and inputmap entries."""
    return CombinedBackbone.parse_backbone_name(backbone_name)


def generate_combined_backbone_name(backbone_names, backbone_combination):
    """
    avoid use "_" because it is the connection between different opts
    avoid use "-" because it shows in each backbone name
    avoid use ":" because it is used for separate model and input name
    """
    if backbone_combination == "none":
        return "&".join(backbone_names)
    if backbone_combination == "concat":
        return "|".join(backbone_names)
    if backbone_combination == "sum":
        return "+".join(backbone_names)
    if backbone_combination.startswith("mRNA"):
        sub_keys = []
        for forward_key in backbone_names:
            model_key, input_names = forward_key.split(":")
            num_inputs = len(input_names.split(","))
            sub_keys.append(model_key + ":" + str(num_inputs))
        return "~".join(sub_keys)
    raise ValueError(f"Unknown backbone combination: {backbone_combination}")


register_model = register_backbone
register_model_architecture = register_backbone_architecture

# Trigger backbone registration after registry helpers are defined.
from .biofm import BioFM  # noqa
from .mrna_assembly import mRNA_Embedding_Assembly_Framework  # noqa
