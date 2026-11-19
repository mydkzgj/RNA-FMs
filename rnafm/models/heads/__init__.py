from argparse import ArgumentParser, Namespace
from collections import OrderedDict
from copy import deepcopy

from torch import nn

from .base import BaseHead, EnsembleDownstreamStreamModule  # noqa: F401

HEAD_REGISTRY = {}
HEAD_ARCHITECTURE_REGISTRY = {}
ARCH_HEAD_NAME_REGISTRY = {}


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


def register_head(*names):
    """Register a head class or legacy builder under one or more names."""

    def register_head_fn(fn):
        if not callable(fn):
            raise TypeError(f"Head builder must be callable: {names}")
        for name in names:
            HEAD_REGISTRY[name] = fn
        return fn

    return register_head_fn


def register_head_architecture(head_name, *arch_names):
    """Register architecture defaults for a head."""

    def register_head_arch_fn(fn):
        if not callable(fn):
            raise TypeError(f"Head architecture must be callable: {arch_names}")
        for arch_name in arch_names:
            HEAD_ARCHITECTURE_REGISTRY[arch_name] = fn
            ARCH_HEAD_NAME_REGISTRY[arch_name] = head_name
        return fn

    return register_head_arch_fn


def _resolve_head_cls_and_arch(head_name):
    cls_or_builder = _find_pattern(HEAD_REGISTRY, head_name)
    arch_config = _find_pattern(HEAD_ARCHITECTURE_REGISTRY, head_name)
    if cls_or_builder is not None:
        return cls_or_builder, arch_config

    base_head_name = _find_pattern(ARCH_HEAD_NAME_REGISTRY, head_name)
    if base_head_name is None:
        return None, arch_config
    return _find_pattern(HEAD_REGISTRY, base_head_name), arch_config


def _build_head(
    head_type,
    head_name=None,
    downstream_args=None,
    backbone_args=None,
    backbone_alphabet=None,
    backbone_inputmap=None,
):
    cls_or_builder, arch_config = _resolve_head_cls_and_arch(head_type)
    if cls_or_builder is None:
        raise ValueError(f"Unknown head: {head_type}")
    ensure_head_backbone_args(backbone_args)

    if isinstance(cls_or_builder, type) and issubclass(cls_or_builder, nn.Module):
        if arch_config is not None and hasattr(cls_or_builder, "acquire_default_args"):
            downstream_args = cls_or_builder.acquire_default_args(
                arch_config=arch_config,
                overrides=downstream_args,
            )
            _nm = _get_arg(downstream_args, "name")
            if _nm:
                head_name = _nm.split(":", 1)[0]
        elif arch_config is not None:
            downstream_args = downstream_args or {}
            arch_config(downstream_args)
            _nm = _get_arg(downstream_args, "name")
            if _nm:
                head_name = _nm.split(":", 1)[0]

        if hasattr(cls_or_builder, "build_head"):
            return cls_or_builder.build_head(
                head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
            )
        return cls_or_builder.create_module_with_name(
            head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
        )

    return cls_or_builder(head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)


def build_heads(head_specs, backbone_args, backbone_alphabet, backbone_inputmap):
    heads = OrderedDict()
    for spec in head_specs:
        if spec is None:
            continue
        if isinstance(spec, dict):
            head_type = spec["type"]
            head_name = spec["name"]
            downstream_args = spec["downstream_args"]
            alias = spec.get("alias", head_name)
        else:
            head_type, head_name, downstream_args = spec
            alias = head_name
        heads[alias] = _build_head(
            head_type, head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap
        )
    return heads


def _backbone_interfaces(backbone):
    """Extract the (args, alphabet, inputmap) dicts a head needs from a backbone
    object -- lets build_head take a ready backbone, mirroring build_backbone.

    Single backbone -> dicts keyed by its name; combined backbone (e.g. mRNA-FMs)
    -> its per-sub-backbone dicts (incl. the "combination" entry)."""
    if hasattr(backbone, "module_dict"):  # combined backbone
        args = dict(getattr(backbone, "args", {}) or {})
        alphabet = dict(getattr(backbone, "alphabet_dict", {}) or {})
        inputmap = getattr(backbone, "inputmap", None) or getattr(backbone, "inputs", None)
        return args, alphabet, inputmap
    name = getattr(backbone.args, "backbone_name", None) or getattr(backbone.args, "arch", "backbone")
    return ({name: backbone.args}, {name: backbone.alphabet}, {name: backbone.inputs})


def build_head(head_name, backbone=None, downstream_args=None, model_location=None, target=None,
               backbone_args=None, backbone_alphabet=None, backbone_inputmap=None):
    """Build a head by arch/class name -- the head counterpart of build_backbone.

    Preferred form ``build_head(name, backbone, model_location=path)``: input dims
    are derived from the backbone, and head-only weights (if given) are loaded from
    ``model_location`` -- mirroring ``build_backbone(name, inputs, model_location=)``.
    ``target`` is the output key the head writes into ``results`` (the symmetric
    counterpart of the backbone's input-key ``inputs``); defaults to the arch's
    target if omitted. ``model_location`` expects a *native* head state_dict (the
    head module's own keys); legacy model-namespace checkpoints load via
    ``BioFM.load_param('overall')``. Or pass explicit ``backbone_args``/
    ``backbone_alphabet``/``backbone_inputmap`` dicts. Returns the head module with
    ``.alias``/``.downstream_arch_args`` attached.
    """
    if target is not None:
        downstream_args = dict(downstream_args or {})
        downstream_args["target"] = target
    if backbone is not None:
        backbone_args, backbone_alphabet, backbone_inputmap = _backbone_interfaces(backbone)
    head = _build_head(
        head_name,
        downstream_args=downstream_args or {},
        backbone_args=backbone_args,
        backbone_alphabet=backbone_alphabet,
        backbone_inputmap=backbone_inputmap,
    )
    built_args = getattr(head, "downstream_arch_args", downstream_args or {})
    head.alias = _get_arg(built_args, "name", head_name)
    if model_location is not None:
        import torch
        state = torch.load(model_location, map_location="cpu", weights_only=False)
        # legacy model-namespace files: strip 'downstream_modules.<name>:<target>.' down
        # to the head's own (native) keys. Native head files pass through unchanged.
        if any(k.startswith("downstream_modules.") and ":" in k for k in state):
            state = {
                k.split(":", 1)[1].split(".", 1)[1]: v
                for k, v in state.items()
                if k.startswith("downstream_modules.") and ":" in k
            }
        missing, unexpected = head.load_state_dict(state, strict=False)
        if missing or unexpected:
            print(f"[build_head] {head_name}: missing={len(missing)} unexpected={len(unexpected)} keys")
    return head


def build_registered_head(head_name, backbone_args, backbone_alphabet, backbone_inputmap, downstream_args=None):
    """Deprecated: prefer ``build_head(name, backbone)``. Returns (alias, module, config)."""

    head = build_head(
        head_name,
        downstream_args=downstream_args,
        backbone_args=backbone_args,
        backbone_alphabet=backbone_alphabet,
        backbone_inputmap=backbone_inputmap,
    )
    return head.alias, head, getattr(head, "downstream_arch_args", downstream_args or {})


def acquire_default_args(cls, parser=None, arch_config=None, overrides=None):
    """Build default head args from ``add_args`` and optional arch config."""

    if parser is None:
        parser = ArgumentParser(add_help=False, conflict_handler="resolve")
    add_args = getattr(cls, "add_args", None)
    if add_args is not None:
        add_args(parser)
    args = parser.parse_args([])
    if arch_config is not None:
        arch_config(args)
    if overrides is not None:
        for key, value in _iter_arg_items(overrides):
            setattr(args, key, value)
    return args


def _iter_arg_items(args):
    if isinstance(args, Namespace):
        return vars(args).items()
    return args.items()


def _get_arg(args, key, default=None):
    if isinstance(args, Namespace):
        return getattr(args, key, default)
    return args.get(key, default)


def ensure_head_backbone_args(backbone_args):
    """Fill fields downstream heads expect from backbone args."""

    for args in backbone_args.values():
        if not hasattr(args, "layers") and hasattr(args, "num_layers"):
            args.layers = args.num_layers
        if not hasattr(args, "num_layers") and hasattr(args, "layers"):
            args.num_layers = args.layers
        if not hasattr(args, "embedding_dim_scale"):
            args.embedding_dim_scale = 1
        if not hasattr(args, "attention_dim_scale"):
            args.attention_dim_scale = 1


def normalize_head_config(downstream_args, backbone_args):
    """Normalize legacy downstream config into the form expected by heads."""

    if isinstance(downstream_args, Namespace):
        downstream_args = deepcopy(vars(downstream_args))
    else:
        downstream_args = deepcopy(downstream_args)
    downstream_args.setdefault("need_token", True)
    downstream_args.setdefault("need_logit", False)
    downstream_args.setdefault("need_embedding", [])
    downstream_args.setdefault("need_attention", [])
    downstream_args.setdefault("need_extrafeat", [])
    downstream_args.setdefault("pre_reduction", [])
    downstream_args.setdefault("pre_normalization", [])
    downstream_args.setdefault("dropout", [])

    def _parse_embedding_config(selected_layers, args):
        if selected_layers == ["all"]:
            return list(range(0, args.layers + 1))
        standard_selected_layers = set()
        for layer in selected_layers:
            assert isinstance(layer, int) and -args.layers <= layer <= args.layers
            if layer >= 0:
                standard_selected_layers.add(layer)
            else:
                standard_selected_layers.add(args.layers + 1 + layer)
        return sorted(standard_selected_layers)

    def _parse_attention_config(selected_layers, args):
        if selected_layers == ["all"]:
            return list(range(1, args.layers + 1))
        standard_selected_layers = set()
        for layer in selected_layers:
            assert isinstance(layer, int) and -args.layers <= layer <= args.layers and layer != 0
            if layer > 0:
                standard_selected_layers.add(layer)
            else:
                standard_selected_layers.add(args.layers + 1 + layer)
        return sorted(standard_selected_layers)

    need_embedding = {}
    for key, args in backbone_args.items():
        embed_layers = _parse_embedding_config(downstream_args.get("need_embedding", []), args)
        if embed_layers:
            need_embedding[key] = embed_layers
    downstream_args["need_embedding"] = need_embedding

    need_attention = {}
    for key, args in backbone_args.items():
        attention_layers = _parse_attention_config(downstream_args.get("need_attention", []), args)
        if attention_layers:
            need_attention[key] = attention_layers
    downstream_args["need_attention"] = need_attention

    need_extrafeat = {}
    for extra_feat in downstream_args.get("need_extrafeat", []):
        extra_feat_name, extra_feat_info = extra_feat.split(":")
        need_extrafeat[extra_feat_name] = {
            "type": extra_feat_info[0],
            "dim": int(extra_feat_info[1:]),
        }
    downstream_args["need_extrafeat"] = need_extrafeat

    pre_reduction = {}
    for reduction in downstream_args.get("pre_reduction", []):
        reduction_name, reduction_dim = reduction.split(":")
        pre_reduction[reduction_name] = int(reduction_dim)
    downstream_args["pre_reduction"] = pre_reduction

    if downstream_args.get("pre_normalization", []) == ["all"]:
        downstream_args["pre_normalization"] = "all"
    else:
        pre_normalization = {}
        for normalization in downstream_args.get("pre_normalization", []):
            normalization_name, normalization_type = normalization.split(":")
            pre_normalization[normalization_name] = normalization_type
        downstream_args["pre_normalization"] = pre_normalization

    dropout = {}
    for dropout_config in downstream_args.get("dropout", []):
        dropout_name, dropout_rate = dropout_config.split(":")
        dropout[dropout_name] = float(dropout_rate)
    downstream_args["dropout"] = dropout

    return downstream_args


@register_head("seqwise")
def _build_seqwise_head(head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
    from .seqwise import choose_seqwise_predictor

    return choose_seqwise_predictor(head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)


@register_head("elewise")
def _build_elewise_head(head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
    from .elewise import choose_elewise_predictor

    return choose_elewise_predictor(head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)


@register_head("pairwise")
def _build_pairwise_head(head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap):
    from .pairwise import choose_pairwise_predictor

    return choose_pairwise_predictor(head_name, downstream_args, backbone_args, backbone_alphabet, backbone_inputmap)


# Trigger concrete head registrations after registry helpers are defined.
from .pairwise.imglike_pw_predictor import ImageLike_PairWise_Predictor  # noqa: E402,F401
from .pairwise.logistic_regression import Protein_Contact_Predictor  # noqa: E402,F401
from .seqwise.seqlike_sw_predictor import SeqLike_SeqWise_Predictor  # noqa: E402,F401
