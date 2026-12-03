# encoding: utf-8
"""Base model.

``BaseModel`` composes a backbone with one or more registered heads on a shared
data/results bus: the backbone reads token inputs and produces per-input outputs,
each head reads from that bus and writes ``results[<target>]`` (plus ``<target>/<k>``
for extra outputs like attention weights). It is the default assembled model and the
base class to subclass for custom assembly strategies. Build one with
``build_model`` (see ``builder.py``).
"""
from collections import OrderedDict

import torch
from torch import nn

from .heads import _backbone_interfaces


class BaseModel(nn.Module):
    def __init__(
        self,
        backbone,
        heads=None,
        backbone_inputmap=None,
        backbone_alphabet=None,
        backbone_control_config=None,
        backbone_frozen=0,
    ):
        super().__init__()
        self.backbone = backbone
        # derive the backbone's interface from the object when not given (mirrors build_head)
        if backbone_inputmap is None or backbone_alphabet is None:
            _, _alphabet, _inputmap = _backbone_interfaces(backbone)
            backbone_inputmap = _inputmap if backbone_inputmap is None else backbone_inputmap
            backbone_alphabet = _alphabet if backbone_alphabet is None else backbone_alphabet
        self.backbone_inputmap = backbone_inputmap
        self.backbone_alphabet = backbone_alphabet
        self.backbone_control_config = backbone_control_config or self._make_default_control_config()
        self.backbone_frozen = backbone_frozen
        if isinstance(heads, list):
            heads = OrderedDict(heads)
        heads = heads or {}
        self.downstream_modules = nn.ModuleDict(
            {name: head for name, head in heads.items() if isinstance(head, nn.Module)}
        )
        self.heads = self.downstream_modules
        # wire each head's control needs (need_logit / embedding / attention) into the backbone
        for head in self.downstream_modules.values():
            downstream_args = getattr(head, "downstream_args", None)
            if downstream_args is not None:
                self.update_backbone_control_info(downstream_args)

    @classmethod
    def build_model(cls, spec, heads=None, token=None):
        """Build a zoo model from a spec: a backbone + zero or more named heads. The
        module-level ``build_model(name, heads)`` (models/__init__.py) dispatches here,
        mirroring ``build_backbone -> cls.build_backbone`` and ``build_head -> cls.build_head``.
        ``heads``: None (backbone only) | "Arch" | "Arch@Data" | a list thereof."""
        from huggingface_hub import hf_hub_download
        from .backbones import build_backbone
        from .heads import build_head
        from .hf_utils import resolve_hf_token

        repo = spec.get("repo", "mydkzgj/RNA-FMs")
        tok = resolve_hf_token(token)
        def _hf(path):
            return hf_hub_download(repo, path, token=tok) if path else None

        backbone = build_backbone(spec["backbone"], model_location=_hf(spec.get("backbone_file")))
        head_modules = {}
        for h in ([heads] if isinstance(heads, str) else list(heads or [])):
            arch, _, data = h.partition("@")             # "Arch" or "Arch@Data"
            variants = spec["heads"][arch]
            data = data or next(iter(variants))          # default = the sole/first data variant
            head = build_head(arch, backbone, model_location=_hf(variants[data]))
            head_modules[head.alias] = head
        model = cls(backbone, head_modules, backbone_frozen=1)
        alphabet = getattr(backbone, "alphabet", None) or getattr(backbone, "alphabet_dict", None)
        return model, alphabet

    # -----------------------------------------------------------------------
    # The CTL workflow as methods: prediction -> attribution -> optimization.
    # These tokenise for you and default ``target`` to the model's sole head;
    # the implementations live in ``rnafm.models.workflow``.
    # -----------------------------------------------------------------------
    def targets(self):
        """The ``results`` keys this model's heads write, in order."""
        return [n.split(":", 1)[1] if ":" in n else n for n in self.downstream_modules]

    def _resolve_target(self, target=None):
        if target is not None:
            return target
        available = self.targets()
        if len(available) == 1:
            return available[0]
        if not available:
            raise RuntimeError(
                "this model has no head, so there is nothing to predict -- build one with "
                "build_model(name, heads=...), or use build_backbone(name) for embeddings")
        raise ValueError(f"this model carries {len(available)} heads, so the target is "
                         f"ambiguous -- pass target=<one of {available}>")

    def _alphabet(self):
        """The one :class:`~rnafm.data.alphabet.Alphabet` this model tokenises with, or
        ``None`` when the backbone reads several token streams.

        ``backbone_alphabet`` is a dict keyed by sub-backbone name -- a single entry for a
        plain backbone, several for a combined one (mRNA-FMs).
        """
        alphabet = self.backbone_alphabet
        if hasattr(alphabet, "get_batch_converter"):
            return alphabet
        if isinstance(alphabet, dict):
            if len(alphabet) != 1:
                return None
            sole = next(iter(alphabet.values()))
            return sole if hasattr(sole, "get_batch_converter") else None
        return getattr(self.backbone, "alphabet", None)

    def _require_alphabet(self):
        alphabet = self._alphabet()
        if alphabet is None:
            raise TypeError(
                "this backbone reads several token streams (mRNA-FMs), so it cannot "
                "tokenise a bare sequence -- pass a prebuilt inputs dict instead")
        return alphabet

    def _k_mer(self):
        """Tokens per residue, read off the vocabulary: 3 for a codon model, else 1."""
        toks = getattr(self._alphabet(), "standard_toks", None) or []
        return len(toks[0]) if toks and isinstance(toks[0], str) else 1

    def _tokenize(self, sequence, name="seq"):
        """``str`` / ``[str]`` / ``[(name, seq)]`` -> ``(descriptions, token tensor)``."""
        alphabet = self._require_alphabet()
        if isinstance(sequence, str):
            data = [(name, sequence)]
        elif len(sequence) and isinstance(sequence[0], str):
            data = [(f"{name}{i}", s) for i, s in enumerate(sequence)]
        else:
            data = list(sequence)
        descriptions, _, tokens = alphabet.get_batch_converter()(data, self._k_mer())
        return descriptions, tokens

    def _inputs(self, sequence, name="seq"):
        """Anything :meth:`_tokenize` accepts, or an already-built inputs dict."""
        if isinstance(sequence, dict):
            return sequence
        descriptions, tokens = self._tokenize(sequence, name=name)
        return {"description": list(descriptions),
                "token": tokens.to(next(self.parameters()).device)}

    def predict(self, sequence, *, target=None, name="seq", **kw):
        """Score ``sequence`` with this model's head -- step 1, **prediction**.

        Returns a float for a single sequence, else an ``(N,)`` array. Pass
        ``features={...}`` for the heads that consume sample-level inputs (iCodon).
        """
        from .workflow.prediction import score_sequences
        tokens = (sequence["token"] if isinstance(sequence, dict)
                  else self._tokenize(sequence, name=name)[1])
        if hasattr(tokens, "detach"):
            tokens = tokens.detach().cpu().numpy()
        scores, _ = score_sequences(self, self._resolve_target(target), tokens,
                                    name=name, **kw)
        return float(scores[0]) if isinstance(sequence, str) else scores

    def attribute(self, sequence, *, target=None, name="seq", features=None):
        """Explain the score of ``sequence`` -- step 2, **attribution**.

        Returns ``(prediction, attenweight, attribution, extra)``. Needs a forward *and*
        a backward pass; for the attention weight alone use
        :func:`~rnafm.models.workflow.attribution.position_weights`.

        ``features`` carries the sample-level inputs some heads consume, the same dict
        :meth:`predict` and :meth:`optimize` take::

            context = {"species": onehot("human", SPECIES), ...}
            model.attribute(cds, features=context)
        """
        from .workflow.attribution import interpret_ctl
        inputs = self._inputs(sequence, name=name)
        if features:
            inputs = {**inputs, **features}
        return interpret_ctl(self, self._resolve_target(target), inputs)

    def motif(self, sequences, *, target=None, name="seq", features=None,
              region=None, signed=True, reduce="mean"):
        """Attribution-weighted motif over a *set* of sequences -- step 2 read across a
        cohort instead of one sequence.

        Returns ``(matrix, attention)``: the ``(L, 4)`` matrix
        :func:`~rnafm.models.workflow.motif.weighted_motif` builds, in ``A, C, G, U``
        column order, and the cohort-mean attention weight over the same region, which
        :func:`~rnafm.models.workflow.motif.plot_motif_logo` takes as its ``attention=``
        overlay. One forward *and* backward pass per sequence, so this costs
        ``len(sequences)`` times a single :meth:`attribute` call.

        ``features`` is shared by the whole cohort, as the sample-level context is in the
        heads that read one (iCodon).
        """
        from .workflow.motif import cohort_attention, weighted_motif
        sequences = [sequences] if isinstance(sequences, str) else list(sequences)
        per_codon = self._k_mer() == 3
        attributions, weights = [], []
        for index, sequence in enumerate(sequences):
            _, attenweight, attribution, _ = self.attribute(
                sequence, target=target, name=f"{name}{index}", features=features)
            attributions.append(attribution)
            weights.append(attenweight)
        matrix = weighted_motif(sequences, attributions, region=region,
                                per_codon=per_codon, signed=signed, reduce=reduce)
        attention = cohort_attention(sequences, weights, region=region,
                                     per_codon=per_codon)
        return matrix, attention

    def optimize(self, sequence, *, target=None, **kw):
        """Search for a higher-scoring variant of ``sequence`` -- step 3,
        **optimization**. Returns a
        :class:`~rnafm.models.workflow.optimization.Trajectory`.

        Takes the same keywords as
        :func:`~rnafm.models.workflow.optimization.optimize` -- ``rounds``, ``guide``,
        ``vocab``, ``direction``, ``features`` and the rest.
        """
        from .workflow.optimization import optimize as _optimize
        return _optimize(self, self._require_alphabet(), sequence,
                         target=self._resolve_target(target), **kw)

    def _backbone_keys(self):
        if hasattr(self.backbone, "module_dict"):
            return list(self.backbone.module_dict.keys())
        if self.backbone_inputmap:
            return list(self.backbone_inputmap.keys())
        return [getattr(self.backbone, "args", None).model_name]

    def _make_default_control_config(self):
        return {
            key: {"need_logit": False, "need_embedding": [], "need_attention": []}
            for key in self._backbone_keys()
        }

    def update_backbone_control_info(self, downstream_args):
        for key in self.backbone_control_config:
            if downstream_args.get("need_logit") is True:
                self.backbone_control_config[key]["need_logit"] = True
            if key in downstream_args.get("need_embedding", {}):
                need_embedding = set(self.backbone_control_config[key]["need_embedding"])
                need_embedding |= set(downstream_args["need_embedding"][key])
                self.backbone_control_config[key]["need_embedding"] = sorted(need_embedding)
            if key in downstream_args.get("need_attention", {}):
                self.backbone_control_config[key]["need_attention"] = True

    def _normalize_raw_inputs(self, inputs):
        if not isinstance(inputs, dict) or "token" not in inputs:
            return inputs
        if isinstance(inputs["token"], dict):
            return inputs
        if not self.backbone_inputmap:
            return inputs

        token_map = {}
        for model_key, input_names in self.backbone_inputmap.items():
            for input_name in input_names:
                token_map[f"{model_key}:{input_name}"] = inputs["token"]
        normalized = dict(inputs)
        normalized["token"] = token_map
        return normalized

    def _forward_backbone(self, raw_inputs, *args, **kwargs):
        if hasattr(self.backbone, "module_dict") and self.backbone_inputmap is not None:
            token = raw_inputs["token"] if isinstance(raw_inputs, dict) and "token" in raw_inputs else raw_inputs
            return self.backbone(
                token,
                self.backbone_inputmap,
                *args,
                backbone_control_args=self.backbone_control_config,
                **kwargs,
            )

        if isinstance(raw_inputs, dict) and "token" in raw_inputs:
            token = raw_inputs["token"]
            if isinstance(token, dict):
                token = next(iter(token.values()))
        else:
            token = raw_inputs

        control_key = next(iter(self.backbone_control_config))
        output = self.backbone(
            token,
            *args,
            backbone_control_args=self.backbone_control_config[control_key],
            return_cls_names=-1,
            cls_input_types=self.backbone.cls_head_inputs if hasattr(self.backbone, "cls_head_inputs") else {},
            **kwargs,
        )
        input_name = self.backbone_inputmap[control_key][0] if self.backbone_inputmap else "input"
        return {f"{control_key}:{input_name}": output}

    def forward(self, inputs, *args, **kwargs):
        raw_inputs = self._normalize_raw_inputs(inputs)
        if self.backbone_frozen == 1:
            self.backbone.eval()
            with torch.no_grad():
                outputs = self._forward_backbone(raw_inputs, *args, **kwargs)
        else:
            outputs = self._forward_backbone(raw_inputs, *args, **kwargs)

        if not self.downstream_modules:
            return outputs
        results = OrderedDict(outputs) if isinstance(outputs, dict) else OrderedDict([("backbone", outputs)])
        for name, head in self.downstream_modules.items():
            if hasattr(head, "get_downstream_input"):
                head_inputs = head.get_downstream_input(raw_inputs, outputs)
                head_output = head(head_inputs)
            else:
                head_output = head(outputs)
            target_name = name.split(":", 1)[1] if ":" in name else name
            if isinstance(head_output, dict):
                for output_key, output_value in head_output.items():
                    if output_key == "output":
                        results[target_name] = output_value.float()
                    else:
                        results[f"{target_name}/{output_key}"] = output_value.float()
            else:
                results[target_name] = head_output.float()
        return results

    def load_param(self, load_choice, model_path):
        try:
            param_dict = torch.load(model_path, map_location="cpu")
        except Exception:
            param_dict = torch.load(model_path, map_location="cpu", weights_only=False)
        if param_dict.get("model") is not None and param_dict.get("args") is not None:
            print("Does not reload weights from official pre-trained file!")
            return 1

        if load_choice == "backbone":
            source_dict = {
                key.replace("backbone.", "", 1): value
                for key, value in param_dict.items()
            }
            self.backbone.load_state_dict(source_dict, strict=False)
            print("Complete Load Weight")
            return None

        if load_choice == "overall":
            target_dict = self.state_dict()
            mapped = OrderedDict()
            for source_key, value in param_dict.items():
                target_key = self._map_overall_key(source_key, target_dict)
                if target_key is not None and target_dict[target_key].shape == value.shape:
                    mapped[target_key] = value
            self.load_state_dict(mapped, strict=False)
            print("Complete Load Weight")
            return None

        if load_choice == "none":
            print("Do not reload Weight by myself.")
            return None
        raise ValueError(f"Unknown load choice: {load_choice}")

    @staticmethod
    def _canonical_state_key(key):
        if ":" not in key:
            return key
        sub_keys = key.split(":")
        module_master_name = sub_keys[0]
        module_branch_name = sub_keys[1].split(".", 1)[1]
        return module_master_name + "." + module_branch_name

    def _map_overall_key(self, source_key, target_dict):
        target_by_canonical = {
            self._canonical_state_key(key): key
            for key in target_dict
        }
        source_canonical = self._canonical_state_key(source_key)
        source_canonical = self._map_legacy_downstream_key(source_canonical)
        if source_canonical in target_by_canonical:
            return target_by_canonical[source_canonical]

        if source_canonical.startswith("backbone.module_dict."):
            parts = source_canonical.split(".", 4)
            if len(parts) == 5:
                with_model = ".".join(parts[:3] + ["model", parts[3], parts[4]])
                if with_model in target_by_canonical:
                    return target_by_canonical[with_model]
        return None

    @staticmethod
    def _map_legacy_downstream_key(key):
        legacy_prefix = "downstream_modules.pc-resnet_1_sym_first."
        new_prefix = "downstream_modules.img-like_pwc_none_resnet_none_1."
        if key.startswith(legacy_prefix):
            suffix = key[len(legacy_prefix):]
            if suffix.startswith("pre_reduction."):
                suffix = "pre_redu_and_norm.embedding.reduction." + suffix[len("pre_reduction."):]
            return new_prefix + suffix
        if key.startswith("backbone."):
            suffix = key[len("backbone."):]
            return "backbone.encoder." + suffix
        return key
