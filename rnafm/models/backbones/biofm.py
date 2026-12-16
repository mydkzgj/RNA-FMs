from collections import OrderedDict
from pathlib import Path
import urllib

import torch
from torch import nn
from rnafm.data import Alphabet
from rnafm.models.layers import RobertaClassificationHead, LM2ClassificationHead
from rnafm.models.backbones import (
    BaseBackbone,
    register_backbone,
    register_backbone_architecture,
)
from .esm import ESM2, MSATransformer, ProteinBertModel

@register_backbone("BioFM")
class BioFM(BaseBackbone):
    """
    FairseqEncoderModel - Base class for encoder-only models.
    """
    def __init__(self, args, encoder, alphabet=None, inputs=None):
        super().__init__(alphabet=alphabet, inputs=inputs)
        self.encoder = encoder
        self.args = args
        if not hasattr(self.args, "num_layers") and hasattr(self.args, "layers"):
            self.args.num_layers = self.args.layers
        if not hasattr(self.args, "layers") and hasattr(self.args, "num_layers"):
            self.args.layers = self.args.num_layers
        self.num_layers = self.args.num_layers

        # classification heads
        if True: #try:
            if getattr(args, "cls_head_names", None) is not None and getattr(args, "cls_head_classes", None) is not None:
                cls_head_names = args.cls_head_names.strip(",").split(",")
                cls_head_classes = [int(num_classes.strip(" ")) for num_classes in
                                    args.cls_head_classes.strip(",").split(",")]
                if getattr(args, "cls_head_weights", None) is not None:
                    cls_head_weights = [float(head_weight.strip(" ")) for head_weight in
                                        args.cls_head_weights.strip(",").split(",")]
                else:
                    cls_head_weights = [1.0] * len(cls_head_names)

                if getattr(args, "cls_head_types", None) is not None:
                    cls_head_types = [head_type.strip(" ") for head_type in args.cls_head_types.strip(",").split(",")]
                else:
                    cls_head_types = [None] * len(cls_head_names)

                if getattr(args, "cls_head_inputs", None) is not None:
                    cls_head_inputs = [head_input.strip(" ") for head_input in
                                       args.cls_head_inputs.strip(",").split(",")]
                else:
                    cls_head_inputs = [None] * len(cls_head_names)

                if getattr(args, "cls_head_inner_dims", None) is not None:
                    cls_head_inner_dims = [
                        int(head_inner_dim.strip(" ")) if int(head_inner_dim.strip(" ")) > 0 else None
                        for head_inner_dim in args.cls_head_inner_dims.strip(",").split(",")
                    ]
                else:
                    cls_head_inner_dims = [None] * len(cls_head_names)

                assert len(cls_head_names) == len(cls_head_classes) and len(cls_head_names) == len(cls_head_weights) \
                       and len(cls_head_names) == len(cls_head_types) and len(cls_head_names) == len(
                    cls_head_inner_dims)

                head_dict = {
                    cls_head_names[i]: (cls_head_classes[i], cls_head_weights[i], cls_head_types[i], cls_head_inputs[i], cls_head_inner_dims[i])
                    for i in range(len(cls_head_names))
                }
                self.register_classification_heads(head_dict, args.embed_dim)  # encoder.encoder.embed_dim)
            else:
                self.classification_heads = None
        else: #except:
            self.classification_heads = None

    @staticmethod
    def add_args(parser):  # only for conventional train.py rather than hydra_train.py
        parser.add_argument(
            "--core_model", type=str, default="ESM-1b", help="core model type",
            choices=["ESM-1b", "ESM-2", "MSA-Transformer"]
        )
        parser.add_argument(
            "--dropout", type=float, metavar="D", help="dropout probability"
        )
        parser.add_argument(
            "--num_layers", dest="layers", default=36, type=int, metavar="N", help="number of layers"
        )
        parser.add_argument(
            "--embed_dim", default=1280, type=int, metavar="N", help="embedding dimension"
        )
        parser.add_argument(
            "--logit_bias", action="store_true", help="whether to apply bias to logits"
        )
        parser.add_argument(
            "--ffn_embed_dim",
            default=5120,
            type=int,
            metavar="N",
            help="embedding dimension for FFN",
        )
        parser.add_argument(
            "--attention_heads",
            default=20,
            type=int,
            metavar="N",
            help="number of attention heads",
        )
        parser.add_argument(
            "--kmer_embed_base_dim",
            default=0,  # 64
            type=int,
            metavar="N",
            help="number of attention heads",
        )
        parser.add_argument(
            "--max-positions", type=int, help="number of positional embeddings to learn", default=512
        )
        parser.add_argument(
            "--token-dropout", help="arguments for ESM2", default=False, action='store_true'
        )
        parser.add_argument(
            "--checkpoint-activations", help="checkpoint activations at each layer (gradient checkpoint)",
            action='store_true',
            default=False,
        )
        parser.add_argument(
            "--offload-activations", help="move checkpointed activations to CPU after they are used.",
            action='store_true',
            default=False
        )

        parser.add_argument(
            "--theme", type=str, default="r-seq", help="sequence field theme", choices=["r-seq", "p-seq"]
        )
        parser.add_argument(
            "--token-theme", type=str, default="rna", help="alphabet token theme", choices=["protein", "rna", "rna-3mer"]
        )

        parser.add_argument(
            "--use-flash-attn", help="whether use flash attention", action='store_true',
        )

        # referenced from
        # checkpoint_activations: bool = field(
        #     default=False, metadata={"help": "checkpoint activations at each layer"}
        # )
        # offload_activations: bool = field(
        #     default=False,
        #     metadata={"help": "move checkpointed activations to CPU after they are used."},
        # )

    @classmethod
    def build_backbone(cls, args, task=None):
        """Build a new backbone instance."""

        _apply_biofm_defaults(args)
        if getattr(args, "state_dict", None) is None:
            args.state_dict = cls.load_state_dict_from_args(args)
        if getattr(args, "state_dict", None) is not None:
            cls.apply_checkpoint_args(args, args.state_dict)

        checkpoint = getattr(args, "state_dict", None)
        if cls.can_build_esm1_from_checkpoint(args, checkpoint, task):
            encoder, alphabet, model_state = ProteinBertModel.from_data(
                checkpoint, theme=args.token_theme
            )
            cls.merge_checkpoint_metadata(args, encoder.args)
            alphabet.theme = args.theme
            alphabet.k_mer = args.k_mer
            encoder.load_state_dict(model_state, strict=False)
            return cls(
                args,
                encoder,
                alphabet=alphabet,
                inputs=args.backbone_inputs or [args.theme],
            )

        # ESM-2 in the public fair-esm format (keys ``encoder.sentence_encoder.*``) ->
        # build via ESM2.from_data, whose upgrade_state_dict maps the keys + reads the
        # config from the checkpoint. Guarded by the arch-preset flag so it only affects
        # protein ESM-2, never our CDS-FM/RNA-FM checkpoints.
        if getattr(args, "load_via", None) == "esm2_from_data" and checkpoint is not None:
            encoder, alphabet, model_state = ESM2.from_data(checkpoint, theme=args.token_theme)
            alphabet.theme = args.theme
            alphabet.k_mer = getattr(args, "k_mer", 1)
            encoder.load_state_dict(model_state, strict=False)
            return cls(
                args,
                encoder,
                alphabet=alphabet,
                inputs=args.backbone_inputs or [args.theme],
            )

        alphabet = cls.build_alphabet(args, task)
        if args.core_model == "ESM-1b":
            encoder = ProteinBertModel(args, alphabet)
        elif args.core_model == "ESM-2":
            encoder = ESM2(
                num_layers=args.layers,
                embed_dim=args.embed_dim,
                attention_heads=args.attention_heads,
                alphabet=alphabet,
                token_dropout=args.token_dropout,
                ffn_embed_dim=getattr(args, "ffn_embed_dim", -1),
            )
        elif args.core_model == "MSA-Transformer":
            encoder = MSATransformer(args, alphabet)
        else:
            raise ValueError(f"Unknown BioFM core_model: {args.core_model}")

        model = cls(args, encoder, alphabet=alphabet, inputs=args.backbone_inputs or [args.theme])
        if getattr(args, "state_dict", None) is not None:
            model.load_state_dict(args.state_dict, strict=False)
        return model

    @staticmethod
    def can_build_esm1_from_checkpoint(args, checkpoint, task=None):
        if task is not None:
            return False
        if args.core_model != "ESM-1b":
            return False
        return (
            isinstance(checkpoint, dict)
            and "args" in checkpoint
            and "model" in checkpoint
            and getattr(checkpoint["args"], "arch", None) == "roberta_large"
        )

    @staticmethod
    def merge_checkpoint_metadata(target_args, checkpoint_args):
        """Keep fairseq checkpoint args while preserving registry metadata."""

        preserved = {
            key: getattr(target_args, key)
            for key in (
                "backbone_name",
                "model_name",
                "backbone_inputs",
                "core_model",
                "alphabet_arch",
                "theme",
                "token_theme",
                "k_mer",
                "prepend_bos",
                "append_eos",
                "model_location",
                "local_path",
                "hub_url",
                "hub_name",
                "hf_repo",
                "hf_filename",
                "state_dict",
            )
            if hasattr(target_args, key)
        }
        target_args.__dict__.clear()
        target_args.__dict__.update(vars(checkpoint_args))
        target_args.__dict__.update(preserved)
        if not hasattr(target_args, "layers") and hasattr(target_args, "num_layers"):
            target_args.layers = target_args.num_layers
        if not hasattr(target_args, "num_layers") and hasattr(target_args, "layers"):
            target_args.num_layers = target_args.layers

    @classmethod
    def load_model_and_alphabet(cls, backbone_name, backbone_inputs=None, **kwargs):
        from rnafm.models.backbones import build_backbone

        model = build_backbone(backbone_name, backbone_inputs=backbone_inputs, **kwargs)
        return model, model.alphabet

    @classmethod
    def load_state_dict_from_args(cls, args):
        model_location = getattr(args, "model_location", None) or getattr(args, "local_path", None)
        if model_location is not None:
            model_data = cls.load_checkpoint_local(model_location)
            if getattr(args, "model_args", None) is not None:
                model_data = {"args": args.model_args, "model": model_data}
            return model_data

        hf_repo = getattr(args, "hf_repo", None)
        hf_filename = getattr(args, "hf_filename", None)
        if hf_repo and hf_filename:
            return cls.load_checkpoint_hf(hf_repo, hf_filename)

        hub_url = getattr(args, "hub_url", None)
        if hub_url is not None:
            return cls.load_checkpoint_hub_url(hub_url)

        hub_name = getattr(args, "hub_name", None)
        if hub_name is not None:
            if hub_name.startswith("http://") or hub_name.startswith("https://"):
                return cls.load_checkpoint_hub_url(hub_name)
            return cls.load_checkpoint_hub_url(f"https://dl.fbaipublicfiles.com/fair-esm/models/{hub_name}.pt")
        return None

    @staticmethod
    def load_checkpoint_hub_url(url):
        try:
            return torch.hub.load_state_dict_from_url(url, progress=False, map_location="cpu")
        except RuntimeError:
            fn = Path(url).name
            return torch.load(f"{torch.hub.get_dir()}/checkpoints/{fn}", map_location="cpu")
        except urllib.error.HTTPError:
            raise Exception(f"Could not load {url}, check if you specified a correct model name?")

    @staticmethod
    def load_checkpoint_hf(repo_id, filename):
        """Download a checkpoint from an HF repo (handles our private RNA-FMs repo).

        Token is resolved robustly (rnafm's XDG override can hide the login token).
        """
        from huggingface_hub import hf_hub_download
        try:
            from ..hf_utils import resolve_hf_token
            token = resolve_hf_token()
        except Exception:
            token = None
        path = hf_hub_download(repo_id=repo_id, filename=filename, token=token)
        return BioFM.load_checkpoint_local(path)

    @staticmethod
    def load_checkpoint_local(model_location):
        model_location = Path(model_location)
        try:
            return torch.load(str(model_location), map_location="cpu")
        except Exception:
            return torch.load(str(model_location), map_location="cpu", weights_only=False)

    @staticmethod
    def apply_checkpoint_args(args, checkpoint):
        checkpoint_args = checkpoint.get("args") if isinstance(checkpoint, dict) else None
        if checkpoint_args is None:
            return
        for key, value in vars(checkpoint_args).items():
            if key.startswith("encoder_"):
                key = key[len("encoder_"):]
            setattr(args, key, value)
        if "model" in checkpoint:
            stripped = BioFM.strip_state_dict_prefixes(checkpoint["model"])
            args.emb_layer_norm_before = any(
                key.startswith("emb_layer_norm_before") for key in stripped
            )

    @classmethod
    def build_alphabet(cls, args, task=None):
        if task is not None and hasattr(task, "source_dictionary"):
            return task.source_dictionary
        alphabet = Alphabet.from_architecture(args.alphabet_arch, args.token_theme)
        alphabet.theme = args.theme
        alphabet.k_mer = args.k_mer
        if args.prepend_bos is not None:
            alphabet.prepend_bos = args.prepend_bos
        if args.append_eos is not None:
            alphabet.append_eos = args.append_eos
        return alphabet

    def load_state_dict(
        self,
        state_dict,
        strict=False,
        model_cfg=None,
        args=None,
    ):
        """Load matching checkpoint parameters and skip incompatible shapes."""

        state_dict = self.upgrade_state_dict(state_dict)
        if "encoder.embed_tokens.weight" in state_dict:
            state_dict["encoder.embed_tokens.weight"][self.alphabet.mask_idx].zero_()
        model_state_dict = self.state_dict()
        new_state_dict = OrderedDict()
        for param_key, value in state_dict.items():
            if param_key not in model_state_dict:
                continue
            if model_state_dict[param_key].shape == value.shape:
                new_state_dict[param_key] = value
        return super().load_state_dict(new_state_dict, strict=False)

    @staticmethod
    def upgrade_state_dict(state_dict):
        if "model" in state_dict:
            state_dict = state_dict["model"]
        stripped = BioFM.strip_state_dict_prefixes(state_dict)
        # ESM-2 fairseq checkpoints carry a *double* 'encoder.encoder.' prefix; the
        # single strip above leaves a residual 'encoder.', which would not align with
        # this wrapper's single 'encoder.' namespace -> strip the residual once more.
        # (ESM-1b loads via ProteinBertModel.from_data and never reaches here.)
        if any(k.startswith("encoder.") for k in stripped):
            stripped = {
                (k[len("encoder."):] if k.startswith("encoder.") else k): v
                for k, v in stripped.items()
            }
        return {"encoder." + key: value for key, value in stripped.items()}

    @staticmethod
    def strip_state_dict_prefixes(state_dict):
        stripped = {}
        for key, value in state_dict.items():
            if key.startswith("encoder.sentence_encoder."):
                stripped[key[len("encoder.sentence_encoder."):]] = value
            elif key.startswith("encoder."):
                stripped[key[len("encoder."):]] = value
            else:
                stripped[key] = value
        return stripped

    def forward(
        self,
        src_tokens,
        features_only=False,
        return_all_hiddens=False,
        return_cls_names=None,
        cls_input_types={},
        **kwargs,
    ):
        if "backbone_control_args" in kwargs:
            return self.forward_backbone(src_tokens, **kwargs)

        # if return_cls_names is not None:
        #     features_only = True

        # features_only, return_all_hiddens,
        result = self.encoder(src_tokens, **kwargs)

        #if classification_head_name is not None:
        #    x = self.classification_heads[classification_head_name](x)  # specify which cls head output

        # classification heads
        if return_cls_names is not None and self.classification_heads is not None and self.args.num_layers in result["representations"]:
            result["cls"] = {}
            for cls_name in self.classification_heads.keys():
                if return_cls_names == -1 or cls_name in return_cls_names:
                    cls_input_type = cls_input_types[cls_name] if cls_name in cls_input_types else self.cls_head_inputs[cls_name]
                    if isinstance(self.classification_heads[cls_name], RobertaClassificationHead):
                        result["cls"][cls_name] = self.classification_heads[cls_name](
                            result["representations"][self.args.num_layers], cls_input_type, **kwargs
                        )
                    elif isinstance(self.classification_heads[cls_name], LM2ClassificationHead):
                        result["cls"][cls_name] = self.classification_heads[cls_name](result["logits"])


        return result

    def forward_backbone(self, input_token, **kwargs):
        backbone_control_args = kwargs["backbone_control_args"]
        repr_layers = backbone_control_args["need_embedding"] or []
        need_head_weights = bool(backbone_control_args["need_attention"])
        results = self.encoder(
            input_token,
            need_head_weights=need_head_weights,
            repr_layers=repr_layers,
            return_contacts=False,
            **kwargs,
        )
        results["logits"] = {"self": results["logits"]}
        return results

    def register_classification_heads(
        self, head_dict, embed_dim, **kwargs
    ):
        """Register classification heads based on head dictionary."""

        self.cls_head_inputs = {}
        self.cls_head_weights = {}
        if head_dict is not {}:
            self.classification_heads = nn.ModuleDict()
            for key in head_dict.keys():
                name = key
                num_classes, head_weight, head_type, input_type, inner_dim = head_dict[key]
                self.cls_head_inputs[name] = input_type
                self.cls_head_weights[name] = head_weight
                if head_type == "lm-cds2trans":
                    self.classification_heads[name] = LM2ClassificationHead(head_type)
                else:
                    self.classification_heads[name] = RobertaClassificationHead(
                        input_dim=embed_dim,
                        inner_dim=inner_dim or embed_dim,
                        num_classes=num_classes,
                        # activation_fn=self.args.pooler_activation_fn,
                        pooler_dropout=0,
                        # q_noise=self.args.quant_noise_pq,
                        # qn_block_size=self.args.quant_noise_pq_block_size,
                        # do_spectral_norm=self.args.spectral_norm_classification_head,
                        head_type=head_type,
                    )
        else:
            self.classification_heads = None


def _parse_cds_fm_version(backbone_name, default):
    return int(backbone_name.split("~", 1)[1]) if "~" in backbone_name else default


def _apply_biofm_defaults(args):
    args.model_name = getattr(args, "model_name", args.backbone_name)
    args.core_model = getattr(args, "core_model", "ESM-1b")
    args.arch = getattr(args, "arch", "roberta_large")
    args.alphabet_arch = getattr(args, "alphabet_arch", "ESM-1b")
    args.theme = getattr(args, "theme", "r-seq")
    args.token_theme = getattr(args, "token_theme", "rna")
    args.k_mer = getattr(args, "k_mer", 1)
    args.prepend_bos = getattr(args, "prepend_bos", None)
    args.append_eos = getattr(args, "append_eos", None)
    args.layers = getattr(args, "layers", getattr(args, "num_layers", 12))
    args.num_layers = getattr(args, "num_layers", args.layers)
    args.embed_dim = getattr(args, "embed_dim", 640)
    args.ffn_embed_dim = getattr(args, "ffn_embed_dim", args.embed_dim * 4)
    args.attention_heads = getattr(args, "attention_heads", 20)
    args.max_positions = getattr(args, "max_positions", 1024)
    args.final_bias = getattr(args, "final_bias", False)
    args.logit_bias = getattr(args, "logit_bias", False)
    args.token_dropout = getattr(args, "token_dropout", False)
    args.dropout = getattr(args, "dropout", 0.1)
    args.attention_dropout = getattr(args, "attention_dropout", 0.1)
    args.activation_dropout = getattr(args, "activation_dropout", 0.1)
    args.max_tokens = getattr(args, "max_tokens", 2 ** 14)
    args.max_tokens_per_msa = getattr(args, "max_tokens_per_msa", args.max_tokens)
    args.embedding_dim_scale = getattr(args, "embedding_dim_scale", 1)
    args.attention_dim_scale = getattr(args, "attention_dim_scale", 1)
    args.model_location = getattr(args, "model_location", None)
    args.local_path = getattr(args, "local_path", None)
    args.hub_url = getattr(args, "hub_url", None)
    args.hub_name = getattr(args, "hub_name", None)
    args.hf_repo = getattr(args, "hf_repo", None)
    args.hf_filename = getattr(args, "hf_filename", None)
    args.model_args = getattr(args, "model_args", None)
    args.state_dict = getattr(args, "state_dict", None)


@register_backbone_architecture("BioFM", "biofm*")
def biofm(args):
    args.model_name = args.backbone_name
    args.core_model = "ESM-1b"
    args.arch = "roberta_large"
    args.alphabet_arch = "ESM-1b"
    args.theme = "r-seq"
    args.token_theme = "rna"
    args.k_mer = 1


@register_backbone_architecture("BioFM", "RNA-FM")
def rna_fm(args):
    args.model_name = "RNA-FM"
    # One place, one layout, for every released artefact: a file per backbone in
    # mydkzgj/RNA-FMs with the task heads beside it, same as CDS-FM. The old public
    # single-file copy (cuhkaih/rnafm, RNA-FM_pretrained.pth) was kept only while the
    # two were cross-checked; they are bit-identical (206 tensors, max|diff| 0.0).
    args.hf_repo = "mydkzgj/RNA-FMs"
    args.hf_filename = "backbones/RNA-FM.pt"
    args.core_model = "ESM-1b"
    args.arch = "roberta_large"
    args.alphabet_arch = "ESM-1b"
    args.theme = "r-seq"
    args.token_theme = "rna"
    args.k_mer = 1
    args.layers = 12
    args.num_layers = 12
    args.embed_dim = 640
    args.ffn_embed_dim = 5120
    args.attention_heads = 20
    args.max_positions = 1024
    args.token_dropout = False
    args.embedding_dim_scale = 1
    args.attention_dim_scale = 1


@register_backbone_architecture("BioFM", "CDS-FM-t24")
def cds_fm_t24(args):
    args.model_name = "CDS-FM-t24"
    args.hub_url = None
    args.core_model = "ESM-2"
    args.arch = "biofm_cds"
    args.alphabet_arch = "BioLM-Seq"
    args.theme = "r-seq"
    args.token_theme = "rna-3mer"
    args.k_mer = 3
    args.prepend_bos = False
    args.append_eos = False
    args.layers = 24
    args.num_layers = 24
    args.embed_dim = 1280
    args.ffn_embed_dim = 5120
    args.attention_heads = 20
    args.max_positions = 1024
    args.token_dropout = False


@register_backbone_architecture("BioFM", "CDS-FM-t24-dist")
def cds_fm_t24_dist(args):
    cds_fm_t24(args)
    args.model_name = "CDS-FM-t24-dist"

@register_backbone_architecture("BioFM", "CDS-FM-base", "CDS-FM-t33*", "CDS-FM-t33")
def cds_fm_t33(args):
    cds_fm_t24(args)
    args.model_name = "CDS-FM-t33"
    args.version = _parse_cds_fm_version(args.backbone_name, 0)


@register_backbone_architecture("BioFM", "CDS-FM", "CDS-FM-t33-dist", "CDS-FM-t33-dist*")
def cds_fm_t33_dist(args):
    cds_fm_t24(args)
    args.model_name = "CDS-FM"
    # CDS-FM-t33-dist weights live in our (private) HF repo; resolved via hf_hub_download
    # + token. (This is the flat7/version-3 checkpoint the CDS heads were trained on.)
    args.hf_repo = "mydkzgj/RNA-FMs"
    args.hf_filename = "backbones/CDS-FM.pt"
    args.layers = 33
    args.num_layers = 33
    args.version = _parse_cds_fm_version(args.backbone_name, 3)


@register_backbone_architecture("BioFM", "ESM-2-t33-650M", "ESM-2*")
def esm2_t33_650M(args):
    # Public protein ESM-2 (fair-esm hub). Loaded via ESM2.from_data (fair-esm key
    # format); the separate contact-regression is a HEAD (Protein-Contact-Predictor),
    # not part of the backbone. Same encoder machinery as CDS-FM, protein alphabet.
    args.model_name = "ESM-2-t33-650M"
    args.hub_url = "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt"
    args.load_via = "esm2_from_data"
    args.core_model = "ESM-2"
    args.arch = "roberta_large"
    args.alphabet_arch = "ESM-1b"
    args.theme = "p-seq"
    args.token_theme = "protein"
    args.k_mer = 1
    args.layers = 33
    args.num_layers = 33
    args.embed_dim = 1280
    args.ffn_embed_dim = 5120
    args.attention_heads = 20
    args.max_positions = 1024
    args.token_dropout = True
    args.embedding_dim_scale = 1
    args.attention_dim_scale = 1


@register_backbone_architecture("BioFM", "ESM-1b-t33-650M", "ESM-1b*")
def esm1b_t33_650M(args):
    # Public protein ESM-1b (fair-esm hub). core_model ESM-1b -> loads via the existing
    # ProteinBertModel.from_data branch (same path as RNA-FM), no special load flag. The
    # contact head is the same backbone-agnostic Protein-Contact-Predictor, with ESM-1b's
    # own regression weights.
    args.model_name = "ESM-1b-t33-650M"
    args.hub_url = "https://dl.fbaipublicfiles.com/fair-esm/models/esm1b_t33_650M_UR50S.pt"
    args.core_model = "ESM-1b"
    args.arch = "roberta_large"
    args.alphabet_arch = "ESM-1b"
    args.theme = "p-seq"
    args.token_theme = "protein"
    args.k_mer = 1
    args.layers = 33
    args.num_layers = 33
    args.embed_dim = 1280
    args.ffn_embed_dim = 5120
    args.attention_heads = 20
    args.max_positions = 1024
    args.token_dropout = False
    args.embedding_dim_scale = 1
    args.attention_dim_scale = 1


@register_backbone_architecture("BioFM", "ESM-2-t36-3B", "ESM-2-3B*")
def esm2_t36_3B(args):
    # Public protein ESM-2 3B (fair-esm hub). Same ESM2.from_data path as ESM-2-t33-650M,
    # only the dims differ (36 layers / 2560 embed / 40 heads). Contact head is the same
    # backbone-agnostic Protein-Contact-Predictor (in_features = 40*36 = 1440).
    args.model_name = "ESM-2-t36-3B"
    args.hub_url = "https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t36_3B_UR50D.pt"
    args.load_via = "esm2_from_data"
    args.core_model = "ESM-2"
    args.arch = "roberta_large"
    args.alphabet_arch = "ESM-1b"
    args.theme = "p-seq"
    args.token_theme = "protein"
    args.k_mer = 1
    args.layers = 36
    args.num_layers = 36
    args.embed_dim = 2560
    args.ffn_embed_dim = 10240
    args.attention_heads = 40
    args.max_positions = 1024
    args.token_dropout = True
    args.embedding_dim_scale = 1
    args.attention_dim_scale = 1
