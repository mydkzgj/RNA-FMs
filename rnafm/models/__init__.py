from .backbones import *  # noqa: F401,F403
from .heads import *  # noqa: F401,F403
from .layers import *  # noqa: F401,F403
from .base import BaseModel  # noqa: F401
from .workflow import *  # noqa: F401,F403

MODEL_REGISTRY = {}


def register_model(name):
    """Register a model-zoo spec under ``name`` (mirrors register_backbone / register_head)."""
    def deco(spec_fn):
        MODEL_REGISTRY[name] = spec_fn
        return spec_fn
    return deco


# The order the models are introduced everywhere else: the three sequence models in the
# order they build on each other -- nucleotide, codon, then the assembled transcript --
# and the protein ESM backbones last, since they are here only as CDS-FM's reference
# point. Alphabetically, "cds-fm" came first and the ESMs sorted into the middle, which
# reads as though they ranked alongside the RNA models. A name missing from this list
# still lists, after the rest, alphabetically.
_DISPLAY_ORDER = ("rna-fm", "cds-fm", "mrna-fms", "esm-1b", "esm-2", "esm-2-3b")


def list_models():
    rank = {name: i for i, name in enumerate(_DISPLAY_ORDER)}
    return sorted(MODEL_REGISTRY, key=lambda n: (rank.get(n, len(rank)), n))


def build_model(name, heads=None, token=None):
    """Build a registered model: a backbone + zero or more named heads, from the HF repo.
    Dispatches to the model class's ``build_model`` classmethod (mirrors
    ``build_backbone(name) -> cls.build_backbone`` and ``build_head(name) -> cls.build_head``).

      build_model("cds-fm")                                  # backbone only (embeddings)
      build_model("cds-fm", heads="mRNA-Expression-Regressor")    # + one head
      build_model("rna-fm",  heads="RNA-SS-Predictor@PDB-All")    # pick a data variant with @
      build_model("cds-fm", heads=["mRNA-Expression-Regressor", "mRNA-Stability-Predictor"])  # many
    """
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model {name!r}; choose from {list_models()}")
    spec = MODEL_REGISTRY[name]()
    cls = spec.get("cls", BaseModel)
    return cls.build_model(spec, heads=heads, token=token)


# ---------------------------------------------------------------------------
# Model zoo -- one entry per backbone family. ``heads`` maps arch -> {data: file}
# in the private repo mydkzgj/RNA-FMs; ``build_model`` picks the head file by
# "Arch@Data" (or the sole data variant when @ is omitted). Replaces the
# hand-written loaders that used to live in pretrained.py.
# ---------------------------------------------------------------------------
@register_model("cds-fm")
def _cds_fm():
    return dict(
        backbone="CDS-FM", backbone_file="backbones/CDS-FM.pt",
        heads={
            "mRNA-Expression-Classifier": {"MPEPE":  "heads/CDS-FM_mRNA-Expression-Classifier_MPEPE.pt"},
            "mRNA-Expression-Regressor":  {"mRFP":   "heads/CDS-FM_mRNA-Expression-Regressor_mRFP.pt"},
            "mRNA-Expression-Ranker":     {"MPEPE":  "heads/CDS-FM_mRNA-Expression-Ranker_MPEPE.pt"},
            "mRNA-Stability-Predictor":   {"iCodon": "heads/CDS-FM_mRNA-Stability-Predictor_iCodon.pt"},
        },
    )


@register_model("rna-fm")
def _rna_fm():
    return dict(
        backbone="RNA-FM", backbone_file="backbones/RNA-FM.pt",
        heads={
            "RNA-SS-Predictor": {
                "PDB-All":     "heads/RNA-FM_RNA-SS-Predictor_PDB-All.pt",
                "PDB-TR1":     "heads/RNA-FM_RNA-SS-Predictor_PDB-TR1.pt",
                "RNAStralign": "heads/RNA-FM_RNA-SS-Predictor_RNAStralign.pt",
                "bpRNA":       "heads/RNA-FM_RNA-SS-Predictor_bpRNA.pt",
            },
        },
    )


# "mrna-fms" matches what the model is called everywhere else (the backbone arch is
# "mRNA-FMs"). The singular "mrna-fm" is deliberately NOT an alias for it: that name
# used to mean the 12-layer codon model, so a script written against it wants something
# closer to CDS-FM than to this three-part assembly, and resolving it here would hand
# back the wrong model without a word. Unregistered, it raises instead.
@register_model("mrna-fms")
def _mrna_fms():
    return dict(
        backbone="mRNA-FMs", backbone_file=None,   # combined backbone auto-assembles sub-backbones
        heads={
            "mRNA-Deg-Cell-Predictor": {"CombOpt": "heads/mRNA-FMs_mRNA-Deg-Cell-Predictor_CombOpt.pt"},
            "mRNA-Deg-Solu-Predictor": {"CombOpt": "heads/mRNA-FMs_mRNA-Deg-Solu-Predictor_CombOpt.pt"},
            "mRNA-RBL-Cell-Predictor": {"CombOpt": "heads/mRNA-FMs_mRNA-RBL-Cell-Predictor_CombOpt.pt"},
        },
    )


# Protein ESM-2 -- backbone from the public fair-esm hub (via its BioFM arch preset),
# and the ESM contact head as a normal head (Protein-Contact-Predictor). Fully
# build_backbone + build_head, exactly like CDS-FM. Contacts come out as results["p-contact"].
@register_model("esm-2")
def _esm2():
    return dict(
        backbone="ESM-2-t33-650M", backbone_file=None,   # backbone downloads from the fair-esm hub
        heads={"Protein-Contact-Predictor": {"UR50D": "heads/ESM-2_Protein-Contact-Predictor_UR50D.pt"}},
    )


@register_model("esm-1b")
def _esm1b():
    return dict(
        backbone="ESM-1b-t33-650M", backbone_file=None,   # backbone downloads from the fair-esm hub
        heads={"Protein-Contact-Predictor": {"UR50S": "heads/ESM-1b_Protein-Contact-Predictor_UR50S.pt"}},
    )


@register_model("esm-2-3b")
def _esm2_3b():
    return dict(
        backbone="ESM-2-t36-3B", backbone_file=None,   # backbone downloads from the fair-esm hub
        heads={"Protein-Contact-Predictor": {"UR50D": "heads/ESM-2-3B_Protein-Contact-Predictor_UR50D.pt"}},
    )
