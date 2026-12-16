# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

import warnings

from rnafm.models.backbones import build_backbone

# This pipeline's own backbone names, kept for backward compatibility with the
# existing .yml configs, mapped onto the library's registered backbones.
_BACKBONE_ALIASES = {
    "rna-fm": "RNA-FM",
    "cds-fm": "CDS-FM",
    "mrna-fm": "CDS-FM",      # historical name for the codon model
}


def choose_backbone(backbone_name):
    arch = _BACKBONE_ALIASES.get(backbone_name)
    if arch is None:
        raise Exception(
            "Wrong Backbone Type! {} (known: {})".format(
                backbone_name, ", ".join(sorted(_BACKBONE_ALIASES))
            )
        )
    if backbone_name == "mrna-fm":
        warnings.warn(
            "MODEL.BACKBONE_NAME 'mrna-fm' used to load the 12-layer codon model, which "
            "is no longer released; loading CDS-FM (33 layers) instead. Use 'cds-fm' to "
            "say so explicitly.",
            stacklevel=2,
        )
    backbone = build_backbone(arch)
    return backbone, backbone.alphabet
