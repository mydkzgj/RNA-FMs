# encoding: utf-8
"""Task registry for the self-contained mRNA downstream demos (prediction + CTL
attribution). Pure data (no rnafm / redevelop imports) so both the golden
generator and the per-task demo scripts can import it.

Each entry ties one task to:
  * the RNA-FMs model-zoo spec that builds the model  (model / heads;
    used as build_model(model, heads=heads), mirrors build_model in the zoo)
  * the committed golden file                 (golden, under the repo's data/)
  * the ORIGINAL ESM-GeneralSeq artefacts the golden is distilled from
    (config / weight / eval set / reference pd + attenweight + attribution CSVs;
    paths relative to ESM-GeneralSeq/redevelop). These are ONLY read by the
    generator on the server -- the demo scripts never touch them.
"""

# ESM-GeneralSeq names sub-backbones/combination differently from RNA-FMs;
# rewrite the reference token-dict keys onto RNA-FMs' keys.
TOKEN_KEY_REMAP = {"CDS-FM-t33-dist:": "CDS-FM:", "mRNA-a:": "mRNA:"}

# golden files live under <repo>/data/verification/<name>.pt (committed)
GOLDEN_DIR = "data/verification"

TASKS = {
    "regressor": dict(
        title="CDS-FM mRNA-Expression Regression (mRFP)",
        model="cds-fm", heads="mRNA-Expression-Regressor",
        combined=False, target="pe", sigmoid=False,
        golden="mRFP.pt", n=8,
        # -- reference (relative to ESM-GeneralSeq/redevelop), generator-only --
        esmgs_config="CONFIGs/mRNA/mRFP/Ensemble/ctl_linear_HP.yml",
        esmgs_opts=["MODEL.BACKBONE_NAMES", "('CDS-FM-t33-dist',)"],
        weight="work_space/mRNA/mRFP/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/CDS-FM-t33-dist_best_model.pth",
        target_set="test",
        pd_csv="work_space/mRNA/mRFP/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/result/pe/pd_test.csv",
        attenweight_csv="work_space/mRNA/mRFP/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/result/pe/attenweight/attenweight_test.csv",
        attribution_csv="work_space/mRNA/mRFP/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/result/pe/attribution/attribute_test.csv",
    ),
    "classifier": dict(
        title="CDS-FM mRNA-Expression Classification (MPEPE)",
        model="cds-fm", heads="mRNA-Expression-Classifier",
        combined=False, target="pe-cls", sigmoid=True,
        golden="MPEPE.pt", n=8,
        esmgs_config="CONFIGs/mRNA/MPEPE/Ensemble/ctl_linear_HP.yml",
        esmgs_opts=["MODEL.BACKBONE_NAMES", "('CDS-FM-t33-dist',)"],
        weight="work_space/mRNA/MPEPE/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/CDS-FM-t33-dist_best_model.pth",
        target_set="Laccase-13B22",
        pd_csv="work_space/mRNA/MPEPE/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/result/pe-cls/pd_Laccase-13B22.csv",
        attenweight_csv="work_space/mRNA/MPEPE/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/result/pe-cls/attenweight/attenweight_Laccase-13B22.csv",
        attribution_csv="work_space/mRNA/MPEPE/Ensemble/ctl_linear_HP#stem-name=CDS-FM-t33-dist/result/pe-cls/attribution/attribute_Laccase-13B22.csv",
    ),
    # -- mRNA-FMs COMBINED backbone (RNA-FM 5'/3'UTR + CDS-FM CDS); ctl-s ensemble,
    #    no extra feats. attribution reference exists on trainval (bs=1), so pd +
    #    attenweight + attribution are all taken from the trainval set. --
    "deg-cell": dict(
        title="mRNA-FMs mRNA-Degradation Cell (CombOpt)",
        model="mrna-fm", heads="mRNA-Deg-Cell-Predictor",
        combined=True, target="r-deg-cell", sigmoid=False,
        golden="Deg-Cell.pt", n=8,
        esmgs_config="CONFIGs/mRNA/CombOpt/Deg-Cell/Ensemble/ctl_linear_HP.yml",
        esmgs_opts=[],
        weight="work_space/mRNA/CombOpt/Deg-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/RNA-FM:2~CDS-FM-t33-dist:1_best_model.pth",
        target_set="trainval",
        pd_csv="work_space/mRNA/CombOpt/Deg-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-deg-cell/pd_trainval.csv",
        attenweight_csv="work_space/mRNA/CombOpt/Deg-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-deg-cell/attenweight/attenweight_trainval.csv",
        attribution_csv="work_space/mRNA/CombOpt/Deg-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-deg-cell/attribution/attribution_trainval.csv",
    ),
    "deg-solu": dict(
        title="mRNA-FMs mRNA-Degradation Solu (CombOpt)",
        model="mrna-fm", heads="mRNA-Deg-Solu-Predictor",
        combined=True, target="r-deg-solu", sigmoid=False,
        golden="Deg-Solu.pt", n=8,
        esmgs_config="CONFIGs/mRNA/CombOpt/Deg-Solu/Ensemble/ctl_linear_HP.yml",
        esmgs_opts=[],
        weight="work_space/mRNA/CombOpt/Deg-Solu/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/RNA-FM:2~CDS-FM-t33-dist:1_best_model.pth",
        target_set="trainval",
        pd_csv="work_space/mRNA/CombOpt/Deg-Solu/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-deg-solu/pd_trainval.csv",
        attenweight_csv="work_space/mRNA/CombOpt/Deg-Solu/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-deg-solu/attenweight/attenweight_trainval.csv",
        attribution_csv="work_space/mRNA/CombOpt/Deg-Solu/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-deg-solu/attribution/attribution_trainval.csv",
    ),
    "rbl-cell": dict(
        title="mRNA-FMs Ribosome-Load Cell (CombOpt)",
        model="mrna-fm", heads="mRNA-RBL-Cell-Predictor",
        combined=True, target="r-rbl-cell", sigmoid=False,
        golden="RBL-Cell.pt", n=8,
        esmgs_config="CONFIGs/mRNA/CombOpt/RBL-Cell/Ensemble/ctl_linear_HP.yml",
        esmgs_opts=[],
        weight="work_space/mRNA/CombOpt/RBL-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/RNA-FM:2~CDS-FM-t33-dist:1_best_model.pth",
        target_set="trainval",
        pd_csv="work_space/mRNA/CombOpt/RBL-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-rbl-cell/pd_trainval.csv",
        attenweight_csv="work_space/mRNA/CombOpt/RBL-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-rbl-cell/attenweight/attenweight_trainval.csv",
        attribution_csv="work_space/mRNA/CombOpt/RBL-Cell/Ensemble/ctl_linear_HP#stem-name=RNA-FM:2~CDS-FM-t33-dist:1/result/r-rbl-cell/attribution/attribution_trainval.csv",
    ),
    "icodon": dict(
        title="CDS-FM mRNA-Stability Regression (iCodon)",
        model="cds-fm", heads="mRNA-Stability-Predictor",
        combined=False, target="r-mrs", sigmoid=False,
        golden="iCodon.pt", n=8,
        esmgs_config="CONFIGs/mRNA/iCodon/Hold-Out/ctl_mlp_HP.yml",
        esmgs_opts=["MODEL.BACKBONE_NAMES", "('CDS-FM-t33-dist',)"],
        weight="work_space/mRNA/iCodon/Hold-Out/ctl_mlp_HP#stem-name=CDS-FM-t33-dist/CDS-FM-t33-dist_best_model.pth",
        # dataloader set for tokens + attribution; prediction pd looked up by name
        # from the full-test pd (all 13 attribution samples are present there).
        target_set="test-protein-7263",
        pd_csv="work_space/mRNA/iCodon/Hold-Out/ctl_mlp_HP#stem-name=CDS-FM-t33-dist/result/r-mrs-back/pd_test.csv",
        attenweight_csv="work_space/mRNA/iCodon/Hold-Out/ctl_mlp_HP#stem-name=CDS-FM-t33-dist/result/r-mrs/attenweight/attenweight_test-protein-7263.csv",
        attribution_csv="work_space/mRNA/iCodon/Hold-Out/ctl_mlp_HP#stem-name=CDS-FM-t33-dist/result/r-mrs/attribution/attribution_test-protein-7263.csv",
    ),
}
