# encoding: utf-8
"""Shared engine for the self-contained mRNA demos: load a committed golden file,
build the RNA-FMs model from the HF repo, and check it reproduces the original
ESM-GeneralSeq results for a few samples -- both the forward PREDICTION and the
CTL EXPLANATIONS (attention weight + attribution).

Runs anywhere with `import rnafm` + HF access (needs the private-repo token via
`token=`, `HF_TOKEN`, or a prior `huggingface-cli login`); no ESM-GeneralSeq /
server needed at runtime.
"""
import os
import torch
from rnafm.models import build_model

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GOLDEN_DIR = os.path.join(REPO_ROOT, "data", "verification")


def run(golden_name, atol_pred=1e-3, atol_interp=1e-4):
    blob = torch.load(os.path.join(GOLDEN_DIR, golden_name), weights_only=False)
    meta, samples = blob["meta"], blob["samples"]
    target = meta["target"]

    print(f"=== {meta['title']} ===")
    print(f"golden {golden_name}: {len(samples)} samples | "
          f"build_model({meta['model']!r}, heads={meta['heads']!r}) -> target {target!r}")

    model, _ = build_model(meta["model"], heads=meta["heads"])
    model.eval()
    model.backbone_frozen = 0                      # grad through the head (attribution)

    n_hook = 0
    for mn, mod in model.named_modules():          # arm CTL attribution on each fold's pre_proj
        if mn.startswith("downstream_modules.seq-like_ctl") and mn.endswith(".pre_proj"):
            mod.init_attribution(); n_hook += 1
    dsm_key = next(k for k in model.downstream_modules if target in k and "ctl" in k)
    dsm = model.downstream_modules[dsm_key]
    aw_key = f"{target}/attenweight"

    mx_pred = mx_aw = mx_at = 0.0
    for s in samples:
        out = model({"description": [s["name"]], "token": s["token"], **s["extra"]})
        pred = out[target].flatten()[0].item()                          # raw forward prediction
        aw = out[aw_key][0].mean(dim=0)[0].detach()                     # cls-query attention
        ret = dsm.do_attribution(out[target], None, extra_inputs=[], verbose=False)
        attr = (ret[0] if isinstance(ret, tuple) else ret)[0].detach()  # per-position attribution

        r_aw = torch.tensor(s["ref_attenweight"]); r_at = torch.tensor(s["ref_attribution"])
        L = min(len(aw), len(r_aw), len(attr), len(r_at))
        d_pred = abs(pred - s["ref_pred"])
        d_aw = (aw[:L] - r_aw[:L]).abs().max().item()
        d_at = (attr[:L] - r_at[:L]).abs().max().item()
        mx_pred = max(mx_pred, d_pred); mx_aw = max(mx_aw, d_aw); mx_at = max(mx_at, d_at)
        prob = f" (p={torch.sigmoid(torch.tensor(pred)).item():.3f})" if meta["sigmoid"] else ""
        print(f"{s['name']:>44s}  pred {pred:+.4f} vs {s['ref_pred']:+.4f}{prob} (d={d_pred:.1e})  "
              f"aw_d={d_aw:.1e}  attr_d={d_at:.1e}")

    ok = mx_pred < atol_pred and mx_aw < atol_interp and mx_at < atol_interp
    print(f"\nMAX  prediction {mx_pred:.2e} | attenweight {mx_aw:.2e} | attribution {mx_at:.2e}  "
          + ("-> MATCH ✅" if ok else "-> MISMATCH ❌"))
    return ok
