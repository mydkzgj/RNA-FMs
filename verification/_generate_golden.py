# encoding: utf-8
"""Golden generator (run ONCE on the server, read-only w.r.t. ESM-GeneralSeq).

For a task it distils a few samples into a self-contained golden file committed
under the repo's data/verification/<task>.pt:

    {name, sequence, gt,
     token,   # RNA-FMs-ready (remapped, bare tensor for a single backbone)
     extra,   # RNA-FMs-ready extra-feature tensors ({} unless the head uses them)
     ref_pred, ref_attenweight, ref_attribution}   # from the ESM-GeneralSeq work_space

The per-task demo scripts then need NOTHING from ESM-GeneralSeq -- they load the
golden, build the RNA-FMs model from HF, and check they reproduce ref_*.

  python _generate_golden.py --task icodon        # needs the redevelop deps (BioLM env)
"""
import sys, os, argparse, csv, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _tasks import TASKS, TOKEN_KEY_REMAP, GOLDEN_DIR

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _read_pd(path):
    """name -> (gt, pd). Handles `name,gt,pd` (expression) and `filename,pred`
    (CombOpt deg/rbl, 2-col, gt absent)."""
    out = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0] in ("name", "filename"):   # skip header
                continue
            if len(row) >= 3:
                out[str(row[0])] = (float(row[1]), float(row[2]))
            else:
                out[str(row[0])] = (float("nan"), float(row[1]))
    return out


def _read_vec(path):
    """name -> [float,...] from a `name,v0,v1,...` csv (no header)."""
    out = {}
    with open(path) as f:
        for row in csv.reader(f):
            if not row or row[0] == "name":
                continue
            out[str(row[0])] = [float(x) for x in row[1:]]
    return out


def _remap_token(token_dict):
    out = {}
    for k, v in token_dict.items():
        for src, dst in TOKEN_KEY_REMAP.items():
            k = k.replace(src, dst)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True, choices=list(TASKS))
    ap.add_argument("--esmgs", default="/mnt/nas/chenjiayang/Projects/ESM-GeneralSeq")
    a = ap.parse_args()
    t = TASKS[a.task]
    redev = os.path.join(a.esmgs, "redevelop")

    pd_map = _read_pd(os.path.join(redev, t["pd_csv"]))
    aw_map = _read_vec(os.path.join(redev, t["attenweight_csv"]))
    at_map = _read_vec(os.path.join(redev, t["attribution_csv"]))
    print(f"[{a.task}] ref: {len(pd_map)} pd, {len(aw_map)} attenweight, {len(at_map)} attribution rows")

    os.chdir(redev)
    sys.path.insert(0, a.esmgs); sys.path.insert(0, redev)
    from config import cfg
    cfg.merge_from_file(t["esmgs_config"])
    cfg.merge_from_list(["MODEL.DEVICE", "cpu", "MODEL.DEVICE_ID", "(0,)",
                         "EVAL.DATALOADER.BATCH_SIZE", "1"] + t["esmgs_opts"])
    from model import build_model
    from data import make_data_loader
    model = build_model(cfg); model.eval()
    model.load_param("overall", os.path.join(redev, t["weight"]))
    loader = make_data_loader(cfg, model.backbone_alphabet, model.backbone_inputmap,
                              t["target_set"], is_train=False)

    golden = []
    for bi, batch in enumerate(loader):
        if len(golden) >= t["n"]:
            break
        data, anns = batch
        nm = data.get("description", data.get("name")); nm = nm[0] if nm else bi
        nm = str(nm)                          # loader ids are ints; csv keys are strings
        if nm not in aw_map or nm not in at_map:            # attenweight/attribution align w/ loader
            continue
        # ref_pred = the ORIGINAL model's forward output (what RNA-FMs must reproduce).
        # cross-check against the committed pd csv: for expression they agree, for
        # CombOpt deg/rbl the pd csv is a different artefact (noted, |Δ| printed).
        with torch.no_grad():
            out = model(data)
        tgt_key = next(k for k in out if k.startswith(t["target"]) and "/" not in k)
        ref_pred = float(out[tgt_key].flatten()[0])
        gt = float(anns[t["target"]].flatten()[0]) if t["target"] in anns else float("nan")
        cmp = float(torch.sigmoid(torch.tensor(ref_pred))) if t["sigmoid"] else ref_pred
        csv_pd = pd_map.get(nm, (None, None))[1]
        note = "" if csv_pd is None else f"  pd_csv={csv_pd:+.4f} |d|={abs(cmp - csv_pd):.1e}"

        seq = data["string"].get("r-seq", data["string"].get("r-seq#mrna", [""]))[0]
        token = next(iter(_remap_token(data["token"]).values())) if not t["combined"] \
            else _remap_token(data["token"])
        extra = {k: v.detach().cpu() for k, v in data.items() if isinstance(v, torch.Tensor)}
        golden.append({
            "name": nm, "sequence": seq, "gt": gt,
            "token": token.detach().cpu() if torch.is_tensor(token) else token,
            "extra": extra,
            "ref_pred": ref_pred,
            "ref_attenweight": aw_map[nm],
            "ref_attribution": at_map[nm],
        })
        print(f"  [{len(golden)-1}] {nm}  gt={gt:+.4f} ref_pred={ref_pred:+.4f}{note} "
              f"len(aw)={len(aw_map[nm])}")

    out_dir = os.path.join(REPO_ROOT, GOLDEN_DIR)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, t["golden"])
    torch.save({"task": a.task, "meta": {k: t[k] for k in
                ("title", "model", "heads", "combined", "target", "sigmoid")},
                "samples": golden}, out_path)
    print(f"SAVED {len(golden)} samples -> {out_path}")


if __name__ == "__main__":
    main()
