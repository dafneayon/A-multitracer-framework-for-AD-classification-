"""
Explainability of the proposed (pooled) model (R1-5).

Method: Integrated Gradients (Sundararajan et al., 2017; Captum), 32 steps, target = AD log-odds
(logit_AD − logit_CN). Reference = mean image of the CN scans of the TRAINING set of that split and of the same
tracer. (A zero reference is not useful here: InstanceNorm makes the network almost invariant to the scale of the
input, so f(αx) ≈ f(x) and the attributions cancel out.) By completeness, the sum of the IG of a scan is
f(x) − f(reference): how much more "AD" the scan is than a typical control; the convergence error is stored. Each scan
is explained with the model in which it was in the TEST set (never with a model that saw it during training). All
5 repetitions are used: each scan receives 5 maps from 5 independent models, which allows reproducibility to be measured.

Outputs (explain/out/):
  regional_ig.csv           per scan and repetition: sum of IG in each of the 110 regions (HO atlas) + total
  maps/ig_<tr>_<dx>_rep<r>.npy   sum of IG maps (128³) per tracer × dx × repetition, and n
  sanity_randomization.csv  model-parameter randomization test (Adebayo et al., 2018) in split 0: Spearman
                            correlation between the regional profiles of the trained model and of a model with random weights
Usage: python explain_pooled.py [--repeats 0 1 2 3 4] [--steps 32]
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training"))
import train_v2 as T  # noqa: E402

TR = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training")
OUT = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "explain/out")
ATL = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "templates/atlas")
os.makedirs(os.path.join(OUT, "maps"), exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def atlas_128():
    """Atlas labels on the 128³ grid of the CNN (nearest neighbour, same centres as Resized)."""
    lab = nib.load(os.path.join(ATL, "atlas_HO_110.nii.gz")).get_fdata().astype(np.int16)
    idx = [np.clip(((np.arange(128) + 0.5) * s / 128).astype(int), 0, s - 1) for s in lab.shape]
    return lab[np.ix_(*idx)]


class LogOdds(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, tracer):
        lg, _ = self.net(x, tracer)
        return (lg[:, 1] - lg[:, 0]).unsqueeze(1)


def load_model(split, random=False):
    net = T.Net("pooled")
    if not random:
        net.load_state_dict(torch.load(os.path.join(TR, "runs", "pooled_suvr", f"split{split:02d}", "best.pt"),
                                       map_location="cpu"))
    return LogOdds(net.to(dev).eval())


def attribute(model, ids, vols, tracers, base, steps, lab, n_reg):
    ig = IntegratedGradients(model)
    rows, maps = [], {}
    for i in ids:
        x = vols[i][None].to(dev)
        t = torch.tensor([tracers[i]], device=dev)
        b0 = base[tracers[i]][None].to(dev)
        att, delta = ig.attribute(x, baselines=b0, target=0, additional_forward_args=(t,), n_steps=steps,
                                  internal_batch_size=8, return_convergence_delta=True)
        a = att[0, 0].detach().cpu().numpy().astype(np.float32)
        with torch.no_grad():
            lo, lb = float(model(x, t)[0, 0]), float(model(b0, t)[0, 0])
        reg = np.bincount(lab.ravel(), weights=a.ravel(), minlength=n_reg + 1)
        rows.append(dict(image_id=i, logodds=lo, logodds_ref=lb, ig_total=float(a.sum()), conv_delta=float(delta),
                         **{f"r{l:03d}": float(reg[l]) for l in range(1, n_reg + 1)}))
        maps[i] = a
    return rows, maps


def load_all(df):
    """All volumes already transformed (SUVR/2.5, 128³) in memory (~7 GB)."""
    tf = T.make_transforms("suvr")
    return {i: tf({"img": r.Filepath})["img"].float() for i, r in df.iterrows()}


def references(split, df, vols):
    sp = pd.read_csv(os.path.join(TR, "splits_v2.csv"))
    sp = sp[(sp.split_id == split) & (sp.partition == "train")]
    tr = df[df.subject_id.isin(sp.subject_id) & (df.dx == "CN")]
    return {m: torch.stack([vols[i] for i in tr.index[tr.Modality == m]]).mean(0) for m in (0, 1)}


def main(a):
    df = pd.read_csv(os.path.join(TR, "df_both_v2.csv")).set_index("image_id")
    tracers = df.Modality.astype(int).to_dict()
    lab = atlas_128()
    n_reg = int(lab.max())
    vols = load_all(df)
    print(f"volumes in memory: {len(vols)}", flush=True)
    all_rows = []
    for r in a.repeats:
        sums = {}
        for f in range(5):
            s = 5 * r + f
            pr = pd.read_csv(os.path.join(TR, "runs", "pooled_suvr", f"split{s:02d}", "predictions.csv"))
            te = pr[pr.partition == "test"].set_index("image_id")
            base = references(s, df, vols)
            rows, maps = attribute(load_model(s), te.index, vols, tracers, base, a.steps, lab, n_reg)
            for row in rows:
                m = te.loc[row["image_id"]]
                row.update(repeat=r, split=s, tracer=m.tracer, dx=m.dx, prob_ad=m.prob_ad,
                           correct=int((m.prob_ad >= 0.5) == m.class_label))
                acc = sums.setdefault((m.tracer, m.dx), [np.zeros((128,) * 3, np.float64), 0])
                acc[0] += maps[row["image_id"]]
                acc[1] += 1
            all_rows += rows
            d = pd.DataFrame(rows)
            print(f"rep {r} fold {f}: {len(rows)} scans | median |delta| {d.conv_delta.abs().median():.3f} | "
                  f"IG sum vs f(x)-f(ref): r = {np.corrcoef(d.ig_total, d.logodds - d.logodds_ref)[0, 1]:.3f}",
                  flush=True)
        for (tr, dx), (m, n) in sums.items():
            np.save(os.path.join(OUT, "maps", f"ig_{tr}_{dx}_rep{r}.npy"), (m / n).astype(np.float32))
        pd.DataFrame(all_rows).to_csv(os.path.join(OUT, "regional_ig.csv"), index=False)

    # model-parameter randomization test (split 0, 40 scans per tracer)
    pr = pd.read_csv(os.path.join(TR, "runs", "pooled_suvr", "split00", "predictions.csv"))
    te = pr[pr.partition == "test"].groupby("tracer").head(40).set_index("image_id")
    base = references(0, df, vols)
    torch.manual_seed(0)
    r_tr, _ = attribute(load_model(0), te.index, vols, tracers, base, a.steps, lab, n_reg)
    r_rand, _ = attribute(load_model(0, random=True), te.index, vols, tracers, base, a.steps, lab, n_reg)
    cols = [f"r{l:03d}" for l in range(1, n_reg + 1)]
    sr = pd.DataFrame([dict(image_id=x["image_id"], tracer=te.loc[x["image_id"], "tracer"],
                            spearman=spearmanr([x[c] for c in cols], [y[c] for c in cols]).statistic)
                       for x, y in zip(r_tr, r_rand)])
    sr.to_csv(os.path.join(OUT, "sanity_randomization.csv"), index=False)
    print(sr.groupby("tracer").spearman.describe())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=32)
    main(ap.parse_args())
