"""
Swapping the tracer indicator at inference (R1-1b).

For the models that receive the tracer (late_fusion, feature_fusion, film), each test scan is evaluated twice
with its model (the one of the split in which it was tested): with the correct indicator and with the opposite one
(FDG <-> AV45). If the model depended on the indicator, the predictions would change substantially. The pooled model
serves as a control: it does not receive the indicator.
All 25 splits are used. Outputs in explain/out/: tracer_swap_scans.csv and SUMMARY_tracer_swap.md
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training"))
import train_v2 as T  # noqa: E402

TR = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training")
OUT = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "explain/out")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = pd.read_csv(os.path.join(TR, "df_both_v2.csv")).set_index("image_id")
tf = T.make_transforms("suvr")
vols = {i: tf({"img": r.Filepath})["img"].float() for i, r in df.iterrows()}
print("volumes in memory:", len(vols), flush=True)

rows = []
for model in ["late_fusion", "feature_fusion", "film", "pooled"]:
    for s in range(25):
        d = os.path.join(TR, "runs", f"{model}_suvr", f"split{s:02d}")
        net = T.Net(model)
        net.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location="cpu"))
        net = net.to(dev).eval()
        te = pd.read_csv(os.path.join(d, "predictions.csv"))
        te = te[te.partition == "test"]
        ids = te.image_id.tolist()
        for k in range(0, len(ids), 16):
            b = ids[k:k + 16]
            x = torch.stack([vols[i] for i in b]).to(dev)
            t = torch.tensor([int(df.loc[i, "Modality"]) for i in b], device=dev)
            with torch.no_grad():
                p0 = torch.softmax(net(x, t)[0], 1)[:, 1].cpu().numpy()
                p1 = torch.softmax(net(x, 1 - t)[0], 1)[:, 1].cpu().numpy()
            for i, a, c in zip(b, p0, p1):
                rows.append(dict(model=model, split=s, image_id=i, tracer=df.loc[i, "tracer"],
                                 y=int(df.loc[i, "class_label"]), p_ok=float(a), p_swap=float(c)))
        chk = pd.DataFrame([r for r in rows if r["model"] == model and r["split"] == s]).merge(te, on="image_id")
        assert np.allclose(chk.p_ok, chk.prob_ad, atol=1e-4), f"{model} split {s}: no reproduce predictions.csv"
    print(model, "done", flush=True)

r = pd.DataFrame(rows)
r.to_csv(os.path.join(OUT, "tracer_swap_scans.csv"), index=False)
r["flip"] = (r.p_ok >= 0.5) != (r.p_swap >= 0.5)
r["dabs"] = (r.p_ok - r.p_swap).abs()
g = []
for (m, tr), q in r.groupby(["model", "tracer"]):
    per = q.groupby("split").apply(lambda z: pd.Series(dict(
        auc_ok=roc_auc_score(z.y, z.p_ok), auc_swap=roc_auc_score(z.y, z.p_swap), flip=z.flip.mean(),
        dabs=z.dabs.median())))
    g.append(dict(model_name=m, tracer_name=tr, n=len(q), class_changed=f"{100 * q.flip.mean():.1f} %",
                  median_diff_prob=round(q.dabs.median(), 4), p95_diff_prob=round(q.dabs.quantile(.95), 4),
                  auroc_correct=round(per.auc_ok.mean(), 3), auroc_swapped=round(per.auc_swap.mean(), 3)))
g = pd.DataFrame(g)
md = ["# Swapping the tracer indicator at inference (R1-1b)", "",
      "Each test scan evaluated with its model, with the correct and with the opposite indicator. 25 splits.", "",
      "| Model | Tracer | n (scan×split) | Class changes (threshold 0.5) | Median |Δprob| | p95 |Δprob| | "
      "AUROC correct | AUROC swapped |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {x.model_name} | {x.tracer_name} | {x.n} | {x.class_changed} | {x.median_diff_prob} | {x.p95_diff_prob} | "
       f"{x.auroc_correct} | {x.auroc_swapped} |" for x in g.itertuples()]
open(os.path.join(OUT, "SUMMARY_tracer_swap.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
