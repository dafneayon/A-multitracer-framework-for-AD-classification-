"""
Fig. 4 — Performance per split (25 = 5 repetitions × 5 folds) of the pooled model and of the single-tracer model of
each tracer, in the style of Fig. 3 of the submitted version (blue/red boxes, 4 metrics). The points of each split
are added (texture in addition to colour); the AUROC of the other models is shown in Fig. 5.
Threshold 0.5, metrics on the test set of each split.
"""
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from sklearn.metrics import roc_auc_score

import estilo as E

E.setup()
B = os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training")
rows = []
for m in ["pooled", "fdg", "amy"]:
    for f in sorted(glob.glob(os.path.join(B, "runs", f"{m}_suvr", "split*", "predictions.csv"))):
        p = pd.read_csv(f)
        p = p[p.partition == "test"]
        for tr, q in p.groupby("tracer"):
            y, pr = q.class_label.values, q.prob_ad.values
            h = pr >= 0.5
            rows.append(dict(modelo=m, tracer=tr, split=int(f.split("split")[-1][:2]), Accuracy=np.mean(h == y),
                             Sensitivity=np.mean(h[y == 1]), Specificity=np.mean(~h[y == 0]), AUROC=roc_auc_score(y, pr)))
d = pd.DataFrame(rows)
d = d[~((d.modelo == "fdg") & (d.tracer != "FDG")) & ~((d.modelo == "amy") & (d.tracer != "AV45"))]
d["grupo"] = np.where(d.modelo == "pooled", "pooled", "single")
d.to_csv(os.path.join(E.OUT, "Fig4_datos.csv"), index=False)

fig, axs = plt.subplots(2, 2, figsize=(E.W2, 4.6))
rng = np.random.default_rng(0)
for ax, (met, lims) in zip(axs.ravel(), [("Accuracy", (0.6, 1.0)), ("Sensitivity", (0.4, 1.0)),
                                         ("Specificity", (0.6, 1.0)), ("AUROC", (0.75, 1.0))]):
    for i, tr in enumerate(["FDG", "AV45"]):
        for j, (g, c, ec) in enumerate([("pooled", E.POOLED, E.EDGE_P), ("single", E.SINGLE, E.EDGE_S)]):
            v = d[(d.tracer == tr) & (d.grupo == g)][met].values
            x = i + (j - 0.5) * 0.36
            ax.boxplot(v, positions=[x], widths=0.28, patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=c, edgecolor="#555555", lw=0.8),
                       medianprops=dict(color="black", lw=1.6), whiskerprops=dict(color="#555555", lw=0.8),
                       capprops=dict(color="#555555", lw=0.8))
            ax.scatter(x + rng.uniform(-0.07, 0.07, len(v)), v, s=6, marker="o" if g == "pooled" else "s",
                       facecolor="white", edgecolor=ec, lw=0.6, zorder=3)
    ax.set_xticks([0, 1], ["FDG", "Florbetapir"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(*lims)
    ax.set_title(met, fontweight="bold")
    E.hgrid(ax)
    if met in ("Accuracy", "Specificity"):
        ax.set_ylabel("Score")
for ax, l in zip(axs.ravel(), "abcd"):
    E.panel(ax, l, x=-0.14)
fig.legend(handles=[Patch(fc=E.POOLED, ec="#555555", label="Pooled (proposed, no tracer input)"),
                    Patch(fc=E.SINGLE, ec="#555555", label="Single-tracer model")],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.subplots_adjust(hspace=0.38, wspace=0.22, bottom=0.11)
E.save(fig, "Fig4_rendimiento_por_split")
print(d.groupby(["tracer", "grupo"])[["Accuracy", "Sensitivity", "Specificity", "AUROC"]].median().round(3))
