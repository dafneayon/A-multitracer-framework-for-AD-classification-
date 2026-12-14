"""
Fig. 8 — Robustness. (a, b) Learning curve (R1-4b): out-of-sample AUROC (5 folds of repetition 0) when training
with 10–100% of the participants of one tracer; the pooled model keeps the other tracer complete; the single-tracer
models are trained with the same number of optimization steps. (c, d) Unseen manufacturer (R1-7b, R2-1): AUROC on all
scans of the manufacturer excluded from training (mean of 3 seeds) and, as a reference, the AUROC of those scans within
the main cross-validation. Below, Δ (pooled − single-tracer) with 95% CI from the participant bootstrap.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as E

E.setup()
B = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training")
ex = pd.read_csv(os.path.join(B, "analysis/suvr/extra/comparisons_extra.csv"))
lc = ex[ex.analysis.str.startswith("Learning curve")].copy()
lc["pct"] = lc.comparison.str.extract(r"(\d+)").astype(int)
lo = ex[ex.analysis.str.startswith("Excluded manufacturer")].copy()
lo["mfr"] = lo.comparison.str.replace("without ", "")

import sys  # noqa: E402
sys.path.insert(0, B)
import analysis_v2 as A  # noqa: E402

preds, _ = A.load("suvr")
df = pd.read_csv(os.path.join(B, "df_both_v2.csv"))
grp = df.set_index("image_id").manufacturer.replace({"Siemens/CTI": "Siemens"})


def within(model, tr, mfr):
    p = preds[model]
    p = p[(p.tracer == tr) & p.image_id.map(grp).eq(mfr)]
    M = A.oof_matrix(p)
    y = p.drop_duplicates("image_id").set_index("image_id").loc[M.index].class_label.values
    return np.mean([A.auc(y, M.values[:, r]) for r in range(M.shape[1])])


fig = plt.figure(figsize=(E.W2, 5.2))
gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.28, left=0.08, right=0.99, top=0.95, bottom=0.10)
for i, (tr, sp) in enumerate([("FDG", "fdg"), ("AV45", "amy")]):
    ax = fig.add_subplot(gs[0, i])
    q = lc[lc.tracer_name == tr].sort_values("pct")
    ax.plot(q.pct, q.auc_a, "-o", color=E.POOLED, mec="#333333", mew=0.5, ms=5, label="Pooled (other tracer: 100 %)")
    ax.plot(q.pct, q.auc_b, "--s", color=E.SINGLE, mec="#333333", mew=0.5, ms=5, label="Single-tracer")
    for _, r in q.iterrows():
        ax.text(r.pct, 0.805,
                f"Δ {r.d_auroc:+.3f}\n[{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]".replace("-", "−"), ha="center", va="bottom",
                fontsize=5.6, color="#333333")
    n_sub = {"FDG": {10: 31, 25: 77, 50: 153, 100: 306}, "AV45": {10: 25, 25: 63, 50: 126, 100: 251}}[tr]
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100], [f"{p} %\n(~{n_sub[p]})" for p in [10, 25, 50, 100]])
    ax.minorticks_off()
    ax.set_xlim(8, 125)
    ax.set_ylim(0.80, 0.96)
    ax.set_xlabel(f"{E.TRACER[tr]} training participants (approx. scans)")
    ax.set_ylabel("AUROC (out-of-fold)")
    ax.set_title(E.TRACER[tr], fontweight="bold")
    E.hgrid(ax)
    E.panel(ax, "ab"[i], x=-0.14)
    if i == 0:
        ax.legend(loc="upper left", frameon=False, fontsize=6.6, ncol=1)
    # LOMO
    ax = fig.add_subplot(gs[1, i])
    q = lo[lo.tracer_name == tr].set_index("mfr").loc[["GE", "Siemens", "Philips"]]
    x = np.arange(3)
    w = [within("pooled", tr, f) for f in q.index]
    ax.scatter(x - 0.12, q.auc_a, marker="o", s=32, color=E.POOLED, edgecolor="#333333", lw=0.5, zorder=3,
               label="Pooled, manufacturer unseen")
    ax.scatter(x + 0.12, q.auc_b, marker="s", s=30, color=E.SINGLE, edgecolor="#333333", lw=0.5, zorder=3,
               label="Single-tracer, manufacturer unseen")
    ax.scatter(x, w, marker="_", s=180, color="black", lw=1.2, zorder=2, label="Pooled, within cross-validation")
    for xi, (_, r) in zip(x, q.iterrows()):
        ax.text(xi, 0.765, f"n = {r.n_scans}\nΔ {r.d_auroc:+.3f}\n[{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]".replace("-", "−"),
                ha="center", va="bottom", fontsize=5.6)
    ax.set_xticks(x, ["GE", "Siemens", "Philips"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(0.76, 1.0)
    ax.set_xlabel("Manufacturer held out from training")
    ax.set_ylabel("AUROC on held-out manufacturer")
    E.hgrid(ax)
    E.panel(ax, "cd"[i], x=-0.14)
    if i == 0:
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.20), frameon=False, fontsize=6.2, ncol=1, borderaxespad=0.1)
E.save(fig, "Fig8_learning_curve_and_manufacturer")
