"""
Fig. 7 — Regional quantification of the attributions (R1-5b, R1-5e) and validity checks (R1-5e: randomization).
(a, b) 12 regions with the largest AD − CN attribution of the pooled model, next to those of the single-tracer model
       (IG density per voxel, normalized to the pooled maximum for each tracer), Harvard–Oxford atlas (110 regions).
(c, d) Complete regional profile (110 regions) of the pooled vs. the single-tracer model, with Spearman ρ.
(e)    Summary of validity per tracer (Spearman correlation between regional profiles): reproducibility across
       repetitions, pooled–single-tracer agreement, biological plausibility (|Cohen's d| of SUVR, AD vs CN), FDG vs
       florbetapir within the pooled model, and model-parameter randomization test (Adebayo et al. 2018).
"""
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.stats import spearmanr

import figstyle as E

E.setup()
X = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "explain/out")
B = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
reg = pd.read_csv(os.path.join(B, "templates/atlas/atlas_regions.csv"))
cols = [f"r{l:03d}" for l in reg.label]
nvox = reg.set_index("label").loc[reg.label].n_vox.values if "n_vox" in reg else None
cmp_ = {tr: pd.read_csv(os.path.join(X, f"region_comparison_{tr}.csv")) for tr in ["FDG", "AV45"]}
nv = cmp_["FDG"].set_index("label").loc[reg.label].n_vox.values


def prof(f, tr):
    d = pd.read_csv(os.path.join(X, f))
    d = d[d.tracer == tr]
    d[cols] = d[cols].values / nv
    return d[d.dx == "AD"].groupby("repeat")[cols].mean() - d[d.dx == "CN"].groupby("repeat")[cols].mean()


P = {tr: prof("regional_ig.csv", tr) for tr in ["FDG", "AV45"]}
S = {"FDG": prof("regional_ig_fdg.csv", "FDG"), "AV45": prof("regional_ig_amy.csv", "AV45")}
rs = pd.read_csv(os.path.join(B, "baselines/regional_suvr.csv")).merge(
    pd.read_csv(os.path.join(B, "training/df_both_v2.csv"))[["image_id", "tracer", "dx"]], on="image_id")
sr = pd.read_csv(os.path.join(X, "sanity_randomization.csv"))


def short(n):
    n = (n.replace("Left ", "L ").replace("Right ", "R ").replace("Cingulate Gyrus, posterior division", "posterior cingulate")
         .replace("Inferior Temporal Gyrus, ", "inf. temporal, ").replace("Lateral Occipital Cortex, superior division",
                                                                         "lat. occipital, sup.")
         .replace("Middle Temporal Gyrus, ", "mid. temporal, ").replace("Inferior Frontal Gyrus, ", "inf. frontal, ")
         .replace("Frontal Medial Cortex", "frontal medial").replace("Precuneous Cortex", "precuneus")
         .replace("Angular Gyrus", "angular").replace("Intracalcarine Cortex", "intracalcarine")
         .replace("temporooccipital part", "temporo-occipital").replace("posterior division", "posterior")
         .replace("anterior division", "anterior").replace("pars triangularis", "triangular")
         .replace("pars opercularis", "opercular").replace("Accumbens", "accumbens").replace("Frontal Pole", "frontal pole")
         .replace("Supramarginal Gyrus, ", "supramarginal, ").replace("Postcentral Gyrus", "postcentral")
         .replace("Paracingulate Gyrus", "paracingulate").replace("Frontal Orbital Cortex", "frontal orbital").replace("Superior Parietal Lobule", "sup. parietal"))
    return n


fig = plt.figure(figsize=(E.W2, 8.4))
gs = fig.add_gridspec(3, 1, height_ratios=[1.25, 1.05, 0.8], hspace=0.42, left=0.03, right=0.98, top=0.97,
                      bottom=0.055)
gtop = gs[0].subgridspec(1, 2, wspace=1.05)
gmid = gs[1].subgridspec(1, 2, wspace=0.45)
val = {}
for i, (tr, sp) in enumerate([("FDG", "fdg"), ("AV45", "amy")]):
    p, s = P[tr].mean(), S[tr].mean()
    k = p.max()
    top = p.sort_values(ascending=False).index[:12][::-1]
    ax = fig.add_subplot(gtop[0, i])
    y = np.arange(len(top))
    ax.barh(y + 0.2, p[top] / k, 0.38, color=E.POOLED, ec="#555555", lw=0.5, label="Pooled")
    ax.barh(y - 0.2, s[top] / k, 0.38, color=E.SINGLE, ec="#555555", lw=0.5, hatch="////", label="Single-tracer")
    ax.set_yticks(y, [short(reg.set_index(pd.Index(cols)).loc[c, "region"]) for c in top], fontsize=6.6)
    ax.set_xlabel("Attribution AD − CN\n(relative to pooled maximum)")
    ax.set_title(E.TRACER[tr], fontweight="bold")
    ax.axvline(0, color="black", lw=0.6)
    E.panel(ax, "ab"[i], x=-0.95, y=1.01)
    ax.xaxis.grid(True, ls=(0, (4, 3)), lw=0.5, color="#BDBDBD"); ax.set_axisbelow(True)
    if i == 1:
        ax.legend(loc="lower right", frameon=False, fontsize=6.8)
    # scatter
    ax2 = fig.add_subplot(gmid[0, i])
    ax2.scatter(p / k, s / k, s=9, marker="o", facecolor=E.POOLED, edgecolor="#333333", lw=0.4, zorder=3)
    for rank, c in enumerate(top[::-1][:3]):     # 0 = largest attribution
        right = p[c] / k > 0.55
        below = rank == 1
        ax2.annotate(short(reg.set_index(pd.Index(cols)).loc[c, "region"]), (p[c] / k, s[c] / k), fontsize=5.8,
                     xytext=(4, -5) if below else ((-4, 5) if right else (-4, 5)), textcoords="offset points",
                     ha="left" if below else "right", va="top" if below else "bottom")
    lim = [min((p / k).min(), (s / k).min()) - 0.05, max((p / k).max(), (s / k).max()) + 0.08]
    ax2.plot(lim, lim, ls=(0, (4, 3)), color="#7A7A7A", lw=0.7)
    ax2.set_xlim(lim); ax2.set_ylim(lim); ax2.set_aspect("equal", adjustable="box")
    rho = spearmanr(p, s).statistic
    ax2.text(0.04, 0.95, f"Spearman ρ = {rho:.2f}\n110 regions", transform=ax2.transAxes, va="top", fontsize=6.8)
    ax2.set_xlabel("Pooled (relative attribution)")
    ax2.set_ylabel("Single-tracer")
    E.panel(ax2, "cd"[i], x=-0.32, y=1.02)
    ax2.set_title(E.TRACER[tr], fontweight="bold")
    # validity
    rep = lambda M: np.median([spearmanr(M.loc[a], M.loc[b]).statistic for a, b in itertools.combinations(M.index, 2)])
    q = rs[rs.tracer == tr]
    a_, c_ = q[q.dx == "AD"][cols], q[q.dx == "CN"][cols]
    dco = (a_.mean() - c_.mean()) / np.sqrt((a_.var() + c_.var()) / 2)
    val[tr] = {"Repeat vs repeat,\npooled": rep(P[tr]),
               "Repeat vs repeat,\nsingle-tracer": rep(S[tr]),
               "Pooled vs\nsingle-tracer": rho,
               "vs |Cohen's d| of\nregional SUVR": spearmanr(p, dco.abs()).statistic,
               "Trained vs\nrandom weights": sr[sr.tracer == tr].spearman.median()}
val_cross = spearmanr(P["FDG"].mean(), P["AV45"].mean()).statistic
ax3 = fig.add_subplot(gs[2].subgridspec(1, 2, width_ratios=[0.32, 1])[0, 1])
labels = [l.replace("\n", " ") for l in val["FDG"].keys()] + ["FDG vs florbetapir (within pooled)"]
yy = np.arange(len(labels))[::-1]
for j, (tr, mk, c) in enumerate([("FDG", "o", E.TRACER_C["FDG"]), ("AV45", "s", E.TRACER_C["AV45"])]):
    v = list(val[tr].values()) + [val_cross if tr == "FDG" else np.nan]
    ax3.scatter(v, yy + (0.14 if j == 0 else -0.14), marker=mk, s=26, color=c, edgecolor="#333333", lw=0.5, zorder=3,
                label=E.TRACER[tr])
    for vv, y0 in zip(v, yy):
        if not np.isnan(vv):
            ax3.text(vv + 0.06, y0 + (0.14 if j == 0 else -0.14), f"{vv:.2f}".replace("-", "−"), va="center", fontsize=5.9)
ax3.set_yticks(yy, labels, fontsize=6.6)
ax3.axvline(0, color="black", lw=0.6)
ax3.set_xlim(-0.3, 1.1)
ax3.set_xlabel("Spearman ρ")
ax3.xaxis.grid(True, ls=(0, (4, 3)), lw=0.5, color="#BDBDBD"); ax3.set_axisbelow(True)
ax3.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), frameon=False, fontsize=6.8, markerscale=0.9)
ax3.set_title("Attribution checks", fontweight="bold", fontsize=8)
E.panel(ax3, "e", x=-0.47, y=1.02)
E.save(fig, "Fig7_IG_regions_and_validity")
print(val, val_cross)
