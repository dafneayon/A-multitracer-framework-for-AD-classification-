"""
Fig. 5 — AUROC differences with 95% CI (participant bootstrap, 2000 replicates) per tracer.
(a) Pre-registered non-inferiority: each joint model − single-tracer model (margin −0.05, dashed line).
(b) Ablation of the tracer indicator: each model with indicator − pooled.
(c) Pooled − non-deep-learning baselines (global SUVR and regional logistic regression).
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as E

E.setup()
A = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training/analysis/suvr")
c = pd.read_csv(os.path.join(A, "comparisons.csv"))
b = pd.read_csv(os.path.join(A, "baselines", "comparisons_baselines.csv"))
TR = [("FDG", "FDG"), ("AV45", "Florbetapir")]

groups = [
    ("(a) Joint model − single-tracer model (pre-registered non-inferiority)",
     [("pooled", "pooled − {s}", "Pooled (proposed)"), ("late_fusion", "late_fusion − {s}", "Late fusion (submitted)"),
      ("feature_fusion", "feature_fusion − {s}", "Feature fusion"), ("film", "film − {s}", "FiLM")], c, True),
    ("(b) Tracer-conditioned model − pooled (ablation of the tracer input)",
     [("late_fusion", "late_fusion − pooled", "Late fusion"), ("feature_fusion", "feature_fusion − pooled", "Feature fusion"),
      ("film", "film − pooled", "FiLM")], c, False),
    ("(c) Pooled − non-deep-learning baseline",
     [("base_suvr", "pooled − suvr_global", "vs global SUVR"), ("base_reg", "pooled − regional_lr", "vs regional SUVR\nlogistic regression")],
     b, False),
]
col = dict(E.COL, base_suvr=E.BASE_SUVR, base_reg=E.BASE_REG)
mk = dict(E.MARK, base_suvr="P", base_reg="X")
spec = {"FDG": "fdg", "AV45": "amy"}

fig, axs = plt.subplots(3, 2, figsize=(E.W2, 5.8),
                        gridspec_kw=dict(height_ratios=[4, 3, 2], hspace=0.75, wspace=0.95))
xl = {0: (-0.065, 0.035), 1: (-0.065, 0.035)}
for gi, (title, items, tab, margin) in enumerate(groups):
    for ti, (tr, trn) in enumerate(TR):
        ax = axs[gi, ti]
        for k, (m, comp, lab) in enumerate(items):
            r = tab[(tab.comparison == comp.format(s=spec[tr])) & (tab.tracer_name == tr)].iloc[0]
            y = len(items) - 1 - k
            ax.plot([r.ci95_lo, r.ci95_hi], [y, y], color=col[m], lw=1.6, solid_capstyle="butt")
            ax.plot(r.d_auroc, y, marker=mk[m], ms=5.5, mfc=col[m], mec="black", mew=0.6, ls="none")
            txt = f"{r.d_auroc:+.3f} [{r.ci95_lo:+.3f}, {r.ci95_hi:+.3f}]".replace("-", "−")
            ax.text(1.03, y, txt, transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=6.1)
            if ti == 0:
                ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7)
        ax.axvline(0, color="black", lw=0.7)
        if margin:
            ax.axvline(-0.05, color="#A33A47", lw=0.9, ls=(0, (4, 2)))
            if ti == 0:
                ax.text(-0.0485, -0.5, "margin −0.05", color="#A33A47", fontsize=6.0, ha="left", va="bottom")
        ax.set_yticks([])
        ax.set_ylim(-0.6, len(items) - 0.2)
        ax.spines["left"].set_visible(False)
        if gi < 2:
            ax.set_xlim(-0.06, 0.03); ax.set_xticks([-0.05, -0.02, 0, 0.02]); ax.set_xticklabels(["−0.05", "−0.02", "0", "0.02"])
        else:
            ax.set_xlim(-0.03, 0.15); ax.set_xticks([0, 0.05, 0.10, 0.15])
        ax.tick_params(axis="x", labelbottom=True)
    axs[gi, 0].text(-0.75, 1.10, title, transform=axs[gi, 0].transAxes, fontsize=7.8,
                    fontweight="bold", ha="left", va="bottom")
for ax in axs[-1]:
    ax.set_xlabel("Difference in AUROC (95 % CI)")
axs[1, 0].set_xlabel(""); axs[1, 1].set_xlabel("")
fig.subplots_adjust(left=0.23, right=0.83, top=0.875, bottom=0.08)
for ti, (tr, trn) in enumerate(TR):
    bb = axs[0, ti].get_position()
    fig.text((bb.x0 + bb.x1) / 2 + 0.06, 0.985, trn, ha="center", va="top", fontsize=9, fontweight="bold")
E.save(fig, "Fig5_forest_AUROC")
