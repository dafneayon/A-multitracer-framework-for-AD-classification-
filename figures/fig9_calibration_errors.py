"""
Fig. 9 (new; R1-6c, R2-4, R2-8) — Calibration, stability across splits and characterization of errors.
(a, b) Reliability diagrams per tracer (test, 25 splits pooled) for all models.
(c, d) Sensitivity per split (threshold 0.5) for all models; the failed late-fusion run is labelled.
(e, f) Error rate of the pooled model per subgroup (Wilson 95% CI), separately for AD (false negatives) and CN (false
positives); p from Fisher's exact / χ² test computed in analysis_errors.py.
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

import figstyle as E

E.setup()
S = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training/analysis/suvr")
cal = pd.read_csv(os.path.join(S, "calibration.csv"))
per = pd.read_csv(os.path.join(S, "errors/metrics_by_split_tracer.csv"))
per = per[per.partition_name == "test"]
sub = pd.read_csv(os.path.join(S, "errors/error_rate_subgroups_pooled.csv"))
MODELS = ["pooled", "single", "late_fusion", "feature_fusion", "film"]
SPEC = {"FDG": "fdg", "AV45": "amy"}


def key(m, tr):
    return SPEC[tr] if m == "single" else m


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


fig = plt.figure(figsize=(E.W2, 8.6))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 0.9, 1.25], hspace=0.55, wspace=0.32)
gs3 = gs[2, :].subgridspec(1, 2, wspace=0.62)

# ------------------------------------------------------------------ (a, b) reliability
for i, tr in enumerate(["FDG", "AV45"]):
    ax = fig.add_subplot(gs[0, i])
    ax.plot([0, 1], [0, 1], color="#555555", ls=":", lw=0.8)
    for m in MODELS[::-1]:
        k = key(m, tr)
        c = cal[(cal.model_name == k) & (cal.tracer_name == tr)].sort_values("prob_mean")
        main = m in ("pooled", "single")
        ax.plot(c.prob_mean, c.frac_ad, marker=E.MARK[k], color=E.COL[k], ms=4.2 if main else 3.2,
                lw=1.2 if main else 0.7, ls="-" if m == "pooled" else ("--" if m == "single" else (0, (1, 1))),
                mec="#333333", mew=0.4, alpha=1 if main else 0.85, zorder=3 if main else 2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel("Mean predicted probability of AD")
    ax.set_ylabel("Observed fraction of AD")
    ax.set_title(E.TRACER[tr], fontweight="bold")
    E.hgrid(ax)
    E.panel(ax, "ab"[i], x=-0.28)
    if i == 0:
        hs = [Line2D([], [], color=E.COL[key(m, tr)], marker=E.MARK[key(m, tr)], mec="#333333", mew=0.4,
                     ls="-" if m == "pooled" else ("--" if m == "single" else (0, (1, 1))), label=E.NAME[key(m, tr)])
              for m in MODELS]
        hs.append(Line2D([], [], color="#555555", ls=":", label="Identity"))
        ax.legend(handles=hs, loc="upper left", frameon=False, fontsize=5.8, handlelength=2.0, markerscale=0.8,
                  labelspacing=0.3, borderaxespad=0.1)

# ------------------------------------------------------------------ (c, d) sensitivity per split
rng = np.random.default_rng(1)
for i, tr in enumerate(["FDG", "AV45"]):
    ax = fig.add_subplot(gs[1, i])
    for j, m in enumerate(MODELS):
        k = key(m, tr)
        q = per[(per.model_name == k) & (per.tracer_name == tr)]
        bp = ax.boxplot(q.sens, positions=[j], widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color="black", lw=1.0), whis=1.5,
                        boxprops=dict(facecolor=E.COL[k], alpha=0.55, lw=0.6),
                        whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
        x = j + rng.uniform(-0.16, 0.16, len(q))
        ax.scatter(x, q.sens, s=7, marker=E.MARK[k], color=E.COL[k], edgecolor="#333333", lw=0.3, zorder=3)
        bad = q[q.sens < 0.3]
        for _, r in bad.iterrows():
            ax.annotate(f"split {int(r.split)}\nAUROC {r.auroc:.2f}", xy=(j, r.sens), xytext=(j + 0.45, 0.12),
                        fontsize=5.8, ha="left", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="#333333"))
    ax.set_xticks(range(len(MODELS)))
    ax.set_xticklabels(["Pooled", "Single-\ntracer", "Late\nfusion", "Feature\nfusion", "FiLM"], fontsize=6.8)
    ax.set_ylim(-0.04, 1.02)
    ax.set_ylabel("Sensitivity (threshold 0.5)")
    E.hgrid(ax)
    E.panel(ax, "cd"[i], x=-0.2)

# ------------------------------------------------------------------ (e, f) error of the pooled model per subgroup
ROWS = [  # (dx, variable, groups, labels, row title)
    ("AD", "amyloid_status", ["A+", "A-"], ["A+", "A−"], "AD · amyloid status"),
    ("AD", "period", ["2011-2016", "2017+"], ["2011–16", "2017+"], "AD · acquisition period"),
    ("AD", "age_group", ["< 75", "≥ 75"], ["<75 y", "≥75 y"], "AD · age"),
    ("CN", "amyloid_status", ["A-", "A+"], ["A−", "A+"], "CN · amyloid status"),
    ("CN", "dx_visit_discordant", [False, True], ["CN", "MCI/dem."], "CN · diagnosis at scan visit"),
    ("CN", "period", ["2011-2016", "2017+"], ["2011–16", "2017+"], "CN · acquisition period"),
    ("CN", "age_group", ["< 75", "≥ 75"], ["<75 y", "≥75 y"], "CN · age"),
]
sub["group_s"] = sub.group.astype(str)
for i, tr in enumerate(["FDG", "AV45"]):
    ax = fig.add_subplot(gs3[0, i])
    yt, yl = [], []
    for r, (dx, var, gr, lab, title) in enumerate(ROWS):
        y0 = len(ROWS) - 1 - r
        q = sub[(sub.tracer_name == tr) & (sub.dx == dx) & (sub.variable == var)]
        pts = []
        for g, l, mk, off in zip(gr, lab, ["o", "o"], [0.17, -0.17]):
            row = q[q.group_s == str(g)]
            if not len(row):
                continue
            row = row.iloc[0]
            lo, hi = wilson(row.errors, row.n)
            filled = g == gr[1]
            col = E.SINGLE if dx == "AD" else E.POOLED
            ax.plot([lo, hi], [y0 + off] * 2, color=col, lw=0.8)
            ax.plot(row.error_rate, y0 + off, marker="o" if filled else "o", ms=4,
                    mfc=col if filled else "white", mec=col, mew=0.9)
            ax.text(1.03, y0 + off, f"{l} ({int(row.errors)}/{int(row.n)})", fontsize=5.6, va="center", ha="left",
                    transform=ax.get_yaxis_transform())
            pts.append(row)
        if pts:
            p = pts[0].p
            ptxt = "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
            ax.text(1.32, y0, ptxt, fontsize=5.6, va="center", ha="right", color="#333333",
                    fontweight="bold" if p < 0.05 else "normal")
        yt.append(y0)
        yl.append(title)
        if r < len(ROWS) - 1:
            ax.axhline(y0 - 0.5, color="#DDDDDD", lw=0.5)
    ax.axhline(len(ROWS) - 3.5, color="#888888", lw=0.7)
    ax.set_yticks(yt)
    ax.set_yticklabels(yl if i == 0 else [""] * len(yl), fontsize=6.6)
    ax.set_ylim(-0.6, len(ROWS) - 0.4)
    ax.set_xlim(0, 1.32)
    ax.set_xticks(np.arange(0, 1.01, 0.2))
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xlabel(f"Pooled error rate, {E.TRACER[tr]}")
    ax.xaxis.grid(True, ls=(0, (4, 3)), lw=0.5, color="#BDBDBD")
    ax.set_axisbelow(True)
    E.panel(ax, "ef"[i], x=-0.06 if i else -0.62)
    if i == 0:
        hs = [Line2D([], [], color=E.SINGLE, marker="o", mfc=E.SINGLE, label="AD scans (false negatives)"),
              Line2D([], [], color=E.POOLED, marker="o", mfc=E.POOLED, label="CN scans (false positives)"),
              Line2D([], [], color="#555555", marker="o", mfc="white", ls="", label="open = first group, filled = second")]
        fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, -0.005), ncol=3, frameon=False, fontsize=6.4)

fig.subplots_adjust(left=0.2, right=0.9, bottom=0.07)
E.save(fig, "Fig9_calibration_and_errors")
