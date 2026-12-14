"""
Comparison of the attributions of the pooled and single-tracer models (R1-5e) and attributions of the errors of the
pooled model (R2-8).

1. Regional AD−CN profile (IG density in 110 regions) of the pooled model and of the single-tracer model of the same
   tracer: Spearman correlation between them (also per repetition), compared with the reproducibility of the pooled model.
2. Per scan: Spearman correlation between the 110 regional attributions of the pooled and single-tracer models for the
   same scan and repetition, vs. pooled vs. pooled in different repetitions of the same scan.
3. Voxel-wise correlation of the AD−CN maps (within the brain).
4. R2-8: regional profiles of the false negatives and false positives of the pooled model vs. TP and TN.
Outputs: explain/out/SUMMARY_specialist_comparison.md, region_comparison_<tr>.csv, maps_pooled_vs_specialist.png
"""
import itertools
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

E = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "explain/out")
reg = pd.read_csv(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "templates/atlas/atlas_regions.csv"))
cols = [f"r{l:03d}" for l in reg.label]
import explain_pooled as X  # noqa: E402

lab = X.atlas_128()
nvox = np.bincount(lab.ravel(), minlength=lab.max() + 1)[reg.label.values]
brain = lab > 0
SPEC = {"FDG": "fdg", "AV45": "amy"}


def dens(df):
    out = df.copy()
    out[cols] = df[cols].values / nvox
    return out


P = dens(pd.read_csv(os.path.join(E, "regional_ig.csv")))
md = ["# Attributions of pooled vs. the specialists (R1-5e) and of the errors (R2-8)", ""]
fig, ax = plt.subplots(2, 2, figsize=(10, 9))
for i, (tr, sm) in enumerate(SPEC.items()):
    S = dens(pd.read_csv(os.path.join(E, f"regional_ig_{sm}.csv")))
    p, s = P[P.tracer == tr], S[S.tracer == tr]

    def prof(d):
        return d[d.dx == "AD"].groupby("repeat")[cols].mean() - d[d.dx == "CN"].groupby("repeat")[cols].mean()

    pp, ps = prof(p), prof(s)
    r_mean = spearmanr(pp.mean(), ps.mean()).statistic
    r_rep = [spearmanr(pp.loc[r], ps.loc[r]).statistic for r in pp.index]
    r_pp = [spearmanr(pp.loc[a], pp.loc[b]).statistic for a, b in itertools.combinations(pp.index, 2)]
    r_ss = [spearmanr(ps.loc[a], ps.loc[b]).statistic for a, b in itertools.combinations(ps.index, 2)]
    # per scan
    m = p.merge(s, on=["image_id", "repeat"], suffixes=("_p", "_s"))
    per_scan = [spearmanr(a, b).statistic for a, b in zip(m[[c + "_p" for c in cols]].values, m[[c + "_s" for c in cols]].values)]
    pw = p.set_index(["image_id", "repeat"])[cols]
    same = []
    for iid, g in pw.groupby(level=0):
        if len(g) >= 2:
            same.append(spearmanr(g.values[0], g.values[1]).statistic)
    # voxel maps
    def vmap(prefix):
        return np.mean([np.load(os.path.join(E, "maps", f"{prefix}_{tr}_AD_rep{r}.npy")) -
                        np.load(os.path.join(E, "maps", f"{prefix}_{tr}_CN_rep{r}.npy")) for r in range(5)], 0)
    mp, ms = vmap("ig"), vmap(f"ig_{sm}")
    r_vox = np.corrcoef(mp[brain], ms[brain])[0, 1]
    top = reg.assign(pooled=pp.mean().values, specialist=ps.mean().values)
    top["rank_pooled"] = top.pooled.rank(ascending=False).astype(int)
    top["rank_specialist"] = top.specialist.rank(ascending=False).astype(int)
    top.sort_values("rank_pooled").to_csv(os.path.join(E, f"region_comparison_{tr}.csv"), index=False)
    ov = len(set(top.nsmallest(10, "rank_pooled").region) & set(top.nsmallest(10, "rank_specialist").region))
    md += [f"## {tr}: pooled vs {sm}", "",
           f"- Regional AD−CN profile (mean of 5 repeats): Spearman **{r_mean:.2f}**; per repeat "
           f"{np.median(r_rep):.2f} ({min(r_rep):.2f}–{max(r_rep):.2f}).",
           f"- Reference, reproducibility across repeats: pooled {np.median(r_pp):.2f}, {sm} {np.median(r_ss):.2f}.",
           f"- Per scan (same scan and repeat): median Spearman {np.median(per_scan):.2f} "
           f"(IQR {np.percentile(per_scan, 25):.2f}–{np.percentile(per_scan, 75):.2f}); pooled with itself in another "
           f"repeat: {np.median(same):.2f}.",
           f"- AD−CN maps voxel by voxel (brain): r = {r_vox:.2f}.",
           f"- Regions shared in the top 10: {ov}/10.", "",
           "| Region | Rank pooled | Rank specialist |", "|---|---|---|"]
    md += [f"| {r.region} | {r.rank_pooled} | {r.rank_specialist} |" for r in top.sort_values("rank_pooled").head(10).itertuples()]
    md.append("")
    # R2-8: errors
    p2 = p.copy()
    p2["res"] = np.select([(p2.dx == "AD") & (p2.correct == 1), p2.dx == "AD", p2.correct == 1], ["TP", "FN", "TN"], "FP")
    g = p2.groupby("res")
    n = g.size()
    pr = g[cols].mean()
    tot = p2.groupby("res").ig_total.mean()
    ref = pp.mean()
    md += [f"### {tr}: attributions of the pooled errors (scan × repeat)", "",
           "| Outcome | n | Mean IG sum (log-odds vs. typical CN) | Spearman with the AD−CN profile |", "|---|---|---|---|"]
    md += [f"| {k} | {n[k]} | {tot[k]:+.2f} | {spearmanr(pr.loc[k] - pr.loc['TN'], ref).statistic:.2f} |"
           for k in ["TP", "FN", "FP", "TN"] if k in n]
    md += ["", "(Spearman computed on the group profile minus that of the TN: do the errors use the same regions?)", ""]
    for j, (mm, name) in enumerate([(mp, "pooled"), (ms, sm)]):
        z = 64
        v = np.percentile(np.abs(mp[brain]), 99.5)
        ax[i, j].imshow(np.rot90(mm[:, :, z]), cmap="RdBu_r", vmin=-v, vmax=v)
        ax[i, j].set_title(f"{name} · {tr} · AD − CN (central axial slice)")
        ax[i, j].axis("off")
plt.tight_layout()
plt.savefig(os.path.join(E, "maps_pooled_vs_specialist.png"), dpi=120, facecolor="white")
open(os.path.join(E, "SUMMARY_specialist_comparison.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
