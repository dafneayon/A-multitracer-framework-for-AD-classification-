"""
Summary of the explainability of the pooled model (R1-5), from the output of explain_pooled.py.

Main measure per region: difference in IG density (IG per voxel) between AD and CN, in AD log-odds.
With a linear approximation, IG ≈ x·w, so the AD−CN difference is positive in the regions the model uses to
discriminate, whether AD has lower uptake (FDG, w<0) or higher uptake (florbetapir, w>0).

Analyses:
  1. Top regions per tracer (mean of 5 repetitions).
  2. Reproducibility: Spearman correlation between the regional profiles of the 5 repetitions (independent models).
  3. Biological plausibility: Spearman correlation between the IG profile and |Cohen's d| of regional SUVR, AD vs CN.
  4. Tracer specificity: Spearman correlation between the FDG and florbetapir profiles of the SAME model.
  5. Randomization test (Adebayo 2018): Spearman correlation between the IG of the trained model and of a random one.
  6. Figures: AD−CN maps over the template and bar plots of the 15 main regions.
"""
import itertools
import os

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

E = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "explain/out")
ATL = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "templates/atlas")
TPL = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "templates/MNI152_PET_1mm.nii")
reg = pd.read_csv(os.path.join(ATL, "atlas_regions.csv"))
cols = [f"r{l:03d}" for l in reg.label]
import explain_pooled as X  # noqa: E402

lab128 = X.atlas_128()
nvox = np.bincount(lab128.ravel(), minlength=lab128.max() + 1)[reg.label.values]

ig = pd.read_csv(os.path.join(E, "regional_ig.csv"))
dens = ig[cols].values / nvox
ig_d = pd.concat([ig[["image_id", "repeat", "tracer", "dx"]], pd.DataFrame(dens, columns=cols)], axis=1)

rs = pd.read_csv(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "baselines/regional_suvr.csv"))
df = pd.read_csv(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training/df_both_v2.csv")).merge(rs, on="image_id")
lines, prof = [], {}
for tr in ["FDG", "AV45"]:
    g = ig_d[ig_d.tracer == tr]
    per_rep = (g[g.dx == "AD"].groupby("repeat")[cols].mean() - g[g.dx == "CN"].groupby("repeat")[cols].mean())
    prof[tr] = per_rep.mean()
    rep_r = [spearmanr(per_rep.loc[a], per_rep.loc[b]).statistic for a, b in itertools.combinations(per_rep.index, 2)]
    s = df[df.tracer == tr]
    a, c = s[s.dx == "AD"][cols], s[s.dx == "CN"][cols]
    d = (a.mean() - c.mean()) / np.sqrt((a.var() + c.var()) / 2)
    bio = spearmanr(prof[tr], d.abs()).statistic
    top = reg.assign(ig=prof[tr].values, d=d.values).sort_values("ig", ascending=False)
    top.to_csv(os.path.join(E, f"regions_{tr}.csv"), index=False)
    lines += [f"## {tr}", f"- Reproducibility across repeats (Spearman, 10 pairs): median {np.median(rep_r):.2f} "
              f"(range {min(rep_r):.2f}–{max(rep_r):.2f})",
              f"- Plausibility: Spearman(IG profile, |Cohen's d| of SUVR AD vs. CN) = {bio:.2f}",
              "- Top 10 regions (IG AD−CN; Cohen's d of the SUVR):"]
    lines += [f"  {i + 1}. {r.region}: IG {r.ig:.2e}; d = {r.d:+.2f}" for i, r in enumerate(top.head(10).itertuples())]
    lines.append("")
    fig, ax = plt.subplots(figsize=(7, 6))
    t15 = top.head(15)[::-1]
    ax.barh(t15.region, t15.ig, color="#3b6ea5" if tr == "FDG" else "#b5523b")
    ax.set_xlabel("IG density difference (AD − CN), log-odds per voxel")
    ax.set_title(f"pooled · {tr}: regions with the largest contribution")
    plt.tight_layout()
    plt.savefig(os.path.join(E, f"region_bars_{tr}.png"), dpi=120)
    plt.close()

cross = spearmanr(prof["FDG"], prof["AV45"]).statistic
lines += [f"## Tracer specificity", f"- Spearman between the FDG and florbetapir profiles: {cross:.2f}", ""]
sr = pd.read_csv(os.path.join(E, "sanity_randomization.csv"))
lines += ["## Parameter randomization test (split 0)",
          *[f"- {t}: Spearman trained vs. randomized, median {v.median():.2f} (IQR {v.quantile(.25):.2f}–{v.quantile(.75):.2f})"
            for t, v in sr.groupby("tracer").spearman], ""]

# AD − CN maps averaged over repetitions, resampled to the 1 mm grid
tpl = nib.load(TPL)
t = tpl.get_fdata()
fig, ax = plt.subplots(2, 5, figsize=(20, 8))
for i, tr in enumerate(["FDG", "AV45"]):
    reps = sorted({int(f.split("rep")[1][0]) for f in os.listdir(os.path.join(E, "maps")) if f.startswith(f"ig_{tr}_AD")})
    m = np.mean([np.load(os.path.join(E, "maps", f"ig_{tr}_AD_rep{r}.npy")) -
                 np.load(os.path.join(E, "maps", f"ig_{tr}_CN_rep{r}.npy")) for r in reps], 0)
    big = zoom(m, [s / 128 for s in t.shape], order=1)
    nib.save(nib.Nifti1Image(big.astype(np.float32), tpl.affine), os.path.join(E, f"ig_AD_minus_CN_{tr}.nii.gz"))
    v = np.percentile(np.abs(big[t > 0]), 99.5)
    for k, z in enumerate([45, 65, 85, 105, 125]):
        a_ = ax[i, k]
        a_.imshow(np.rot90(t[:, :, z]), cmap="gray")
        a_.imshow(np.rot90(np.ma.masked_where(np.abs(big[:, :, z]) < 0.15 * v, big[:, :, z])), cmap="RdBu_r",
                  vmin=-v, vmax=v, alpha=.75)
        a_.set_title(f"{tr} · AD − CN · z={z}")
        a_.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(E, "IG_maps_AD_minus_CN.png"), dpi=90)
open(os.path.join(E, "SUMMARY_explainability.md"), "w").write("# Explainability of the pooled model (IG)\n\n" + "\n".join(lines))
print("\n".join(lines))
