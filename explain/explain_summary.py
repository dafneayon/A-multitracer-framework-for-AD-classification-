"""
Resumen de la explicabilidad del modelo pooled (R1-5), a partir de explain_pooled.py.

Medida principal por región: diferencia de densidad de IG (IG por vóxel) entre AD y CN, en log-odds de AD.
Con una aproximación lineal, IG ≈ x·w, así que la diferencia AD−CN es positiva en las regiones que el modelo usa para
discriminar, tanto si AD tiene menos captación (FDG, w<0) como más (florbetapir, w>0).

Análisis:
  1. Top regiones por trazador (media de 5 repeticiones).
  2. Reproducibilidad: Spearman entre los perfiles regionales de las 5 repeticiones (modelos independientes).
  3. Plausibilidad biológica: Spearman entre el perfil IG y |d de Cohen| de la SUVR regional AD vs CN.
  4. Especificidad por trazador: Spearman entre los perfiles de FDG y de florbetapir del MISMO modelo.
  5. Prueba de aleatorización (Adebayo 2018): Spearman entre IG del modelo entrenado y de uno aleatorio.
  6. Figuras: mapas AD−CN sobre la plantilla y barras de las 15 regiones principales.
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

E = os.path.expanduser("~/data_v2/explain/out")
ATL = os.path.expanduser("~/data_v2/templates/atlas")
TPL = os.path.expanduser("~/data_v2/templates/MNI152_PET_1mm.nii")
reg = pd.read_csv(os.path.join(ATL, "atlas_regions.csv"))
cols = [f"r{l:03d}" for l in reg.label]
import explain_pooled as X  # noqa: E402

lab128 = X.atlas_128()
nvox = np.bincount(lab128.ravel(), minlength=lab128.max() + 1)[reg.label.values]

ig = pd.read_csv(os.path.join(E, "regional_ig.csv"))
dens = ig[cols].values / nvox
ig_d = pd.concat([ig[["image_id", "repeat", "tracer", "dx"]], pd.DataFrame(dens, columns=cols)], axis=1)

rs = pd.read_csv(os.path.expanduser("~/data_v2/baselines/regional_suvr.csv"))
df = pd.read_csv(os.path.expanduser("~/data_v2/training/df_both_v2.csv")).merge(rs, on="image_id")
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
    top.to_csv(os.path.join(E, f"regiones_{tr}.csv"), index=False)
    lines += [f"## {tr}", f"- Reproducibilidad entre repeticiones (Spearman, 10 pares): mediana {np.median(rep_r):.2f} "
              f"(rango {min(rep_r):.2f}–{max(rep_r):.2f})",
              f"- Plausibilidad: Spearman(perfil IG, |d de Cohen| de SUVR AD vs CN) = {bio:.2f}",
              "- 10 regiones principales (IG AD−CN; d de Cohen de la SUVR):"]
    lines += [f"  {i + 1}. {r.region}: IG {r.ig:.2e}; d = {r.d:+.2f}" for i, r in enumerate(top.head(10).itertuples())]
    lines.append("")
    fig, ax = plt.subplots(figsize=(7, 6))
    t15 = top.head(15)[::-1]
    ax.barh(t15.region, t15.ig, color="#3b6ea5" if tr == "FDG" else "#b5523b")
    ax.set_xlabel("Diferencia de densidad IG (AD − CN), log-odds por vóxel")
    ax.set_title(f"pooled · {tr}: regiones con mayor contribución")
    plt.tight_layout()
    plt.savefig(os.path.join(E, f"barras_regiones_{tr}.png"), dpi=120)
    plt.close()

cross = spearmanr(prof["FDG"], prof["AV45"]).statistic
lines += [f"## Especificidad por trazador", f"- Spearman entre los perfiles de FDG y florbetapir: {cross:.2f}", ""]
sr = pd.read_csv(os.path.join(E, "sanity_randomization.csv"))
lines += ["## Prueba de aleatorización de parámetros (split 0)",
          *[f"- {t}: Spearman entrenado vs aleatorio, mediana {v.median():.2f} (RIC {v.quantile(.25):.2f}–{v.quantile(.75):.2f})"
            for t, v in sr.groupby("tracer").spearman], ""]

# mapas AD − CN promediados sobre repeticiones, llevados a la rejilla de 1 mm
tpl = nib.load(TPL)
t = tpl.get_fdata()
fig, ax = plt.subplots(2, 5, figsize=(20, 8))
for i, tr in enumerate(["FDG", "AV45"]):
    reps = sorted({int(f.split("rep")[1][0]) for f in os.listdir(os.path.join(E, "maps")) if f.startswith(f"ig_{tr}_AD")})
    m = np.mean([np.load(os.path.join(E, "maps", f"ig_{tr}_AD_rep{r}.npy")) -
                 np.load(os.path.join(E, "maps", f"ig_{tr}_CN_rep{r}.npy")) for r in reps], 0)
    big = zoom(m, [s / 128 for s in t.shape], order=1)
    nib.save(nib.Nifti1Image(big.astype(np.float32), tpl.affine), os.path.join(E, f"ig_AD_menos_CN_{tr}.nii.gz"))
    v = np.percentile(np.abs(big[t > 0]), 99.5)
    for k, z in enumerate([45, 65, 85, 105, 125]):
        a_ = ax[i, k]
        a_.imshow(np.rot90(t[:, :, z]), cmap="gray")
        a_.imshow(np.rot90(np.ma.masked_where(np.abs(big[:, :, z]) < 0.15 * v, big[:, :, z])), cmap="RdBu_r",
                  vmin=-v, vmax=v, alpha=.75)
        a_.set_title(f"{tr} · AD − CN · z={z}")
        a_.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(E, "mapas_IG_AD_menos_CN.png"), dpi=90)
open(os.path.join(E, "RESUMEN_explicabilidad.md"), "w").write("# Explicabilidad del modelo pooled (IG)\n\n" + "\n".join(lines))
print("\n".join(lines))
