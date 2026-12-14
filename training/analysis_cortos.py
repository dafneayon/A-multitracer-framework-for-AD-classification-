"""
Short analyses requested by the reviewers (exploratory). Outputs in analysis/suvr/cortos/.

1. R1-5d: is "more focal" vs "more diffuse" real or an effect of the scale? Permutation test at the REGIONAL level
   (110 regions; the per-scan maps were not saved, so it is not voxel-wise) on the correctly classified AD scans:
   (a) focality = Gini coefficient of the regional |IG| normalized per scan (invariant to magnitude);
   (b) normalized profile per region, FDG vs florbetapir, with max-T correction (FWE).
   The tracer labels are permuted per PARTICIPANT (participants with both tracers keep their dependence).
2. Minor comment 12: combining the two predictions of participants with FDG and florbetapir from the same visit
   (242 pairs): participant-level AUROC of FDG alone, florbetapir alone and the mean, for the pooled model and for
   the two single-tracer models; bootstrap CI.
3. R2-7: training vs validation loss at the selected epoch, validation vs test AUROC.
4. R2-2: characteristics per partition (train / validation / test) across the 25 splits.
5. R1-3a / R2-1: scans per scanner model × tracer × diagnosis.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

import analysis_v2 as A

B = A.BASE
OUT = os.path.join(B, "analysis", "suvr", "cortos")
os.makedirs(OUT, exist_ok=True)
N_BOOT, N_PERM = int(os.environ.get("N_BOOT", 2000)), int(os.environ.get("N_PERM", 5000))
rng = np.random.default_rng(A.SEED)
df = pd.read_csv(os.path.join(B, "df_both_v2.csv"))
cl = pd.read_csv(os.path.expanduser("~/data_v2/cohort/clinica_por_scan.csv"))
md = ["# Análisis cortos (R1-5d, menor 12, R2-7, R2-2, R1-3a/R2-1)", ""]

# ---------------------------------------------------------------- 1) R1-5d
E = os.path.expanduser("~/data_v2/explain/out")
reg = pd.read_csv(os.path.expanduser("~/data_v2/templates/atlas/atlas_regions.csv"))
cols = [f"r{l:03d}" for l in reg.label]
ig = pd.read_csv(os.path.join(E, "regional_ig.csv"))
ig = ig[(ig.dx == "AD") & (ig.correct == 1)].merge(df[["image_id", "subject_id"]], on="image_id")
g = ig.groupby(["image_id", "subject_id", "tracer"])[cols].mean().reset_index()
X = np.abs(g[cols].values)
X = X / X.sum(1, keepdims=True)


def gini(v):
    v = np.sort(v)
    n = len(v)
    return (2 * np.arange(1, n + 1) - n - 1).dot(v) / (n * v.sum())


g["gini"] = [gini(r) for r in X]
g["top10"] = np.sort(X, 1)[:, ::-1][:, :10].sum(1)
subj = g.subject_id.values
lab = (g.tracer == "FDG").values
usub = np.unique(subj)


def perm_labels():
    """Permutes the tracer per participant: participants with a single tracer swap their label at random with other
    single-tracer participants; participants with both tracers swap their two scans with probability 1/2."""
    new = lab.copy()
    single = [s for s in usub if (subj == s).sum() == 1]
    idx_single = np.array([np.where(subj == s)[0][0] for s in single])
    new[idx_single] = rng.permutation(lab[idx_single])
    for s in usub:
        ii = np.where(subj == s)[0]
        if len(ii) == 2 and rng.random() < .5:
            new[ii] = new[ii[::-1]]
    return new


obs_g = g.gini[lab].mean() - g.gini[~lab].mean()
obs_t = g.top10[lab].mean() - g.top10[~lab].mean()
obs_r = X[lab].mean(0) - X[~lab].mean(0)
null_g, null_t, null_max = [], [], []
for _ in range(N_PERM):
    L = perm_labels()
    null_g.append(g.gini[L].mean() - g.gini[~L].mean())
    null_t.append(g.top10[L].mean() - g.top10[~L].mean())
    null_max.append(np.abs(X[L].mean(0) - X[~L].mean(0)).max())
p_g = (1 + np.sum(np.abs(null_g) >= abs(obs_g))) / (N_PERM + 1)
p_t = (1 + np.sum(np.abs(null_t) >= abs(obs_t))) / (N_PERM + 1)
null_max = np.array(null_max)
p_fwe = np.array([(1 + np.sum(null_max >= abs(v))) / (N_PERM + 1) for v in obs_r])
rr = reg.assign(dif_FDG_menos_AV45=obs_r, p_fwe=p_fwe).sort_values("p_fwe")
rr.to_csv(os.path.join(OUT, "permutacion_regiones_FDG_vs_AV45.csv"), index=False)
md += ["## 1. R1-5d: focalidad de las atribuciones, FDG vs florbetapir (AD bien clasificados, pooled)", "",
       f"n = {lab.sum()} scans FDG y {(~lab).sum()} florbetapir; {N_PERM} permutaciones por sujeto. "
       "Cada perfil se normaliza por scan (suma de |IG| regional = 1), así que la magnitud global no influye.", "",
       "| Medida | FDG | Florbetapir | Diferencia | p (permutación) |", "|---|---|---|---|---|",
       f"| Gini regional (más alto = más focal) | {g.gini[lab].mean():.3f} | {g.gini[~lab].mean():.3f} | {obs_g:+.3f} | {p_g:.3g} |",
       f"| Fracción en las 10 regiones principales | {g.top10[lab].mean():.3f} | {g.top10[~lab].mean():.3f} | {obs_t:+.3f} | {p_t:.3g} |",
       "", f"Regiones con diferencia significativa tras corrección FWE (max-T, p < 0.05): {int((p_fwe < .05).sum())} de 110.", "",
       "| Región | FDG − florbetapir (fracción de |IG|) | p FWE |", "|---|---|---|"]
md += [f"| {r.region} | {r.dif_FDG_menos_AV45:+.4f} | {r.p_fwe:.3g} |" for r in rr.head(12).itertuples()]
md.append("")

# ---------------------------------------------------------------- 2) minor comment 12
pairs = pd.read_csv(os.path.expanduser("~/data_v2/cohort/pares_misma_visita.csv"))
preds, _ = A.load("suvr")


def oof(model, ids):
    p = preds[model]
    return p[p.image_id.isin(ids)].pivot_table(index="image_id", columns="repeat", values="prob_ad")


Pf, Pa = oof("pooled", pairs.image_id_fdg), oof("pooled", pairs.image_id_av45)
Sf, Sa = oof("fdg", pairs.image_id_fdg), oof("amy", pairs.image_id_av45)
pairs = pairs[pairs.image_id_fdg.isin(Pf.index) & pairs.image_id_av45.isin(Pa.index)].reset_index(drop=True)
y = (pairs.dx == "AD").astype(int).values
mats = {"pooled · FDG": Pf.loc[pairs.image_id_fdg].values, "pooled · florbetapir": Pa.loc[pairs.image_id_av45].values,
        "especialistas · FDG": Sf.loc[pairs.image_id_fdg].values, "especialistas · florbetapir": Sa.loc[pairs.image_id_av45].values}
mats["pooled · media de ambos"] = (mats["pooled · FDG"] + mats["pooled · florbetapir"]) / 2
mats["especialistas · media de ambos"] = (mats["especialistas · FDG"] + mats["especialistas · florbetapir"]) / 2
idx = list(A.boot_indices(np.arange(len(y)), N_BOOT, rng))
res = {k: A.rep_metrics(y, M) for k, M in mats.items()}
f_auc = lambda M, i: np.mean([A.auc(y[i], M[i, r]) for r in range(M.shape[1])])
md += ["## 2. Menor 12: combinar FDG y florbetapir de la misma visita", "",
       f"{len(y)} sujetos ({y.sum()} AD, {len(y) - y.sum()} CN) con ambos scans de la misma visita (mediana "
       f"{pairs.dias.median():.0f} días entre scans). Predicciones fuera de muestra; ambos scans de un sujeto están "
       "siempre en el mismo fold.", "", "| Entrada | AUROC [IC 95 %] | Exactitud | Sens. | Espec. |", "|---|---|---|---|---|"]
for k, M in mats.items():
    lo, hi = A.ci([f_auc(M, i) for i in idx])
    r = res[k]
    md.append(f"| {k} | {r['auroc']:.3f} [{lo:.3f}, {hi:.3f}] | {r['acc']:.3f} | {r['sens']:.3f} | {r['spec']:.3f} |")
for fam in ["pooled", "especialistas"]:
    comb, best = mats[f"{fam} · media de ambos"], max([f"{fam} · FDG", f"{fam} · florbetapir"], key=lambda k: res[k]["auroc"])
    d = [f_auc(comb, i) - f_auc(mats[best], i) for i in idx]
    lo, hi = A.ci(d)
    md.append(f"\n{fam}: media − mejor trazador solo ({best}) = {res[f'{fam} · media de ambos']['auroc'] - res[best]['auroc']:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]")
md.append("")

# ---------------------------------------------------------------- 3) R2-7
rows = []
for m in ["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"]:
    for d in sorted(glob.glob(os.path.join(B, "runs", f"{m}_suvr", "split*"))):
        s = json.load(open(os.path.join(d, "summary.json")))
        h = pd.read_csv(os.path.join(d, "history.csv")).set_index("epoch")
        pr = pd.read_csv(os.path.join(d, "predictions.csv"))
        aucs = {part: A.auc(q.class_label.values, q.prob_ad.values) for part, q in pr.groupby("partition")}
        e = s["best_epoch"]
        rows.append(dict(modelo=m, split=s["split_id"], best_epoch=e, train_loss=h.loc[e, "train_loss"],
                         val_loss=h.loc[e, "val_loss"], min_train_loss=h.train_loss.min(),
                         val_auroc=aucs.get("val"), test_auroc=aucs.get("test")))
ov = pd.DataFrame(rows)
ov.to_csv(os.path.join(OUT, "sobreajuste_por_split.csv"), index=False)
q = lambda x: f"{x.median():.3f} [{x.quantile(.25):.3f}–{x.quantile(.75):.3f}]"
md += ["## 3. R2-7: entrenamiento vs validación vs test (mediana [RIC] de 25 splits)", "",
       "| Modelo | Época elegida | Pérdida train | Pérdida val | AUROC val | AUROC test |", "|---|---|---|---|---|---|"]
for m, g2 in ov.groupby("modelo", sort=False):
    md.append(f"| {m} | {g2.best_epoch.median():.0f} | {q(g2.train_loss)} | {q(g2.val_loss)} | {q(g2.val_auroc)} | {q(g2.test_auroc)} |")
md += ["", "La pérdida de entrenamiento es la media de la época con dropout activo, así que no es directamente comparable "
       "con la de validación; el indicador de sobreajuste relevante es AUROC val ≈ AUROC test.", ""]

# ---------------------------------------------------------------- 4) R2-2
sp = pd.read_csv(os.path.join(B, "splits_v2.csv"))
x = sp.merge(df[["subject_id", "image_id", "tracer", "dx"]], on="subject_id").merge(
    cl[["image_id", "age", "sex", "MMSE_visita", "amyloid_positive_sujeto"]], on="image_id", how="left")
part = []
for (s, p_, tr), g2 in x.groupby(["split_id", "partition", "tracer"]):
    part.append(dict(split=s, particion=p_, trazador=tr, sujetos=g2.subject_id.nunique(), scans=len(g2),
                     pct_ad=100 * (g2.dx == "AD").mean(), edad=g2.age.mean(), pct_mujer=100 * (g2.sex == "Female").mean(),
                     mmse=g2.MMSE_visita.mean()))
part = pd.DataFrame(part)
part.to_csv(os.path.join(OUT, "caracteristicas_por_particion.csv"), index=False)
md += ["## 4. R2-2: características por partición (media [mín–máx] sobre 25 splits)", "",
       "| Trazador | Partición | Sujetos | Scans | % AD | Edad | % mujeres | MMSE |", "|---|---|---|---|---|---|---|---|"]
rg = lambda v, f="{:.1f}": f"{f.format(v.mean())} [{f.format(v.min())}–{f.format(v.max())}]"
for (tr, p_), g2 in part.groupby(["trazador", "particion"]):
    md.append(f"| {tr} | {p_} | {rg(g2.sujetos, '{:.0f}')} | {rg(g2.scans, '{:.0f}')} | {rg(g2.pct_ad)} | {rg(g2.edad)} | "
              f"{rg(g2.pct_mujer)} | {rg(g2.mmse)} |")
md.append("")

# ---------------------------------------------------------------- 5) scanners
t = df.groupby(["tracer", "fabricante", "modelo_escaner", "dx"]).size().unstack("dx", fill_value=0).reset_index()
t.to_csv(os.path.join(OUT, "scans_por_escaner.csv"), index=False)
md += ["## 5. Scans por modelo de escáner", "", "| Trazador | Fabricante | Modelo | AD | CN |", "|---|---|---|---|---|"]
md += [f"| {r.tracer} | {r.fabricante} | {r.modelo_escaner} | {r.AD} | {r.CN} |" for r in t.itertuples()]
open(os.path.join(OUT, "RESUMEN_cortos.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
