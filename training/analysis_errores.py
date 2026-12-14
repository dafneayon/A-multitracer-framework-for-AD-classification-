"""
Errors, predictive values, thresholds and calibration per tracer (R2-4, R2-8, R1-6c). Exploratory.

1. R2-4: sensitivity, specificity, PPV, NPV and accuracy with 95% CI (participant bootstrap), at two thresholds:
   0.5 (as in the main analysis) and one selected on the VALIDATION set per tracer and split (Youden), as suggested
   in R1-6c.
2. R2-8: pooled confusion matrix (OOF, mean per repetition) and characterization of the false positives and
   negatives of the pooled model: age, sex, MMSE, CDR-SB, amyloid status, diagnosis at the visit, period and
   manufacturer; error rate per subgroup with Fisher's exact test (within AD and within CN).
3. R1-6c: search for failed runs (sensitivity or specificity < 0.30 in a split and tracer, on the test or
   validation set), score distribution per tracer, reliability diagrams and Brier score per tracer, and stability
   of the validation threshold across splits.
Outputs: analysis/suvr/errores/
"""
import glob
import os

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_curve

import analysis_v2 as A

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(A.BASE, "analysis", "suvr", "errores")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)
MODELS = ["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"]
cl = pd.read_csv(os.path.expanduser("~/data_v2/cohort/clinica_por_scan.csv"))

allp = {}
for m in MODELS:
    fs = sorted(glob.glob(os.path.join(A.BASE, "runs", f"{m}_suvr", "split*", "predictions.csv")))
    assert len(fs) == 25, m
    allp[m] = pd.concat(pd.read_csv(f).assign(split=int(f.split("split")[-1][:2])) for f in fs)


def youden(y, p):
    if len(np.unique(y)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y, p)
    return float(np.clip(thr[np.argmax(tpr - fpr)], 0, 1))


# validation threshold per model, split and tracer
thr_rows = []
for m, p in allp.items():
    for (s, tr), q in p[p.partition == "val"].groupby(["split", "tracer"]):
        thr_rows.append(dict(modelo=m, split=s, tracer=tr, umbral_val=youden(q.class_label.values, q.prob_ad.values)))
thr = pd.DataFrame(thr_rows)


def bin_metrics(y, H):
    """H: scans × repetitions of binary predictions; mean over repetitions."""
    out = {k: [] for k in ["sens", "spec", "vpp", "vpn", "acc"]}
    for r in range(H.shape[1]):
        h = H[:, r]
        tp, fn = np.sum(h & (y == 1)), np.sum(~h & (y == 1))
        fp, tn = np.sum(h & (y == 0)), np.sum(~h & (y == 0))
        out["sens"].append(tp / (tp + fn) if tp + fn else np.nan)
        out["spec"].append(tn / (tn + fp) if tn + fp else np.nan)
        out["vpp"].append(tp / (tp + fp) if tp + fp else np.nan)
        out["vpn"].append(tn / (tn + fn) if tn + fn else np.nan)
        out["acc"].append((tp + tn) / len(y))
    return {k: float(np.nanmean(v)) for k, v in out.items()}


# ---------------------------------------------------------------- 1) R2-4
rows, conf = [], []
for m, p in allp.items():
    te = p[p.partition == "test"].merge(thr, left_on=["split", "tracer"], right_on=["split", "tracer"], how="left")
    te = te[te.modelo == m] if "modelo" in te else te
    for tr in sorted(te.tracer.unique()):
        q = te[te.tracer == tr]
        P = q.pivot_table(index="image_id", columns="repeat", values="prob_ad")
        U = q.pivot_table(index="image_id", columns="repeat", values="umbral_val").loc[P.index]
        meta = q.drop_duplicates("image_id").set_index("image_id").loc[P.index]
        y, subj = meta.class_label.values, meta.subject_id.values
        for nombre, H in [("0.5", P.values >= 0.5), ("validación (Youden)", P.values >= U.values)]:
            est = bin_metrics(y, H)
            bs = [bin_metrics(y[i], H[i]) for i in A.boot_indices(subj, N_BOOT, rng)]
            row = dict(modelo=m, trazador=tr, umbral=nombre, n=len(y), n_ad=int(y.sum()))
            for k, v in est.items():
                lo, hi = A.ci([b[k] for b in bs])
                row.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
            rows.append(row)
            if nombre == "0.5":
                conf.append(dict(modelo=m, trazador=tr,
                                 VP=np.sum(H & (y[:, None] == 1)) / H.shape[1], FN=np.sum(~H & (y[:, None] == 1)) / H.shape[1],
                                 FP=np.sum(H & (y[:, None] == 0)) / H.shape[1], VN=np.sum(~H & (y[:, None] == 0)) / H.shape[1]))
met = pd.DataFrame(rows)
met.to_csv(os.path.join(OUT, "metricas_vpp_vpn_umbral.csv"), index=False)
conf = pd.DataFrame(conf)
conf.to_csv(os.path.join(OUT, "matriz_confusion.csv"), index=False)

# ---------------------------------------------------------------- 2) R2-8 errors of the pooled model
te = allp["pooled"][allp["pooled"].partition == "test"].copy()
te["pred"] = (te.prob_ad >= 0.5).astype(int)
te["error"] = (te.pred != te.class_label).astype(int)
sc = te.groupby("image_id").agg(tasa_error=("error", "mean"), prob_media=("prob_ad", "mean"),
                                y=("class_label", "first")).reset_index()
sc = sc.merge(cl, on="image_id")
sc["resultado"] = np.select([(sc.y == 1) & (sc.tasa_error < .5), (sc.y == 1), (sc.y == 0) & (sc.tasa_error < .5)],
                            ["VP", "FN", "VN"], "FP")
sc["amiloide"] = sc.amyloid_positive_sujeto.map({True: "A+", False: "A-", "True": "A+", "False": "A-"})
sc["dx_visita_discordante"] = ~(((sc.dx == "CN") & (sc.DX_visita == "CN")) | ((sc.dx == "AD") & (sc.DX_visita == "Dementia")))
med = cl.age.median()
sc["edad_grupo"] = np.where(sc.age < med, f"< {med:.0f}", f"≥ {med:.0f}")
sc.to_csv(os.path.join(OUT, "errores_por_scan_pooled.csv"), index=False)


def fmt(x):
    x = pd.Series(x).dropna()
    return f"{x.mean():.1f} ± {x.std():.1f}" if len(x) else "—"


carac = []
for tr in ["FDG", "AV45"]:
    for res in ["VP", "FN", "VN", "FP"]:
        g = sc[(sc.tracer == tr) & (sc.resultado == res)]
        carac.append({"Trazador": tr, "Resultado": res, "n": len(g), "Edad": fmt(g.age),
                      "Mujeres %": f"{100 * (g.sex == 'Female').mean():.0f}" if len(g) else "—",
                      "MMSE": fmt(g.MMSE_visita), "CDR-SB": fmt(g.CDRSB_visita),
                      "A+ %": f"{100 * (g.amiloide == 'A+').mean():.0f}" if len(g) else "—",
                      "DX visita discordante %": f"{100 * g.dx_visita_discordante.mean():.0f}" if len(g) else "—",
                      "2017+ %": f"{100 * (g.periodo == '2017+').mean():.0f}" if len(g) else "—",
                      "Prob. media": f"{g.prob_media.mean():.2f}" if len(g) else "—"})
carac = pd.DataFrame(carac)
carac.to_csv(os.path.join(OUT, "caracterizacion_errores_pooled.csv"), index=False)

tasas = []
for tr in ["FDG", "AV45"]:
    for dx in ["AD", "CN"]:
        s = sc[(sc.tracer == tr) & (sc.dx == dx)]
        for var in ["amiloide", "dx_visita_discordante", "edad_grupo", "sex", "periodo", "fabricante"]:
            t = s.dropna(subset=[var])
            ct = pd.crosstab(t[var], t.tasa_error >= .5)
            p = np.nan
            if ct.shape == (2, 2):
                p = stats.fisher_exact(ct.values)[1]
            elif ct.shape[0] > 2 and ct.shape[1] == 2:
                p = stats.chi2_contingency(ct.values)[1]
            for g, gg in t.groupby(var):
                tasas.append(dict(trazador=tr, dx=dx, variable=var, grupo=str(g), n=len(gg),
                                  errores=int((gg.tasa_error >= .5).sum()),
                                  tasa_error=float((gg.tasa_error >= .5).mean()), p=p))
tasas = pd.DataFrame(tasas)
tasas.to_csv(os.path.join(OUT, "tasa_error_subgrupos_pooled.csv"), index=False)

# ---------------------------------------------------------------- 3) R1-6c
per = []
for m, p in allp.items():
    for (s, part, tr), q in p.groupby(["split", "partition", "tracer"]):
        y, pr = q.class_label.values, q.prob_ad.values
        t = A.thr_metrics(y, pr)
        per.append(dict(modelo=m, split=s, particion=part, trazador=tr, n=len(y), auroc=A.auc(y, pr),
                        sens=t["sens"], spec=t["spec"], brier=np.mean((pr - y) ** 2),
                        prob_med_cn=np.median(pr[y == 0]), prob_med_ad=np.median(pr[y == 1])))
per = pd.DataFrame(per)
per.to_csv(os.path.join(OUT, "metricas_por_split_trazador.csv"), index=False)
fallos = per[(per.sens < .3) | (per.spec < .3)]
fallos.to_csv(os.path.join(OUT, "corridas_fallidas.csv"), index=False)
thr_stats = thr.groupby(["modelo", "tracer"]).umbral_val.describe()[["50%", "min", "max"]].reset_index()

# figures: scores per tracer and reliability diagrams
fig, ax = plt.subplots(2, 3, figsize=(13, 7), sharex=True)
for i, tr in enumerate(["FDG", "AV45"]):
    for j, m in enumerate(["pooled", "late_fusion", "fdg" if tr == "FDG" else "amy"]):
        q = allp[m][(allp[m].partition == "test") & (allp[m].tracer == tr)]
        a_ = ax[i, j]
        for dx, c, h in [("CN", "#2457c5", "//"), ("AD", "#c0392b", "\\\\")]:
            a_.hist(q[q.dx == dx].prob_ad, bins=np.linspace(0, 1, 26), alpha=.55, color=c, label=dx, hatch=h,
                    edgecolor="k", linewidth=.3)
        a_.axvline(.5, color="k", ls="--", lw=.8)
        a_.set_title(f"{m} · {tr}")
        a_.set_xlabel("Probabilidad de AD (test, 25 splits)")
        a_.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "distribucion_scores.png"), dpi=150, facecolor="white")
plt.close()

cal = A.calibration({m: p[p.partition == "test"] for m, p in allp.items()})
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
marks = dict(zip(MODELS, ["o", "s", "^", "D", "v", "P"]))
for i, tr in enumerate(["FDG", "AV45"]):
    a_ = ax[i]
    a_.plot([0, 1], [0, 1], "k:", lw=.8)
    for m in MODELS:
        c = cal[(cal.modelo == m) & (cal.trazador == tr)]
        if len(c):
            a_.plot(c.prob_media, c.frac_ad, marker=marks[m], lw=1, label=m)
    a_.set_title(f"Confiabilidad · {tr}")
    a_.set_xlabel("Probabilidad predicha")
    a_.set_ylabel("Fracción observada de AD")
    a_.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "diagramas_confiabilidad.png"), dpi=150, facecolor="white")
plt.close()

# ---------------------------------------------------------------- summary
f3 = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
md = ["# Errores, valores predictivos, umbrales y calibración (R2-4, R2-8, R1-6c)", "",
      "## 1. Métricas en el punto de operación (media de 5 repeticiones; IC 95 % bootstrap de sujetos)", "",
      "| Modelo | Trazador | Umbral | Sens. | Espec. | VPP | VPN | Exactitud |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {r.modelo} | {r.trazador} | {r.umbral} | {f3(r, 'sens')} | {f3(r, 'spec')} | {f3(r, 'vpp')} | {f3(r, 'vpn')} | "
       f"{f3(r, 'acc')} |" for _, r in met.iterrows()]
md += ["", "Umbral de validación (Youden) por split: mediana [mín, máx]", "", "| Modelo | Trazador | Umbral |", "|---|---|---|"]
md += [f"| {r.modelo} | {r.tracer} | {r['50%']:.2f} [{r['min']:.2f}, {r['max']:.2f}] |" for _, r in thr_stats.iterrows()]
md += ["", "## 2. Matriz de confusión (umbral 0.5; media por repetición)", "",
       "| Modelo | Trazador | VP | FN | FP | VN |", "|---|---|---|---|---|---|"]
md += [f"| {r.modelo} | {r.trazador} | {r.VP:.1f} | {r.FN:.1f} | {r.FP:.1f} | {r.VN:.1f} |" for _, r in conf.iterrows()]
md += ["", "## 3. Caracterización de los errores de pooled (resultado mayoritario en 5 repeticiones)", "",
       "| " + " | ".join(carac.columns) + " |", "|" + "---|" * len(carac.columns)]
md += ["| " + " | ".join(str(v) for v in r) + " |" for r in carac.values]
md += ["", "### Tasa de error por subgrupo (pooled; p de Fisher o χ² dentro de cada trazador × diagnóstico)", "",
       "| Trazador | Dx | Variable | Grupo | n | Errores | Tasa | p |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {r.trazador} | {r.dx} | {r.variable} | {r.grupo} | {r.n} | {r.errores} | {r.tasa_error:.2f} | {r.p:.3g} |"
       for _, r in tasas.iterrows()]
md += ["", "## 4. Corridas fallidas (sens. o espec. < 0.30 en un split × trazador × partición)", "",
       f"{len(fallos)} casos de {len(per)}." if len(fallos) else f"Ninguno de {len(per)} (split × trazador × partición × modelo).", ""]
if len(fallos):
    md += ["| Modelo | Split | Partición | Trazador | n | AUROC | Sens. | Espec. |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.modelo} | {r.split} | {r.particion} | {r.trazador} | {r.n} | {r.auroc:.3f} | {r.sens:.2f} | {r.spec:.2f} |"
           for _, r in fallos.iterrows()]
md += ["", "Mínimos por modelo y trazador en test:", "", "| Modelo | Trazador | Sens. mín | Espec. mín | AUROC mín |",
       "|---|---|---|---|---|"]
mins = per[per.particion == "test"].groupby(["modelo", "trazador"])[["sens", "spec", "auroc"]].min().reset_index()
md += [f"| {r.modelo} | {r.trazador} | {r.sens:.2f} | {r.spec:.2f} | {r.auroc:.3f} |" for _, r in mins.iterrows()]
md += ["", "Figuras: distribucion_scores.png, diagramas_confiabilidad.png"]
open(os.path.join(OUT, "RESUMEN_errores.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
