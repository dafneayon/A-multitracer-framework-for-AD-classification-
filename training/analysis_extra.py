"""
Intervalos de confianza formales de los análisis EXPLORATORIOS (no pre-registrados), con los mismos métodos que
analysis_v2 (bootstrap de sujetos, 2000 réplicas, semilla 2026; DeLong sobre la probabilidad promediada):

  1. ScaleIntensity vs SUVR (R1-8c): mismo modelo, 25 splits. ΔAUROC = scaleintensity − suvr.
  2. Fabricante dejado fuera (R1-7b, R2-1): por fabricante excluido, pooled − especialista sobre sus scans;
     las 3 semillas hacen de "repeticiones" (se promedia el AUROC sobre semillas en cada réplica).
  3. Curva de aprendizaje (R1-4b): por trazador y fracción, pooled − especialista (pasos equivalentes) sobre las
     predicciones fuera de muestra de los 5 folds de la repetición 0; Nadeau–Bengio con los 5 folds.
  4. Periodo 2011–2016 (R1-3a): comparaciones primarias, secundarias y ablación restringidas a esos scans.
Salidas: analysis/suvr/extra/*.csv y RESUMEN_extra.md
"""
import glob
import os

import numpy as np
import pandas as pd

import analysis_v2 as A

B = A.BASE
OUT = os.path.join(B, "analysis", "suvr", "extra")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)
df = pd.read_csv(os.path.join(B, "df_both_v2.csv"))


def read_runs(pattern):
    fs = sorted(glob.glob(pattern))
    p = pd.concat(pd.read_csv(f).assign(src=f) for f in fs)
    return p[p.partition == "test"].copy()


def paired(pa, pb, rep_col):
    """ΔAUROC (a − b) promediado sobre 'rep_col', IC bootstrap de sujetos, DeLong sobre la media por scan."""
    Ma = pa.pivot_table(index="image_id", columns=rep_col, values="prob_ad")
    Mb = pb.pivot_table(index="image_id", columns=rep_col, values="prob_ad")
    ids = Ma.index.intersection(Mb.index)
    assert len(ids) == len(Ma) == len(Mb) and not Ma.isna().any().any() and not Mb.isna().any().any()
    meta = pa.drop_duplicates("image_id").set_index("image_id").loc[ids]
    y, subj = meta.class_label.values, meta.subject_id.values
    X, Y = Ma.loc[ids].values, Mb.loc[ids].values
    R = X.shape[1]
    f = lambda idx: np.mean([A.auc(y[idx], X[idx, r]) - A.auc(y[idx], Y[idx, r]) for r in range(R)])
    allidx = np.arange(len(y))
    d = f(allidx)
    bs = [f(i) for i in A.boot_indices(subj, N_BOOT, rng)]
    lo, hi = A.ci(bs)
    _, p = A.delong_paired(y, X.mean(1), Y.mean(1))
    auc_a = np.mean([A.auc(y, X[:, r]) for r in range(R)])
    auc_b = np.mean([A.auc(y, Y[:, r]) for r in range(R)])
    return dict(n_scans=len(ids), n_rep=R, auc_a=auc_a, auc_b=auc_b, d_auroc=d, ic95_lo=lo, ic95_hi=hi, p_delong=p)


rows = []
# ---------------------------------------------------------------- 1) ScaleIntensity
for m in ["pooled", "fdg", "amy"]:
    a = read_runs(os.path.join(B, "runs", f"{m}_scaleintensity", "split*", "predictions.csv"))
    b = read_runs(os.path.join(B, "runs", f"{m}_suvr", "split*", "predictions.csv"))
    for tr in sorted(a.tracer.unique()):
        r = paired(a[a.tracer == tr], b[b.tracer == tr], "repeat")
        rows.append(dict(analisis="ScaleIntensity − SUVR", comparacion=m, trazador=tr, **r))

# ---------------------------------------------------------------- 2) fabricante dejado fuera
lomo = {m: read_runs(os.path.join(B, "runs_lomo", f"{m}_suvr", "*", "split*", "predictions.csv")) for m in ["pooled", "fdg", "amy"]}
for m, p in lomo.items():
    p["fab"] = p.src.str.extract(r"/sin_([A-Za-z]+)_s\d/")[0]
    p["seed"] = p.src.str.extract(r"_s(\d)/")[0].astype(int)
for fab in ["GE", "Siemens", "Philips"]:
    for tr, spec in A.SINGLE.items():
        a = lomo["pooled"][(lomo["pooled"].fab == fab) & (lomo["pooled"].tracer == tr)]
        b = lomo[spec][(lomo[spec].fab == fab) & (lomo[spec].tracer == tr)]
        r = paired(a, b, "seed")
        rows.append(dict(analisis="Fabricante excluido: pooled − especialista", comparacion=f"sin {fab}", trazador=tr, **r))

# ---------------------------------------------------------------- 3) curva de aprendizaje
for tr, spec in A.SINGLE.items():
    for pct in [10, 25, 50, 100]:
        if pct == 100:
            a = read_runs(os.path.join(B, "runs", "pooled_suvr", "split0[0-4]", "predictions.csv"))
            b = read_runs(os.path.join(B, "runs_lc_pasos", f"{spec}_suvr", f"{tr}_100", "split*", "predictions.csv"))
        else:
            a = read_runs(os.path.join(B, "runs_lc", "pooled_suvr", f"{tr}_{pct:02d}", "split*", "predictions.csv"))
            b = read_runs(os.path.join(B, "runs_lc_pasos", f"{spec}_suvr", f"{tr}_{pct:02d}", "split*", "predictions.csv"))
        a, b = a[a.tracer == tr].assign(rep=0), b[b.tracer == tr].assign(rep=0)
        r = paired(a, b, "rep")
        per = []
        for fold in range(5):
            sa, sb = a[a.fold == fold], b[b.fold == fold]
            mm = sa.merge(sb, on="image_id", suffixes=("_a", "_b"))
            per.append(A.auc(mm.class_label_a.values, mm.prob_ad_a.values) - A.auc(mm.class_label_a.values, mm.prob_ad_b.values))
        n_test = len(a) / 5
        _, p_nb = A.nadeau_bengio(per, n_test, n_test * 0.65 / 0.20)
        rows.append(dict(analisis="Curva de aprendizaje: pooled − especialista", comparacion=f"{pct} %", trazador=tr,
                         p_nadeau_bengio=p_nb, **r))
ex = pd.DataFrame(rows)
ex.to_csv(os.path.join(OUT, "comparaciones_extra.csv"), index=False)

# ---------------------------------------------------------------- 4) periodo 2011–2016
preds, _ = A.load("suvr")
ids = set(df.image_id[df.periodo == "2011-2016"])
pf = {m: p[p.image_id.isin(ids)].copy() for m, p in preds.items() if m in ["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"]}
per_rows = []
for jm in ["late_fusion", "pooled", "feature_fusion", "film"]:
    for tr, sm in A.SINGLE.items():
        c = A.compare(jm, sm, tr, pf, N_BOOT, rng)
        c["tipo"] = "primaria" if jm == "late_fusion" else "secundaria"
        per_rows.append(c)
for jm in ["late_fusion", "feature_fusion", "film"]:
    for tr in A.SINGLE:
        c = A.compare(jm, "pooled", tr, pf, N_BOOT, rng)
        c["tipo"] = "ablación"
        c["no_inferior"] = c["superior"] = c["equivalente"] = np.nan
        per_rows.append(c)
pe = pd.DataFrame(per_rows)
pe.to_csv(os.path.join(OUT, "comparaciones_2011_2016.csv"), index=False)
mt = A.model_table(pf, N_BOOT, rng)
mt.to_csv(os.path.join(OUT, "metricas_2011_2016.csv"), index=False)

# ---------------------------------------------------------------- resumen
f = lambda v, lo, hi: f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"
md = ["# Análisis exploratorios con IC 95 % (bootstrap de sujetos)", ""]
for an, g in ex.groupby("analisis", sort=False):
    md += [f"## {an}", "", "| Comparación | Trazador | n | AUROC a | AUROC b | ΔAUROC [IC 95 %] | p DeLong |" +
           (" p Nadeau–Bengio |" if "Curva" in an else ""), "|---|---|---|---|---|---|---|" + ("---|" if "Curva" in an else "")]
    for _, r in g.iterrows():
        md.append(f"| {r.comparacion} | {r.trazador} | {r.n_scans} | {r.auc_a:.3f} | {r.auc_b:.3f} | "
                  f"{f(r.d_auroc, r.ic95_lo, r.ic95_hi)} | {r.p_delong:.3g} |" +
                  (f" {r.p_nadeau_bengio:.3g} |" if "Curva" in an else ""))
    md.append("")
md += ["## Periodo 2011–2016 (AD y CN de las mismas fases)", "",
       "| Tipo | Comparación | Trazador | n | ΔAUROC [IC 95 %] | No inferior | p DeLong | p Nadeau–Bengio |",
       "|---|---|---|---|---|---|---|---|"]
for _, r in pe.iterrows():
    ni = "—" if pd.isna(r.no_inferior) else ("sí" if r.no_inferior else "no")
    md.append(f"| {r.tipo} | {r.comparacion} | {r.trazador} | {r.n_scans} | {f(r.d_auroc, r.ic95_lo, r.ic95_hi)} | {ni} | "
              f"{r.p_delong:.3g} | {r.p_nadeau_bengio:.3g} |")
md += ["", "| Modelo | Trazador | n | AUROC 2011–2016 [IC 95 %] |", "|---|---|---|---|"]
md += [f"| {r.modelo} | {r.trazador} | {r.n_scans} | {r.auroc:.3f} [{r.auroc_lo:.3f}, {r.auroc_hi:.3f}] |" for _, r in mt.iterrows()]
open(os.path.join(OUT, "RESUMEN_extra.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
