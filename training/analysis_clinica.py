"""
Análisis con datos clínicos de ADNIMERGE (cohort/clinica_por_scan.csv).

1) Sensibilidad a la etiqueta (R1-3b/c; exploratorio): se repiten las comparaciones principales excluyendo del TEST
   los scans cuyo diagnóstico en la visita (±180 días) no coincide con la etiqueta (CN con MCI/Dementia en la visita,
   AD con MCI) y los scans sin visita en ±180 días. Los modelos NO se reentrenan.
2) Subgrupos por sexo y edad (previstos en el pre-registro "cuando estén disponibles"): métricas por modelo.
Salidas: analysis/suvr/clinica/{comparaciones_etiqueta_visita.csv, subgrupos_sexo_edad.csv, RESUMEN_clinica.md}
"""
import os

import numpy as np
import pandas as pd

import analysis_v2 as A

OUT = os.path.join(A.BASE, "analysis", "suvr", "clinica")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)
cl = pd.read_csv(os.path.expanduser("~/data_v2/cohort/clinica_por_scan.csv"))
ok = ((cl.dx == "CN") & (cl.DX_visita == "CN")) | ((cl.dx == "AD") & (cl.DX_visita == "Dementia"))
keep_ids = set(cl.image_id[ok])
excl = cl[~ok]

preds, _ = A.load("suvr")
preds = {m: p for m, p in preds.items() if m in ["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"]}
pf = {m: p[p.image_id.isin(keep_ids)].copy() for m, p in preds.items()}

rows = []
for jm in ["late_fusion", "pooled", "feature_fusion", "film"]:
    for tr, sm in A.SINGLE.items():
        c = A.compare(jm, sm, tr, pf, N_BOOT, rng)
        c["tipo"] = "primaria" if jm == "late_fusion" else "secundaria"
        rows.append(c)
for jm in ["late_fusion", "feature_fusion", "film"]:
    for tr in A.SINGLE:
        c = A.compare(jm, "pooled", tr, pf, N_BOOT, rng)
        c["tipo"] = "ablación"
        c["no_inferior"] = c["superior"] = c["equivalente"] = np.nan
        rows.append(c)
cp = pd.DataFrame(rows)
cp.to_csv(os.path.join(OUT, "comparaciones_etiqueta_visita.csv"), index=False)
mt = A.model_table(pf, N_BOOT, rng)
mt.to_csv(os.path.join(OUT, "metricas_etiqueta_visita.csv"), index=False)

# subgrupos por sexo y edad (mediana de la cohorte)
med = cl.age.median()
cl["edad_grupo"] = np.where(cl.age < med, f"< {med:.0f}", f"≥ {med:.0f}")
sg = []
for m, p in preds.items():
    q = p.merge(cl[["image_id", "sex", "edad_grupo"]], on="image_id")
    for var in ["sex", "edad_grupo"]:
        for (tr, g), s in q.groupby(["tracer", var]):
            M = A.oof_matrix(s)
            meta = s.drop_duplicates("image_id").set_index("image_id").loc[M.index]
            sg.append(dict(modelo=m, trazador=tr, variable=var, grupo=g, n=len(meta), n_ad=int(meta.class_label.sum()),
                           **A.rep_metrics(meta.class_label.values, M.values)))
sg = pd.DataFrame(sg)
sg.to_csv(os.path.join(OUT, "subgrupos_sexo_edad.csv"), index=False)

f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
md = ["# Análisis con datos clínicos (ADNIMERGE)", "",
      f"Excluidos del test: {len(excl)} scans ({excl.groupby(['tracer', 'dx']).size().to_dict()}).", "",
      "## Comparaciones sin scans con diagnóstico discordante en la visita", "",
      "| Tipo | Comparación | Trazador | n | ΔAUROC [IC 95 %] | No inferior | p DeLong | p Nadeau–Bengio |",
      "|---|---|---|---|---|---|---|---|"]
for _, r in cp.iterrows():
    ni = "—" if pd.isna(r.no_inferior) else ("sí" if r.no_inferior else "no")
    md.append(f"| {r.tipo} | {r.comparacion} | {r.trazador} | {r.n_scans} | {f(r.d_auroc, r.ic95_lo, r.ic95_hi)} | {ni} | "
              f"{r.p_delong:.3g} | {r.p_nadeau_bengio:.3g} |")
md += ["", "## Métricas sin scans discordantes", "", "| Modelo | Trazador | n | AUROC | Sensibilidad | Especificidad |",
       "|---|---|---|---|---|---|"]
md += [f"| {r.modelo} | {r.trazador} | {r.n_scans} | {f(r.auroc, r.auroc_lo, r.auroc_hi)} | "
       f"{f(r.sens, r.sens_lo, r.sens_hi)} | {f(r.spec, r.spec_lo, r.spec_hi)} |" for _, r in mt.iterrows()]
md += ["", "## Subgrupos por sexo y edad (AUROC)", "", "| Modelo | Trazador | Variable | Grupo | n (AD) | AUROC | Sens. | Espec. |",
       "|---|---|---|---|---|---|---|---|"]
md += [f"| {r.modelo} | {r.trazador} | {r.variable} | {r.grupo} | {r.n} ({r.n_ad}) | {r.auroc:.3f} | {r.sens:.3f} | {r.spec:.3f} |"
       for _, r in sg.sort_values(["modelo", "trazador", "variable", "grupo"]).iterrows()]
open(os.path.join(OUT, "RESUMEN_clinica.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
