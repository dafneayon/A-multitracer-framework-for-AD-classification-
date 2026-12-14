"""
Datos clínicos por scan desde ADNIMERGE (R1-3b/c, R2-10).

- Edad en el scan = AGE (edad en la visita basal) + (fecha del scan − EXAMDATE_bl) / 365.25.
- Sexo, escolaridad, APOE4 y DX_bl: constantes por sujeto.
- Diagnóstico, MMSE, CDR-SB y CDR global en la visita: visita de ADNIMERGE más cercana a la fecha del scan con ese
  dato disponible, como máximo a 180 días (se guarda la distancia en días).
Salidas: cohort/clinica_por_scan.csv, cohort/TABLA1.md
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

B = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
MAXD = 180
am = pd.read_csv(os.path.join(B, "metadata/adnimerge/ADNIMERGE.csv"), low_memory=False,
                 parse_dates=["EXAMDATE", "EXAMDATE_bl"])
d = pd.read_csv(os.path.join(B, "training/df_both_v2.csv"), parse_dates=["acq_date"])

subj = am.sort_values("EXAMDATE").groupby("PTID").agg(
    AGE_bl=("AGE", "first"), EXAMDATE_bl=("EXAMDATE_bl", "first"), sex=("PTGENDER", "first"),
    educ=("PTEDUCAT", "first"), apoe4=("APOE4", "first"), DX_bl=("DX_bl", "first"))
d = d.merge(subj, left_on="subject_id", right_index=True, how="left")
d["age"] = d.AGE_bl + (d.acq_date - d.EXAMDATE_bl).dt.days / 365.25


def nearest(col):
    t = am.dropna(subset=[col, "EXAMDATE"])[["PTID", "EXAMDATE", col]]
    vals, days = [], []
    for r in d.itertuples():
        s = t[t.PTID == r.subject_id]
        if not len(s):
            vals.append(np.nan); days.append(np.nan); continue
        dd = (s.EXAMDATE - r.acq_date).abs().dt.days
        i = dd.idxmin()
        vals.append(s.at[i, col] if dd[i] <= MAXD else np.nan)
        days.append(dd[i])
    return vals, days


for col in ["DX", "MMSE", "CDRSB", "CDGLOBAL"]:
    d[f"{col}_visita"], d[f"{col}_dias"] = nearest(col)

keep = ["image_id", "subject_id", "tracer", "dx", "acq_date", "periodo", "fabricante", "amyloid_positive_sujeto",
        "age", "sex", "educ", "apoe4", "DX_bl", "DX_visita", "DX_dias", "MMSE_visita", "MMSE_dias",
        "CDRSB_visita", "CDGLOBAL_visita", "CDRSB_dias"]
d[keep].to_csv(os.path.join(B, "cohort/clinica_por_scan.csv"), index=False)

# ---------------------------------------------------------------- tabla 1
def fmt_cont(x):
    x = x.dropna()
    return f"{x.mean():.1f} ± {x.std():.1f} (n={len(x)})"


def p_cont(a, b):
    a, b = a.dropna(), b.dropna()
    return stats.ttest_ind(a, b, equal_var=False).pvalue if len(a) > 1 and len(b) > 1 else np.nan


def p_cat(a, b):
    t = pd.crosstab(pd.concat([a, b]).values, ["a"] * len(a) + ["b"] * len(b))
    return stats.chi2_contingency(t)[1] if t.shape[0] > 1 else np.nan


md = ["# Tabla 1 (ADNIMERGE; valores en la visita más cercana al scan, ±180 días)", ""]
for tr in ["FDG", "AV45"]:
    s = d[d.tracer == tr]
    a, c = s[s.dx == "AD"], s[s.dx == "CN"]
    rows = [("Scans (sujetos)", f"{len(a)} ({a.subject_id.nunique()})", f"{len(c)} ({c.subject_id.nunique()})", ""),
            ("Edad (años)", fmt_cont(a.age), fmt_cont(c.age), f"{p_cont(a.age, c.age):.2g}"),
            ("Mujeres, n (%)", f"{(a.sex == 'Female').sum()} ({100 * (a.sex == 'Female').mean():.0f} %)",
             f"{(c.sex == 'Female').sum()} ({100 * (c.sex == 'Female').mean():.0f} %)", f"{p_cat(a.sex, c.sex):.2g}"),
            ("Escolaridad (años)", fmt_cont(a.educ), fmt_cont(c.educ), f"{p_cont(a.educ, c.educ):.2g}"),
            ("Portadores APOE ε4, n (%)", f"{(a.apoe4 > 0).sum()} ({100 * (a.apoe4 > 0).mean():.0f} %)",
             f"{(c.apoe4 > 0).sum()} ({100 * (c.apoe4 > 0).mean():.0f} %)",
             f"{p_cat(a.apoe4.dropna() > 0, c.apoe4.dropna() > 0):.2g}"),
            ("MMSE", fmt_cont(a.MMSE_visita), fmt_cont(c.MMSE_visita), f"{p_cont(a.MMSE_visita, c.MMSE_visita):.2g}"),
            ("CDR-SB", fmt_cont(a.CDRSB_visita), fmt_cont(c.CDRSB_visita), f"{p_cont(a.CDRSB_visita, c.CDRSB_visita):.2g}"),
            ("Amiloide positivo, n (%)", f"{(a.amyloid_positive_sujeto == 1).sum()} / {a.amyloid_positive_sujeto.notna().sum()}",
             f"{(c.amyloid_positive_sujeto == 1).sum()} / {c.amyloid_positive_sujeto.notna().sum()}", "")]
    md += [f"## {tr}", "", "| | AD | CN | p |", "|---|---|---|---|"] + [f"| {a_} | {b_} | {c_} | {p_} |" for a_, b_, c_, p_ in rows] + [""]

md += ["## Diagnóstico en la visita del scan vs etiqueta usada", "",
       "| Trazador | Etiqueta | " + " | ".join(["CN", "MCI", "Dementia", "sin visita ±180 d"]) + " |", "|---|---|---|---|---|---|"]
for tr in ["FDG", "AV45"]:
    for dx in ["AD", "CN"]:
        s = d[(d.tracer == tr) & (d.dx == dx)]
        v = s.DX_visita.fillna("sin visita ±180 d").value_counts()
        md.append(f"| {tr} | {dx} | " + " | ".join(str(int(v.get(k, 0))) for k in ["CN", "MCI", "Dementia", "sin visita ±180 d"]) + " |")
md += ["", f"DX_bl (grupo basal de ADNIMERGE) vs etiqueta: " +
       ", ".join(f"{k}: {v}" for k, v in d.groupby(["dx", "DX_bl"]).size().items())]
open(os.path.join(B, "cohort/TABLA1.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
print("\nsujetos sin ADNIMERGE:", d[d.AGE_bl.isna()].subject_id.nunique())
