"""
Analyses with clinical data from ADNIMERGE (cohort/clinical_by_scan.csv).

1) Label sensitivity (R1-3b/c; exploratory): the main comparisons are repeated after excluding from the TEST set
   the scans whose diagnosis at the visit (±180 days) does not match the label (CN with MCI/dementia at the visit,
   AD with MCI) and the scans without a visit within ±180 days. The models are NOT retrained.
2) Subgroups by sex and age (planned in the pre-registration "when available"): metrics per model.
Outputs: analysis/suvr/clinical/{comparisons_visit_label.csv, subgroups_sex_age.csv, SUMMARY_clinical.md}
"""
import os

import numpy as np
import pandas as pd

import analysis_v2 as A

OUT = os.path.join(A.BASE, "analysis", "suvr", "clinical")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)
cl = pd.read_csv(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "cohort/clinical_by_scan.csv"))
ok = ((cl.dx == "CN") & (cl.DX_visit == "CN")) | ((cl.dx == "AD") & (cl.DX_visit == "Dementia"))
keep_ids = set(cl.image_id[ok])
excl = cl[~ok]

preds, _ = A.load("suvr")
preds = {m: p for m, p in preds.items() if m in ["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"]}
pf = {m: p[p.image_id.isin(keep_ids)].copy() for m, p in preds.items()}

rows = []
for jm in ["late_fusion", "pooled", "feature_fusion", "film"]:
    for tr, sm in A.SINGLE.items():
        c = A.compare(jm, sm, tr, pf, N_BOOT, rng)
        c["comp_type"] = "primary" if jm == "late_fusion" else "secondary"
        rows.append(c)
for jm in ["late_fusion", "feature_fusion", "film"]:
    for tr in A.SINGLE:
        c = A.compare(jm, "pooled", tr, pf, N_BOOT, rng)
        c["comp_type"] = "ablation"
        c["non_inferior"] = c["superior"] = c["equivalent"] = np.nan
        rows.append(c)
cp = pd.DataFrame(rows)
cp.to_csv(os.path.join(OUT, "comparisons_visit_label.csv"), index=False)
mt = A.model_table(pf, N_BOOT, rng)
mt.to_csv(os.path.join(OUT, "metrics_visit_label.csv"), index=False)

# subgroups by sex and age (cohort median)
med = cl.age.median()
cl["age_group"] = np.where(cl.age < med, f"< {med:.0f}", f"≥ {med:.0f}")

# participant-level bootstrap CI (separate generator, so the other results do not change)
rng_sg = np.random.default_rng(A.SEED)


def rep_ci(meta, M):
    y, subj, X = meta.class_label.values, meta.subject_id.values, M.values
    est = A.rep_metrics(y, X)
    bs = [A.rep_metrics(y[i], X[i]) for i in A.boot_indices(subj, N_BOOT, rng_sg)]
    out = {}
    for k, v in est.items():
        lo, hi = A.ci([b[k] for b in bs])
        out.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
    return out


sg = []
for m, p in preds.items():
    q = p.merge(cl[["image_id", "sex", "age_group"]], on="image_id")
    for var in ["sex", "age_group"]:
        for (tr, g), s in q.groupby(["tracer", var]):
            M = A.oof_matrix(s)
            meta = s.drop_duplicates("image_id").set_index("image_id").loc[M.index]
            sg.append(dict(model_name=m, tracer_name=tr, variable=var, group=g, n=len(meta), n_ad=int(meta.class_label.sum()),
                           **rep_ci(meta, M)))
sg = pd.DataFrame(sg)
sg.to_csv(os.path.join(OUT, "subgroups_sex_age.csv"), index=False)

f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
md = ["# Analyses with clinical data (ADNIMERGE)", "",
      f"Excluded from test: {len(excl)} scans ({excl.groupby(['tracer', 'dx']).size().to_dict()}).", "",
      "## Comparisons without scans with a discordant diagnosis at the visit", "",
      "| Type | Comparison | Tracer | n | ΔAUROC [95% CI] | Non-inferior | p DeLong | p Nadeau–Bengio |",
      "|---|---|---|---|---|---|---|---|"]
for _, r in cp.iterrows():
    ni = "—" if pd.isna(r.non_inferior) else ("yes" if r.non_inferior else "no")
    md.append(f"| {r.comp_type} | {r.comparison} | {r.tracer_name} | {r.n_scans} | {f(r.d_auroc, r.ci95_lo, r.ci95_hi)} | {ni} | "
              f"{r.p_delong:.3g} | {r.p_nadeau_bengio:.3g} |")
md += ["", "## Metrics without discordant scans", "", "| Model | Tracer | n | AUROC | Sensitivity | Specificity |",
       "|---|---|---|---|---|---|"]
md += [f"| {r.model_name} | {r.tracer_name} | {r.n_scans} | {f(r.auroc, r.auroc_lo, r.auroc_hi)} | "
       f"{f(r.sens, r.sens_lo, r.sens_hi)} | {f(r.spec, r.spec_lo, r.spec_hi)} |" for _, r in mt.iterrows()]
md += ["", "## Subgroups by sex and age (AUROC)", "", "| Model | Tracer | Variable | Group | n (AD) | AUROC | Sens. | Spec. |",
       "|---|---|---|---|---|---|---|---|"]
md += [f"| {r.model_name} | {r.tracer_name} | {r.variable} | {r.group} | {r.n} ({r.n_ad}) | {r.auroc:.3f} | {r.sens:.3f} | {r.spec:.3f} |"
       for _, r in sg.sort_values(["model_name", "tracer_name", "variable", "group"]).iterrows()]
open(os.path.join(OUT, "SUMMARY_clinical.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
