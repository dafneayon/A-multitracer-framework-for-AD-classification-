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
Outputs: analysis/suvr/errors/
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

OUT = os.path.join(A.BASE, "analysis", "suvr", "errors")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)
MODELS = ["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"]
cl = pd.read_csv(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "cohort/clinical_by_scan.csv"))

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
        thr_rows.append(dict(model_name=m, split=s, tracer=tr, threshold_val=youden(q.class_label.values, q.prob_ad.values)))
thr = pd.DataFrame(thr_rows)


def bin_metrics(y, H):
    """H: scans × repetitions of binary predictions; mean over repetitions."""
    out = {k: [] for k in ["sens", "spec", "ppv", "npv", "acc"]}
    for r in range(H.shape[1]):
        h = H[:, r]
        tp, fn = np.sum(h & (y == 1)), np.sum(~h & (y == 1))
        fp, tn = np.sum(h & (y == 0)), np.sum(~h & (y == 0))
        out["sens"].append(tp / (tp + fn) if tp + fn else np.nan)
        out["spec"].append(tn / (tn + fp) if tn + fp else np.nan)
        out["ppv"].append(tp / (tp + fp) if tp + fp else np.nan)
        out["npv"].append(tn / (tn + fn) if tn + fn else np.nan)
        out["acc"].append((tp + tn) / len(y))
    return {k: float(np.nanmean(v)) for k, v in out.items()}


# ---------------------------------------------------------------- 1) R2-4
rows, conf = [], []
for m, p in allp.items():
    te = p[p.partition == "test"].merge(thr, left_on=["split", "tracer"], right_on=["split", "tracer"], how="left")
    te = te[te.model_name == m] if "model_name" in te else te
    for tr in sorted(te.tracer.unique()):
        q = te[te.tracer == tr]
        P = q.pivot_table(index="image_id", columns="repeat", values="prob_ad")
        U = q.pivot_table(index="image_id", columns="repeat", values="threshold_val").loc[P.index]
        meta = q.drop_duplicates("image_id").set_index("image_id").loc[P.index]
        y, subj = meta.class_label.values, meta.subject_id.values
        for name, H in [("0.5", P.values >= 0.5), ("validation (Youden)", P.values >= U.values)]:
            est = bin_metrics(y, H)
            bs = [bin_metrics(y[i], H[i]) for i in A.boot_indices(subj, N_BOOT, rng)]
            row = dict(model_name=m, tracer_name=tr, threshold=name, n=len(y), n_ad=int(y.sum()))
            for k, v in est.items():
                lo, hi = A.ci([b[k] for b in bs])
                row.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
            rows.append(row)
            if name == "0.5":
                conf.append(dict(model_name=m, tracer_name=tr,
                                 TP=np.sum(H & (y[:, None] == 1)) / H.shape[1], FN=np.sum(~H & (y[:, None] == 1)) / H.shape[1],
                                 FP=np.sum(H & (y[:, None] == 0)) / H.shape[1], TN=np.sum(~H & (y[:, None] == 0)) / H.shape[1]))
met = pd.DataFrame(rows)
met.to_csv(os.path.join(OUT, "metrics_ppv_npv_threshold.csv"), index=False)
conf = pd.DataFrame(conf)
conf.to_csv(os.path.join(OUT, "confusion_matrix_counts.csv"), index=False)

# ---------------------------------------------------------------- 2) R2-8 errors of the pooled model
te = allp["pooled"][allp["pooled"].partition == "test"].copy()
te["pred"] = (te.prob_ad >= 0.5).astype(int)
te["error"] = (te.pred != te.class_label).astype(int)
sc = te.groupby("image_id").agg(error_rate=("error", "mean"), prob_mean=("prob_ad", "mean"),
                                y=("class_label", "first")).reset_index()
sc = sc.merge(cl, on="image_id")
sc["outcome"] = np.select([(sc.y == 1) & (sc.error_rate < .5), (sc.y == 1), (sc.y == 0) & (sc.error_rate < .5)],
                            ["TP", "FN", "TN"], "FP")
sc["amyloid_status"] = sc.amyloid_positive_subject.map({True: "A+", False: "A-", "True": "A+", "False": "A-"})
sc["dx_visit_discordant"] = ~(((sc.dx == "CN") & (sc.DX_visit == "CN")) | ((sc.dx == "AD") & (sc.DX_visit == "Dementia")))
med = cl.age.median()
sc["age_group"] = np.where(sc.age < med, f"< {med:.0f}", f"≥ {med:.0f}")
sc.to_csv(os.path.join(OUT, "errors_by_scan_pooled.csv"), index=False)


def fmt(x):
    x = pd.Series(x).dropna()
    return f"{x.mean():.1f} ± {x.std():.1f}" if len(x) else "—"


char_rows = []
for tr in ["FDG", "AV45"]:
    for res in ["TP", "FN", "TN", "FP"]:
        g = sc[(sc.tracer == tr) & (sc.outcome == res)]
        char_rows.append({"Tracer": tr, "Outcome": res, "n": len(g), "Age": fmt(g.age),
                      "Female %": f"{100 * (g.sex == 'Female').mean():.0f}" if len(g) else "—",
                      "MMSE": fmt(g.MMSE_visit), "CDR-SB": fmt(g.CDRSB_visit),
                      "A+ %": f"{100 * (g.amyloid_status == 'A+').mean():.0f}" if len(g) else "—",
                      "DX discordant at visit %": f"{100 * g.dx_visit_discordant.mean():.0f}" if len(g) else "—",
                      "2017+ %": f"{100 * (g.period == '2017+').mean():.0f}" if len(g) else "—",
                      "Mean prob.": f"{g.prob_mean.mean():.2f}" if len(g) else "—"})
char_rows = pd.DataFrame(char_rows)
char_rows.to_csv(os.path.join(OUT, "error_characterization_pooled.csv"), index=False)

rates = []
for tr in ["FDG", "AV45"]:
    for dx in ["AD", "CN"]:
        s = sc[(sc.tracer == tr) & (sc.dx == dx)]
        for var in ["amyloid_status", "dx_visit_discordant", "age_group", "sex", "period", "manufacturer"]:
            t = s.dropna(subset=[var])
            ct = pd.crosstab(t[var], t.error_rate >= .5)
            p = np.nan
            if ct.shape == (2, 2):
                p = stats.fisher_exact(ct.values)[1]
            elif ct.shape[0] > 2 and ct.shape[1] == 2:
                p = stats.chi2_contingency(ct.values)[1]
            for g, gg in t.groupby(var):
                rates.append(dict(tracer_name=tr, dx=dx, variable=var, group=str(g), n=len(gg),
                                  errors=int((gg.error_rate >= .5).sum()),
                                  error_rate=float((gg.error_rate >= .5).mean()), p=p))
rates = pd.DataFrame(rates)
rates.to_csv(os.path.join(OUT, "error_rate_subgroups_pooled.csv"), index=False)

# ---------------------------------------------------------------- 3) R1-6c
per = []
for m, p in allp.items():
    for (s, part, tr), q in p.groupby(["split", "partition", "tracer"]):
        y, pr = q.class_label.values, q.prob_ad.values
        t = A.thr_metrics(y, pr)
        per.append(dict(model_name=m, split=s, partition_name=part, tracer_name=tr, n=len(y), auroc=A.auc(y, pr),
                        sens=t["sens"], spec=t["spec"], brier=np.mean((pr - y) ** 2),
                        prob_med_cn=np.median(pr[y == 0]), prob_med_ad=np.median(pr[y == 1])))
per = pd.DataFrame(per)
per.to_csv(os.path.join(OUT, "metrics_by_split_tracer.csv"), index=False)
failures = per[(per.sens < .3) | (per.spec < .3)]
failures.to_csv(os.path.join(OUT, "failed_runs.csv"), index=False)
thr_stats = thr.groupby(["model_name", "tracer"]).threshold_val.describe()[["50%", "min", "max"]].reset_index()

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
        a_.set_xlabel("AD probability (test, 25 splits)")
        a_.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "score_distribution.png"), dpi=150, facecolor="white")
plt.close()

cal = A.calibration({m: p[p.partition == "test"] for m, p in allp.items()})
fig, ax = plt.subplots(1, 2, figsize=(11, 5))
marks = dict(zip(MODELS, ["o", "s", "^", "D", "v", "P"]))
for i, tr in enumerate(["FDG", "AV45"]):
    a_ = ax[i]
    a_.plot([0, 1], [0, 1], "k:", lw=.8)
    for m in MODELS:
        c = cal[(cal.model_name == m) & (cal.tracer_name == tr)]
        if len(c):
            a_.plot(c.prob_mean, c.frac_ad, marker=marks[m], lw=1, label=m)
    a_.set_title(f"Reliability · {tr}")
    a_.set_xlabel("Predicted probability")
    a_.set_ylabel("Observed fraction of AD")
    a_.legend(fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "reliability_diagrams.png"), dpi=150, facecolor="white")
plt.close()

# ---------------------------------------------------------------- summary
f3 = lambda r, k: f"{r[k]:.3f} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]"
md = ["# Errors, predictive values, thresholds and calibration (R2-4, R2-8, R1-6c)", "",
      "## 1. Metrics at the operating point (mean of 5 repeats; 95% CI from participant bootstrap)", "",
      "| Model | Tracer | Threshold | Sens. | Spec. | PPV | NPV | Accuracy |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {r.model_name} | {r.tracer_name} | {r.threshold} | {f3(r, 'sens')} | {f3(r, 'spec')} | {f3(r, 'ppv')} | {f3(r, 'npv')} | "
       f"{f3(r, 'acc')} |" for _, r in met.iterrows()]
md += ["", "Validation threshold (Youden) per split: median [min, max]", "", "| Model | Tracer | Threshold |", "|---|---|---|"]
md += [f"| {r.model_name} | {r.tracer} | {r['50%']:.2f} [{r['min']:.2f}, {r['max']:.2f}] |" for _, r in thr_stats.iterrows()]
md += ["", "## 2. Confusion matrix (threshold 0.5; mean per repeat)", "",
       "| Model | Tracer | TP | FN | FP | TN |", "|---|---|---|---|---|---|"]
md += [f"| {r.model_name} | {r.tracer_name} | {r.TP:.1f} | {r.FN:.1f} | {r.FP:.1f} | {r.TN:.1f} |" for _, r in conf.iterrows()]
md += ["", "## 3. Characterization of the pooled errors (majority outcome over 5 repeats)", "",
       "| " + " | ".join(char_rows.columns) + " |", "|" + "---|" * len(char_rows.columns)]
md += ["| " + " | ".join(str(v) for v in r) + " |" for r in char_rows.values]
md += ["", "### Error rate per subgroup (pooled; Fisher or χ² p within each tracer × diagnosis)", "",
       "| Tracer | Dx | Variable | Group | n | Errors | Rate | p |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {r.tracer_name} | {r.dx} | {r.variable} | {r.group} | {r.n} | {r.errors} | {r.error_rate:.2f} | {r.p:.3g} |"
       for _, r in rates.iterrows()]
md += ["", "## 4. Failed runs (sens. or spec. < 0.30 in a split × tracer × partition)", "",
       f"{len(failures)} cases out of {len(per)}." if len(failures) else f"None of {len(per)} (split × tracer × partition × model).", ""]
if len(failures):
    md += ["| Model | Split | Partition | Tracer | n | AUROC | Sens. | Spec. |", "|---|---|---|---|---|---|---|---|"]
    md += [f"| {r.model_name} | {r.split} | {r.partition_name} | {r.tracer_name} | {r.n} | {r.auroc:.3f} | {r.sens:.2f} | {r.spec:.2f} |"
           for _, r in failures.iterrows()]
md += ["", "Minimum per model and tracer in test:", "", "| Model | Tracer | Min sens. | Min spec. | Min AUROC |",
       "|---|---|---|---|---|"]
mins = per[per.partition_name == "test"].groupby(["model_name", "tracer_name"])[["sens", "spec", "auroc"]].min().reset_index()
md += [f"| {r.model_name} | {r.tracer_name} | {r.sens:.2f} | {r.spec:.2f} | {r.auroc:.3f} |" for _, r in mins.iterrows()]
md += ["", "Figures: score_distribution.png, reliability_diagrams.png"]
open(os.path.join(OUT, "SUMMARY_errors.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
