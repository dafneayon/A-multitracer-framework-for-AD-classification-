"""
Comparison of CNNs vs. non-deep-learning baselines (R1-4a). EXPLORATORY analysis (not part of the pre-registration);
uses exactly the same methods as analysis_v2 (participant bootstrap, DeLong, McNemar, Nadeau–Bengio).
Output: training/analysis/suvr/baselines/{metrics_baselines.csv, comparisons_baselines.csv, SUMMARY_baselines.md}
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training"))
import analysis_v2 as A  # noqa: E402

BL = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "baselines/runs")
OUT = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training/analysis/suvr/baselines")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)

preds, _ = A.load("suvr")
for d in sorted(glob.glob(os.path.join(BL, "*_suvr"))):
    p = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "split*", "predictions.csv"))))
    preds[os.path.basename(d)[:-5]] = p[p.partition == "test"].copy()
baselines = ["suvr_global", "regional_lr"]

mt = A.model_table({k: preds[k] for k in baselines + ["pooled", "fdg", "amy"]}, N_BOOT, rng)
mt.to_csv(os.path.join(OUT, "metrics_baselines.csv"), index=False)
rows = []
for cnn in ["pooled", "single"]:
    for tr, single in A.SINGLE.items():
        a = single if cnn == "single" else cnn
        for b in baselines:
            c = A.compare(a, b, tr, preds, N_BOOT, rng)
            c["non_inferior"] = c["superior"] = c["equivalent"] = np.nan
            c["comp_type"] = "exploratory: CNN − baseline"
            rows.append(c)
cp = pd.DataFrame(rows)
cp.to_csv(os.path.join(OUT, "comparisons_baselines.csv"), index=False)

f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
md = ["# CNN vs. non-deep-learning baselines (exploratory, R1-4a)", "", f"Bootstrap: {N_BOOT} participant-level replicates.", "",
      "| Model | Tracer | AUROC | Accuracy | Sensitivity | Specificity | Brier |", "|---|---|---|---|---|---|---|"]
md += [f"| {r.model_name} | {r.tracer_name} | {f(r.auroc, r.auroc_lo, r.auroc_hi)} | {f(r.acc, r.acc_lo, r.acc_hi)} | "
       f"{f(r.sens, r.sens_lo, r.sens_hi)} | {f(r.spec, r.spec_lo, r.spec_hi)} | {f(r.brier, r.brier_lo, r.brier_hi)} |"
       for _, r in mt.iterrows()]
md += ["", "| Comparison | Tracer | ΔAUROC [95% CI] | p DeLong | p Nadeau–Bengio | ΔAccuracy [95% CI] | p McNemar |",
       "|---|---|---|---|---|---|---|"]
md += [f"| {r.comparison} | {r.tracer_name} | {f(r.d_auroc, r.ci95_lo, r.ci95_hi)} | {r.p_delong:.3g} | "
       f"{r.p_nadeau_bengio:.3g} | {f(r.d_accuracy, r.ci95_acc_lo, r.ci95_acc_hi)} | {r.p_mcnemar:.3g} |"
       for _, r in cp.iterrows()]
open(os.path.join(OUT, "SUMMARY_baselines.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
