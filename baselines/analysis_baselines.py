"""
Comparación CNN vs. baselines sin deep learning (R1-4a). Análisis EXPLORATORIO (no incluido en el pre-registro);
usa exactamente los mismos métodos que analysis_v2 (bootstrap de sujetos, DeLong, McNemar, Nadeau–Bengio).
Salida: training/analysis/suvr/baselines/{metricas_baselines.csv, comparaciones_baselines.csv, RESUMEN_baselines.md}
"""
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training"))
import analysis_v2 as A  # noqa: E402

BL = os.path.expanduser("~/data_v2/baselines/runs")
OUT = os.path.expanduser("~/data_v2/training/analysis/suvr/baselines")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)

preds, _ = A.load("suvr")
for d in sorted(glob.glob(os.path.join(BL, "*_suvr"))):
    p = pd.concat(pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, "split*", "predictions.csv"))))
    preds[os.path.basename(d)[:-5]] = p[p.partition == "test"].copy()
baselines = ["suvr_global", "regional_lr"]

mt = A.model_table({k: preds[k] for k in baselines + ["pooled", "fdg", "amy"]}, N_BOOT, rng)
mt.to_csv(os.path.join(OUT, "metricas_baselines.csv"), index=False)
rows = []
for cnn in ["pooled", "single"]:
    for tr, single in A.SINGLE.items():
        a = single if cnn == "single" else cnn
        for b in baselines:
            c = A.compare(a, b, tr, preds, N_BOOT, rng)
            c["no_inferior"] = c["superior"] = c["equivalente"] = np.nan
            c["tipo"] = "exploratoria: CNN − baseline"
            rows.append(c)
cp = pd.DataFrame(rows)
cp.to_csv(os.path.join(OUT, "comparaciones_baselines.csv"), index=False)

f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
md = ["# CNN vs. baselines sin deep learning (exploratorio, R1-4a)", "", f"Bootstrap {N_BOOT} réplicas por sujeto.", "",
      "| Modelo | Trazador | AUROC | Exactitud | Sensibilidad | Especificidad | Brier |", "|---|---|---|---|---|---|---|"]
md += [f"| {r.modelo} | {r.trazador} | {f(r.auroc, r.auroc_lo, r.auroc_hi)} | {f(r.acc, r.acc_lo, r.acc_hi)} | "
       f"{f(r.sens, r.sens_lo, r.sens_hi)} | {f(r.spec, r.spec_lo, r.spec_hi)} | {f(r.brier, r.brier_lo, r.brier_hi)} |"
       for _, r in mt.iterrows()]
md += ["", "| Comparación | Trazador | ΔAUROC [IC 95 %] | p DeLong | p Nadeau–Bengio | ΔExactitud [IC 95 %] | p McNemar |",
       "|---|---|---|---|---|---|---|"]
md += [f"| {r.comparacion} | {r.trazador} | {f(r.d_auroc, r.ic95_lo, r.ic95_hi)} | {r.p_delong:.3g} | "
       f"{r.p_nadeau_bengio:.3g} | {f(r.d_exactitud, r.ic95_acc_lo, r.ic95_acc_hi)} | {r.p_mcnemar:.3g} |"
       for _, r in cp.iterrows()]
open(os.path.join(OUT, "RESUMEN_baselines.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
