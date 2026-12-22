"""
Sensitivity analysis for the preliminary hyperparameter searches (exploratory).
The participants that were in the validation sets of the preliminary Bayesian searches (Weights & Biases Sweeps on
single-tracer SFCNs) are removed from the TEST folds and the main comparisons are repeated. The models are NOT
retrained. Participant lists: hparam_search_val_<TRACER>.csv (column subject_id; TRACER = FDG or AV45); a tracer
without a list is left unchanged.
Outputs: analysis/suvr/hparams/{comparisons_without_search_val.csv, metrics_without_search_val.csv}
"""
import os

import numpy as np
import pandas as pd

import analysis_v2 as A

OUT = os.path.join(A.BASE, "analysis", "suvr", "hparams")
os.makedirs(OUT, exist_ok=True)
N_BOOT = int(os.environ.get("N_BOOT", 2000))
rng = np.random.default_rng(A.SEED)

excl = {}
for tr in A.SINGLE:
    f = os.path.join(A.BASE, f"hparam_search_val_{tr}.csv")
    if os.path.exists(f):
        excl[tr] = set(pd.read_csv(f).subject_id.astype(str))
print("excluded participants:", {k: len(v) for k, v in excl.items()})

preds, _ = A.load("suvr")
preds = {m: p for m, p in preds.items() if m in ["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"]}


def drop(p):
    bad = np.zeros(len(p), bool)
    for tr, s in excl.items():
        bad |= (p.tracer.values == tr) & p.subject_id.astype(str).isin(s).values
    return p[~bad].copy()


pf = {m: drop(p) for m, p in preds.items()}
rows = []
for jm in ["pooled", "late_fusion", "feature_fusion", "film"]:
    for tr, sm in A.SINGLE.items():
        c = A.compare(jm, sm, tr, pf, N_BOOT, rng)
        c["excluded"] = len(excl.get(tr, []))
        rows.append(c)
cp = pd.DataFrame(rows)
cp.to_csv(os.path.join(OUT, "comparisons_without_search_val.csv"), index=False)
A.model_table(pf, N_BOOT, rng).to_csv(os.path.join(OUT, "metrics_without_search_val.csv"), index=False)
print(cp.to_string())
