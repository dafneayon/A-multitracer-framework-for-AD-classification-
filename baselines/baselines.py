"""
Non-deep-learning baselines (R1-4a), with the same 25 splits as the CNNs (splits_v2.csv) and the same prediction
format (runs/<model>_suvr/splitXX/predictions.csv), so that they can be compared with analysis_v2.

Each baseline is fitted separately for each tracer (a linear model cannot share weights between FDG and
florbetapir: the direction of the effect is opposite, hypometabolism vs. deposition):
  suvr_global   1 variable. FDG: meta-ROI SUVR (approx. Landau 2011; pons reference).
                AV45: Centiloid cortical SUVR (whole-cerebellum reference). Unpenalized logistic regression.
  regional_lr   110 regional SUVR values (Harvard–Oxford). Standardization + L2 logistic regression; C selected on
                the validation set by log-loss (as for the early stopping of the CNNs) over a grid of 11 values.
Usage: python baselines.py
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
TR = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training")
OUT = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "baselines/runs")
C_GRID = np.logspace(-3, 2, 11)
KEEP = ["image_id", "subject_id", "tracer", "dx", "class_label", "partition", "repeat", "fold", "period",
        "manufacturer", "amyloid_positive_subject", "prob_ad"]

df = pd.read_csv(os.path.join(TR, "df_both_v2.csv"))
reg = pd.read_csv(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "baselines/regional_suvr.csv"))
df = df.merge(reg, on="image_id", validate="1:1")
assert len(df) == 858
REG_COLS = [c for c in reg.columns if c.startswith("r") and c[1:].isdigit()]
df["global_suvr"] = np.where(df.tracer == "FDG", df.metaroi_suvr, df.ctx_suvr)
sp = pd.read_csv(os.path.join(TR, "splits_v2.csv"))


def fit_predict(name, d):
    tr, va = d[d.partition == "train"], d[d.partition == "val"]
    if name == "suvr_global":
        cols, best_c = ["global_suvr"], None
        m = LogisticRegression(C=np.inf, max_iter=1000)
        m.fit(tr[cols], tr.class_label)
    else:
        cols, best = REG_COLS, (np.inf, None)
        for c in C_GRID:
            m = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=5000))
            m.fit(tr[cols], tr.class_label)
            ll = log_loss(va.class_label, m.predict_proba(va[cols])[:, 1], labels=[0, 1])
            if ll < best[0]:
                best = (ll, c)
        best_c = best[1]
        m = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=5000))
        m.fit(tr[cols], tr.class_label)
    out = d[d.partition.isin(["val", "test"])].copy()
    out["prob_ad"] = m.predict_proba(out[cols])[:, 1]
    return out, best_c


for name in ["suvr_global", "regional_lr"]:
    for s in range(25):
        d = df.merge(sp[sp.split_id == s][["subject_id", "partition", "repeat", "fold"]], on="subject_id")
        parts, info = [], {"model": name, "split_id": s}
        for tracer in ["FDG", "AV45"]:
            o, c = fit_predict(name, d[d.tracer == tracer])
            parts.append(o)
            te = o[o.partition == "test"]
            info[f"C_{tracer}"] = c
            info[f"test_{tracer}_auroc"] = roc_auc_score(te.class_label, te.prob_ad)
        od = os.path.join(OUT, f"{name}_suvr", f"split{s:02d}")
        os.makedirs(od, exist_ok=True)
        pd.concat(parts)[KEEP].to_csv(os.path.join(od, "predictions.csv"), index=False)
        json.dump(info, open(os.path.join(od, "summary.json"), "w"), indent=1, default=float)
    S = pd.DataFrame([json.load(open(os.path.join(OUT, f"{name}_suvr", f"split{s:02d}", "summary.json")))
                      for s in range(25)])
    print(name, {t: f"{S[f'test_{t}_auroc'].mean():.3f}±{S[f'test_{t}_auroc'].std():.3f}" for t in ["FDG", "AV45"]},
          "| C:", S.filter(like="C_").mode().iloc[0].to_dict() if name == "regional_lr" else "")
