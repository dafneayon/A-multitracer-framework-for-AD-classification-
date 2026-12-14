"""
Summarizes the FDG–AV45 consistency (pairs from the same visit):
  - pass 1 (PET template) vs pass 2 (AV45 template): paired Wilcoxon test
  - AD vs CN and A+ vs A− in each pass: Mann–Whitney test + rank-biserial correlation
Output: qc/paired_consistency_summary.csv
"""
import glob
import json
import os

import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
d = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(BASE, "qc", "paired_consistency", "*.json"))])
amy = {}
for f in glob.glob(os.path.join(BASE, "processed", "AV45", "*", "*", "preproc_log.json")):
    j = json.load(open(f))
    amy[j["subject"]] = "A+" if j.get("amyloid_positive") else "A-"
d["amy"] = d.subject.map(amy)
print(f"Pairs analysed: {len(d)} ({d.dx.value_counts().to_dict()}, {d.amy.value_counts().to_dict()})\n")

rows = []
for m in ["disc_mean_mm", "disc_p95_mm"]:
    a, b = d[f"{m}_pass1"], d[f"{m}_pass2"]
    p = wilcoxon(a, b).pvalue
    rows.append(dict(test_name="pass1 vs pass2 (all)", metric=m, median_1=round(a.median(), 2),
                     median_2=round(b.median(), 2), effect=round(float((b < a).mean()), 2), p=p,
                     note="effect = fraction of participants that improve"))
    for tag in ["pass1", "pass2"]:
        for col, (g1, g2) in [("dx", ("AD", "CN")), ("amy", ("A+", "A-"))]:
            x = d.loc[d[col] == g1, f"{m}_{tag}"]
            y = d.loc[d[col] == g2, f"{m}_{tag}"]
            u, p = mannwhitneyu(x, y)
            rows.append(dict(test_name=f"{tag}: {g1} vs {g2}", metric=m, median_1=round(x.median(), 2),
                             median_2=round(y.median(), 2), effect=round(1 - 2 * u / (len(x) * len(y)), 3), p=p,
                             note="effect = rank-biserial correlation"))
res = pd.DataFrame(rows)
res["p"] = res.p.map(lambda v: f"{v:.2g}")
res.to_csv(os.path.join(BASE, "qc", "paired_consistency_summary.csv"), index=False)
print(res.to_string(index=False))
