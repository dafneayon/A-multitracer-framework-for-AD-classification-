"""
SCAN-level partitions for the additional experiments (not part of the pre-registration; exploratory).

1) Leave-one-manufacturer-out (R1-7b, R2-1) -> splits_lomo.csv
   Test = all scans of the excluded manufacturer (GE, Siemens [includes Siemens/CTI] or Philips).
   Training/validation = scans of the other manufacturers, from participants without any scan of the excluded one
   (no participant leakage). Validation = 15% of those participants, stratified by dx. 3 seeds per manufacturer
   -> 9 splits.

2) Learning curve (R1-4b) -> splits_lc.csv
   On repetition 0 of splits_v2 (5 folds). The TRAINING set of one tracer T is reduced to 10, 25 or 50% of its
   participants (stratified by dx, nested subsets: 10 ⊂ 25 ⊂ 50); the other tracer is kept complete.
   Validation and test sets are unchanged. The single-tracer model of T (fdg or amy) is compared with the pooled
   model -> 6 configurations × 5 folds.

Columns: split_id, config, image_id, partition, repeat, fold. Scans that do not appear are not used.
"""
import os

import numpy as np
import pandas as pd

B = os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training")
df = pd.read_csv(os.path.join(B, "df_both_v2.csv"))
df["fab3"] = df.fabricante.replace({"Siemens/CTI": "Siemens"})
sv2 = pd.read_csv(os.path.join(B, "splits_v2.csv"))

# ---------------------------------------------------------------- 1) LOMO
rows, sid = [], 0
for fab in ["GE", "Siemens", "Philips"]:
    held_subj = set(df.loc[df.fab3 == fab, "subject_id"])
    test = df[df.fab3 == fab]
    pool = df[~df.subject_id.isin(held_subj)]
    subj = pool.groupby("subject_id").dx.first()
    for seed in range(3):
        rng = np.random.default_rng(100 + seed)
        val_subj = set()
        for dx, g in subj.groupby(subj):
            ids = g.index.values
            val_subj |= set(rng.choice(ids, int(round(0.15 * len(ids))), replace=False))
        part = np.where(pool.subject_id.isin(val_subj), "val", "train")
        for img, p in zip(pool.image_id, part):
            rows.append((sid, f"sin_{fab}_s{seed}", img, p, seed, 0))
        rows += [(sid, f"sin_{fab}_s{seed}", img, "test", seed, 0) for img in test.image_id]
        sid += 1
lomo = pd.DataFrame(rows, columns=["split_id", "config", "image_id", "partition", "repeat", "fold"])
lomo.to_csv(os.path.join(B, "splits_lomo.csv"), index=False)

# ---------------------------------------------------------------- 2) learning curve
rows, sid = [], 0
for tracer in ["FDG", "AV45"]:
    for frac in [0.10, 0.25, 0.50]:
        for fold in range(5):
            sp = sv2[sv2.split_id == fold]  # repetition 0
            d = df.merge(sp[["subject_id", "partition", "repeat", "fold"]], on="subject_id")
            tr_T = d[(d.partition == "train") & (d.tracer == tracer)]
            subj = tr_T.groupby("subject_id").dx.first()
            keep = set()
            for dx, g in subj.groupby(subj):
                ids = np.random.default_rng(500 + fold).permutation(np.sort(g.index.values))  # same permutation
                keep |= set(ids[: max(2, int(round(frac * len(ids))))])                 # -> nested
            drop = (d.partition == "train") & (d.tracer == tracer) & ~d.subject_id.isin(keep)
            dd = d[~drop]
            rows += [(sid, f"{tracer}_{int(frac * 100):02d}", r.image_id, r.partition, r.repeat, r.fold)
                     for r in dd.itertuples()]
            sid += 1
lc = pd.DataFrame(rows, columns=["split_id", "config", "image_id", "partition", "repeat", "fold"])
lc.to_csv(os.path.join(B, "splits_lc.csv"), index=False)

# ---------------------------------------------------------------- summary
m = lambda s: s.merge(df[["image_id", "tracer", "dx", "subject_id", "fab3"]], on="image_id")
L = m(lomo)
print("LOMO (semilla 0):")
print(L[L.repeat == 0].groupby(["config", "partition", "tracer"]).size().unstack([1, 2]).fillna(0).astype(int))
leak = L.groupby(["split_id", "subject_id"]).partition.nunique().gt(1).sum()
print("sujetos en más de una partición:", leak)
C = m(lc)
print("\nCurva de aprendizaje (fold 0), scans de entrenamiento:")
print(C[(C.fold == 0) & (C.partition == "train")].groupby(["config", "tracer"]).size().unstack())
print("val/test idénticos a splits_v2:",
      all(C[(C.split_id == s) & (C.partition != "train")].shape[0] == C[(C.split_id == s % 5) & (C.partition != "train")].shape[0]
          for s in C.split_id.unique()))
