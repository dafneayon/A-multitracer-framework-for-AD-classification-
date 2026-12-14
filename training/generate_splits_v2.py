"""
Splits shared by ALL models (response to R1-2b): repeated stratified cross-validation at the participant
level, 5 repetitions × 5 folds = 25 splits.

- Unit: participant (their FDG and AV45 scans always fall in the same partition).
- Strata: diagnosis × tracer profile (fdg_only, amy_only, both).
- In each split: test = 1 fold (20% of the participants); from the rest, validation = 15% of all participants
  (stratified in the same way), for early stopping and threshold selection; training = the rest (~65%).
- Each participant appears exactly once in the test set per repetition → complete out-of-fold predictions.
- The single-tracer models use the rows of their tracer with the SAME assignment of participants, so that all
  models are evaluated on the same participants (paired comparisons, DeLong, McNemar).

Output: training/splits_v2.csv (split_id, repeat, fold, subject_id, partition) and a balance summary.
"""
import os

import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

BASE = os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training")
N_REPEATS, N_FOLDS, VAL_FRAC_TOTAL, SEED = 5, 5, 0.15, 42

df = pd.read_csv(os.path.join(BASE, "df_both_v2.csv"))
subj = df.groupby("subject_id").agg(dx=("dx", "first"), perfil=("perfil_trazador", "first")).reset_index()
subj["estrato"] = subj.dx + "_" + subj.perfil

rows = []
for r in range(N_REPEATS):
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED + r)
    for f, (trval_idx, test_idx) in enumerate(skf.split(subj, subj.estrato)):
        trval = subj.iloc[trval_idx]
        val_size = VAL_FRAC_TOTAL / (1 - 1 / N_FOLDS)
        tr, va = train_test_split(trval, test_size=val_size, stratify=trval.estrato,
                                  random_state=SEED + 100 * r + f)
        sid = r * N_FOLDS + f
        for part, s in [("train", tr), ("val", va), ("test", subj.iloc[test_idx])]:
            rows += [dict(split_id=sid, repeat=r, fold=f, subject_id=x, partition=part) for x in s.subject_id]

sp = pd.DataFrame(rows)
sp.to_csv(os.path.join(BASE, "splits_v2.csv"), index=False)

# checks
assert sp.groupby(["split_id", "subject_id"]).size().max() == 1, "sujeto repetido dentro de un split"
tests = sp[sp.partition == "test"].groupby(["repeat", "subject_id"]).size()
assert (tests == 1).all() and tests.groupby("repeat").size().eq(len(subj)).all(), "test no cubre a todos"

# balance per partition (in scans)
x = sp.merge(df, on="subject_id")
bal = x.groupby(["partition", "tracer", "dx"]).size().unstack("dx").groupby(["partition", "tracer"]).sum()
bal = (bal / N_REPEATS / N_FOLDS).round(1)
print(f"{sp.split_id.nunique()} splits | {len(subj)} sujetos | scans medios por split:\n{bal}")
per = x[x.partition == "test"].groupby(["tracer", "periodo", "dx"]).size().unstack("dx") / N_REPEATS / N_FOLDS
print("\nTest medio por periodo:\n", per.round(1))
