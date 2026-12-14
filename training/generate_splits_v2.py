"""
Splits compartidos por TODOS los modelos (respuesta a R1-2b): validación cruzada estratificada repetida
a nivel de sujeto, 5 repeticiones × 5 folds = 25 splits.

- Unidad: sujeto (sus scans FDG y AV45 siempre caen en la misma partición).
- Estratos: diagnóstico × perfil de trazador (fdg_only, amy_only, both).
- En cada split: test = 1 fold (20 % de los sujetos); del resto, validación = 15 % del total de sujetos
  (estratificada igual), para early stopping y selección de umbral; entrenamiento = resto (~65 %).
- Cada sujeto aparece exactamente una vez en test por repetición → predicciones out-of-fold completas.
- Los modelos de un solo trazador usan las filas de su trazador con la MISMA asignación de sujetos, de modo
  que todos los modelos se evalúan en los mismos sujetos (comparaciones pareadas, DeLong, McNemar).

Salida: training/splits_v2.csv (split_id, repeat, fold, subject_id, partition) y resumen de balance.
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

# comprobaciones
assert sp.groupby(["split_id", "subject_id"]).size().max() == 1, "sujeto repetido dentro de un split"
tests = sp[sp.partition == "test"].groupby(["repeat", "subject_id"]).size()
assert (tests == 1).all() and tests.groupby("repeat").size().eq(len(subj)).all(), "test no cubre a todos"

# balance por partición (en scans)
x = sp.merge(df, on="subject_id")
bal = x.groupby(["partition", "tracer", "dx"]).size().unstack("dx").groupby(["partition", "tracer"]).sum()
bal = (bal / N_REPEATS / N_FOLDS).round(1)
print(f"{sp.split_id.nunique()} splits | {len(subj)} sujetos | scans medios por split:\n{bal}")
per = x[x.partition == "test"].groupby(["tracer", "periodo", "dx"]).size().unstack("dx") / N_REPEATS / N_FOLDS
print("\nTest medio por periodo:\n", per.round(1))
