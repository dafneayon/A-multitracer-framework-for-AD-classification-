"""
Particiones a nivel de SCAN para los experimentos adicionales (no forman parte del pre-registro; exploratorios).

1) Fabricante, dejando uno fuera (R1-7b, R2-1) -> splits_lomo.csv
   Test = todos los scans del fabricante excluido (GE, Siemens [incluye Siemens/CTI] o Philips).
   Entrenamiento/validación = scans de los demás fabricantes, de sujetos sin ningún scan del excluido (sin fuga de
   sujetos). Validación = 15 % de esos sujetos, estratificada por dx. 3 semillas por fabricante -> 9 splits.

2) Curva de aprendizaje (R1-4b) -> splits_lc.csv
   Sobre la repetición 0 de splits_v2 (5 folds). Se reduce el ENTRENAMIENTO de un trazador T al 10, 25 o 50 % de
   sus sujetos (estratificado por dx, subconjuntos anidados: 10 ⊂ 25 ⊂ 50); el otro trazador queda completo.
   Validación y test sin cambios. Se compara el especialista de T (fdg o amy) con pooled -> 6 configs × 5 folds.

Columnas: split_id, config, image_id, partition, repeat, fold. Los scans que no aparecen no se usan.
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

# ---------------------------------------------------------------- 2) curva de aprendizaje
rows, sid = [], 0
for tracer in ["FDG", "AV45"]:
    for frac in [0.10, 0.25, 0.50]:
        for fold in range(5):
            sp = sv2[sv2.split_id == fold]  # repetición 0
            d = df.merge(sp[["subject_id", "partition", "repeat", "fold"]], on="subject_id")
            tr_T = d[(d.partition == "train") & (d.tracer == tracer)]
            subj = tr_T.groupby("subject_id").dx.first()
            keep = set()
            for dx, g in subj.groupby(subj):
                ids = np.random.default_rng(500 + fold).permutation(np.sort(g.index.values))  # misma permutación
                keep |= set(ids[: max(2, int(round(frac * len(ids))))])                 # -> anidados
            drop = (d.partition == "train") & (d.tracer == tracer) & ~d.subject_id.isin(keep)
            dd = d[~drop]
            rows += [(sid, f"{tracer}_{int(frac * 100):02d}", r.image_id, r.partition, r.repeat, r.fold)
                     for r in dd.itertuples()]
            sid += 1
lc = pd.DataFrame(rows, columns=["split_id", "config", "image_id", "partition", "repeat", "fold"])
lc.to_csv(os.path.join(B, "splits_lc.csv"), index=False)

# ---------------------------------------------------------------- resumen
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
