"""
Builds the study-specific AV45 template, balanced by amyloid status (not by diagnosis).

Input: outputs of AV45 pass 1 (registered to MNI152_PET_1mm) in processed_av45_pass1/.
  1. Amyloid status from cortical SUVR (GAAIN/Centiloid cortical VOI, whole-cerebellum reference) >= 1.11
  2. Excludes registrations with low QC (fraction of signal in the brain < 5th percentile)
  3. Takes the same number of positive and negative scans (at random, seed 42)
  4. Averages their SUVR images (without mask or smoothing) and symmetrizes them about x = 0 mm
  5. Saves templates/AV45_template_v2.nii.gz (same grid and space as MNI152_PET_1mm)
Usage: python build_av45_template.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd
import nibabel as nib

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
P1 = os.path.join(BASE, "processed", "AV45")  # AV45 registered to the PET template (final version)
OUT_T = os.path.join(BASE, "experimentos", "AV45_template_v2.nii.gz")
SEED = 42

logs = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(P1, "*", "*", "preproc_log.json"))])
if logs.empty:
    raise SystemExit("No hay salidas de la pasada 1")
logs["path"] = [os.path.join(P1, s, i, "pet_mni_suvr.nii.gz") for s, i in zip(logs.subject, logs.image_id)]
thr = logs.qc_frac_signal_in_brain.quantile(0.05)
ok = logs[logs.qc_frac_signal_in_brain >= thr]
pos, neg = ok[ok.amyloid_positive], ok[~ok.amyloid_positive]
n = min(len(pos), len(neg))
sel = pd.concat([pos.sample(n, random_state=SEED), neg.sample(n, random_state=SEED)])

ref = nib.load(sel.path.iloc[0])
acc = np.zeros(ref.shape, np.float64)
for p in sel.path:
    acc += nib.load(p).get_fdata()
mean = acc / len(sel)

# symmetrize about x = 0 mm: index i <-> index j with x_j = -x_i
x0, dx = ref.affine[0, 3], ref.affine[0, 0]
i = np.arange(ref.shape[0])
j = np.round((-(x0 + i * dx) - x0) / dx).astype(int)
valid = (j >= 0) & (j < ref.shape[0])
sym = mean.copy()
sym[i[valid]] = 0.5 * (mean[i[valid]] + mean[j[valid]])
nib.save(nib.Nifti1Image(sym.astype(np.float32), ref.affine), OUT_T)

sel[["subject", "image_id", "dx", "ctx_suvr", "amyloid_positive"]].to_csv(
    os.path.join(BASE, "experimentos", "AV45_template_v2_composicion.csv"), index=False)
print(f"Pasada 1: {len(logs)} AV45 | QC >= p5 ({thr:.3f}): {len(ok)} | positivos {len(pos)}, negativos {len(neg)}")
print(f"Plantilla con {n} positivos + {n} negativos -> {OUT_T}")
print("Composición por diagnóstico:\n", pd.crosstab(sel.dx, sel.amyloid_positive.map({True: "A+", False: "A-"})))
print("Estatus amiloide vs diagnóstico (todos los de la pasada 1):\n",
      pd.crosstab(logs.dx, logs.amyloid_positive.map({True: "A+", False: "A-"})))

# visual QC
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
brain = nib.load(os.path.join(BASE, "templates", "brain_mask_recuperada_de_FDG.nii.gz")).get_fdata() > 0
c = [int(v) for v in np.array(np.nonzero(brain)).mean(1)]
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, sl in zip(ax, [sym[c[0]], sym[:, c[1]], sym[:, :, c[2]]]):
    a.imshow(sl.T, origin="lower", cmap="gray")
    a.axis("off")
fig.suptitle(f"Plantilla AV45 v2: {n} A+ + {n} A- (simetrizada)")
plt.savefig(os.path.join(BASE, "qc", "AV45_template_v2.png"), dpi=80)
