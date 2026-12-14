"""
Fig. 1 — Examples of preprocessed SUVR images (coronal, sagittal, axial) per tracer and diagnosis.
Fixes: panel labels (c) and (d) visible (minor comment 6), and shows the common pipeline (mask → smoothing) for both
tracers (R1-7d). Cases chosen objectively: an amyloid-positive AD participant and an amyloid-negative CN participant
with FDG and florbetapir from the same visit, closest to the median of their group in the meta-ROI SUVR (FDG) and the
cortical SUVR (florbetapir), both correctly classified by the pooled model.
"""
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd

import estilo as E

B = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
E.setup()
df = pd.read_csv(os.path.join(B, "training/df_both_v2.csv"))
pairs = pd.read_csv(os.path.join(B, "cohort/pares_misma_visita.csv"))
rs = pd.read_csv(os.path.join(B, "baselines/regional_suvr.csv")) if os.path.exists(os.path.join(B, "baselines/regional_suvr.csv")) else None
err = pd.read_csv(os.path.join(B, "training/analysis/suvr/errores/errores_por_scan_pooled.csv"))
ok = set(err.image_id[err.tasa_error == 0])
meta = rs.set_index("image_id")
mcol = [c for c in meta.columns if "meta" in c.lower()]
amy = df.set_index("image_id").ctx_suvr


def pick(dx, apos):
    q = pairs[pairs.dx == dx].merge(df[["image_id", "amyloid_positive_sujeto"]], left_on="image_id_av45", right_on="image_id")
    q = q[(q.amyloid_positive_sujeto == apos) & q.image_id_fdg.isin(ok) & q.image_id_av45.isin(ok) & (q.dias <= 30)]
    f = meta.loc[q.image_id_fdg, mcol[0]].values if mcol else np.zeros(len(q))
    a = amy.loc[q.image_id_av45].values
    allf = meta.loc[df.image_id[(df.dx == dx) & (df.tracer == "FDG")], mcol[0]] if mcol else pd.Series([0])
    alla = amy.loc[df.image_id[(df.dx == dx) & (df.tracer == "AV45")]]
    z = np.abs((f - allf.median()) / allf.std()) + np.abs((a - alla.median()) / alla.std())
    r = q.iloc[int(np.argmin(z))]
    return r.image_id_fdg, r.image_id_av45, r.subject


cn = pick("CN", False)
ad = pick("AD", True)
print("CN:", cn, "AD:", ad)
path = df.set_index("image_id").Filepath

img0 = nib.load(path[cn[0]])
aff = img0.affine
inv = np.linalg.inv(aff)
X, Y, Z = 0, -18, 14   # MNI mm (sagittal: midline rather than slightly paramedian; coronal posterior; axial)
i, j, k = np.round(inv @ [X, Y, Z, 1])[:3].astype(int)


mask = img0.get_fdata() > 0.05
nz = np.argwhere(mask)
lo, hi = np.maximum(nz.min(0) - 3, 0), np.minimum(nz.max(0) + 4, mask.shape)


def views(p):
    v = nib.load(p).get_fdata()
    v = v[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    jj, ii, kk = j - lo[1], i - lo[0], k - lo[2]
    return [np.rot90(v[:, jj, :]), np.rot90(v[ii, :, :]), np.rot90(v[:, :, kk])]


rows = [("a", "FDG", "CN", cn[0]), ("b", "FDG", "AD", ad[0]), ("c", "Florbetapir", "CN", cn[1]),
        ("d", "Florbetapir", "AD", ad[1])]
sx, sy, sz = hi - lo
fig = plt.figure(figsize=(E.W2, 3.0))
wr = [0.30 * sx, sx, sy, sx, 0.12 * sx, 0.30 * sx, sx, sy, sx]
gs = fig.add_gridspec(5, 9, width_ratios=wr, height_ratios=[0.42 * sz, sz, sz, 0.10 * sz, 0.08 * sz], hspace=0.05, wspace=0.03)
vmin, vmax = 0, 2.5
for c0, tr in [(1, "FDG"), (6, "Florbetapir")]:
    ax = fig.add_subplot(gs[0, c0:c0 + 3]); ax.axis("off")
    ax.text(0.5, 0.80, tr, ha="center", va="bottom", fontsize=9, fontweight="bold", transform=ax.transAxes)
for n, (lab, tr, dx, iid) in enumerate(rows):
    r, c0 = 1 + n % 2, 1 if n < 2 else 6
    axl = fig.add_subplot(gs[r, c0 - 1]); axl.axis("off")
    axl.text(0.95, 0.5, f"({lab})\n{dx}", ha="right", va="center", fontsize=8.5, fontweight="bold",
             transform=axl.transAxes)
    for m, v in enumerate(views(path[iid])):
        ax = fig.add_subplot(gs[r, c0 + m])
        im = ax.imshow(v, cmap="jet", vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
        ax.set_xticks([]); ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_visible(False)
        if r == 1:
            ax.set_title(["Coronal", "Sagittal", "Axial"][m] + f"\n{['y', 'x', 'z'][m]} = {[Y, X, Z][m]} mm", fontsize=7,
                         pad=2)
        if m in (0, 2):
            ax.text(0.04, 0.03, "L", color="white", fontsize=6.5, transform=ax.transAxes)
            ax.text(0.96, 0.03, "R", color="white", fontsize=6.5, transform=ax.transAxes, ha="right")
cax = fig.add_subplot(gs[4, 2:8])
cb = fig.colorbar(im, cax=cax, orientation="horizontal")
cb.set_label("SUVR (reference: pons for FDG, whole cerebellum for florbetapir)", fontsize=7.5, labelpad=2)
cb.outline.set_linewidth(0.5)
cax.tick_params(labelsize=7)
E.save(fig, "Fig1_ejemplos_SUVR")
open(os.path.join(E.OUT, "Fig1_casos.txt"), "w").write(f"CN {cn}\nAD {ad}\ncoordenadas MNI x={X} y={Y} z={Z}\n")
