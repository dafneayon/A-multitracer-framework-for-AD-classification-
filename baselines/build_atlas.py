"""
Regional atlas for the baselines (R1-4a) and the explainability analysis (R1-5), on the PET template grid (200×215×180).
- Harvard–Oxford cortical (maxprob thr25, 1 mm, split by hemisphere): 96 regions.
- Harvard–Oxford subcortical: 14 grey-matter regions (thalamus, caudate, putamen, pallidum, hippocampus, amygdala,
  accumbens, ×2). White matter, whole cortex, ventricles and brainstem are excluded.
- FDG meta-ROI approximating Landau et al. (2011): angular gyrus, posterior cingulate and inferior temporal gyrus
  (posterior division and temporooccipital part), bilateral, built from Harvard–Oxford regions.
Everything is resampled with nearest-neighbour interpolation and restricted to the brain mask used in preprocessing.
"""
import os
import nibabel as nib
import numpy as np
import pandas as pd
from nilearn import datasets, image

T = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "templates")
OUT = os.path.join(T, "atlas")
tpl = nib.load(os.path.join(T, "MNI152_PET_1mm.nii"))
mask = nib.load(os.path.join(T, "brain_mask_recovered_from_FDG.nii.gz")).get_fdata() > 0

cort = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-1mm", data_dir=OUT, symmetric_split=True)
sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=OUT)
rs = lambda m: np.rint(image.resample_to_img(m, tpl, interpolation="nearest", force_resample=True,
                                             copy_header=True).get_fdata()).astype(int)
C, S = rs(cort.maps), rs(sub.maps)

lab = np.zeros(C.shape, np.int16)
rows = []
for i, name in enumerate(cort.labels[1:], start=1):
    lab[C == i] = i
    rows.append((i, name, "cortical"))
keep = [n for n in sub.labels[1:] if not any(k in n for k in ("White Matter", "Cerebral Cortex", "Ventricle", "Brain-Stem"))]
nxt = len(cort.labels)
for name in keep:
    j = sub.labels.index(name)
    sel = (S == j) & (lab == 0)
    lab[sel] = nxt
    rows.append((nxt, name, "subcortical"))
    nxt += 1
lab[~mask] = 0
regions = pd.DataFrame(rows, columns=["label", "region", "type"])
regions["n_vox"] = [int((lab == l).sum()) for l in regions.label]
regions.to_csv(os.path.join(OUT, "atlas_regions.csv"), index=False)
nib.save(nib.Nifti1Image(lab, tpl.affine), os.path.join(OUT, "atlas_HO_110.nii.gz"))

meta_names = ["Angular Gyrus", "Cingulate Gyrus, posterior division", "Inferior Temporal Gyrus, posterior division",
              "Inferior Temporal Gyrus, temporooccipital part"]
meta_lab = regions[regions.region.str.replace("Left ", "").str.replace("Right ", "").isin(meta_names)].label
meta = np.isin(lab, meta_lab.values).astype(np.uint8)
nib.save(nib.Nifti1Image(meta, tpl.affine), os.path.join(OUT, "metaroi_FDG_landau_aprox.nii.gz"))
print(regions.groupby("type").size().to_dict(), "| empty regions:", (regions.n_vox == 0).sum(),
      "| meta-ROI:", list(regions[regions.label.isin(meta_lab)].region), int(meta.sum()), "voxels")
