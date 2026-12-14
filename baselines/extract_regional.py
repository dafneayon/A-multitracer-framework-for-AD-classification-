"""SUVR media por región (atlas HO de 110 regiones) y en la meta-ROI de FDG, sobre pet_mni_suvr.nii.gz
(SUVR en MNI, sin suavizar ni enmascarar; referencia: pons en FDG, cerebelo completo en AV45)."""
import os, numpy as np, pandas as pd, nibabel as nib
from joblib import Parallel, delayed
T = os.path.expanduser("~/data_v2/templates/atlas")
lab = nib.load(f"{T}/atlas_HO_110.nii.gz").get_fdata().astype(int).ravel()
meta = nib.load(f"{T}/metaroi_FDG_landau_aprox.nii.gz").get_fdata().ravel() > 0
reg = pd.read_csv(f"{T}/atlas_regions.csv")
cnt = np.bincount(lab, minlength=lab.max() + 1)

def one(r):
    f = r.Filepath.replace("pet_mni_suvr_brain_smooth.nii.gz", "pet_mni_suvr.nii.gz")
    v = np.asarray(nib.load(f).dataobj, dtype=np.float32).ravel()
    s = np.bincount(lab, weights=v, minlength=lab.max() + 1) / np.maximum(cnt, 1)
    d = {"image_id": r.image_id, "metaroi_suvr": float(v[meta].mean())}
    d.update({f"r{l:03d}": float(s[l]) for l in reg.label})
    return d

df = pd.read_csv(os.path.expanduser("~/data_v2/training/df_both_v2.csv"))
out = Parallel(n_jobs=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))(delayed(one)(r) for r in df.itertuples())
pd.DataFrame(out).to_csv("regional_suvr.csv", index=False)
print("listo", len(out))
