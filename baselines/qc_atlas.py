import os, nibabel as nib, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
T=os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "templates"); t=nib.load(f"{T}/MNI152_PET_1mm.nii").get_fdata()
a=nib.load(f"{T}/atlas/atlas_HO_110.nii.gz").get_fdata(); m=nib.load(f"{T}/atlas/metaroi_FDG_landau_aprox.nii.gz").get_fdata()
cm=plt.get_cmap("tab20"); fig,ax=plt.subplots(2,4,figsize=(16,8))
for k,z in enumerate([45,70,95,120]):
    for r,(ov,ttl) in enumerate([(a,"Atlas HO 110"),(m,"meta-ROI FDG")]):
        x=ax[r,k]; x.imshow(np.rot90(t[:,:,z]),cmap="gray"); o=np.ma.masked_equal(np.rot90(ov[:,:,z]),0)
        x.imshow(o%20 if r==0 else o,cmap=cm if r==0 else "autumn",alpha=.5,interpolation="nearest"); x.set_title(f"{ttl} z={z}"); x.axis("off")
plt.tight_layout(); os.makedirs(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "qc"),exist_ok=True); plt.savefig(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "qc/atlas_HO_metaroi.png"),dpi=80)
