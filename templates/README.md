# Templates and atlases (not included)

Image files are not distributed in this repository. The pipeline expects the following
files in `$DATA_ROOT/templates/`:

| File | Content | Source |
|---|---|---|
| `MNI152_PET_1mm.nii` | PET template in MNI space (200 × 215 × 180, 1 mm) used for both tracers | MNI152 PET template distributed with SPM |
| `voi_cortex_centiloid.nii.gz`, `ref_wholecerebellum_AV45.nii.gz`, `ref_pons_FDG.nii.gz` | Centiloid cortical VOI and reference regions | GAAIN Centiloid standard VOIs (https://www.gaain.org/centiloid-project), resampled to the template grid |
| `brain_mask_recovered_from_FDG.nii.gz` | Binary brain mask in template space | Recovered from the brain mask applied to the FDG images of the submitted version |
| `roi_wm_centrum_semiovale.nii.gz` | White-matter ROI used only for QC | Derived from the template |
| `atlas/atlas_HO_110.nii.gz` | Harvard–Oxford cortical and subcortical atlas, 110 regions (`atlas/atlas_regions.csv`) | FSL; built with `baselines/build_atlas.py` |
| `atlas/metaroi_FDG_landau_aprox.nii.gz` | Approximate FDG meta-ROI (angular, posterior cingulate, inferior temporal) | Built with `baselines/build_atlas.py` |
