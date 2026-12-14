# PET preprocessing pipeline v2 (revision of JMI-260582)

Script: `preprocess_pet.py` (parameters in the `PARAMS` dictionary). This pipeline replaces the original one,
whose parameters were not preserved; **all scans (original cohort and new ones) are reprocessed with it**,
so that no processing difference is aligned with the diagnosis.

## Inputs
| Resource | File | Source |
|---|---|---|
| Template | `templates/MNI152_PET_1mm.nii` | Same as in the original pipeline. 200×215×180, 1 mm, origin (−91, −127, −73) |
| Brain mask | `templates/brain_mask_recovered_from_FDG.nii.gz` | Recovered from the support (identical in all participants) of the FDG volumes of the original pipeline; 1 886 539 voxels |
| FDG reference | `templates/ref_pons_FDG.nii.gz` | GAAIN Centiloid `voi_Pons_1mm.nii` (Klunk et al., Alzheimer's & Dementia 2015), resampled by nearest neighbour to the template grid |
| AV45 reference | `templates/ref_wholecerebellum_AV45.nii.gz` | GAAIN Centiloid `voi_WhlCbl_1mm.nii`, as above |
| Images | `dicom/<TRACER>/<SUBJECT>/<IMAGE_ID>/` | IDA, type *Original*, DICOM; selected in `cohort/scans_master_v2.csv` |

QC of the VOI locations on the template: `qc/templates_vois.png`
(pons centre at (−0.6, −28.3, −34.4) mm; cerebellum centre at (−0.9, −61.0, −35.5) mm).

## Steps and parameters
| # | Step | Parameters |
|---|---|---|
| 1 | DICOM → NIfTI | `dcm2niix -z y -b y` (JSON with `FrameDuration`). If several NIfTI files are produced, the largest one is used |
| 2 | Time window | The last **30 min** (FDG, 30–60 min p.i.) or **20 min** (AV45, 50–70 min p.i.) of the acquisition are averaged, summing `FrameDuration` from the last frame. Static acquisitions (1 frame) are used as they are. *Early* series (AV45 perfusion frames) were excluded when selecting images |
| 3 | Motion correction | **Rigid** registration (ANTs, Mattes MI metric) of each frame to the mean of the selected frames; the corrected frames are averaged. The maximum translation (mm) is logged |
| 4 | Spatial normalization | Direct PET→template registration with ANTsPy: **center-of-mass** initialization, then **rigid + affine** (Mattes MI; iterations 2100/1200/1200/10; shrink factors 6/4/2/1; sigmas 3/2/1/0 vox) and **SyN** (Mattes MI; iterations 40/20/0; gradient step 0.2; flow σ 3; total σ 0). Linear resampling to 1 mm. Random seed 42, 4 ITK threads |
| 5 | SUVR | Voxel / mean in the reference VOI ∩ brain mask, in template space (pons for FDG; whole cerebellum for AV45) |
| 6 | Mask and smoothing | **First** the brain mask (template space), **then** a 3D isotropic Gaussian filter of **6 mm FWHM** (σ = 2.548 mm). Same order for both tracers |
| 7 | QC | **Fraction of the head signal inside the brain mask** (valid for both tracers); correlation with the template (informative only for FDG: the template has FDG-like contrast, and for amyloid-negative AV45 it is negative by design); median SUVR; fraction of the brain outside the field of view; PNG montage in `qc/preproc/` |

## Validation against the original pipeline
Same scan (FDG, 002_S_0295, I239487) processed with both pipelines:
voxel-wise correlation **r = 0.981**; left–right asymmetry pattern r = 0.986 (correct orientation);
mean SUVR 1.26 (v2) vs. 1.34 (original), a difference attributable to the GAAIN pons VOI.
Test on the cluster: ~2 min and ~2 GB of RAM per scan (4 CPUs).

## Choice of template for AV45 (v2.2, response to R1-7a)
**Decision: FDG and AV45 are registered to the same PET template (`MNI152_PET_1mm`).** A study-specific
florbetapir template was evaluated as an alternative and rejected because it introduced diagnosis-dependent error.

Motivation for the test: the PET template has FDG-like contrast; florbetapir contrast is almost inverted in
amyloid-negative scans and similar in amyloid-positive scans, which could produce status-dependent errors.

Procedure:
1. All AV45 scans registered to `MNI152_PET_1mm` (final version, `processed/AV45/`).
2. **Amyloid status**: cortical SUVR (GAAIN cortical VOI `voi_ctx`, whole-cerebellum reference) ≥ **1.11** = A+
   (AD 100 A+/15 A−; CN 68 A+/204 A−).
3. **Alternative AV45 template** (`build_av45_template.py`): average of 167 A+ and 167 A− scans (QC ≥ p5),
   symmetrized → `experiments/AV45_template_v2.nii.gz`. All AV45 scans registered to it
   (`--av45_template_study`) → `experiments/processed_AV45_template_AV45/`.
4. **FDG–AV45 consistency** (`paired_consistency.py`, `paired_consistency_summary.py`): in 242 participants with
   FDG and AV45 from the same visit (≤ 90 days; 98 AD, 144 CN; 125 A+, 117 A−), rigid intra-subject AV45→FDG
   alignment and, for ~29 000 brain points of the template (4 mm grid), the distance between their position
   according to the FDG registration and according to the AV45 registration → `qc/paired_consistency_summary.csv`.

Results (median of the per-participant mean discrepancy):

| AV45 template | All | AD vs CN | A+ vs A− |
|---|---|---|---|
| **PET (chosen)** | 4.34 mm | 4.35 vs 4.33 mm, p = 0.63, r_rb = −0.04 | 4.36 vs 4.32 mm, p = 0.18, r_rb = −0.10 |
| Study AV45 | 3.85 mm | 4.41 vs 3.48 mm, p = 2×10⁻¹⁸, r_rb = −0.66 | 4.26 vs 3.44 mm, p = 4×10⁻¹⁵, r_rb = −0.58 |

(95th percentile: PET 8.38 mm, AD vs CN 8.38 vs 8.36 mm, p = 0.44; A+ vs A− 8.65 vs 7.88 mm, p = 0.007,
r_rb = −0.20. Study AV45: 7.02 mm, AD vs CN 8.00 vs 6.36 mm, p = 3×10⁻¹⁷.)

In addition, with the AV45 template the mean cortical SUVR of the groups moved closer (AD 1.38→1.25; CN 0.97→1.19):
the SyN deformation towards an average template absorbed part of the pathological signal.
Conclusion: the AV45 template reduces the mean error but makes it dependent on diagnosis and amyloid status,
and it attenuates the biological contrast; the common PET template gives a similar registration error in AD and CN.

Per-image metrics (`registration_bias.py` → `qc/registration_bias.csv`: fraction of signal in the brain,
SyN |log det J|, motion) also differ between groups for FDG; they reflect biology (atrophy, motion,
uptake pattern) and are not used as evidence of registration error.

## Outputs (per scan)
`processed/<TRACER>/<SUBJECT>/<IMAGE_ID>/`
- `pet_mni.nii.gz`: static PET in template space (no SUVR)
- `pet_mni_suvr_brain_smooth.nii.gz`: **CNN input**
- `xfm_*`: ANTs transforms
- `pet_mni_suvr.nii.gz`: SUVR without mask or smoothing
- `preproc_log.json`: parameters, template used, frames, motion, manufacturer/model, cortical SUVR,
  amyloid status (AV45), |log det J| and QC metrics

## Differences from the original pipeline (for the response to R1-7)
| Aspect | Original (inferred from the volumes) | v2 |
|---|---|---|
| Mask/smoothing order | FDG: smoothing → mask (abrupt edge). AV45: mask → smoothing | Mask → smoothing for **both** |
| Mask space | Template (the text said "patient space") | Template (documented) |
| Reference regions | Not preserved | Standard GAAIN/Centiloid VOIs |
| AV45 frames | 5 scans used *Early* series | Late series only (50–70 min) |
| Registration parameters | Not preserved | Documented above, with a fixed seed |

## Proposed text for the Methods
> All PET images were reprocessed with a single, fully scripted pipeline (ANTsPy, version reported in the
> repository). DICOM images were converted with dcm2niix. For dynamic acquisitions, frames covering the
> last 30 min (FDG, 30–60 min post-injection) or 20 min (florbetapir, 50–70 min post-injection) were rigidly
> realigned to their mean (Mattes mutual information) and averaged. Static images were registered directly
> to a PET template in MNI space (200 × 215 × 180 voxels, 1 mm isotropic) using center-of-mass
> initialization followed by rigid, affine and symmetric normalization (SyN) transformations with Mattes
> mutual information; the same PET template was used for both tracers. To test for amyloid-status-dependent
> registration error, we compared, in 242 participants with FDG and florbetapir scans from the same visit,
> the positions assigned to the same template points by the FDG and the florbetapir registrations (after
> rigid intra-subject alignment). The median discrepancy was 4.3 mm and did not differ between AD and CN
> (p = 0.63) or between amyloid-positive and -negative participants (p = 0.18). A study-specific
> florbetapir template, built from equal numbers of amyloid-positive and -negative scans, was evaluated as an
> alternative and rejected because it made the discrepancy diagnosis-dependent (AD 4.4 vs CN 3.5 mm,
> p < 0.001) and attenuated cortical SUVR differences between groups.
> SUVR images were obtained by dividing each voxel by the mean uptake within the
> GAAIN Centiloid pons (FDG) or whole-cerebellum (florbetapir) volumes of interest. A binary brain mask in
> template space was then applied, followed by a 6 mm FWHM isotropic Gaussian kernel; the same order of
> operations was used for both tracers. Registration quality was checked visually and with image-based
> metrics.

## Open points at the time of writing
- QC threshold to exclude failed registrations (to be set after reviewing the distribution of `qc_corr_template`).
- Whether the CNN should keep applying `ScaleIntensity` (R1-8c) or use the SUVR directly.
