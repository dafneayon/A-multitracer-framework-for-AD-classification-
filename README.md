# A Multi-tracer Deep Learning Framework for Alzheimer's Disease Classification Using ¹⁸F-FDG and Amyloid (¹⁸F-Florbetapir) PET

Code for the revised version of the manuscript by Dafne G. Ayon, Sara E. Early and Nils D. Forkert
(Journal of Medical Imaging, JMI-260582, under revision).

**Revision.** The submitted version proposed a network conditioned on a tracer embedding. In the
revision, the proposed model is a **pooled SFCN** trained on FDG and florbetapir PET **without any
tracer input**. Tracer-conditioned networks (late fusion, i.e. the submitted model; feature fusion;
FiLM) are evaluated as ablations, together with single-tracer SFCNs and logistic-regression
baselines on global and regional SUVR. The code of the submitted version is available under the
git tag [`v1-submitted`](../../tree/v1-submitted).

## Contents

```
cohort/       participant/scan selection, DICOM organisation and checks, image ID lists
pipeline/     PET preprocessing (ANTsPy): late-frame averaging, registration, SUVR, mask, smoothing
training/     cross-validation splits, network training, statistical analysis, pre-registered plan
baselines/    regional SUVR extraction and logistic-regression baselines
explain/      Integrated Gradients, tracer probe and tracer-swap analyses
figures/      scripts that produce the manuscript figures from the results
templates/    description of the templates and atlases required (images not included)
```

## Data

PET data were obtained from the Alzheimer's Disease Neuroimaging Initiative (ADNI,
adni.loni.usc.edu) and cannot be redistributed. Researchers can apply for access at
https://adni.loni.usc.edu/data-samples/access-data/. This repository contains no images and no
ADNI clinical data; it contains only identifiers and derived assignments needed to reproduce the cohort:

| File | Content |
|---|---|
| `cohort/imageIDs_FDG_noprefix.txt`, `cohort/imageIDs_AV45_noprefix.txt` | ADNI Image IDs (without the "I" prefix) of the 471 FDG and 387 florbetapir scans, for download from the IDA (Type = Original) |
| `cohort/cohort_scans.csv` | One row per scan: image ID, participant ID, tracer, diagnostic group (ADNI baseline), acquisition year and period, manufacturer and scanner model |
| `training/splits_v2.csv` | 5 × 5 repeated participant-level cross-validation (25 splits): partition (train/val/test) of every participant |
| `training/splits_lc*.csv`, `training/splits_lomo.csv` | Splits of the learning-curve and leave-one-manufacturer-out experiments |
| `cohort/ACQUISITION.md` | Acquisition parameters (activity, frames, voxel size, reconstruction) summarised by tracer and manufacturer |
| `training/PREREGISTRATION.md` | Pre-registered statistical analysis plan (English translation) |
| `training/preregistration_original/PREREGISTRO_ANALISIS.md` | Frozen original of the plan as it was fixed on 2026-12-02 (written in Spanish; kept unchanged so that its hash can be verified); SHA-256 `e35d4c9b067c247f62bd957eeda56450e384909ad090cc2e18fc5d94f64b4a07` |

Cohort: 858 scans from 601 participants (216 AD, 385 CN); FDG 211 AD / 260 CN, florbetapir
115 AD / 272 CN; 257 participants with both tracers.

## Setup

```bash
pip install -r requirements.txt          # plus dcm2niix
export DATA_ROOT=/path/to/working/folder # default: ~/data_v2
```

`DATA_ROOT` must have the same layout as this repository (`cohort/`, `pipeline/`, `training/`, ...)
plus `raw/` (DICOM downloaded from IDA), `templates/` (see `templates/README.md`) and the
outputs created by the scripts (`dicom/`, `processed/`, `training/runs/`, ...). The SLURM files are examples for our cluster;
adjust partitions and activate your environment where indicated. The cohort scripts read the private master
list `cohort/scans_master_v2.csv` (not distributed, because it contains ADNI acquisition dates and visits), with
columns `subject, dx, tracer, image_id, acq_date, visit, source, note, manufacturer, model, year`.

## Workflow

1. **Cohort and download.** Download the image IDs from the IDA, then organise and verify:
   `cohort/organize_dicom.py`, `cohort/verify_download.py`, `cohort/verify_metadata.py`.
   `cohort/clinical_adnimerge.py`, `cohort/demographics_dicom.py` and `cohort/acquisition_dicom.py`
   build the descriptive tables (Table 1) from ADNI files you download yourself (ADNIMERGE, DICOM
   headers); they also need the scan acquisition dates from the IDA metadata.
2. **Preprocessing** (`pipeline/`, see `PREPROCESSING.md`): `run_all.sh` / `preprocess_array.slurm`
   runs `preprocess_pet.py` for every scan: DICOM → NIfTI (dcm2niix), rigid frame realignment and
   mean of the late frames (FDG 30–60 min, florbetapir 50–70 min), rigid + affine + SyN registration
   to the MNI152 PET template (same template for both tracers), SUVR (pons for FDG, whole
   cerebellum for florbetapir; GAAIN VOIs), brain mask, 6 mm FWHM Gaussian smoothing.
   `paired_consistency*.py`, `registration_bias.py` and `build_av45_template.py` reproduce the
   registration-bias checks and the rejected study-specific florbetapir template.
3. **Cohort table:** `python cohort/build_df_both.py` writes `training/df_both_v2.csv`.
4. **Training** (`training/train_v2.py`): models `pooled`, `fdg`, `amy`, `late_fusion`,
   `feature_fusion`, `film`; identical hyperparameters (Adam, lr 1e-4, weight decay 5e-4,
   batch 6 with 3 FDG + 3 florbetapir scans for joint models, max 200 epochs, early stopping with
   patience 8, seed 1000 + split). Input: SUVR / 2.5 clipped to [0, 1], resampled to 128³
   (`--intensity scaleintensity` reproduces the per-scan min–max scaling of the submitted version).
   `train_v2_all.slurm` runs the 25 splits of all models; `train_extra.slurm` and
   `train_lc_steps.slurm` run the leave-one-manufacturer-out and learning-curve experiments.
5. **Statistics** (`training/analysis_v2.py`): pre-registered non-inferiority analysis
   (margin −0.05 AUROC, participant-level bootstrap with 2000 replicates, DeLong, McNemar,
   Nadeau–Bengio corrected t-test). Exploratory analyses: `analysis_extra.py` (learning curves,
   manufacturers, intensity scaling, combining tracers), `analysis_clinical.py` (label
   discordance, amyloid status), `analysis_short.py` (acquisition period), `analysis_errors.py`
   (calibration, operating points, error analysis).
6. **Baselines** (`baselines/`): `build_atlas.py`, `extract_regional.py`, `baselines.py`,
   `analysis_baselines.py`.
7. **Explainability** (`explain/`): Integrated Gradients for the pooled and single-tracer models
   (`explain_pooled.py`, `explain_specialists.py`, `explain_compare.py`, `explain_summary.py`),
   linear tracer probe (`probe_tracer.py`) and tracer-swap test (`tracer_swap.py`).
8. **Figures** (`figures/`): one script per manuscript figure.

## License

MIT (see `LICENSE`).

## Citation

If you use this code, please cite the article once published.
