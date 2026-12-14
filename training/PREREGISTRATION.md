# Pre-registration of the statistical analysis (revision of JMI-260582)

> **English translation.** The authoritative, frozen document is the original Spanish file
> `training/preregistration_original/PREREGISTRO_ANALISIS.md`, whose SHA-256 hash is
> `e35d4c9b067c247f62bd957eeda56450e384909ad090cc2e18fc5d94f64b4a07` (verify with `sha256sum`).
> The original was not edited after it was fixed; this translation was added later and has no other changes.

**Fixed on 2026-12-02**, after launching the training runs (job 51789599) and **before computing any
comparison between models**. At that time only one result existed: `late_fusion`, split 0 (the test of the
script), whose single-model metrics had already been seen. This document is not modified afterwards;
any additional analysis is reported as exploratory.

## Data
- 858 scans (471 FDG, 387 florbetapir) from 601 participants; `df_both_v2.csv`.
- Repeated stratified cross-validation at the participant level, 5 repetitions × 5 folds (`splits_v2.csv`),
  identical for all models. In each repetition every participant is in the test set exactly once.
- Out-of-fold (OOF) prediction per scan and repetition: `prob_ad` of the fold in which the participant was in test.

## Models
`fdg`, `amy` (single tracer), `pooled` (both tracers, no indicator), `late_fusion` (model of the manuscript),
`feature_fusion`, `film`. Same hyperparameters, splits and intensity (SUVR/2.5, clipped to [0, 1]).

## Main hypothesis (non-inferiority)
- **Primary comparisons (2):** `late_fusion` vs `fdg` evaluated on the FDG scans, and `late_fusion` vs
  `amy` evaluated on the florbetapir scans.
- **Primary metric:** AUROC.
- **Non-inferiority margin:** Δ = −0.05 (AUROC of the joint model − AUROC of the single-tracer model).
- **Criterion:** non-inferiority if the lower bound of the two-sided 95% CI of the difference is > −0.05
  (equivalent to a one-sided test with α = 0.025). If the lower bound is also > 0, superiority is reported;
  if the upper bound is < 0.05, equivalence (TOST with ±0.05).
- No multiplicity correction is applied to the 2 primary comparisons (each answers a different
  question: FDG and florbetapir); both are reported.

## Estimation and intervals
- **AUROC per repetition:** on the OOF predictions of the 471 FDG (or 387 florbetapir) scans of that repetition.
  **Point estimate:** mean of the 5 repetitions.
- **95% CI:** participant-level bootstrap (2000 replicates, seed 2026): participants are resampled with
  replacement (with all their scans) and, in each replicate, the AUROC difference per repetition is recomputed
  and averaged over repetitions. Percentile interval.
- **Complementary test of training variability:** corrected resampled t-test of
  Nadeau and Bengio (2003) on the 25 per-split differences, with corrected variance
  (1/J + n_test/n_train)·s², J = 25.
- **DeLong** (paired) and **McNemar** (exact, threshold 0.5) on the OOF probability averaged over the
  5 repetitions per scan.

## Secondary metrics (descriptive, no formal margin)
Accuracy, sensitivity, specificity (threshold 0.5; and Youden threshold chosen on validation per tracer),
Brier score and expected calibration error (10 bins), each with a 95% CI from the participant bootstrap.

## Secondary comparisons
1. `pooled`, `feature_fusion` and `film` vs the corresponding single-tracer model: same non-inferiority
   criterion (−0.05 AUROC), reported as secondary.
2. **Ablation of the tracer indicator (R1-1a):** `late_fusion` vs `pooled`, `feature_fusion` vs `pooled`,
   `film` vs `pooled`: AUROC difference with 95% CI (two-sided, no margin).
3. For all comparisons: table with the difference, 95% CI, DeLong p, McNemar p,
   Nadeau–Bengio p and effect size.

## Subgroups (descriptive, with 95% CI)
ADNI period (2005–2010, 2011–2016, 2017+), scanner manufacturer (GE, Siemens, Philips,
Siemens/CTI), amyloid status (A+/A−, from florbetapir cortical SUVR) and, when available,
sex and age. Analysis restricted to the 2011–2016 period as a control for the phase confounder (R1-3a).

## Calibration
Reliability diagrams and Brier score per tracer and model (R1-6c).
