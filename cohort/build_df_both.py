"""Build training/df_both_v2.csv, the table read by all training and analysis scripts.

Inputs:
  cohort/cohort_scans.csv      list of ADNI image IDs used (published in this repository)
  <DATA_ROOT>/processed/...    output of pipeline/preprocess_pet.py (one folder per scan,
                               with pet_mni_suvr_brain_smooth.nii.gz and preproc_log.json)
Adds the image path, numeric labels, the cortical florbetapir SUVR and QC values computed
by the pipeline, and the participant-level amyloid status (florbetapir cortical SUVR >= 1.11,
whole-cerebellum reference), which is copied to the FDG scans of the same participant.

Usage: python cohort/build_df_both.py   (DATA_ROOT defaults to ~/data_v2)
"""
import json
import os

import pandas as pd

ROOT = os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")))
HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 1.11

df = pd.read_csv(os.path.join(HERE, "cohort_scans.csv"))
df["Filepath"] = [os.path.join(ROOT, "processed", t, s, i, "pet_mni_suvr_brain_smooth.nii.gz")
                  for t, s, i in zip(df.tracer, df.subject_id, df.image_id)]
df["class_label"] = (df.dx == "AD").astype(int)
df["Modality"] = (df.tracer == "AV45").astype(int)

logs = [json.load(open(os.path.join(os.path.dirname(f), "preproc_log.json"))) for f in df.Filepath]
for k in ["ctx_suvr", "qc_wm_ctx_ratio", "qc_frac_signal_in_brain"]:
    df[k] = [lg.get(k) for lg in logs]

av = df[df.tracer == "AV45"].set_index("subject_id").ctx_suvr
df["amyloid_positive_sujeto"] = df.subject_id.map(av >= THRESHOLD)

order = ["Filepath", "class_label", "Modality", "subject_id", "dx", "tracer", "image_id", "year",
         "periodo", "fabricante", "modelo_escaner", "ctx_suvr", "amyloid_positive_sujeto",
         "perfil_trazador", "par_misma_visita", "qc_wm_ctx_ratio", "qc_frac_signal_in_brain"]
out = os.path.join(ROOT, "training", "df_both_v2.csv")
df[order].to_csv(out, index=False)
print(out, len(df), "scans")
