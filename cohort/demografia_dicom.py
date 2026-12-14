"""Sexo, edad y peso por scan desde la cabecera DICOM (primer archivo de cada imagen)."""
import glob, os, pandas as pd, pydicom
d = pd.read_csv("cohort/scans_master_v2.csv")
rows = []
for r in d.itertuples():
    fs = [f for f in glob.glob(f"dicom/{r.tracer}/{r.subject}/{r.image_id}/**/*", recursive=True) if os.path.isfile(f)]
    h = pydicom.dcmread(sorted(fs)[0], stop_before_pixels=True, force=True)
    age = str(h.get("PatientAge") or "")
    rows.append(dict(image_id=r.image_id, sex=h.get("PatientSex"), age_dicom=float(age[:3]) if age[:3].isdigit() else None,
                     weight_kg=float(h.get("PatientWeight")) if h.get("PatientWeight") else None))
pd.DataFrame(rows).to_csv("cohort/demografia_dicom.csv", index=False)
