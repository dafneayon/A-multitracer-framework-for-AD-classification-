"""
Parámetros de adquisición y reconstrucción por scan desde la cabecera DICOM (R2-1): dosis inyectada, duración y
número de frames, método de reconstrucción, kernel, corrección de atenuación/dispersión, tamaño de vóxel.
Se lee el primer archivo de cada serie (y se cuentan los frames). Salidas: cohort/adquisicion_dicom.csv, ADQUISICION.md
"""
import glob
import os

import numpy as np
import pandas as pd
import pydicom

B = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
d = pd.read_csv(os.path.join(B, "cohort/scans_master_v2.csv"))
df = pd.read_csv(os.path.join(B, "training/df_both_v2.csv"))
d = d[d.image_id.isin(df.image_id)]


def g(h, tag, default=None):
    v = h.get(tag, default)
    return v.value if hasattr(v, "value") else v


rows = []
for r in d.itertuples():
    fs = sorted(f for f in glob.glob(os.path.join(B, f"dicom/{r.tracer}/{r.subject}/{r.image_id}/**/*"), recursive=True)
                if os.path.isfile(f))
    h = pydicom.dcmread(fs[0], stop_before_pixels=True, force=True)
    dose = None
    seq = h.get("RadiopharmaceuticalInformationSequence")
    if seq:
        dose = seq[0].get("RadionuclideTotalDose")
    ps = h.get("PixelSpacing")
    rows.append(dict(image_id=r.image_id, tracer=r.tracer, fabricante=h.get("Manufacturer"),
                     modelo=h.get("ManufacturerModelName"),
                     dosis_MBq=float(dose) / 1e6 if dose else np.nan,
                     frame_s=float(h.get("ActualFrameDuration")) / 1000 if h.get("ActualFrameDuration") else np.nan,
                     n_frames=h.get("NumberOfTimeSlices"), recon=str(h.get("ReconstructionMethod") or ""),
                     kernel=str(h.get("ConvolutionKernel") or ""), corregido=str(h.get("CorrectedImage") or ""),
                     atenuacion=str(h.get("AttenuationCorrectionMethod") or ""),
                     vox_xy=float(ps[0]) if ps else np.nan, vox_z=float(h.get("SliceThickness") or np.nan)))
a = pd.DataFrame(rows)
a.to_csv(os.path.join(B, "cohort/adquisicion_dicom.csv"), index=False)
a["duracion_min"] = a.frame_s * pd.to_numeric(a.n_frames, errors="coerce") / 60
q = lambda v: f"{v.median():.1f} [{v.quantile(.25):.1f}–{v.quantile(.75):.1f}] (n={v.notna().sum()})"
md = ["# Parámetros de adquisición (cabecera DICOM)", "", "| Trazador | Fabricante | Scans | Dosis MBq | Duración total min | "
      "Frames | Vóxel xy mm | Corte mm |", "|---|---|---|---|---|---|---|---|"]
for (tr, fab), s in a.groupby(["tracer", "fabricante"]):
    md.append(f"| {tr} | {fab} | {len(s)} | {q(s.dosis_MBq)} | {q(s.duracion_min)} | "
              f"{pd.to_numeric(s.n_frames, errors='coerce').median():.0f} | {q(s.vox_xy)} | {q(s.vox_z)} |")
md += ["", "## Métodos de reconstrucción más frecuentes", ""]
for tr in ["FDG", "AV45"]:
    md += [f"### {tr}", ""] + [f"- {k or '(vacío)'}: {v}" for k, v in a[a.tracer == tr].recon.value_counts().head(8).items()] + [""]
open(os.path.join(B, "cohort/ADQUISICION.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
