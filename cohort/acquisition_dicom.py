"""
Acquisition and reconstruction parameters per scan from the DICOM header (R2-1): injected dose, duration and
number of frames, reconstruction method, kernel, attenuation/scatter correction, voxel size.
The first file of each series is read (and the frames are counted). Outputs: cohort/acquisition_dicom.csv, ACQUISITION.md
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
    rows.append(dict(image_id=r.image_id, tracer=r.tracer, manufacturer=h.get("Manufacturer"),
                     model_name=h.get("ManufacturerModelName"),
                     dose_MBq=float(dose) / 1e6 if dose else np.nan,
                     frame_s=float(h.get("ActualFrameDuration")) / 1000 if h.get("ActualFrameDuration") else np.nan,
                     n_frames=h.get("NumberOfTimeSlices"), recon=str(h.get("ReconstructionMethod") or ""),
                     kernel=str(h.get("ConvolutionKernel") or ""), corrected=str(h.get("CorrectedImage") or ""),
                     attenuation=str(h.get("AttenuationCorrectionMethod") or ""),
                     vox_xy=float(ps[0]) if ps else np.nan, vox_z=float(h.get("SliceThickness") or np.nan)))
a = pd.DataFrame(rows)
a.to_csv(os.path.join(B, "cohort/acquisition_dicom.csv"), index=False)
a["duration_min"] = a.frame_s * pd.to_numeric(a.n_frames, errors="coerce") / 60
q = lambda v: f"{v.median():.1f} [{v.quantile(.25):.1f}–{v.quantile(.75):.1f}] (n={v.notna().sum()})"
md = ["# Acquisition parameters (DICOM header)", "", "| Tracer | Manufacturer | Scans | Dose MBq | Total duration min | "
      "Frames | Voxel xy mm | Slice mm |", "|---|---|---|---|---|---|---|---|"]
for (tr, mfr), s in a.groupby(["tracer", "manufacturer"]):
    md.append(f"| {tr} | {mfr} | {len(s)} | {q(s.dose_MBq)} | {q(s.duration_min)} | "
              f"{pd.to_numeric(s.n_frames, errors='coerce').median():.0f} | {q(s.vox_xy)} | {q(s.vox_z)} |")
md += ["", "## Most frequent reconstruction methods", ""]
for tr in ["FDG", "AV45"]:
    md += [f"### {tr}", ""] + [f"- {k or '(empty)'}: {v}" for k, v in a[a.tracer == tr].recon.value_counts().head(8).items()] + [""]
open(os.path.join(B, "cohort/ACQUISITION.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
