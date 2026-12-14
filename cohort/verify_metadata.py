"""
Checks that each image organized in $DATA_ROOT/dicom matches the master list,
by comparing against (a) the DICOM headers and (b) the IDA metadata XML files included in the downloads.

Checks per scan:
  - subject:       DICOM PatientID and XML subjectIdentifier == master subject
  - Image ID:      XML imageUID == image_id
  - date:          DICOM AcquisitionDate/SeriesDate and XML dateAcquired == acq_date (±1 day)
  - tracer:        DICOM / XML radiopharmaceutical consistent with the tracer (FDG vs florbetapir/AV45)
  - diagnosis:     XML researchGroup == master dx (ADNI entry group)
  - late frames:   the series description does not contain "early"
  - completeness:  number of .dcm files == number of slices × number of frames in the header
  - geometry:      all headers with the same matrix (Rows × Columns)
Output: cohort/metadata_verification.csv (one row per scan) and a summary on screen.
Usage (requires pydicom):
  python cohort/verify_metadata.py
"""
import glob
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime

import pandas as pd
import pydicom

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
st = pd.read_csv(os.path.join(BASE, "cohort", "download_status.csv"))

# --- IDA XML files (the ADNI_<subject>_..._I<id>.xml files with complete metadata) ---
xml_meta = {}
for f in glob.glob(os.path.join(BASE, "raw", "**", "ADNI_*_I*.xml"), recursive=True):
    try:
        r = ET.parse(f).getroot()
    except ET.ParseError:
        continue
    g = lambda p: (r.find(p).text if r.find(p) is not None else None)
    iid = g(".//imageUID")
    if not iid:
        continue
    d = {"xml_subject": g(".//subjectIdentifier"), "xml_group": g(".//researchGroup"),
         "xml_visit": g(".//visitIdentifier"), "xml_date": g(".//dateAcquired"),
         "xml_description": g(".//imagingProtocol/description"), "xml_age": g(".//subjectAge"),
         "xml_sex": g(".//subjectSex")}
    for p in r.iter("protocol"):
        d["xml_" + p.get("term").replace(" ", "_")] = p.text
    for s in r.iter("subjectInfo"):
        d["xml_" + s.get("item").replace(" ", "_")] = s.text
    for a in r.iter("assessmentScore"):
        d["xml_" + a.get("attribute")] = a.text
    xml_meta["I" + iid] = d


def norm_date(s):
    for fmt in ("%Y%m%d", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(str(s)[:10] if fmt == "%Y-%m-%d" else str(s), fmt)
        except (ValueError, TypeError):
            pass
    return None


def tracer_from(text):
    t = (text or "").lower()
    if any(k in t for k in ("av45", "av-45", "av_45", "florbetapir", "florabetapir", "florbetatpir", "amyvid", "fbp")):
        return "AV45"
    if any(k in t for k in ("fdg", "fluorodeoxyglucose", "deoxyglucose")):
        return "FDG"
    return None


# IDA catalogue: Image IDs returned by searches filtered by radiopharmaceutical (ground truth for the tracer)
catalog = {}
M = os.path.join(BASE, "metadata")
for iid in pd.read_csv(os.path.join(M, "fdg_idasearch_transcribed.csv")).image_id:
    catalog[iid] = "FDG"
for line in open(os.path.join(M, "av45_idasearch_ids_transcribed.txt")):
    catalog[line.split()[0]] = "AV45"
px = pd.read_csv(os.path.join(M, "ida_xml_parsed.csv"))
for iid in px.loc[px.Radiopharmaceutical.eq("18F-AV45"), "image_id"]:
    catalog[iid] = "AV45"


rows = []
for _, s in st[st.organized].iterrows():
    d = os.path.realpath(os.path.join(BASE, "dicom", s.tracer, s.subject, s.image_id))
    files = sorted(f for f in os.listdir(d) if f.lower().endswith(".dcm"))
    out = {"image_id": s.image_id, "subject": s.subject, "tracer": s.tracer, "dx": s.dx,
           "acq_date_master": s.acq_date, "n_dcm": len(files)}
    hdrs = [pydicom.dcmread(os.path.join(d, f), stop_before_pixels=True,
                            specific_tags=["ImagePositionPatient", "AcquisitionTime", "FrameReferenceTime",
                                           "Rows", "Columns", "NumberOfFrames"]) for f in files]
    z = {round(float(x.ImagePositionPatient[2]), 2) for x in hdrs if "ImagePositionPatient" in x}
    t = {(str(getattr(x, "AcquisitionTime", "")), str(getattr(x, "FrameReferenceTime", ""))) for x in hdrs}
    h = pydicom.dcmread(os.path.join(d, files[0]), stop_before_pixels=True)
    rp = ""
    if "RadiopharmaceuticalInformationSequence" in h and len(h.RadiopharmaceuticalInformationSequence):
        it = h.RadiopharmaceuticalInformationSequence[0]
        rp = str(getattr(it, "Radiopharmaceutical", "")) + " " + str(
            getattr(getattr(it, "RadiopharmaceuticalCodeSequence", [None])[0] or {}, "CodeMeaning", "")
            if getattr(it, "RadiopharmaceuticalCodeSequence", None) else "")
    out.update(
        dcm_patient=str(getattr(h, "PatientID", "")),
        dcm_date=str(getattr(h, "AcquisitionDate", "") or getattr(h, "SeriesDate", "") or getattr(h, "StudyDate", "")),
        dcm_series=str(getattr(h, "SeriesDescription", "")),
        dcm_radiopharm=rp.strip(),
        dcm_manufacturer=str(getattr(h, "Manufacturer", "")),
        dcm_model=str(getattr(h, "ManufacturerModelName", "")),
        dcm_slices=int(getattr(h, "NumberOfSlices", 0) or 0),
        dcm_frames=int(getattr(h, "NumberOfTimeSlices", 1) or 1),
        dcm_nframes_file=int(getattr(h, "NumberOfFrames", 1) or 1),
        dcm_matrix=f"{getattr(h, 'Rows', '?')}x{getattr(h, 'Columns', '?')}",
        geom_consistent=len({(x.Rows, x.Columns) for x in hdrs}) == 1,
        slices_detected=len(z),
        frames_detected=len(t),
        IDA_catalog=catalog.get(s.image_id),
    )
    out.update(xml_meta.get(s.image_id, {}))

    issues = []
    if s.subject not in out["dcm_patient"]:
        issues.append(f"PatientID DICOM={out['dcm_patient']}")
    if out.get("xml_subject") and out["xml_subject"] != s.subject:
        issues.append(f"XML subject={out['xml_subject']}")
    dm, dd, dx_ = norm_date(s.acq_date), norm_date(out["dcm_date"]), norm_date(out.get("xml_date"))
    if dd and dm and abs((dd - dm).days) > 1:
        issues.append(f"DICOM date {dd.date()} vs master {dm.date()}")
    if dx_ and dm and abs((dx_ - dm).days) > 1:
        issues.append(f"XML date {dx_.date()} vs master {dm.date()}")
    notices = []
    # tracer: the IDA catalogue takes precedence; the series description confirms it; the radiopharmaceutical field
    # of the header is not reliable (several scanners leave "FDG" by default) and is only reported as a warning
    cat = out["IDA_catalog"]
    series_tr = tracer_from(out["dcm_series"]) or tracer_from(out.get("xml_description"))
    head_tr = tracer_from(out["dcm_radiopharm"])
    if cat is None:
        issues.append("Image ID not in the transcribed IDA catalog")
    elif cat != s.tracer:
        issues.append(f"IDA catalog={cat} vs master {s.tracer}")
    if series_tr and series_tr != s.tracer:
        issues.append(f"series description suggests {series_tr}")
    if head_tr and head_tr != s.tracer:
        notices.append(f"header radiopharmaceutical field says {head_tr}")
    grp = out.get("xml_group")
    if grp and grp != s.dx:
        issues.append(f"group IDA={grp} vs dx={s.dx}")
    desc = (out["dcm_series"] + " " + str(out.get("xml_description") or "")).lower()
    if "early" in desc:
        issues.append("EARLY series")
    # completeness: files = unique slices × detected frames (from frame times), except for multi-frame DICOM
    if out["dcm_nframes_file"] == 1 and len(files) != out["slices_detected"] * out["frames_detected"]:
        issues.append(f"files {len(files)} != slices {out['slices_detected']} × frames {out['frames_detected']}")
    if out["dcm_slices"] and out["slices_detected"] != out["dcm_slices"] and out["dcm_nframes_file"] == 1:
        issues.append(f"slices detected {out['slices_detected']} != NumberOfSlices {out['dcm_slices']}")
    if not out["geom_consistent"]:
        issues.append("matrix inconsistent across files")
    out["xml_found"] = s.image_id in xml_meta
    out["notices"] = "; ".join(notices)
    out["problems"] = "; ".join(issues)
    out["ok"] = not issues
    rows.append(out)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(BASE, "cohort", "metadata_verification.csv"), index=False)

print(f"Scans verified: {len(res)} of {len(st)} in the master "
      f"({(~st.organized).sum()} not downloaded/completed)")
print(pd.crosstab([res.tracer], res.ok.map({True: "OK", False: "with problems"}), margins=True))
print(f"With IDA XML: {res.xml_found.sum()}")
if (~res.ok).any():
    tipos = res.loc[~res.ok, "problems"].str.split("; ").explode().str.replace(r"[=\d].*", "", regex=True)
    print("\nProblem types:\n", tipos.value_counts().to_string())
    print("\nExamples:\n", res.loc[~res.ok, ["tracer", "subject", "image_id", "problems"]].head(15).to_string())
print("\nNotices (non-blocking):", res.notices.replace("", None).dropna().str.replace(r"says .*", "says X", regex=True)
      .value_counts().to_dict())
print("Frames detected per tracer:\n", pd.crosstab(res.tracer, res.frames_detected))
print("\nManufacturers:", res.dcm_manufacturer.value_counts().to_dict())
