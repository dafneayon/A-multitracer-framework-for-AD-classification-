"""
Verifica que cada imagen organizada en ~/data_v2/dicom corresponda a lo que dice el master,
comparando contra (a) las cabeceras DICOM y (b) los XML de metadatos de IDA incluidos en las descargas.

Chequeos por scan:
  - sujeto:        PatientID del DICOM y subjectIdentifier del XML == subject del master
  - Image ID:      imageUID del XML == image_id
  - fecha:         AcquisitionDate/SeriesDate del DICOM y dateAcquired del XML == acq_date (±1 día)
  - trazador:      radiofármaco del DICOM / XML coherente con el trazador (FDG vs florbetapir/AV45)
  - diagnóstico:   researchGroup del XML == dx del master (grupo de entrada a ADNI)
  - frames tardíos: la descripción de serie no contiene "early"
  - completitud:   nº de archivos .dcm == nº de cortes × nº de frames de la cabecera
  - geometría:     todas las cabeceras con la misma matriz (Rows × Columns)
Salida: cohort/verificacion_metadatos.csv (una fila por scan) y resumen en pantalla.
Uso (con el entorno venv, que tiene pydicom):
  source ~/software/init-conda && conda activate venv && python ~/data_v2/cohort/verificar_metadatos.py
"""
import glob
import os
import re
import xml.etree.ElementTree as ET
from datetime import datetime

import pandas as pd
import pydicom

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
st = pd.read_csv(os.path.join(BASE, "cohort", "estado_descarga.csv"))

# --- XML de IDA (los ADNI_<sujeto>_..._I<id>.xml con metadatos completos) ---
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


# Catálogo de IDA: Image IDs devueltos por búsquedas filtradas por radiofármaco (fuente de verdad del trazador)
catalog = {}
M = os.path.join(BASE, "metadata")
for iid in pd.read_csv(os.path.join(M, "fdg_idasearch_transcrito.csv")).image_id:
    catalog[iid] = "FDG"
for line in open(os.path.join(M, "av45_idasearch_ids_transcrito.txt")):
    catalog[line.split()[0]] = "AV45"
px = pd.read_csv(os.path.join(M, "ida_xml_parsed.csv"))
for iid in px.loc[px.Radiopharmaceutical.eq("18F-AV45"), "image_id"]:
    catalog[iid] = "AV45"


rows = []
for _, s in st[st.organizado].iterrows():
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
        geom_consistente=len({(x.Rows, x.Columns) for x in hdrs}) == 1,
        cortes_detectados=len(z),
        frames_detectados=len(t),
        catalogo_IDA=catalog.get(s.image_id),
    )
    out.update(xml_meta.get(s.image_id, {}))

    issues = []
    if s.subject not in out["dcm_patient"]:
        issues.append(f"PatientID DICOM={out['dcm_patient']}")
    if out.get("xml_subject") and out["xml_subject"] != s.subject:
        issues.append(f"sujeto XML={out['xml_subject']}")
    dm, dd, dx_ = norm_date(s.acq_date), norm_date(out["dcm_date"]), norm_date(out.get("xml_date"))
    if dd and dm and abs((dd - dm).days) > 1:
        issues.append(f"fecha DICOM {dd.date()} vs master {dm.date()}")
    if dx_ and dm and abs((dx_ - dm).days) > 1:
        issues.append(f"fecha XML {dx_.date()} vs master {dm.date()}")
    avisos = []
    # trazador: el catálogo de IDA manda; la descripción de serie lo confirma; el campo de radiofármaco
    # de la cabecera no es fiable (varios escáneres dejan "FDG" por defecto) y solo se anota como aviso
    cat = out["catalogo_IDA"]
    serie_tr = tracer_from(out["dcm_series"]) or tracer_from(out.get("xml_description"))
    head_tr = tracer_from(out["dcm_radiopharm"])
    if cat is None:
        issues.append("Image ID no está en el catálogo de IDA transcrito")
    elif cat != s.tracer:
        issues.append(f"catálogo IDA={cat} vs master {s.tracer}")
    if serie_tr and serie_tr != s.tracer:
        issues.append(f"descripción de serie sugiere {serie_tr}")
    if head_tr and head_tr != s.tracer:
        avisos.append(f"campo radiofármaco de cabecera dice {head_tr}")
    grp = out.get("xml_group")
    if grp and grp != s.dx:
        issues.append(f"grupo IDA={grp} vs dx={s.dx}")
    desc = (out["dcm_series"] + " " + str(out.get("xml_description") or "")).lower()
    if "early" in desc:
        issues.append("serie EARLY")
    # completitud: archivos = cortes únicos × frames detectados (por tiempos), salvo DICOM multi-frame
    if out["dcm_nframes_file"] == 1 and len(files) != out["cortes_detectados"] * out["frames_detectados"]:
        issues.append(f"archivos {len(files)} != cortes {out['cortes_detectados']} × frames {out['frames_detectados']}")
    if out["dcm_slices"] and out["cortes_detectados"] != out["dcm_slices"] and out["dcm_nframes_file"] == 1:
        issues.append(f"cortes detectados {out['cortes_detectados']} != NumberOfSlices {out['dcm_slices']}")
    if not out["geom_consistente"]:
        issues.append("matriz inconsistente entre archivos")
    out["xml_encontrado"] = s.image_id in xml_meta
    out["avisos"] = "; ".join(avisos)
    out["problemas"] = "; ".join(issues)
    out["ok"] = not issues
    rows.append(out)

res = pd.DataFrame(rows)
res.to_csv(os.path.join(BASE, "cohort", "verificacion_metadatos.csv"), index=False)

print(f"Scans verificados: {len(res)} de {len(st)} en el master "
      f"(faltan {(~st.organizado).sum()} sin descargar/completar)")
print(pd.crosstab([res.tracer], res.ok.map({True: "OK", False: "con problemas"}), margins=True))
print(f"Con XML de IDA: {res.xml_encontrado.sum()}")
if (~res.ok).any():
    tipos = res.loc[~res.ok, "problemas"].str.split("; ").explode().str.replace(r"[=\d].*", "", regex=True)
    print("\nTipos de problema:\n", tipos.value_counts().to_string())
    print("\nEjemplos:\n", res.loc[~res.ok, ["tracer", "subject", "image_id", "problemas"]].head(15).to_string())
print("\nAvisos (no bloquean):", res.avisos.replace("", None).dropna().str.replace(r"dice .*", "dice X", regex=True)
      .value_counts().to_dict())
print("Frames detectados por trazador:\n", pd.crosstab(res.tracer, res.frames_detectados))
print("\nFabricantes:", res.dcm_manufacturer.value_counts().to_dict())
