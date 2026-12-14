"""
Verifica las imágenes descargadas de IDA contra scans_master_v2.csv.

IDA guarda cada imagen como  .../ADNI/<sujeto>/<serie>/<fecha>/I<id>/*.dcm
El script busca todas las carpetas I<id> bajo raw/ y cuenta sus .dcm.

Uso:  python3 ~/data_v2/cohort/verificar_descarga.py
Salida: cohort/estado_descarga.csv  (una fila por scan del master)
"""
import os
import re
import pandas as pd

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
RAW = os.path.join(BASE, "raw")
master = pd.read_csv(os.path.join(BASE, "cohort", "scans_master_v2.csv"))

found = {}  # image_id -> (ruta, n_dcm)
for root, dirs, files in os.walk(RAW):
    name = os.path.basename(root)
    if re.fullmatch(r"I\d+", name):
        n_dcm = sum(f.lower().endswith(".dcm") for f in files)
        prev = found.get(name)
        if prev is None or n_dcm > prev[1]:
            found[name] = (root, n_dcm)

master["carpeta"] = master.image_id.map(lambda i: found.get(i, (None, 0))[0])
master["n_dcm"] = master.image_id.map(lambda i: found.get(i, (None, 0))[1])
master["estado"] = "FALTA"
master.loc[master.carpeta.notna() & (master.n_dcm == 0), "estado"] = "solo_xml_sin_dcm"
master.loc[master.n_dcm > 0, "estado"] = "OK"

extra = sorted(set(found) - set(master.image_id))
out = os.path.join(BASE, "cohort", "estado_descarga.csv")
master.to_csv(out, index=False)

print(pd.crosstab([master.tracer, master.origen], master.estado, margins=True))
print(f"\nCarpetas I<id> descargadas que NO están en el master (se ignoran): {len(extra)}")
falta = master[master.estado != "OK"]
if len(falta):
    for t in ["FDG", "AV45"]:
        ids = falta[falta.tracer == t].image_id.str[1:].tolist()
        if ids:
            p = os.path.join(BASE, "cohort", f"faltan_{t}_sinI.txt")
            open(p, "w").write(",".join(ids) + "\n")
            print(f"Faltan {len(ids)} {t} -> {p}")
print(f"\nDetalle: {out}")
