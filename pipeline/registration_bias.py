"""
¿El registro depende del diagnóstico o del estatus amiloide? (respuesta a R1-7a)

Compara métricas de calidad/deformación del registro entre AD y CN, y entre A+ y A−,
para FDG (plantilla PET) y AV45 en la pasada 1 (plantilla PET) y la pasada 2 (plantilla AV45).
Métricas: fracción de señal dentro del cerebro, |log det J| medio de SyN, movimiento entre frames.
Prueba de Mann–Whitney y diferencia de medianas (tamaño de efecto: correlación biserial de rangos).
Salida: qc/registration_bias.csv
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
sets = {
    "FDG (plantilla PET)": os.path.join(BASE, "processed", "FDG"),
    "AV45 (plantilla PET, final)": os.path.join(BASE, "processed", "AV45"),
    "AV45 (plantilla AV45, descartada)": os.path.join(BASE, "experimentos", "processed_AV45_plantilla_AV45"),
}
status = {}  # estatus amiloide por sujeto, de la pasada 1
p1 = glob.glob(os.path.join(sets["AV45 (plantilla PET, final)"], "*", "*", "preproc_log.json"))
for f in p1:
    d = json.load(open(f))
    status[d["subject"]] = "A+" if d.get("amyloid_positive") else "A-"

rows = []
for name, root in sets.items():
    logs = pd.DataFrame([json.load(open(f)) for f in glob.glob(os.path.join(root, "*", "*", "preproc_log.json"))])
    if logs.empty:
        continue
    logs["amy"] = logs.subject.map(status)
    for metric in ["qc_frac_signal_in_brain", "qc_mean_abs_logjac", "motion_max_trans_mm"]:
        if metric not in logs:
            continue
        for col, (g1, g2) in [("dx", ("AD", "CN")), ("amy", ("A+", "A-"))]:
            a = logs.loc[logs[col] == g1, metric].dropna()
            b = logs.loc[logs[col] == g2, metric].dropna()
            if len(a) < 5 or len(b) < 5:
                continue
            u, p = mannwhitneyu(a, b)
            rows.append(dict(conjunto=name, metrica=metric, comparacion=f"{g1} vs {g2}", n1=len(a), n2=len(b),
                             mediana1=round(a.median(), 4), mediana2=round(b.median(), 4),
                             efecto_rbc=round(1 - 2 * u / (len(a) * len(b)), 3), p=round(p, 4)))
res = pd.DataFrame(rows)
res.to_csv(os.path.join(BASE, "qc", "registration_bias.csv"), index=False)
print(res.to_string(index=False))
