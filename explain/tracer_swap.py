"""
Swapping the tracer indicator at inference (R1-1b).

For the models that receive the tracer (late_fusion, feature_fusion, film), each test scan is evaluated twice
with its model (the one of the split in which it was tested): with the correct indicator and with the opposite one
(FDG <-> AV45). If the model depended on the indicator, the predictions would change substantially. The pooled model
serves as a control: it does not receive the indicator.
All 25 splits are used. Outputs in explain/out/: tracer_swap_scans.csv and RESUMEN_tracer_swap.md
"""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

sys.path.insert(0, os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training"))
import train_v2 as T  # noqa: E402

TR = os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training")
OUT = os.path.expanduser("~/data_v2/explain/out")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
df = pd.read_csv(os.path.join(TR, "df_both_v2.csv")).set_index("image_id")
tf = T.make_transforms("suvr")
vols = {i: tf({"img": r.Filepath})["img"].float() for i, r in df.iterrows()}
print("volúmenes en memoria:", len(vols), flush=True)

rows = []
for model in ["late_fusion", "feature_fusion", "film", "pooled"]:
    for s in range(25):
        d = os.path.join(TR, "runs", f"{model}_suvr", f"split{s:02d}")
        net = T.Net(model)
        net.load_state_dict(torch.load(os.path.join(d, "best.pt"), map_location="cpu"))
        net = net.to(dev).eval()
        te = pd.read_csv(os.path.join(d, "predictions.csv"))
        te = te[te.partition == "test"]
        ids = te.image_id.tolist()
        for k in range(0, len(ids), 16):
            b = ids[k:k + 16]
            x = torch.stack([vols[i] for i in b]).to(dev)
            t = torch.tensor([int(df.loc[i, "Modality"]) for i in b], device=dev)
            with torch.no_grad():
                p0 = torch.softmax(net(x, t)[0], 1)[:, 1].cpu().numpy()
                p1 = torch.softmax(net(x, 1 - t)[0], 1)[:, 1].cpu().numpy()
            for i, a, c in zip(b, p0, p1):
                rows.append(dict(model=model, split=s, image_id=i, tracer=df.loc[i, "tracer"],
                                 y=int(df.loc[i, "class_label"]), p_ok=float(a), p_swap=float(c)))
        chk = pd.DataFrame([r for r in rows if r["model"] == model and r["split"] == s]).merge(te, on="image_id")
        assert np.allclose(chk.p_ok, chk.prob_ad, atol=1e-4), f"{model} split {s}: no reproduce predictions.csv"
    print(model, "listo", flush=True)

r = pd.DataFrame(rows)
r.to_csv(os.path.join(OUT, "tracer_swap_scans.csv"), index=False)
r["flip"] = (r.p_ok >= 0.5) != (r.p_swap >= 0.5)
r["dabs"] = (r.p_ok - r.p_swap).abs()
g = []
for (m, tr), q in r.groupby(["model", "tracer"]):
    per = q.groupby("split").apply(lambda z: pd.Series(dict(
        auc_ok=roc_auc_score(z.y, z.p_ok), auc_swap=roc_auc_score(z.y, z.p_swap), flip=z.flip.mean(),
        dabs=z.dabs.median())))
    g.append(dict(modelo=m, trazador=tr, n=len(q), cambian_de_clase=f"{100 * q.flip.mean():.1f} %",
                  mediana_dif_prob=round(q.dabs.median(), 4), p95_dif_prob=round(q.dabs.quantile(.95), 4),
                  auroc_correcto=round(per.auc_ok.mean(), 3), auroc_intercambiado=round(per.auc_swap.mean(), 3)))
g = pd.DataFrame(g)
md = ["# Intercambio del indicador de trazador en inferencia (R1-1b)", "",
      "Cada scan de test evaluado con su modelo, con el indicador correcto y con el contrario. 25 splits.", "",
      "| Modelo | Trazador | n (scan×split) | Cambian de clase (umbral 0.5) | Mediana |Δprob| | p95 |Δprob| | "
      "AUROC correcto | AUROC intercambiado |", "|---|---|---|---|---|---|---|---|"]
md += [f"| {x.modelo} | {x.trazador} | {x.n} | {x.cambian_de_clase} | {x.mediana_dif_prob} | {x.p95_dif_prob} | "
       f"{x.auroc_correcto} | {x.auroc_intercambiado} |" for x in g.itertuples()]
open(os.path.join(OUT, "RESUMEN_tracer_swap.md"), "w").write("\n".join(md) + "\n")
print("\n".join(md))
