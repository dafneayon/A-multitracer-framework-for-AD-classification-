"""
Explicabilidad del modelo propuesto (pooled) (R1-5).

Método: Integrated Gradients (Sundararajan et al., 2017; Captum), 32 pasos, objetivo = log-odds de AD
(logit_AD − logit_CN). Referencia = imagen media de los CN del conjunto de ENTRENAMIENTO de ese split y del mismo
trazador. (Una referencia de ceros no sirve aquí: la InstanceNorm hace la red casi invariante a la escala de la
entrada, así que f(αx) ≈ f(x) y las atribuciones se cancelan.) Por completitud, la suma de IG de un scan es
f(x) − f(referencia): cuánto más "AD" es ese scan que un control típico; se guarda el error de convergencia. Cada scan se explica con el modelo en el que estuvo en TEST
(nunca con un modelo que lo vio en entrenamiento). Se usan las 5 repeticiones: cada scan obtiene 5 mapas de 5 modelos
independientes, lo que permite medir la reproducibilidad.

Salidas (explain/out/):
  regional_ig.csv           por scan y repetición: suma de IG en cada una de las 110 regiones (atlas HO) + total
  maps/ig_<tr>_<dx>_rep<r>.npy   suma de mapas IG (128³) por trazador × dx × repetición, y n
  sanity_randomization.csv  prueba de aleatorización de parámetros (Adebayo et al., 2018) en el split 0: correlación
                            de Spearman entre perfiles regionales del modelo entrenado y de uno con pesos aleatorios
Uso: python explain_pooled.py [--repeats 0 1 2 3 4] [--steps 32]
"""
import argparse
import os
import sys

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from scipy.stats import spearmanr

sys.path.insert(0, os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training"))
import train_v2 as T  # noqa: E402

TR = os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training")
OUT = os.path.expanduser("~/data_v2/explain/out")
ATL = os.path.expanduser("~/data_v2/templates/atlas")
os.makedirs(os.path.join(OUT, "maps"), exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def atlas_128():
    """Etiquetas del atlas en la rejilla 128³ de la CNN (vecino más cercano, mismos centros que Resized)."""
    lab = nib.load(os.path.join(ATL, "atlas_HO_110.nii.gz")).get_fdata().astype(np.int16)
    idx = [np.clip(((np.arange(128) + 0.5) * s / 128).astype(int), 0, s - 1) for s in lab.shape]
    return lab[np.ix_(*idx)]


class LogOdds(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x, tracer):
        lg, _ = self.net(x, tracer)
        return (lg[:, 1] - lg[:, 0]).unsqueeze(1)


def load_model(split, random=False):
    net = T.Net("pooled")
    if not random:
        net.load_state_dict(torch.load(os.path.join(TR, "runs", "pooled_suvr", f"split{split:02d}", "best.pt"),
                                       map_location="cpu"))
    return LogOdds(net.to(dev).eval())


def attribute(model, ids, vols, tracers, base, steps, lab, n_reg):
    ig = IntegratedGradients(model)
    rows, maps = [], {}
    for i in ids:
        x = vols[i][None].to(dev)
        t = torch.tensor([tracers[i]], device=dev)
        b0 = base[tracers[i]][None].to(dev)
        att, delta = ig.attribute(x, baselines=b0, target=0, additional_forward_args=(t,), n_steps=steps,
                                  internal_batch_size=8, return_convergence_delta=True)
        a = att[0, 0].detach().cpu().numpy().astype(np.float32)
        with torch.no_grad():
            lo, lb = float(model(x, t)[0, 0]), float(model(b0, t)[0, 0])
        reg = np.bincount(lab.ravel(), weights=a.ravel(), minlength=n_reg + 1)
        rows.append(dict(image_id=i, logodds=lo, logodds_ref=lb, ig_total=float(a.sum()), conv_delta=float(delta),
                         **{f"r{l:03d}": float(reg[l]) for l in range(1, n_reg + 1)}))
        maps[i] = a
    return rows, maps


def load_all(df):
    """Todos los volúmenes ya transformados (SUVR/2.5, 128³) en memoria (~7 GB)."""
    tf = T.make_transforms("suvr")
    return {i: tf({"img": r.Filepath})["img"].float() for i, r in df.iterrows()}


def references(split, df, vols):
    sp = pd.read_csv(os.path.join(TR, "splits_v2.csv"))
    sp = sp[(sp.split_id == split) & (sp.partition == "train")]
    tr = df[df.subject_id.isin(sp.subject_id) & (df.dx == "CN")]
    return {m: torch.stack([vols[i] for i in tr.index[tr.Modality == m]]).mean(0) for m in (0, 1)}


def main(a):
    df = pd.read_csv(os.path.join(TR, "df_both_v2.csv")).set_index("image_id")
    tracers = df.Modality.astype(int).to_dict()
    lab = atlas_128()
    n_reg = int(lab.max())
    vols = load_all(df)
    print(f"volúmenes en memoria: {len(vols)}", flush=True)
    all_rows = []
    for r in a.repeats:
        sums = {}
        for f in range(5):
            s = 5 * r + f
            pr = pd.read_csv(os.path.join(TR, "runs", "pooled_suvr", f"split{s:02d}", "predictions.csv"))
            te = pr[pr.partition == "test"].set_index("image_id")
            base = references(s, df, vols)
            rows, maps = attribute(load_model(s), te.index, vols, tracers, base, a.steps, lab, n_reg)
            for row in rows:
                m = te.loc[row["image_id"]]
                row.update(repeat=r, split=s, tracer=m.tracer, dx=m.dx, prob_ad=m.prob_ad,
                           correct=int((m.prob_ad >= 0.5) == m.class_label))
                acc = sums.setdefault((m.tracer, m.dx), [np.zeros((128,) * 3, np.float64), 0])
                acc[0] += maps[row["image_id"]]
                acc[1] += 1
            all_rows += rows
            d = pd.DataFrame(rows)
            print(f"rep {r} fold {f}: {len(rows)} scans | |delta| mediana {d.conv_delta.abs().median():.3f} | "
                  f"suma IG vs f(x)-f(ref): r = {np.corrcoef(d.ig_total, d.logodds - d.logodds_ref)[0, 1]:.3f}",
                  flush=True)
        for (tr, dx), (m, n) in sums.items():
            np.save(os.path.join(OUT, "maps", f"ig_{tr}_{dx}_rep{r}.npy"), (m / n).astype(np.float32))
        pd.DataFrame(all_rows).to_csv(os.path.join(OUT, "regional_ig.csv"), index=False)

    # prueba de aleatorización de parámetros (split 0, 40 scans por trazador)
    pr = pd.read_csv(os.path.join(TR, "runs", "pooled_suvr", "split00", "predictions.csv"))
    te = pr[pr.partition == "test"].groupby("tracer").head(40).set_index("image_id")
    base = references(0, df, vols)
    torch.manual_seed(0)
    r_tr, _ = attribute(load_model(0), te.index, vols, tracers, base, a.steps, lab, n_reg)
    r_rand, _ = attribute(load_model(0, random=True), te.index, vols, tracers, base, a.steps, lab, n_reg)
    cols = [f"r{l:03d}" for l in range(1, n_reg + 1)]
    sr = pd.DataFrame([dict(image_id=x["image_id"], tracer=te.loc[x["image_id"], "tracer"],
                            spearman=spearmanr([x[c] for c in cols], [y[c] for c in cols]).statistic)
                       for x, y in zip(r_tr, r_rand)])
    sr.to_csv(os.path.join(OUT, "sanity_randomization.csv"), index=False)
    print(sr.groupby("tracer").spearman.describe())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--steps", type=int, default=32)
    main(ap.parse_args())
