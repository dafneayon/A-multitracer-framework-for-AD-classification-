"""
Integrated Gradients of the single-tracer models fdg and amy (R1-5e: "the same maps for the single-tracer baselines").

Same method as explain_pooled.py (IG with 32 steps, AD log-odds, reference = mean of the CN training scans of the
same tracer and split; each scan explained by the model of the split in which it was tested; 25 splits).
Outputs (explain/out/): regional_ig_fdg.csv, regional_ig_amy.csv, maps/ig_<model>_<tr>_<dx>_rep<r>.npy
"""
import os

import numpy as np
import pandas as pd
import torch

import explain_pooled as X

T = X.T


def load(model, split):
    net = T.Net(model)
    net.load_state_dict(torch.load(os.path.join(X.TR, "runs", f"{model}_suvr", f"split{split:02d}", "best.pt"),
                                   map_location="cpu"))
    return X.LogOdds(net.to(X.dev).eval())


def main():
    df = pd.read_csv(os.path.join(X.TR, "df_both_v2.csv")).set_index("image_id")
    tracers = df.Modality.astype(int).to_dict()
    lab = X.atlas_128()
    n_reg = int(lab.max())
    vols = X.load_all(df)
    print("volumes in memory:", len(vols), flush=True)
    for model in ["fdg", "amy"]:
        rows_all = []
        for r in range(5):
            sums = {}
            for f in range(5):
                s = 5 * r + f
                pr = pd.read_csv(os.path.join(X.TR, "runs", f"{model}_suvr", f"split{s:02d}", "predictions.csv"))
                te = pr[pr.partition == "test"].set_index("image_id")
                rows, maps = X.attribute(load(model, s), te.index, vols, tracers, X.references(s, df, vols), 32, lab, n_reg)
                for row in rows:
                    m = te.loc[row["image_id"]]
                    row.update(model_name=model, repeat=r, split=s, tracer=m.tracer, dx=m.dx, prob_ad=m.prob_ad,
                               correct=int((m.prob_ad >= 0.5) == m.class_label))
                    acc = sums.setdefault((m.tracer, m.dx), [np.zeros((128,) * 3, np.float64), 0])
                    acc[0] += maps[row["image_id"]]
                    acc[1] += 1
                rows_all += rows
                d = pd.DataFrame(rows)
                print(f"{model} rep {r} fold {f}: {len(rows)} scans | completeness r = "
                      f"{np.corrcoef(d.ig_total, d.logodds - d.logodds_ref)[0, 1]:.3f}", flush=True)
            for (tr, dx), (m, n) in sums.items():
                np.save(os.path.join(X.OUT, "maps", f"ig_{model}_{tr}_{dx}_rep{r}.npy"), (m / n).astype(np.float32))
            pd.DataFrame(rows_all).to_csv(os.path.join(X.OUT, f"regional_ig_{model}.csv"), index=False)


if __name__ == "__main__":
    main()
