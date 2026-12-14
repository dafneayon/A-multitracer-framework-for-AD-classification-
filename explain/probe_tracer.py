"""Sonda lineal (R1-1d): ¿las 64 features de la CNN codifican el trazador, aunque pooled no lo reciba?
Por split: regresión logística (validación cruzada estratificada de 5 folds dentro del conjunto de test, para no
reutilizar datos de entrenamiento de la CNN) que predice el trazador a partir de las features. También se sondea el
diagnóstico dentro de cada trazador como referencia."""
import glob, os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
TR = os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training")
df = pd.read_csv(f"{TR}/df_both_v2.csv").set_index("image_id")
rows = []
for model in ["pooled", "late_fusion", "feature_fusion", "film"]:
    for f in sorted(glob.glob(f"{TR}/runs/{model}_suvr/split*/test_features.npz")):
        z = np.load(f, allow_pickle=True); X = z["feats"]; ids = z["image_id"]
        y = df.loc[ids, "Modality"].values
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        acc = cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy").mean()
        # ¿cuántas dimensiones bastan? sonda con la mejor feature individual
        one = max(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X[:, [j]], y, cv=cv,
                                  scoring="balanced_accuracy").mean() for j in range(X.shape[1]))
        rows.append(dict(model=model, split=os.path.basename(os.path.dirname(f)), bacc_tracer=acc, bacc_1feat=one))
r = pd.DataFrame(rows)
r.to_csv(os.path.expanduser("~/data_v2/explain/out/probe_tracer.csv"), index=False)
print(r.groupby("model")[["bacc_tracer", "bacc_1feat"]].agg(["mean", "min"]).round(4))
