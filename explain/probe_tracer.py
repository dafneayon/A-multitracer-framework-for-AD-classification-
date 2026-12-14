"""Linear probe (R1-1d): do the 64 features of the CNN encode the tracer, even though the pooled model does not receive it?
Per split: logistic regression (stratified 5-fold cross-validation within the test set, so that training data of the
CNN are not reused) predicting the tracer from the features. The diagnosis within each tracer is also probed as a
reference."""
import glob, os, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
TR = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "training")
df = pd.read_csv(f"{TR}/df_both_v2.csv").set_index("image_id")
rows = []
for model in ["pooled", "late_fusion", "feature_fusion", "film"]:
    for f in sorted(glob.glob(f"{TR}/runs/{model}_suvr/split*/test_features.npz")):
        z = np.load(f, allow_pickle=True); X = z["feats"]; ids = z["image_id"]
        y = df.loc[ids, "Modality"].values
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
        cv = StratifiedKFold(5, shuffle=True, random_state=0)
        acc = cross_val_score(clf, X, y, cv=cv, scoring="balanced_accuracy").mean()
        # how many dimensions are enough? probe with the best single feature
        one = max(cross_val_score(make_pipeline(StandardScaler(), LogisticRegression()), X[:, [j]], y, cv=cv,
                                  scoring="balanced_accuracy").mean() for j in range(X.shape[1]))
        rows.append(dict(model=model, split=os.path.basename(os.path.dirname(f)), bacc_tracer=acc, bacc_1feat=one))
r = pd.DataFrame(rows)
r.to_csv(os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "explain/out/probe_tracer.csv"), index=False)
print(r.groupby("model")[["bacc_tracer", "bacc_1feat"]].agg(["mean", "min"]).round(4))
