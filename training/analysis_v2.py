"""
Pre-registered statistical analysis (PREREGISTRO_ANALISIS.md). Reads the predictions in runs/<model>_<int>/split*/
and writes, in analysis/:
  metricas_modelos.csv         metrics per model and tracer (mean over repetitions + 95% bootstrap CI)
  comparaciones.csv            all comparisons: ΔAUROC, 95% CI, non-inferiority (−0.05), TOST,
                               DeLong, McNemar, Nadeau–Bengio, Δaccuracy
  subgrupos.csv                metrics per period, manufacturer and amyloid status
  calibracion.csv              reliability curves (10 bins)
  RESUMEN.md                   readable tables
Only models with all 25 splits completed are used (incomplete ones are listed and skipped).
Usage: python analysis_v2.py [--intensity suvr] [--boot 2000]
"""
import argparse
import glob
import json
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

BASE = os.environ.get("ANALYSIS_BASE", os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training"))
MARGIN, SEED, N_SPLITS, N_REP = -0.05, 2026, 25, 5
warnings.filterwarnings("ignore", message="Mean of empty slice")  # subgroups with a single class
SINGLE = {"FDG": "fdg", "AV45": "amy"}
JOINT = ["late_fusion", "pooled", "feature_fusion", "film"]


# ---------------------------------------------------------------- loading
def load(intensity):
    preds, summ = {}, {}
    for d in sorted(glob.glob(os.path.join(BASE, "runs", f"*_{intensity}"))):
        model = os.path.basename(d)[: -len(intensity) - 1]
        files = sorted(glob.glob(os.path.join(d, "split*", "predictions.csv")))
        if len(files) < N_SPLITS:
            print(f"  {model}: {len(files)}/{N_SPLITS} splits -> se omite")
            continue
        p = pd.concat(pd.read_csv(f) for f in files)
        preds[model] = p[p.partition == "test"].copy()
        summ[model] = pd.DataFrame([json.load(open(f.replace("predictions.csv", "summary.json"))) for f in files])
    return preds, summ


def oof_matrix(p):
    """scans × repetitions with OOF prob_ad (each scan appears once in the test set per repetition)."""
    m = p.pivot_table(index="image_id", columns="repeat", values="prob_ad")
    assert m.shape[1] == N_REP and not m.isna().any().any(), "OOF incompleto"
    return m


# ---------------------------------------------------------------- metrics
def auc(y, p):
    return roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan


def thr_metrics(y, p, thr=0.5):
    yh = p >= thr
    return dict(acc=np.mean(yh == y), sens=np.mean(yh[y == 1]) if (y == 1).any() else np.nan,
                spec=np.mean(~yh[y == 0]) if (y == 0).any() else np.nan)


def ece(y, p, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    return sum(abs(p[e == b].mean() - y[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any())


def rep_metrics(y, M):
    """Metrics averaged over repetitions (columns of M)."""
    out = {k: [] for k in ["auroc", "acc", "sens", "spec", "brier", "ece"]}
    for r in range(M.shape[1]):
        p = M[:, r]
        out["auroc"].append(auc(y, p))
        for k, v in thr_metrics(y, p).items():
            out[k].append(v)
        out["brier"].append(np.mean((p - y) ** 2))
        out["ece"].append(ece(y, p))
    return {k: float(np.nanmean(v)) for k, v in out.items()}


# ---------------------------------------------------------------- participant bootstrap
def boot_indices(subjects, n_boot, rng):
    """Replicates of row indices obtained by resampling participants (with all their scans)."""
    uniq, inv = np.unique(subjects, return_inverse=True)
    rows_by_subj = [np.where(inv == i)[0] for i in range(len(uniq))]
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        yield np.concatenate([rows_by_subj[i] for i in pick])


def ci(a):
    a = np.asarray(a)[~np.isnan(a)]
    return np.percentile(a, [2.5, 97.5]) if len(a) else (np.nan, np.nan)


# ---------------------------------------------------------------- DeLong (Sun & Xu 2014) and McNemar
def _midrank(x):
    j = np.argsort(x)
    z = x[j]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n)
    out[j] = t
    return out


def delong_paired(y, p1, p2):
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    aucs, v10, v01 = [], [], []
    for p in (p1, p2):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        a = (tz[:m].sum() - m * (m + 1) / 2) / (m * n)
        aucs.append(a)
        v10.append((tz[:m] - tx) / n)
        v01.append(1 - (tz[m:] - ty) / m)
    s10, s01 = np.cov(np.vstack(v10)), np.cov(np.vstack(v01))
    var = (s10[0, 0] + s10[1, 1] - 2 * s10[0, 1]) / m + (s01[0, 0] + s01[1, 1] - 2 * s01[0, 1]) / n
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return aucs[0] - aucs[1], 2 * stats.norm.sf(abs(z))


def mcnemar(y, p1, p2, thr=0.5):
    c1, c2 = (p1 >= thr) == y, (p2 >= thr) == y
    b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    return b, c, (stats.binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)


def nadeau_bengio(d, n_test, n_train):
    d = np.asarray(d)
    J = len(d)
    var = (1 / J + n_test / n_train) * d.var(ddof=1)
    t = d.mean() / np.sqrt(var)
    return t, 2 * stats.t.sf(abs(t), J - 1)


# ---------------------------------------------------------------- comparison
def compare(a, b, tracer, preds, n_boot, rng):
    pa, pb = preds[a], preds[b]
    pa, pb = pa[pa.tracer == tracer], pb[pb.tracer == tracer]
    Ma, Mb = oof_matrix(pa), oof_matrix(pb)
    ids = Ma.index.intersection(Mb.index)
    assert len(ids) == len(Ma) == len(Mb), "los modelos no se evaluaron en los mismos scans"
    meta = pa.drop_duplicates("image_id").set_index("image_id").loc[ids]
    y, subj = meta.class_label.values, meta.subject_id.values
    A, B = Ma.loc[ids].values, Mb.loc[ids].values

    d_auc = np.mean([auc(y, A[:, r]) - auc(y, B[:, r]) for r in range(N_REP)])
    d_acc = np.mean([thr_metrics(y, A[:, r])["acc"] - thr_metrics(y, B[:, r])["acc"] for r in range(N_REP)])
    bs_auc, bs_acc = [], []
    for idx in boot_indices(subj, n_boot, rng):
        yy = y[idx]
        bs_auc.append(np.mean([auc(yy, A[idx, r]) - auc(yy, B[idx, r]) for r in range(N_REP)]))
        bs_acc.append(np.mean([thr_metrics(yy, A[idx, r])["acc"] - thr_metrics(yy, B[idx, r])["acc"]
                               for r in range(N_REP)]))
    lo, hi = ci(bs_auc)
    alo, ahi = ci(bs_acc)
    dl, p_delong = delong_paired(y, A.mean(1), B.mean(1))
    b_, c_, p_mcn = mcnemar(y, A.mean(1), B.mean(1))

    # Nadeau–Bengio on the 25 split-level differences
    per = []
    for s in range(N_SPLITS):
        sa, sb = pa[pa.repeat * 5 + pa.fold == s], pb[pb.repeat * 5 + pb.fold == s]
        mm = sa.merge(sb, on="image_id", suffixes=("_a", "_b"))
        per.append(auc(mm.class_label_a.values, mm.prob_ad_a.values) - auc(mm.class_label_a.values, mm.prob_ad_b.values))
    n_test = len(pa) / N_SPLITS
    n_train = n_test * 0.65 / 0.20
    t_nb, p_nb = nadeau_bengio(per, n_test, n_train)

    return dict(comparacion=f"{a} − {b}", trazador=tracer, n_scans=len(ids), d_auroc=d_auc, ic95_lo=lo, ic95_hi=hi,
                no_inferior=lo > MARGIN, superior=lo > 0, equivalente=(lo > MARGIN) and (hi < -MARGIN),
                p_delong=p_delong, p_nadeau_bengio=p_nb, t_nadeau_bengio=t_nb,
                d_exactitud=d_acc, ic95_acc_lo=alo, ic95_acc_hi=ahi,
                mcnemar_b_a_acierta=b_, mcnemar_c_b_acierta=c_, p_mcnemar=p_mcn)


def model_table(preds, n_boot, rng):
    rows = []
    for model, p in preds.items():
        for tr in sorted(p.tracer.unique()):
            q = p[p.tracer == tr]
            M = oof_matrix(q)
            meta = q.drop_duplicates("image_id").set_index("image_id").loc[M.index]
            y, subj, A = meta.class_label.values, meta.subject_id.values, M.values
            est = rep_metrics(y, A)
            bs = [rep_metrics(y[i], A[i]) for i in boot_indices(subj, n_boot, rng)]
            row = dict(modelo=model, trazador=tr, n_scans=len(y))
            for k, v in est.items():
                lo, hi = ci([b[k] for b in bs])
                row.update({k: v, f"{k}_lo": lo, f"{k}_hi": hi})
            rows.append(row)
    return pd.DataFrame(rows)


def subgroups(preds):
    rows = []
    amy_lbl = {True: "A+", False: "A-"}
    for model, p in preds.items():
        for tr in sorted(p.tracer.unique()):
            q = p[p.tracer == tr].copy()
            q["amiloide"] = q.amyloid_positive_sujeto.map(amy_lbl)
            for col in ["periodo", "fabricante", "amiloide"]:
                for g, gq in q.groupby(col):
                    M = oof_matrix(gq)
                    y = gq.drop_duplicates("image_id").set_index("image_id").loc[M.index].class_label.values
                    m = rep_metrics(y, M.values)
                    rows.append(dict(modelo=model, trazador=tr, variable=col, grupo=g, n=len(y),
                                     n_ad=int(y.sum()), **{k: m[k] for k in ["auroc", "acc", "sens", "spec"]}))
    return pd.DataFrame(rows)


def calibration(preds, bins=10):
    rows = []
    for model, p in preds.items():
        for tr in sorted(p.tracer.unique()):
            q = p[p.tracer == tr]
            e = np.clip((q.prob_ad.values * bins).astype(int), 0, bins - 1)
            for b in range(bins):
                s = e == b
                if s.any():
                    rows.append(dict(modelo=model, trazador=tr, bin=b, n=int(s.sum()),
                                     prob_media=q.prob_ad.values[s].mean(), frac_ad=q.class_label.values[s].mean()))
    return pd.DataFrame(rows)


def main(a):
    rng = np.random.default_rng(SEED)
    out = os.path.join(BASE, "analysis", a.intensity)
    os.makedirs(out, exist_ok=True)
    print("Cargando predicciones:")
    preds, summ = load(a.intensity)
    if not preds:
        raise SystemExit("Ningún modelo tiene los 25 splits completos todavía.")

    mt = model_table(preds, a.boot, rng)
    mt.to_csv(os.path.join(out, "metricas_modelos.csv"), index=False)

    comps = []
    for jm in JOINT:  # primary (late_fusion) and secondary (others) comparisons against a single-tracer model
        for tr, sm in SINGLE.items():
            if jm in preds and sm in preds:
                c = compare(jm, sm, tr, preds, a.boot, rng)
                c["tipo"] = "primaria" if jm == "late_fusion" else "secundaria"
                comps.append(c)
    for jm in ["late_fusion", "feature_fusion", "film"]:  # ablation of the tracer indicator (R1-1a)
        for tr in SINGLE:
            if jm in preds and "pooled" in preds:
                c = compare(jm, "pooled", tr, preds, a.boot, rng)
                c["tipo"] = "ablación (sin margen)"
                c["no_inferior"] = c["superior"] = c["equivalente"] = np.nan
                comps.append(c)
    cp = pd.DataFrame(comps)
    if len(cp):
        cp.to_csv(os.path.join(out, "comparaciones.csv"), index=False)
    sg = subgroups(preds)
    sg.to_csv(os.path.join(out, "subgrupos.csv"), index=False)
    calibration(preds).to_csv(os.path.join(out, "calibracion.csv"), index=False)

    ep = pd.concat(s.assign(modelo=m) for m, s in summ.items())
    epochs = ep.groupby("modelo").agg(epoca_mejor_mediana=("best_epoch", "median"),
                                      epocas_max=("epochs_run", "max"), llegaron_al_tope=("hit_max_epochs", "sum"))
    epochs.to_csv(os.path.join(out, "epocas.csv"))

    f = lambda v, lo, hi: f"{v:.3f} [{lo:.3f}, {hi:.3f}]"
    md = ["# Resumen del análisis pre-registrado", "",
          f"Modelos con 25 splits: {', '.join(preds)}. Bootstrap: {a.boot} réplicas por sujeto.", "",
          "## Métricas por modelo (media de 5 repeticiones, IC 95 %)", "",
          "| Modelo | Trazador | n | AUROC | Exactitud | Sensibilidad | Especificidad | Brier |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in mt.iterrows():
        md.append(f"| {r.modelo} | {r.trazador} | {r.n_scans} | {f(r.auroc, r.auroc_lo, r.auroc_hi)} | "
                  f"{f(r.acc, r.acc_lo, r.acc_hi)} | {f(r.sens, r.sens_lo, r.sens_hi)} | "
                  f"{f(r.spec, r.spec_lo, r.spec_hi)} | {f(r.brier, r.brier_lo, r.brier_hi)} |")
    if len(cp):
        md += ["", f"## Comparaciones (ΔAUROC; no inferioridad si límite inferior > {MARGIN})", "",
               "| Tipo | Comparación | Trazador | ΔAUROC [IC 95 %] | No inferior | p DeLong | p Nadeau–Bengio | "
               "ΔExactitud [IC 95 %] | p McNemar |", "|---|---|---|---|---|---|---|---|---|"]
        for _, r in cp.iterrows():
            ni = "—" if pd.isna(r.no_inferior) else ("sí" if r.no_inferior else "no")
            md.append(f"| {r.tipo} | {r.comparacion} | {r.trazador} | {f(r.d_auroc, r.ic95_lo, r.ic95_hi)} | {ni} | "
                      f"{r.p_delong:.3g} | {r.p_nadeau_bengio:.3g} | "
                      f"{f(r.d_exactitud, r.ic95_acc_lo, r.ic95_acc_hi)} | {r.p_mcnemar:.3g} |")
    md += ["", "## Épocas", "", "| Modelo | Época mejor (mediana) | Épocas máx. | Llegaron al tope |", "|---|---|---|---|"]
    md += [f"| {m} | {r.epoca_mejor_mediana:.0f} | {r.epocas_max:.0f} | {int(r.llegaron_al_tope)} |"
           for m, r in epochs.iterrows()]
    open(os.path.join(out, "RESUMEN.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--intensity", default="suvr")
    ap.add_argument("--boot", type=int, default=2000)
    main(ap.parse_args())
