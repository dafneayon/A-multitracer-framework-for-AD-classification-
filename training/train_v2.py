"""
Entrenamiento v2 (revisión JMI-260582). Un split (de splits_v2.csv) y un modelo por ejecución.

Modelos (--model), todos con el mismo backbone SFCN e hiperparámetros:
  fdg            SFCN solo con FDG
  amy            SFCN solo con florbetapir
  pooled         SFCN con ambos trazadores, SIN indicador de trazador              (R1-1a)
  late_fusion    modelo del paper: logits del SFCN + embedding del trazador -> MLP  (modelo original)
  feature_fusion features de 64-d del SFCN + embedding del trazador -> MLP          (R1-1c)
  film           el trazador modula cada bloque convolucional (FiLM)               (R1-1c, R1-4c)

Cambios respecto al código original (y comentario del revisor que atienden):
  - splits compartidos por todos los modelos, a nivel de sujeto (R1-2b)
  - mismo máximo de épocas, paciencia, lr, weight decay y batch para todos (R1-6a, R1-6b)
  - dropout sobre el vector de 64 features, no sobre los 2 logits (R1-8d)
  - intensidad: SUVR / 2.5 recortado a [0, 1] (constante fija común) en lugar de ScaleIntensity (R1-8c);
    --intensity scaleintensity reproduce el comportamiento original como análisis de sensibilidad
  - se guardan logits, probabilidades, features de 64-d y época de parada por scan (R1-2, R1-1d, R1-6c)
  - umbral de decisión elegido en validación por trazador (Youden), además del 0.5 por defecto (R1-6c)
  - modelos con ambos trazadores: cada batch de entrenamiento lleva mitad FDG y mitad AV45 (R1-6d); las
    clases no se balancean (el umbral de validación por trazador corrige la calibración)

Uso: python train_v2.py --model late_fusion --split_id 0 [--intensity suvr|scaleintensity]
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.data import CacheDataset, DataLoader
from monai.transforms import Compose, EnsureChannelFirstd, LoadImaged, Lambdad, Resized, ScaleIntensityd
from sklearn.metrics import roc_auc_score, roc_curve

BASE = os.path.join(os.environ.get("DATA_ROOT", os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))), "training")
HP = dict(batch_size=6, lr=1e-4, weight_decay=5e-4, max_epochs=200, patience=8, image_size=(128, 128, 128),
          suvr_divisor=2.5, embed_dim=8, head_hidden=32, head_dropout=0.5, feature_dropout=0.5,
          block_dropout=0.5, film_embed=16, seed_base=1000)


# ---------------------------------------------------------------- modelo
class SFCNBackbone(nn.Module):
    """SFCN (InstanceNorm, 5 bloques conv + proyección a 64) que devuelve un vector de 64 features.
    Con film=True, cada bloque se modula por gamma/beta derivados del trazador (FiLM)."""
    CH = [32, 64, 128, 256, 256]

    def __init__(self, film=False):
        super().__init__()
        ins = [1] + self.CH[:-1]
        self.convs = nn.ModuleList(nn.Conv3d(i, o, 3, padding=1) for i, o in zip(ins, self.CH))
        self.norms = nn.ModuleList(nn.InstanceNorm3d(o) for o in self.CH)
        self.pool = nn.MaxPool3d(2)
        self.drop_block = nn.Dropout3d(HP["block_dropout"])
        self.conv6 = nn.Conv3d(256, 64, 1)
        self.norm6 = nn.InstanceNorm3d(64)
        self.film = film
        if film:
            self.tracer_emb = nn.Embedding(2, HP["film_embed"])
            self.film_layers = nn.ModuleList(nn.Linear(HP["film_embed"], 2 * c) for c in self.CH + [64])
            for fl in self.film_layers:  # inicia como identidad (gamma=0 -> escala 1, beta=0)
                nn.init.zeros_(fl.weight)
                nn.init.zeros_(fl.bias)

    def _mod(self, x, k, e):
        if not self.film:
            return x
        g, b = self.film_layers[k](e).chunk(2, dim=1)
        return x * (1 + g[..., None, None, None]) + b[..., None, None, None]

    def forward(self, x, tracer=None):
        e = self.tracer_emb(tracer) if self.film else None
        for k, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            x = F.relu(self._mod(norm(conv(x)), k, e))
            x = self.pool(x)
            if k < 4:
                x = self.drop_block(x)
        x = F.relu(self._mod(self.norm6(self.conv6(x)), 5, e))
        return F.adaptive_avg_pool3d(x, 1).flatten(1)  # [B, 64]


class Net(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.backbone = SFCNBackbone(film=(kind == "film"))
        self.feat_drop = nn.Dropout(HP["feature_dropout"])
        if kind in ("fdg", "amy", "pooled", "film", "late_fusion"):
            self.classifier = nn.Linear(64, 2)
        if kind in ("late_fusion", "feature_fusion"):
            self.emb = nn.Embedding(2, HP["embed_dim"])
            n_in = (2 if kind == "late_fusion" else 64) + HP["embed_dim"]
            self.head = nn.Sequential(nn.Linear(n_in, HP["head_hidden"]), nn.ReLU(),
                                      nn.Dropout(HP["head_dropout"]), nn.Linear(HP["head_hidden"], 2))

    def forward(self, x, tracer):
        f = self.backbone(x, tracer)
        z = self.feat_drop(f)
        if self.kind == "late_fusion":
            return self.head(torch.cat([self.classifier(z), self.emb(tracer)], 1)), f
        if self.kind == "feature_fusion":
            return self.head(torch.cat([z, self.emb(tracer)], 1)), f
        return self.classifier(z), f


# ---------------------------------------------------------------- datos
def make_transforms(intensity):
    t = [LoadImaged(keys="img", image_only=True), EnsureChannelFirstd(keys="img")]
    if intensity == "suvr":
        t.append(Lambdad(keys="img", func=lambda v: (v / HP["suvr_divisor"]).clamp(0, 1)))
    else:
        t.append(ScaleIntensityd(keys="img"))
    t.append(Resized(keys="img", spatial_size=HP["image_size"]))
    return Compose(t)


class BalancedTracerBatchSampler(torch.utils.data.Sampler):
    """Cada batch tiene la mitad de scans FDG y la mitad AV45 (R1-6d). En cada época se recorren todos los
    scans del trazador mayoritario; el minoritario se baraja y se reutiliza (remuestreo) hasta igualarlo."""

    def __init__(self, tracers, batch_size, seed):
        self.groups = [np.where(np.asarray(tracers) == t)[0] for t in (0, 1)]
        self.half = batch_size // 2
        self.rng = np.random.default_rng(seed)
        self.n_batches = int(np.ceil(max(len(g) for g in self.groups) / self.half))

    def __len__(self):
        return self.n_batches

    def __iter__(self):
        need = self.n_batches * self.half
        streams = []
        for g in self.groups:
            reps = [self.rng.permutation(g) for _ in range(int(np.ceil(need / len(g))))]
            streams.append(np.concatenate(reps)[:need])
        for b in range(self.n_batches):
            sl = slice(b * self.half, (b + 1) * self.half)
            batch = np.concatenate([streams[0][sl], streams[1][sl]])
            yield self.rng.permutation(batch).tolist()


def make_loader(df, tf, shuffle, seed, balance_tracer=False, steps_per_epoch=None):
    items = [dict(img=r.Filepath, label=int(r.class_label), tracer=int(r.Modality), idx=int(i))
             for i, r in df.iterrows()]
    ds = CacheDataset(items, transform=tf, cache_rate=1.0, num_workers=4, progress=False)
    if balance_tracer:
        bs = BalancedTracerBatchSampler([it["tracer"] for it in items], HP["batch_size"], seed)
        return DataLoader(ds, batch_sampler=bs, num_workers=2)
    g = torch.Generator().manual_seed(seed)
    if steps_per_epoch:  # época de tamaño fijo en pasos (muestreo con reemplazo), p. ej. para la curva de aprendizaje
        smp = torch.utils.data.RandomSampler(ds, replacement=True, num_samples=steps_per_epoch * HP["batch_size"],
                                             generator=g)
        return DataLoader(ds, batch_size=HP["batch_size"], sampler=smp, num_workers=2)
    return DataLoader(ds, batch_size=HP["batch_size"], shuffle=shuffle, num_workers=2, generator=g)


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    out = {"idx": [], "logits": [], "feats": [], "loss": []}
    for b in loader:
        x, y, t = b["img"].to(dev), b["label"].to(dev), b["tracer"].to(dev)
        lg, f = model(x, t)
        out["idx"].append(b["idx"].numpy())
        out["logits"].append(lg.cpu().numpy())
        out["feats"].append(f.cpu().numpy())
        out["loss"].append(F.cross_entropy(lg, y, reduction="none").cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    tp, tn = int(((yhat == 1) & (y == 1)).sum()), int(((yhat == 0) & (y == 0)).sum())
    fp, fn = int(((yhat == 1) & (y == 0)).sum()), int(((yhat == 0) & (y == 1)).sum())
    return dict(n=len(y), acc=(tp + tn) / len(y), sens=tp / max(tp + fn, 1), spec=tn / max(tn + fp, 1),
                auroc=roc_auc_score(y, p) if len(set(y)) == 2 else float("nan"),
                brier=float(np.mean((p - y) ** 2)), tp=tp, tn=tn, fp=fp, fn=fn)


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p)
    return float(th[np.argmax(tpr - fpr)])


# ---------------------------------------------------------------- main
def main(a):
    seed = HP["seed_base"] + a.split_id
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(os.path.join(BASE, "df_both_v2.csv"))
    if a.model == "fdg":
        df = df[df.tracer == "FDG"]
    elif a.model == "amy":
        df = df[df.tracer == "AV45"]
    if a.splits_file is None:  # experimento principal: splits_v2 a nivel de sujeto
        sp = pd.read_csv(os.path.join(BASE, "splits_v2.csv"))
        sp = sp[sp.split_id == a.split_id]
        df = df.merge(sp[["subject_id", "partition", "repeat", "fold"]], on="subject_id")
        out_dir = os.path.join(BASE, "runs", f"{a.model}_{a.intensity}", f"split{a.split_id:02d}")
    else:  # experimentos adicionales: particiones a nivel de scan; los scans no listados no se usan
        sp = pd.read_csv(os.path.join(BASE, a.splits_file))
        sp = sp[sp.split_id == a.split_id]
        config = sp.config.iloc[0]
        df = df.merge(sp[["image_id", "partition", "repeat", "fold"]], on="image_id").reset_index(drop=True)
        out_dir = os.path.join(BASE, a.exp, f"{a.model}_{a.intensity}", config, f"split{a.split_id:02d}")
    if os.path.exists(os.path.join(out_dir, "summary.json")):
        print(f"ya existe {out_dir}/summary.json; nada que hacer")
        return
    os.makedirs(out_dir, exist_ok=True)

    tf = make_transforms(a.intensity)
    t0 = time.time()
    two_tracers = a.model not in ("fdg", "amy")
    loaders = {p: make_loader(df[df.partition == p], tf, p == "train", seed,
                              balance_tracer=(p == "train" and two_tracers),
                              steps_per_epoch=a.steps_per_epoch if p == "train" else None)
               for p in ["train", "val", "test"]}
    print(f"[{a.model} | split {a.split_id}] train {len(loaders['train'].dataset)} val {len(loaders['val'].dataset)} "
          f"test {len(loaders['test'].dataset)} | caché en {time.time() - t0:.0f}s", flush=True)

    model = Net(a.model).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=HP["lr"], weight_decay=HP["weight_decay"])
    best, best_ep, wait, hist = float("inf"), 0, 0, []
    ckpt = os.path.join(out_dir, "best.pt")
    for ep in range(1, HP["max_epochs"] + 1):
        model.train()
        tr_loss = []
        for b in loaders["train"]:
            x, y, t = b["img"].to(dev), b["label"].to(dev), b["tracer"].to(dev)
            opt.zero_grad()
            loss = F.cross_entropy(model(x, t)[0], y)
            loss.backward()
            opt.step()
            tr_loss.append(loss.item())
        v = predict(model, loaders["val"], dev)
        vl = float(v["loss"].mean())
        hist.append(dict(epoch=ep, train_loss=float(np.mean(tr_loss)), val_loss=vl))
        if vl < best:
            best, best_ep, wait = vl, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            wait += 1
        print(f"ep {ep:03d} train {hist[-1]['train_loss']:.4f} val {vl:.4f} best {best:.4f}@{best_ep} wait {wait}",
              flush=True)
        if wait >= HP["patience"]:
            break
    pd.DataFrame(hist).to_csv(os.path.join(out_dir, "history.csv"), index=False)

    model.load_state_dict(torch.load(ckpt, map_location=dev))
    preds = []
    for part in ["val", "test"]:
        r = predict(model, loaders[part], dev)
        sub = df.loc[r["idx"]].copy()
        sub["logit0"], sub["logit1"] = r["logits"][:, 0], r["logits"][:, 1]
        sub["prob_ad"] = torch.softmax(torch.tensor(r["logits"]), 1)[:, 1].numpy()
        preds.append(sub)
        if part == "test":
            np.savez_compressed(os.path.join(out_dir, "test_features.npz"), image_id=sub.image_id.values,
                                feats=r["feats"])
    pr = pd.concat(preds)
    keep = ["image_id", "subject_id", "tracer", "dx", "class_label", "partition", "repeat", "fold", "periodo",
            "fabricante", "amyloid_positive_sujeto", "logit0", "logit1", "prob_ad"]
    pr[keep].to_csv(os.path.join(out_dir, "predictions.csv"), index=False)

    summ = dict(model=a.model, intensity=a.intensity, split_id=a.split_id, balance_tracer=two_tracers,
                splits_file=a.splits_file or "splits_v2.csv", steps_per_epoch=a.steps_per_epoch,
                best_epoch=best_ep, epochs_run=len(hist),
                hit_max_epochs=len(hist) == HP["max_epochs"], best_val_loss=best, n_params=n_params, hp=HP,
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                slurm_partition=os.environ.get("SLURM_JOB_PARTITION", ""))
    val, test = pr[pr.partition == "val"], pr[pr.partition == "test"]
    for tr in sorted(test.tracer.unique()):
        vt, tt = val[val.tracer == tr], test[test.tracer == tr]
        thr = youden(vt.class_label.values, vt.prob_ad.values)
        summ[f"thr_val_{tr}"] = thr
        summ[f"test_{tr}_0.5"] = metrics(tt.class_label.values, tt.prob_ad.values, 0.5)
        summ[f"test_{tr}_valthr"] = metrics(tt.class_label.values, tt.prob_ad.values, thr)
    summ["test_all_0.5"] = metrics(test.class_label.values, test.prob_ad.values, 0.5)
    json.dump(summ, open(os.path.join(out_dir, "summary.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v for k, v in summ.items() if k.startswith("test_") or k in ("best_epoch", "n_params")},
                     default=float, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["fdg", "amy", "pooled", "late_fusion", "feature_fusion", "film"])
    ap.add_argument("--split_id", type=int, required=True)
    ap.add_argument("--intensity", default="suvr", choices=["suvr", "scaleintensity"])
    ap.add_argument("--splits_file", default=None, help="p. ej. splits_lomo.csv o splits_lc.csv (nivel de scan)")
    ap.add_argument("--steps_per_epoch", type=int, default=None,
                    help="fija los pasos por época (paciencia y máximo de épocas pasan a contarse en esos pasos)")
    ap.add_argument("--exp", default="runs", help="carpeta de salida para --splits_file (runs_lomo, runs_lc)")
    main(ap.parse_args())
