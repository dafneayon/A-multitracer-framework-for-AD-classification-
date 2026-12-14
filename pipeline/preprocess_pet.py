"""
Pipeline v2 de preprocesamiento PET (FDG y florbetapir/AV45) — revisión JMI-260582.
Todos los parámetros están en el diccionario PARAMS y se documentan en PREPROCESAMIENTO.md.

Pasos (idénticos para ambos trazadores, salvo ventana temporal y región de referencia):
  1. DICOM -> NIfTI (dcm2niix, con JSON de tiempos de frame)
  2. Selección de frames tardíos: FDG 30 min finales (30–60 p.i.), AV45 20 min finales (50–70 p.i.)
  3. Corrección de movimiento: registro rígido de cada frame a la media de los frames, y promedio
  4. Registro directo PET->plantilla (ANTs): centro de masa -> rígido -> afín -> SyN, métrica MI
  5. SUVR en espacio plantilla: voxel / media en VOI de referencia (pons FDG; cerebelo completo AV45)
  6. Máscara de cerebro (espacio plantilla) y DESPUÉS suavizado gaussiano 6 mm FWHM (mismo orden en ambos)
  7. QC: correlación con la plantilla, SUVR de referencia, montaje PNG

Uso:
  python preprocess_pet.py --image_id I239487            # un scan del master
  python preprocess_pet.py --index 0                     # fila 0 del master (para SLURM arrays)
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import nibabel as nib
from scipy import ndimage

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
TPL = os.path.join(BASE, "templates")

PARAMS = {
    "version": "v2.2",
    # FDG y AV45 usan la MISMA plantilla PET. La plantilla AV45 propia del estudio se probó y se descartó:
    # introducía error de registro dependiente del diagnóstico (ver PREPROCESAMIENTO.md). Se conserva solo
    # como opción experimental (--av45_template_estudio) para reproducir esa comparación.
    "template": os.path.join(TPL, "MNI152_PET_1mm.nii"),
    "template_av45": os.path.join(BASE, "experimentos", "AV45_template_v2.nii.gz"),
    "cortex_voi": os.path.join(TPL, "voi_cortex_centiloid.nii.gz"),
    "amyloid_threshold_suvr": 1.11,  # florbetapir, referencia cerebelo completo
    "brain_mask": os.path.join(TPL, "brain_mask_recuperada_de_FDG.nii.gz"),
    "ref_voi": {"FDG": os.path.join(TPL, "ref_pons_FDG.nii.gz"),
                "AV45": os.path.join(TPL, "ref_wholecerebellum_AV45.nii.gz")},
    # duración (s) de la ventana tardía a promediar, contada desde el final de la adquisición
    "late_window_s": {"FDG": 30 * 60, "AV45": 20 * 60},
    "motion_correction": {"type": "Rigid", "metric": "MI (Mattes)", "reference": "media de los frames seleccionados"},
    "registration": {
        "tool": "ANTsPy ants.registration",
        "initialization": "alineación por centro de masa",
        "type_of_transform": "SyN (rígido + afín + SyN)",
        "aff_metric": "mattes", "syn_metric": "mattes",
        "aff_iterations": (2100, 1200, 1200, 10), "aff_shrink_factors": (6, 4, 2, 1), "aff_smoothing_sigmas": (3, 2, 1, 0),
        "reg_iterations": (40, 20, 0), "grad_step": 0.2, "flow_sigma": 3, "total_sigma": 0,
        "interpolation_output": "linear",
        "random_seed": 42,
    },
    "smoothing_fwhm_mm": 6.0,
    "order": "SUVR -> máscara de cerebro -> suavizado (ambos trazadores)",
}

OUT_FINAL = os.path.join(BASE, "processed")
OUT_EXP = os.path.join(BASE, "experimentos", "processed_AV45_plantilla_AV45")
QC_FINAL = os.path.join(BASE, "qc", "preproc")
QC_EXP = os.path.join(BASE, "experimentos", "qc_AV45_plantilla_AV45")
DICOM_ROOT = os.path.join(BASE, "dicom")
MASTER = os.path.join(BASE, "cohort", "scans_master_v2.csv")


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Falló: {' '.join(cmd)}\n{r.stdout}\n{r.stderr}")
    return r.stdout


def dicom_to_nifti(dcm_dir, tmp):
    exe = shutil.which("dcm2niix") or os.path.join(os.path.dirname(sys.executable), "dcm2niix")
    run([exe, "-z", "y", "-b", "y", "-f", "pet", "-o", tmp, dcm_dir])
    niis = sorted(glob.glob(os.path.join(tmp, "*.nii.gz")))
    if not niis:
        raise RuntimeError("dcm2niix no produjo NIfTI")
    # si dcm2niix separa en varios archivos, usar el de más frames/vóxeles
    nii = max(niis, key=lambda p: np.prod(nib.load(p).shape))
    js = nii.replace(".nii.gz", ".json")
    meta = json.load(open(js)) if os.path.exists(js) else {}
    return nii, meta, len(niis)


def select_late_frames(img4d, meta, window_s):
    """Devuelve índices de los frames cuya suma de duración cubre los últimos `window_s` segundos."""
    n = img4d.shape[3] if img4d.ndim == 4 else 1
    if n == 1:
        return [0], "estática (1 frame)"
    dur = meta.get("FrameDuration")
    if not dur or len(dur) != n:
        return list(range(n)), "sin tiempos de frame en el JSON: se promedian todos"
    idx, acc = [], 0.0
    for i in reversed(range(n)):
        if acc >= window_s - 1:
            break
        idx.append(i)
        acc += dur[i]
    idx = sorted(idx)
    return idx, f"{len(idx)}/{n} frames tardíos ({acc / 60:.0f} min)"


def to_ants(arr, ref_nib):
    import ants
    img = ants.from_numpy(arr.astype(np.float32))
    # copiar geometría desde nibabel (RAS) a ANTs (LPS)
    aff = ref_nib.affine
    zooms = np.sqrt((aff[:3, :3] ** 2).sum(0))
    direction = aff[:3, :3] / zooms
    flip = np.diag([-1, -1, 1])
    img.set_spacing(tuple(float(z) for z in zooms))
    img.set_origin(tuple(float(o) for o in flip @ aff[:3, 3]))
    img.set_direction(flip @ direction)
    return img


def process(row, av45_template_estudio=False):
    import ants
    os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "4")
    os.environ["ANTS_RANDOM_SEED"] = str(PARAMS["registration"]["random_seed"])
    tracer, subject, image_id = row.tracer, row.subject, row.image_id
    if tracer == "AV45" and av45_template_estudio:  # experimento descartado, solo para reproducirlo
        template_path = PARAMS["template_av45"]
        out_dir, qc_dir = os.path.join(OUT_EXP, subject, image_id), QC_EXP
    else:
        template_path = PARAMS["template"]
        out_dir, qc_dir = os.path.join(OUT_FINAL, tracer, subject, image_id), QC_FINAL
    dcm_dir = os.path.join(DICOM_ROOT, tracer, subject, image_id)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(qc_dir, exist_ok=True)
    log = {"image_id": image_id, "subject": subject, "tracer": tracer, "dx": row.dx,
           "params_version": PARAMS["version"], "template": os.path.basename(template_path)}

    with tempfile.TemporaryDirectory() as tmp:
        # 1. DICOM -> NIfTI
        nii, meta, n_files = dicom_to_nifti(os.path.realpath(dcm_dir), tmp)
        raw = nib.load(nii)
        data = raw.get_fdata(dtype=np.float32)
        log.update(n_niftis=n_files, raw_shape=str(data.shape), raw_zooms=str(raw.header.get_zooms()),
                   manufacturer=meta.get("Manufacturer"), model=meta.get("ManufacturersModelName"))

        # 2. frames tardíos
        idx, frame_note = select_late_frames(data, meta, PARAMS["late_window_s"][tracer])
        log["frames"] = frame_note
        geo = nib.Nifti1Image(data[..., 0] if data.ndim == 4 else data, raw.affine)
        frames = [data[..., i] for i in idx] if data.ndim == 4 else [data]

        # 3. corrección de movimiento + promedio
        if len(frames) > 1:
            fx = [to_ants(f, geo) for f in frames]
            mean0 = ants.from_numpy(np.mean([f.numpy() for f in fx], 0), origin=fx[0].origin,
                                    spacing=fx[0].spacing, direction=fx[0].direction)
            moved, motion = [], []
            for f in fx:
                r = ants.registration(fixed=mean0, moving=f, type_of_transform="Rigid",
                                      aff_metric="mattes", random_seed=PARAMS["registration"]["random_seed"])
                moved.append(r["warpedmovout"].numpy())
                p = ants.read_transform(r["fwdtransforms"][0]).parameters
                motion.append(float(np.linalg.norm(p[-3:])))
            static = ants.from_numpy(np.mean(moved, 0), origin=fx[0].origin, spacing=fx[0].spacing,
                                     direction=fx[0].direction)
            log["motion_max_trans_mm"] = round(max(motion), 2)
        else:
            static = to_ants(frames[0], geo)
            log["motion_max_trans_mm"] = 0.0

        # 4. registro a la plantilla
        rp = PARAMS["registration"]
        tpl = ants.image_read(template_path)
        init = ants.affine_initializer(tpl, static, search_factor=180, radian_fraction=0.0, use_principal_axis=False,
                                       local_search_iterations=0)  # = traslación por centro de masa
        reg = ants.registration(fixed=tpl, moving=static, type_of_transform="SyN", initial_transform=init,
                                aff_metric=rp["aff_metric"], syn_metric=rp["syn_metric"],
                                aff_iterations=rp["aff_iterations"], aff_shrink_factors=rp["aff_shrink_factors"],
                                aff_smoothing_sigmas=rp["aff_smoothing_sigmas"], reg_iterations=rp["reg_iterations"],
                                grad_step=rp["grad_step"], flow_sigma=rp["flow_sigma"], total_sigma=rp["total_sigma"],
                                random_seed=rp["random_seed"])
        warped = ants.apply_transforms(fixed=tpl, moving=static, transformlist=reg["fwdtransforms"],
                                       interpolator=rp["interpolation_output"])
        tpl_nib = nib.load(template_path)
        pet_mni = warped.numpy().astype(np.float32)
        pet_mni[pet_mni < 0] = 0
        nib.save(nib.Nifti1Image(pet_mni, tpl_nib.affine), os.path.join(out_dir, "pet_mni.nii.gz"))
        for k, t in enumerate(reg["fwdtransforms"]):  # [Warp, Affine]
            name = "xfm_0_warp.nii.gz" if t.endswith("Warp.nii.gz") else f"xfm_{k}_affine.mat"
            shutil.copy(t, os.path.join(out_dir, name))
        # cuánto deforma SyN (para comparar AD vs CN y amiloide+ vs −): |log det J| medio en el cerebro
        warp = [t for t in reg["fwdtransforms"] if t.endswith("Warp.nii.gz")]
        if warp:
            jac = ants.create_jacobian_determinant_image(tpl, warp[0], do_log=True).numpy()
            brain_j = nib.load(PARAMS["brain_mask"]).get_fdata() > 0
            log["qc_mean_abs_logjac"] = round(float(np.abs(jac[brain_j]).mean()), 4)

    # 5. SUVR
    brain = nib.load(PARAMS["brain_mask"]).get_fdata() > 0
    ref = (nib.load(PARAMS["ref_voi"][tracer]).get_fdata() > 0) & brain
    ref_mean = float(pet_mni[ref].mean())
    suvr = pet_mni / ref_mean
    log["ref_mean_raw"] = ref_mean
    ctx = (nib.load(PARAMS["cortex_voi"]).get_fdata() > 0) & brain
    log["ctx_suvr"] = round(float(suvr[ctx].mean()), 4)
    # comprobación del trazador por la imagen (independiente de cabeceras): sustancia blanca / corteza.
    # FDG: corteza >> sustancia blanca (~0.6); florbetapir: sustancia blanca >= corteza (A- y A+)
    wm = nib.load(os.path.join(TPL, "roi_wm_centrum_semiovale.nii.gz")).get_fdata() > 0
    log["qc_wm_ctx_ratio"] = round(float(pet_mni[wm].mean() / max(pet_mni[ctx].mean(), 1e-6)), 3)
    if tracer == "AV45":
        log["amyloid_positive"] = bool(log["ctx_suvr"] >= PARAMS["amyloid_threshold_suvr"])
    # SUVR sin máscara ni suavizado (insumo para construir la plantilla AV45)
    nib.save(nib.Nifti1Image(suvr.astype(np.float32), tpl_nib.affine), os.path.join(out_dir, "pet_mni_suvr.nii.gz"))

    # 6. máscara -> suavizado
    sigma_vox = PARAMS["smoothing_fwhm_mm"] / (2 * np.sqrt(2 * np.log(2)))  # vóxel de 1 mm
    final = ndimage.gaussian_filter(np.where(brain, suvr, 0).astype(np.float32), sigma=sigma_vox)
    nib.save(nib.Nifti1Image(final.astype(np.float32), tpl_nib.affine),
             os.path.join(out_dir, "pet_mni_suvr_brain_smooth.nii.gz"))

    # 7. QC
    T = tpl_nib.get_fdata()
    # correlación con la plantilla: solo informativa para FDG (la plantilla tiene contraste tipo FDG;
    # en AV45 amiloide-negativo es negativa por diseño)
    log["qc_corr_template"] = round(float(np.corrcoef(T[brain], pet_mni[brain])[0, 1]), 3)
    # métrica válida para ambos trazadores: fracción de la señal de la cabeza que cae dentro de la máscara
    # de cerebro (un registro desplazado o girado la reduce)
    head = ndimage.binary_dilation(brain, iterations=15)
    log["qc_frac_signal_in_brain"] = round(float(pet_mni[brain].sum() / max(pet_mni[head].sum(), 1e-6)), 3)
    log["qc_suvr_median_brain"] = round(float(np.median(suvr[brain])), 3)
    log["qc_frac_brain_outside_fov"] = round(float((pet_mni[brain] <= 0).mean()), 3)
    save_montage(final, brain, os.path.join(qc_dir, f"{tracer}_{subject}_{image_id}.png"), log)
    json.dump(log, open(os.path.join(out_dir, "preproc_log.json"), "w"), indent=1, default=str)
    return log


def save_montage(vol, brain, path, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    c = [int(x) for x in ndimage.center_of_mass(brain)]
    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for a, sl in zip(ax, [vol[c[0]], vol[:, c[1]], vol[:, :, c[2]]]):
        a.imshow(sl.T, origin="lower", cmap="hot", vmin=0, vmax=np.percentile(vol[brain], 99.5))
        a.contour((sl > 0).T, [0.5], colors="cyan", linewidths=0.5)
        a.axis("off")
    fig.suptitle(f"{log['tracer']} {log['subject']} {log['image_id']} ({log['dx']}) | r_tpl={log['qc_corr_template']} "
                 f"| señal en cerebro={log['qc_frac_signal_in_brain']} "
                 f"| SUVR med={log['qc_suvr_median_brain']} | {log['frames']}", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=70)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--image_id")
    g.add_argument("--index", type=int)
    ap.add_argument("--av45_template_estudio", action="store_true",
                    help="Experimento descartado: registrar AV45 a la plantilla AV45 propia del estudio")
    args = ap.parse_args()
    master = pd.read_csv(MASTER)
    row = master[master.image_id == args.image_id].iloc[0] if args.image_id else master.iloc[args.index]
    try:
        res = process(row, av45_template_estudio=args.av45_template_estudio)
        print(json.dumps(res, default=str))
    except Exception as e:
        os.makedirs(os.path.join(BASE, "qc", "preproc_errors"), exist_ok=True)
        open(os.path.join(BASE, "qc", "preproc_errors", f"{row.image_id}.txt"), "w").write(str(e))
        raise
