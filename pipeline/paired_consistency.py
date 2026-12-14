"""
Consistency of the FDG and AV45 registrations in the same participant and visit (response to R1-7a).

Idea: FDG and AV45 scans from the same visit show the same anatomy. If both registrations to the template were
perfect, a template point x would fall on the SAME anatomical point in the two native images.
  1. The native static images are reconstructed (same steps 1–3 as the pipeline).
  2. Rigid intra-subject registration AV45 -> FDG (Mattes MI): R.
  3. For brain points x in the template (4 mm grid):
       p_fdg  = T_fdg(x)        (template -> native FDG)
       p_av45 = T_av45(x)       (template -> native AV45)
       discrepancy(x) = || R(p_fdg) - p_av45 ||   (mm)
  4. The mean discrepancy and its 95th percentile are reported per participant, for AV45 pass 1 (PET template)
     and pass 2 (AV45 template), with the same R. A template that reduces tracer- or status-dependent error
     should reduce the discrepancy and its difference between groups.
Usage: python paired_consistency.py --index N   (row of cohort/pares_misma_visita.csv)
"""
import argparse
import glob
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd
import nibabel as nib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_pet import PARAMS, DICOM_ROOT, dicom_to_nifti, select_late_frames, to_ants  # noqa: E402

BASE = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
OUT = os.path.join(BASE, "qc", "paired_consistency")


def make_static(tracer, subject, image_id):
    """Steps 1–3 of the pipeline: DICOM->NIfTI, late frames, motion correction and averaging."""
    import ants
    dcm_dir = os.path.realpath(os.path.join(DICOM_ROOT, tracer, subject, image_id))
    with tempfile.TemporaryDirectory() as tmp:
        nii, meta, _ = dicom_to_nifti(dcm_dir, tmp)
        raw = nib.load(nii)
        data = raw.get_fdata(dtype=np.float32)
    idx, _ = select_late_frames(data, meta, PARAMS["late_window_s"][tracer])
    geo = nib.Nifti1Image(data[..., 0] if data.ndim == 4 else data, raw.affine)
    frames = [data[..., i] for i in idx] if data.ndim == 4 else [data]
    fx = [to_ants(f, geo) for f in frames]
    if len(fx) == 1:
        return fx[0]
    mean0 = ants.from_numpy(np.mean([f.numpy() for f in fx], 0), origin=fx[0].origin,
                            spacing=fx[0].spacing, direction=fx[0].direction)
    moved = [ants.registration(fixed=mean0, moving=f, type_of_transform="Rigid", aff_metric="mattes",
                               random_seed=PARAMS["registration"]["random_seed"])["warpedmovout"].numpy()
             for f in fx]
    return ants.from_numpy(np.mean(moved, 0), origin=fx[0].origin, spacing=fx[0].spacing,
                           direction=fx[0].direction)


def xfms(root, tracer, subject, image_id):
    d = os.path.join(root, tracer, subject, image_id)
    warp = glob.glob(os.path.join(d, "xfm_*warp.nii.gz"))
    aff = glob.glob(os.path.join(d, "xfm_*affine.mat"))
    if not warp or not aff:
        raise RuntimeError(f"faltan transformaciones en {d}")
    return [warp[0], aff[0]]  # same order as ANTs fwdtransforms: [Warp, Affine]


def main(i):
    import ants
    os.environ["ANTS_RANDOM_SEED"] = str(PARAMS["registration"]["random_seed"])
    pr = pd.read_csv(os.path.join(BASE, "cohort", "pares_misma_visita.csv")).iloc[i]
    os.makedirs(OUT, exist_ok=True)

    fdg = make_static("FDG", pr.subject, pr.image_id_fdg)
    av = make_static("AV45", pr.subject, pr.image_id_av45)
    rig = ants.registration(fixed=fdg, moving=av, type_of_transform="Rigid", aff_metric="mattes",
                            random_seed=PARAMS["registration"]["random_seed"])

    # brain points in the template, 4 mm grid, in LPS physical coordinates (ANTs convention)
    tpl = nib.load(PARAMS["template"])
    brain = nib.load(PARAMS["brain_mask"]).get_fdata() > 0
    ijk = np.argwhere(brain)
    ijk = ijk[(ijk % 4 == 0).all(1)]
    ras = nib.affines.apply_affine(tpl.affine, ijk)
    pts = pd.DataFrame({"x": -ras[:, 0], "y": -ras[:, 1], "z": ras[:, 2]})

    p_fdg = ants.apply_transforms_to_points(3, pts, xfms(os.path.join(BASE, "processed"), "FDG",
                                                         pr.subject, pr.image_id_fdg))
    p_fdg_in_av = ants.apply_transforms_to_points(3, p_fdg, rig["fwdtransforms"])
    res = {"subject": pr.subject, "dx": pr.dx, "dias_entre_scans": int(pr.dias), "n_puntos": len(pts)}
    # pass1 = PET template (final version, processed/AV45); pass2 = AV45 template (rejected experiment)
    for tag, av_dir in [("pasada1", os.path.join(BASE, "processed", "AV45")),
                        ("pasada2", os.path.join(BASE, "experimentos", "processed_AV45_plantilla_AV45"))]:
        p_av = ants.apply_transforms_to_points(3, pts, xfms(av_dir, "", pr.subject, pr.image_id_av45))
        dist = np.linalg.norm(p_fdg_in_av[["x", "y", "z"]].values - p_av[["x", "y", "z"]].values, axis=1)
        res[f"disc_media_mm_{tag}"] = round(float(dist.mean()), 3)
        res[f"disc_p95_mm_{tag}"] = round(float(np.percentile(dist, 95)), 3)
    json.dump(res, open(os.path.join(OUT, f"{pr.subject}.json"), "w"))
    print(json.dumps(res))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, required=True)
    main(ap.parse_args().index)
