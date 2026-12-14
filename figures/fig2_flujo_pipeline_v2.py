"""
Fig. 2 (v2) — (a) Diagrama de flujo de la cohorte en formato STARD (columna principal, cajas blancas, cambios de la
revisión como caja lateral, color solo para identificar el trazador). (b) Pipeline de preprocesamiento como tira de
imágenes reales del mismo participante CN de la Fig. 1 (corte sagital medio), una fila por trazador.
"""
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from nibabel.processing import resample_from_to
from scipy.ndimage import zoom

import estilo as E

E.setup()
D = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
NAT = os.path.join(D, "figuras", "datos_nativos")   # dcm2niix de dicom/<tr>/019_S_4835/<id> (paso 1)
INK, GR = "#333333", "#6B6B6B"
FDG_C, FBP_C = E.TRACER_C["FDG"], E.TRACER_C["AV45"]


def shade(c, f):
    c = np.array(plt.matplotlib.colors.to_rgb(c))
    return tuple(np.clip(c + (1 - c) * (f - 1), 0, 1))


def box(ax, x, y, w, h, head, body="", ec=GR, fc="white", accent=None, ls="-", fs=6.4, hfs=6.9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=0.7, ls=ls,
                                zorder=3))
    if accent:
        ax.add_patch(Rectangle((x, y), 1.1, h, fc=accent, ec="none", zorder=4))
    xt = x + (2.4 if accent else 1.8)
    ax.text(xt, y + h - 1.4, head, ha="left", va="top", fontsize=hfs, fontweight="bold", zorder=5,
            color=accent or INK)
    if body:
        ax.text(xt, y + h - 5.0, body, ha="left", va="top", fontsize=fs, zorder=5, linespacing=1.35, color=INK)


def arrow(ax, p0, p1, color=GR, lw=0.8, conn="arc3"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, color=color, lw=lw, zorder=2,
                                 shrinkA=0, shrinkB=0, connectionstyle=conn))


fig = plt.figure(figsize=(E.W2, 7.0))
# ===================================================================== (a) STARD
ax = fig.add_axes([0.0, 0.44, 1.0, 0.56])
ax.set_xlim(0, 100)
ax.set_ylim(0, 68)
ax.axis("off")
E.panel(ax, "a", x=0.0, y=0.985)
X0, W = 14, 54            # columna principal
box(ax, X0, 49.0, W, 13.0, "ADNI Image and Data Archive",
    "Participants with an AD or CN baseline diagnosis and FDG and/or\nflorbetapir PET; most recent scan per participant and tracer;\nlate-frame series (FDG 30–60 min, florbetapir 50–70 min)")
arrow(ax, (X0 + W / 2, 49.0), (X0 + W / 2, 40.5))
box(ax, X0, 28.5, W, 12.0, "Analysed cohort: 858 scans, 601 participants",
    "216 AD, 385 CN · 257 participants with both tracers\nOne scan per participant and tracer; metadata verified\n"
    "against IDA and DICOM headers")
for x, tr, col, head, body in [
        (1, "FDG", FDG_C, "FDG: 471 scans (211 AD, 260 CN)",
         "2005–10: 91 · 2011–16: 296 · 2017+: 84\nGE 227 · Siemens 170 · Philips 73 · other 1"),
        (51, "AV45", FBP_C, "Florbetapir: 387 scans (115 AD, 272 CN)",
         "2011–16: 223 (90 AD) · 2017+: 164 (25 AD)\nGE 177 · Siemens 150 · Philips 59 · other 1")]:
    box(ax, x, 12.5, 48, 10.5, head, body, ec=col, accent=col, fc=shade(col, 1.9))
    ax.plot([X0 + W / 2, X0 + W / 2, x + 24], [28.5, 25.8, 25.8], color=GR, lw=0.8, zorder=2)
    arrow(ax, (x + 24, 25.8), (x + 24, 23.0))
box(ax, 1, 0.5, 98, 9.0, "Evaluation: 5 × 5 repeated participant-level cross-validation",
    "65 % training · 15 % validation (early stopping) · 20 % test; identical splits for all models; "
    "a participant's FDG\nand florbetapir scans always fall in the same partition")
for x in (25, 75):
    arrow(ax, (x, 12.5), (x, 9.5))

# ===================================================================== (b) pipeline
STEPS = ["1  DICOM → NIfTI\n(native, all frames)", "2  Late frames,\nmotion-corrected mean",
         "3  Affine + SyN to\nMNI152 PET template", "4  SUVR\n(reference VOI)", "5  Brain mask,\n6 mm FWHM smoothing",
         "6  Network input\n128³, SUVR/2.5 → [0, 1]"]
CASES = [("FDG", "I317883", FDG_C, "ref_pons_FDG.nii.gz", "pons"),
         ("AV45", "I318820", FBP_C, "ref_wholecerebellum_AV45.nii.gz", "whole cerebellum")]
tpl = nib.load(os.path.join(D, "templates", "MNI152_PET_1mm.nii"))
xmid = int(round((np.linalg.inv(tpl.affine) @ np.array([0, 0, 0, 1]))[0]))


def sag_native(img4d, frame=None):
    can = nib.as_closest_canonical(img4d)
    v = can.get_fdata()
    v = v[..., frame] if frame is not None else v.mean(-1)
    z = can.header.get_zooms()[:3]
    return np.rot90(v[v.shape[0] // 2]), z


def sag_mni(path, x=xmid):
    v = nib.load(path).get_fdata()
    return np.rot90(v[x])


def square(a, fill=np.nan):
    """Rellena a cuadrado (fondo negro) para que todas las miniaturas tengan el mismo tamaño."""
    h, w = a.shape
    n = max(h, w)
    out = np.full((n, n), fill, dtype=float)
    out[(n - h) // 2:(n - h) // 2 + h, (n - w) // 2:(n - w) // 2 + w] = a
    return out


def crop(a, ref=None, thr=0.08, pad=4):
    r = a if ref is None else ref
    m = r > thr * np.nanmax(r)
    rr, cc = np.where(m)
    return (slice(max(rr.min() - pad, 0), rr.max() + pad), slice(max(cc.min() - pad, 0), cc.max() + pad))


gs = fig.add_gridspec(2, 6, left=0.075, right=0.995, bottom=0.01, top=0.355, wspace=0.05, hspace=0.06)
fig.text(0.0, 0.425, "(b)", fontsize=9, fontweight="bold", va="top")
for r, (tr, iid, col, ref, refname) in enumerate(CASES):
    nat = nib.load(os.path.join(NAT, f"{iid}.nii.gz"))
    pdir = os.path.join(D, "processed", tr, "019_S_4835", iid)
    mni = sag_mni(os.path.join(pdir, "pet_mni.nii.gz"))
    suvr = sag_mni(os.path.join(pdir, "pet_mni_suvr.nii.gz"))
    smo = sag_mni(os.path.join(pdir, "pet_mni_suvr_brain_smooth.nii.gz"))
    refm = sag_mni(os.path.join(D, "templates", ref)) > 0.5
    tplm = sag_mni(os.path.join(D, "templates", "MNI152_PET_1mm.nii"))
    sl = crop(mni, mni)
    v3 = nib.load(os.path.join(pdir, "pet_mni_suvr_brain_smooth.nii.gz")).get_fdata()
    inp = np.clip(zoom(v3, [128 / s for s in v3.shape], order=1) / 2.5, 0, 1)
    inp = np.rot90(inp[int(round(xmid * 128 / v3.shape[0]))])
    nat_frames, z = sag_native(nat, 0), None
    f0, zz = sag_native(nat, 0)
    mean, _ = sag_native(nat)
    asp = zz[2] / zz[1]
    iso = lambda im: zoom(im, (asp, 1), order=1)
    mean_i = iso(mean)
    sc = crop(mean_i, mean_i)
    mean_sq = square(mean_i[sc])
    maskm = sag_mni(os.path.join(D, "templates", "brain_mask_recuperada_de_FDG.nii.gz")) > 0.5
    for c in range(6):
        a = fig.add_subplot(gs[r, c])
        a.set_facecolor("black")
        a.set_xticks([])
        a.set_yticks([])
        for s_ in a.spines.values():
            s_.set_visible(True)
            s_.set_color(col if c == 0 else "#BBBBBB")
            s_.set_linewidth(1.2 if c == 0 else 0.5)
        if c == 0:
            n = nat.shape[3]
            vmax = np.nanpercentile(mean_sq, 99.5)
            L = mean_sq.shape[0]
            off = 0.09 * L
            for k in range(min(n, 3) - 1, -1, -1):
                fr = square(iso(sag_native(nat, n - 1 - k)[0])[sc], fill=0.0)
                x0, y0 = k * off, (2 - k) * off
                a.imshow(fr, cmap="gray", vmin=0, vmax=vmax, extent=(x0, x0 + L, y0 + L, y0), zorder=3 - k)
                a.add_patch(Rectangle((x0, y0), L, L, fc="none", ec="#9A9A9A", lw=0.4, zorder=3 - k))
            a.set_xlim(-0.02 * L, L + 2 * off + 0.02 * L)
            a.set_ylim(L + 2 * off + 0.02 * L, -0.02 * L)
            a.text(0.96, 0.04, f"{n} frames", transform=a.transAxes, ha="right", va="bottom", color="white",
                   fontsize=5.6, zorder=6)
        elif c == 1:
            a.imshow(mean_sq, cmap="gray", vmin=0, vmax=np.nanpercentile(mean_sq, 99.5))
        elif c == 2:
            a.imshow(square(mni[sl]), cmap="gray", vmin=0, vmax=np.percentile(mni, 99.7))
            a.contour(square(maskm[sl], fill=0), levels=[0.5], colors=["#FFD34D"], linewidths=0.6)
            a.text(0.04, 0.04, "template brain", transform=a.transAxes, ha="left", va="bottom", color="#FFD34D",
                   fontsize=5.6)
        elif c == 3:
            a.imshow(square(suvr[sl]), cmap="jet", vmin=0, vmax=2.5)
            a.contour(square(refm[sl].astype(float), fill=0), levels=[0.5], colors=["white"], linewidths=0.7)
            a.text(0.04, 0.04, refname, transform=a.transAxes, ha="left", va="bottom", color="white", fontsize=5.6)
        elif c == 4:
            a.imshow(np.ma.masked_invalid(square(np.where(smo[sl] > 0, smo[sl], np.nan))), cmap="jet", vmin=0,
                     vmax=2.5)
        else:
            si = crop(inp, inp, thr=0.05, pad=2)
            a.imshow(np.ma.masked_invalid(square(np.where(inp[si] > 0, inp[si], np.nan))), cmap="jet", vmin=0,
                     vmax=1)
            a.text(0.96, 0.04, "128 × 128", transform=a.transAxes, ha="right", va="bottom", color="white",
                   fontsize=5.6)
        if r == 0:
            a.set_title(STEPS[c], fontsize=6.2, pad=3, linespacing=1.15, loc="left")
        if c == 0:
            a.set_ylabel("FDG" if tr == "FDG" else "Florbetapir", fontsize=7, fontweight="bold", color=col,
                         labelpad=4)
fig.text(0.995, 0.425, "Mid-sagittal slice of the CN participant in Fig. 1; same steps and parameters for both tracers",
         ha="right", va="top", fontsize=6.0, style="italic", color="#555555")
E.save(fig, "Fig2_flujo_y_preprocesamiento_v2")
