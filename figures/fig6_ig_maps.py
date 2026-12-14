"""
Fig. 6 — Attribution maps (Integrated Gradients), AD − CN, on axial slices over the MNI152 T1 template, in the style
of Fig. 4 of the submitted version (black background, L/R, z in MNI mm, colour bar).
Rows: (a) pooled · FDG, (b) single-tracer FDG, (c) pooled · florbetapir, (d) single-tracer florbetapir (R1-5e).
Map = mean over AD scans − mean over CN scans of the IG attribution (AD log-odds per voxel), each scan explained by
the model of the split in which it was tested, averaged over the 5 repetitions. Resampled from 128³ to the 1 mm grid
(linear interpolation). Common scale per tracer (pooled and single-tracer models share the scale); display threshold
= 20% of the 99.5th percentile of |attribution| of the tracer (R1-5c). Red: towards AD; blue: towards CN.
"""
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from nilearn import datasets, image
from scipy.ndimage import gaussian_filter, zoom

import figstyle as E

E.setup()
EX = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "explain/out/maps")
B = os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2"))
ref = nib.load(os.path.join(B, "templates/MNI152_PET_1mm.nii"))
t1 = image.resample_to_img(datasets.load_mni152_template(resolution=1), ref, interpolation="continuous",
                           force_resample=True, copy_header=True).get_fdata()
brain = nib.load(os.path.join(B, "templates/atlas/atlas_HO_110.nii.gz")).get_fdata() > 0
pet_mask = ref.get_fdata() > 0.2 * ref.get_fdata().max()
mask = brain | pet_mask
inv = np.linalg.inv(ref.affine)


def amap(prefix, tr):
    m = np.mean([np.load(os.path.join(EX, f"{prefix}_{tr}_AD_rep{r}.npy")) -
                 np.load(os.path.join(EX, f"{prefix}_{tr}_CN_rep{r}.npy")) for r in range(5)], 0)
    big = zoom(gaussian_filter(m, 1.0), [s / 128 for s in ref.shape], order=1) * 1e4
    big[~mask] = 0
    nib.save(nib.Nifti1Image(big.astype(np.float32), ref.affine), os.path.join(E.OUT, f"IG_AD_minus_CN_{prefix}_{tr}.nii.gz"))
    return big


rows = [("a", "FDG · pooled (proposed)", "ig", "FDG"), ("b", "FDG · single-tracer", "ig_fdg", "FDG"),
        ("c", "Florbetapir · pooled (proposed)", "ig", "AV45"), ("d", "Florbetapir · single-tracer", "ig_amy", "AV45")]
maps = {(p, tr): amap(p, tr) for _, _, p, tr in rows}
vmax = {tr: np.percentile(np.abs(np.concatenate([maps[(p, t)][mask] for _, _, p, t in rows if t == tr])), 99.5)
        for tr in ["FDG", "AV45"]}
THR = 0.20
zs = [-12, 2, 16, 30, 44]
ks = [int(round((inv @ [0, 0, z, 1])[2])) for z in zs]
cmap = LinearSegmentedColormap.from_list("cold_hot", ["#00FFFF", "#0047FF", "#00007F", "#000000", "#7F0000", "#FF2A00",
                                                     "#FFFF00"])
gl = np.argwhere(mask)
lo, hi = gl.min(0) - 2, gl.max(0) + 3

fig = plt.figure(figsize=(E.W2, 7.0), facecolor="black")
gs = fig.add_gridspec(8, 6, width_ratios=[1] * 5 + [0.09], height_ratios=[0.2, 1] * 4, hspace=0.0, wspace=0.02,
                      left=0.005, right=0.92, top=0.995, bottom=0.005)
for r, (lab, title, p, tr) in enumerate(rows):
    m = maps[(p, tr)]
    axh = fig.add_subplot(gs[2 * r, :5]); axh.axis("off")
    axh.text(0.0, 0.15, f"({lab}) {title}", color="white", fontsize=7.6, fontweight="bold", transform=axh.transAxes,
             va="bottom", ha="left")
    for c, (z, k) in enumerate(zip(zs, ks)):
        ax = fig.add_subplot(gs[2 * r + 1, c])
        bg = np.rot90(t1[lo[0]:hi[0], lo[1]:hi[1], k])
        ov = np.rot90(m[lo[0]:hi[0], lo[1]:hi[1], k])
        ax.imshow(bg, cmap="gray", vmin=0, vmax=1.45 * np.percentile(t1[mask], 99), interpolation="bilinear")
        im = ax.imshow(np.ma.masked_where(np.abs(ov) < THR * vmax[tr], ov), cmap=cmap, vmin=-vmax[tr], vmax=vmax[tr],
                       interpolation="bilinear")
        ax.set_facecolor("black"); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.text(0.04, 0.04, f"z = {z}".replace("-", "−"), color="white", fontsize=6.5, transform=ax.transAxes)
        ax.text(0.05, 0.88, "L", color="white", fontsize=6.5, transform=ax.transAxes)
        ax.text(0.95, 0.88, "R", color="white", fontsize=6.5, transform=ax.transAxes, ha="right")
    cax = fig.add_subplot(gs[2 * r + 1, 5])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_edgecolor("white"); cb.outline.set_linewidth(0.5)
    t = vmax[tr]
    cb.set_ticks([-t, -THR * t, 0, THR * t, t])
    cb.set_ticklabels([f"{-t:.2f}".replace("-", "−"), f"{-THR * t:.2f}".replace("-", "−"), "0", f"{THR * t:.2f}",
                       f"{t:.2f}"])
    cax.tick_params(colors="white", labelsize=5.8, width=0.5, length=2)
    cb.set_label("AD − CN (×10⁻⁴)", color="white", fontsize=6.5, labelpad=1)
E.save(fig, "Fig6_IG_maps_pooled_vs_specialist")
print({k: f"{v:.2e}" for k, v in vmax.items()})
