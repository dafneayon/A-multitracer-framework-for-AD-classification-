"""
Fig. 3 (v2) — Architecture, in the style of the 3D network diagrams of the literature (blocks drawn as cuboids whose
height/depth is proportional to the spatial resolution and whose width is proportional to the number of channels;
input shown with real images). (a) Proposed (pooled) model. (b) Ablations with a tracer indicator: a single diagram
with the three entry points of the tracer, in the same colours as Figs. 5 and 9.
"""
import os

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from scipy.ndimage import zoom

import figstyle as E

E.setup()
B = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "processed")
INK = "#333333"
FDG_C, FBP_C = E.TRACER_C["FDG"], E.TRACER_C["AV45"]
BLUES = ["#D6E3F3", "#BBD0EA", "#9DBBE0", "#7FA5D3", "#6E9BC9"]


def axial(tr, iid):
    v = nib.load(os.path.join(B, tr, "019_S_4835", iid, "pet_mni_suvr_brain_smooth.nii.gz")).get_fdata()
    v = zoom(v, [128 / s for s in v.shape], order=1)
    sl = np.rot90(v[:, :, 66])
    m = sl > 0.05
    r, c = np.where(m)
    return np.ma.masked_where(~m, sl)[r.min() - 2:r.max() + 3, c.min() - 2:c.max() + 3]


def shade(c, f):
    c = np.array(plt.matplotlib.colors.to_rgb(c))
    return tuple(np.clip(c * f if f < 1 else c + (1 - c) * (f - 1), 0, 1))


def cuboid(ax, x, yc, w, h, color, lw=0.6, k=0.5):
    """Cuboid with a w×h front face centred at yc; depth = h (same resolution along the 3 axes)."""
    d = h * k
    dx, dy = d * 0.7, d * 0.5
    y = yc - h / 2 - dy / 2
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h), (x, y + h)], fc=color, ec=INK, lw=lw, zorder=3))
    ax.add_patch(Polygon([(x, y + h), (x + dx, y + h + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         fc=shade(color, 1.35), ec=INK, lw=lw, zorder=3))
    ax.add_patch(Polygon([(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
                         fc=shade(color, 0.85), ec=INK, lw=lw, zorder=3))
    return x + w + dx, y, y + h + dy   # right edge, bottom, top


def box(ax, x, y, w, h, text, fc="white", ec=INK, fs=6.4, bold=False, lw=0.6, color=INK, r=0.25):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                zorder=4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color, zorder=6,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(ax, p0, p1, color=INK, lw=0.8, ms=6, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=color, lw=lw, ls=ls, zorder=2,
                                 shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}"))


def vector(ax, x, yc, n, h, color, label=None, cell=0.55):
    """Feature vector drawn as a column of cells."""
    k = min(n, 8)
    hh = h / k
    for i in range(k):
        ax.add_patch(Rectangle((x, yc - h / 2 + i * hh), cell, hh, fc=color, ec=INK, lw=0.45, zorder=3))
    if label:
        ax.text(x + cell / 2, yc - h / 2 - 0.5, label, ha="center", va="top", fontsize=6.2)
    return x + cell


SP = [64, 32, 16, 8, 4]
CH = [32, 64, 128, 256, 256]
H = lambda s: 2.4 + 1.6 * (np.log2(s) - 2)       # 4³→2.4, 64³→8.8
Wc = lambda c: 0.35 + 0.28 * (np.log2(c) - 5)    # 32→0.35, 256→1.19


def backbone(ax, x0, yc, colors, labels=True, lw=0.6, gap=2.4, sc=1.0):
    """Draws blocks 1–6; returns useful positions."""
    xs, tops, bots = [], [], []
    x = x0
    for i, (s, c) in enumerate(zip(SP, CH)):
        xr, yb, yt = cuboid(ax, x, yc, Wc(c), sc * H(s), colors[i], lw=lw, k=0.42)
        xs.append((x, xr))
        tops.append(yt)
        bots.append(yb)
        if labels:
            ax.text((x + xr) / 2, yt + 0.45, f"Block {i + 1}", ha="center", va="bottom", fontsize=6.3,
                    fontweight="bold")
            ax.text((x + xr) / 2, yb - 0.45, f"{c} ch\n{s}³", ha="center", va="top", fontsize=6.0, linespacing=1.1)
        x = xr + gap
    xr, yb, yt = cuboid(ax, x, yc, Wc(64), sc * H(4), colors[5], lw=lw, k=0.42)
    xs.append((x, xr))
    tops.append(yt)
    bots.append(yb)
    if labels:
        ax.text((x + xr) / 2, yt + 0.45, "Block 6", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
        ax.text((x + xr) / 2, yb - 0.45, "64 ch\n4³", ha="center", va="top", fontsize=6.0, linespacing=1.1)
    return xs, tops, bots


PAL = dict(b6="#C9C3E6", feat="#E9E4F7", head="#F2F2F2", out="#F6D6D1")

fig = plt.figure(figsize=(E.W2, 8.2))
HC = 1.95  # height (inches) of panel (c)
# ============================================================== (a) pooled
ax = fig.add_axes([0.0, (0.52 * 6.0 + HC + 0.25) / fig.get_figheight(), 1.0, 0.46 * 6.0 / fig.get_figheight()])
ax.set_xlim(0, 70)
ax.set_ylim(1.5, 25)
ax.set_aspect("equal")
ax.axis("off")
E.panel(ax, "a", x=0.0, y=0.97)
ax.text(3.0, 25.0, "Proposed model (pooled): one network for both tracers, no tracer input", fontsize=8,
        fontweight="bold", va="top")
yc = 13.0
fdg, fbp = axial("FDG", "I317883"), axial("AV45", "I318820")
for img, y0, tr, col in [(fdg, 14.2, "FDG", FDG_C), (fbp, 4.6, "Florbetapir", FBP_C)]:
    ax.imshow(img, cmap="jet", vmin=0, vmax=2.5, extent=(1.0, 7.4, y0, y0 + 6.8), zorder=3, interpolation="bilinear")
    ax.add_patch(Rectangle((1.0, y0), 6.4, 6.8, fc="none", ec=col, lw=1.4, zorder=4))
ax.text(4.2, 21.4, "FDG", ha="center", va="bottom", fontsize=6.6, color=FDG_C, fontweight="bold")
ax.text(4.2, 12.6, "or", ha="center", va="center", fontsize=6.6, style="italic")
ax.text(4.2, 4.2, "Florbetapir", ha="center", va="top", fontsize=6.6, color=FBP_C, fontweight="bold")
ax.text(4.2, 3.0, "SUVR, 128³", ha="center", va="top", fontsize=6.2, color="#555555")
arrow(ax, (8.0, yc), (10.4, yc))
xs, tops, bots = backbone(ax, 10.9, yc, BLUES + [PAL["b6"]])
x_a, x_b = xs[0][0], xs[5][1]
yb = 4.4
ax.plot([x_a, x_a, x_b, x_b], [yb + 0.5, yb, yb, yb + 0.5], color=INK, lw=0.6)
ax.text(x_a, yb - 0.35,
        "Blocks 1–5: Conv 3×3×3 → InstanceNorm → ReLU → MaxPool 2 (Dropout3D 0.5 in blocks 1–4)\n"
        "Block 6: Conv 1×1×1 → InstanceNorm → ReLU",
        ha="left", va="top", fontsize=6.0, linespacing=1.25)
x = xs[5][1] + 1.0
arrow(ax, (x, yc), (x + 2.6, yc))
ax.text(x + 1.3, yc + 0.45, "GAP", ha="center", va="bottom", fontsize=6.0)
xv = x + 2.9
x = vector(ax, xv, yc, 64, 6.4, PAL["feat"], "64")
arrow(ax, (x + 0.3, yc), (x + 5.4, yc))
ax.text(x + 2.85, yc + 0.45, "Dropout 0.5\nLinear", ha="center", va="bottom", fontsize=6.0, linespacing=1.15)
x = vector(ax, x + 5.7, yc, 2, 1.8, PAL["out"], "2")
arrow(ax, (x + 0.3, yc), (x + 4.0, yc))
ax.text(x + 2.15, yc + 0.45, "softmax", ha="center", va="bottom", fontsize=6.0)
box(ax, x + 4.2, yc - 1.5, 5.6, 3.0, "P(AD)", fc=PAL["out"], bold=True, fs=7.2)
ax.text(x + 7.0, yc - 2.0, "AD if ≥ 0.5", ha="center", va="top", fontsize=6.0, color="#555555")
ax.text(69.5, 3.0, "2.95 M parameters\nFDG and florbetapir scans\ntrained together\n(tracer-balanced mini-batches)",
        ha="right", va="bottom", fontsize=6.0, style="italic", color="#555555", linespacing=1.25)

# ============================================================== (b) ablations
ax = fig.add_axes([0.0, (HC + 0.25) / fig.get_figheight(), 1.0, 0.50 * 6.0 / fig.get_figheight()])
ax.set_xlim(0, 70)
ax.set_ylim(0, 28.5)
ax.set_aspect("equal")
ax.axis("off")
E.panel(ax, "b", x=0.0, y=0.985)
ax.text(3.0, 28.5, "Tracer-conditioned ablations: where the tracer identity enters the same network", fontsize=8,
        fontweight="bold", va="top")
yc = 15.0
GREY = ["#E3E3E3"] * 6
box(ax, 1.0, yc - 2.0, 6.4, 4.0, "PET\n128³", fc="#F2F2F2", fs=6.4)
arrow(ax, (7.8, yc), (10.2, yc))
xs, tops, bots = backbone(ax, 10.7, yc, GREY, labels=False, gap=1.9, sc=0.8)
for i, (a_, b_) in enumerate(xs):
    ax.text((a_ + b_) / 2, tops[i] + 0.35, f"{i + 1}", ha="center", va="bottom", fontsize=6.0)
x = xs[5][1] + 0.9
arrow(ax, (x, yc), (x + 2.0, yc))
xf = x + 2.3
x = vector(ax, xf, yc, 64, 5.2, "#E3E3E3")
ax.text(xf - 0.25, yc - 2.9, "64", ha="right", va="top", fontsize=6.0)

# tracer identity
tid_x, tid_y = 25.0, 0.6
box(ax, tid_x - 5.5, tid_y, 11.0, 2.8, "", fc="white", lw=0.8)
ax.text(tid_x, tid_y + 1.95, "Tracer identity", ha="center", va="center", fontsize=6.4, fontweight="bold", zorder=7)
ax.text(tid_x - 2.6, tid_y + 0.8, "FDG = 0", ha="center", va="center", fontsize=6.2, color=FDG_C, fontweight="bold",
        zorder=7)
ax.text(tid_x + 2.6, tid_y + 0.8, "FBP = 1", ha="center", va="center", fontsize=6.2, color=FBP_C,
        fontweight="bold", zorder=7)

# --- FiLM (green)
cF = E.FILM
ybus = 7.4
box(ax, 6.0, 4.6, 8.0, 2.6, "Embedding 16\n→ Linear", fc=shade(cF, 1.6), ec=cF, fs=6.0, lw=0.9)
ax.annotate("", xy=(10.0, 4.6), xytext=(tid_x - 5.5, tid_y + 1.4),
            arrowprops=dict(arrowstyle="-|>", color=cF, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0,
                            connectionstyle="angle,angleA=180,angleB=-90,rad=0"))
xm = [xs[i][0] + Wc(CH[i]) / 2 for i in range(5)]
ax.plot([10.0, 10.0], [7.2, ybus + 1.0], color=cF, lw=0.9)
ax.plot([10.0, xm[-1]], [ybus + 1.0, ybus + 1.0], color=cF, lw=0.9)
for i in range(5):
    arrow(ax, (xm[i], ybus + 1.0), (xm[i], bots[i] - 0.05), color=cF, lw=0.8, ms=5)
ax.text(1.0, 5.9, "FiLM", ha="left", va="center", fontsize=6.8, color=cF, fontweight="bold")
ax.text(15.0, ybus + 0.6, "γ, β per block:  h′ = (1 + γ) h + β", ha="left", va="top", fontsize=6.0, color=cF)

# --- Feature fusion (gold)
cX = E.FEAT
xcf = xf + 7.0
ax.add_patch(plt.Circle((xcf, yc), 0.8, fc="white", ec=cX, lw=1.0, zorder=4))
ax.text(xcf, yc, "C", ha="center", va="center", fontsize=6.0, color=cX, fontweight="bold", zorder=5)
arrow(ax, (x + 0.25, yc), (xcf - 0.85, yc), lw=0.8, ms=5)
box(ax, xcf - 3.3, 4.6, 6.6, 2.6, "Embedding 8", fc=shade(cX, 1.6), ec=cX, fs=6.0, lw=0.9)
ax.annotate("", xy=(xcf, 4.6), xytext=(tid_x + 5.5, tid_y + 1.9),
            arrowprops=dict(arrowstyle="-|>", color=cX, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0,
                            connectionstyle="angle,angleA=0,angleB=-90,rad=0"))
arrow(ax, (xcf, 7.2), (xcf, yc - 0.85), color=cX, lw=0.9, ms=5)
box(ax, xcf + 2.0, yc - 1.7, 8.0, 3.4, "MLP\n72 → 32 → 2", fc=shade(cX, 1.6), ec=cX, fs=6.0, lw=0.9)
arrow(ax, (xcf + 0.8, yc), (xcf + 2.0, yc), color=cX, lw=0.9, ms=5)
ax.text(xcf + 6.0, yc + 2.1, "Feature fusion", ha="center", va="bottom", fontsize=6.8, color=cX, fontweight="bold")

# --- Late fusion (grey, submitted model)
cL = "#6B6B6B"
yl = 23.0
xv0 = xf + 0.27
arrow(ax, (xv0, yc + 2.7), (xv0, yl - 1.0), lw=0.8, ms=5)
box(ax, xv0 - 2.4, yl - 1.0, 4.8, 2.0, "Linear", fc="#F2F2F2", fs=6.0)
xlg = xv0 + 3.4
vector(ax, xlg, yl, 2, 1.8, "#F2F2F2")
ax.text(xlg + 0.27, yl + 1.2, "logits", ha="center", va="bottom", fontsize=5.8)
arrow(ax, (xv0 + 2.4, yl), (xlg - 0.05, yl), lw=0.8, ms=5)
xcl = xcf
ax.add_patch(plt.Circle((xcl, yl), 0.8, fc="white", ec=cL, lw=1.0, zorder=4))
ax.text(xcl, yl, "C", ha="center", va="center", fontsize=6.0, color=cL, fontweight="bold", zorder=5)
arrow(ax, (xlg + 0.6, yl), (xcl - 0.85, yl), lw=0.8, ms=5)
box(ax, xcl + 2.0, yl - 1.7, 8.0, 3.4, "MLP\n10 → 32 → 2", fc="#EDEDED", ec=cL, fs=6.0, lw=0.9)
arrow(ax, (xcl + 0.8, yl), (xcl + 2.0, yl), color=cL, lw=0.9, ms=5)
ax.text(xcl + 6.0, yl + 2.1, "Late fusion (submitted model)", ha="center", va="bottom", fontsize=6.8, color=cL,
        fontweight="bold")
xe = xcl + 19.5
box(ax, xe - 3.3, 4.6, 6.6, 2.6, "Embedding 8", fc="#EDEDED", ec=cL, fs=6.0, lw=0.9)
ax.annotate("", xy=(xe, 4.6), xytext=(tid_x + 5.5, tid_y + 0.8),
            arrowprops=dict(arrowstyle="-|>", color=cL, lw=0.9, mutation_scale=6, shrinkA=0, shrinkB=0,
                            connectionstyle="angle,angleA=0,angleB=-90,rad=0"))
ax.plot([xe, xe], [7.2, yl - 3.2], color=cL, lw=0.9)
ax.plot([xe, xcl], [yl - 3.2, yl - 3.2], color=cL, lw=0.9)
arrow(ax, (xcl, yl - 3.2), (xcl, yl - 0.85), color=cL, lw=0.9, ms=5)
for yy in [yc, yl]:
    x0 = xcl + 10.0
    arrow(ax, (x0, yy), (x0 + 1.8, yy), lw=0.8, ms=5)
    box(ax, x0 + 2.0, yy - 1.2, 5.0, 2.4, "P(AD)", fc=PAL["out"], bold=True, fs=6.6)
ax.text(3.0, 27.0, "Same backbone, splits and hyperparameters as (a); C = concatenation",
        ha="left", va="top", fontsize=6.0, style="italic", color="#555555", linespacing=1.25)

# ============================================================== (c) comparators
ax = fig.add_axes([0.0, 0.0, 1.0, HC / fig.get_figheight()])
ax.set_xlim(0, 70)
ax.set_ylim(0, 19.5)
ax.set_aspect("equal")
ax.axis("off")
E.panel(ax, "c", x=0.0, y=0.97)
ax.text(3.0, 19.5, "Comparators", fontsize=8, fontweight="bold", va="top")
ax.text(1.0, 16.2, "Single-tracer models: same SFCN as (a), one network per tracer", fontsize=6.6, color=E.EDGE_S,
        fontweight="bold", va="center")
REDS = [shade(E.SINGLE, f) for f in (1.75, 1.6, 1.45, 1.3, 1.15)] + ["#E3E3E3"]
for img, yy, tr, col in [(fdg, 10.6, "FDG only", FDG_C), (fbp, 3.4, "Florbetapir only", FBP_C)]:
    ax.imshow(img, cmap="jet", vmin=0, vmax=2.5, extent=(1.0, 5.2, yy - 2.1, yy + 2.1), zorder=3,
              interpolation="bilinear")
    ax.add_patch(Rectangle((1.0, yy - 2.1), 4.2, 4.2, fc="none", ec=col, lw=1.2, zorder=4))
    arrow(ax, (5.6, yy), (7.2, yy), ms=5)
    xs_, tp_, bt_ = backbone(ax, 7.6, yy, REDS, labels=False, gap=0.7, sc=0.42)
    xe_ = xs_[5][1] + 0.6
    arrow(ax, (xe_, yy), (xe_ + 1.6, yy), ms=5)
    box(ax, xe_ + 1.8, yy - 1.1, 4.6, 2.2, "P(AD)", fc=PAL["out"], bold=True, fs=6.2)
    ax.text(xe_ + 7.0, yy, tr, ha="left", va="center", fontsize=6.4, color=col, fontweight="bold")
ax.plot([39.0, 39.0], [0.5, 17.5], color="#BBBBBB", lw=0.6, ls=(0, (3, 2)))
ax.text(40.5, 16.2, "Non-deep-learning baselines (fitted per tracer)", fontsize=6.6, color="#444444",
        fontweight="bold", va="center")
for yy, col, a_txt, b_txt in [
        (10.6, E.BASE_SUVR, "Global SUVR\n(FDG meta-ROI; florbetapir\ncortical, Centiloid VOI)", "Logistic\nregression"),
        (3.4, E.BASE_REG, "110 regional SUVR\n(Harvard–Oxford atlas)", "Standardise →\nL2 logistic regression\n(C tuned on validation)")]:
    box(ax, 40.5, yy - 2.4, 11.2, 4.8, a_txt, fc="white", ec=col, fs=5.8, lw=1.0)
    arrow(ax, (51.9, yy), (53.0, yy), ms=5)
    box(ax, 53.2, yy - 2.4, 11.0, 4.8, b_txt, fc="#F4F4F4", ec=col, fs=5.8, lw=1.0)
    arrow(ax, (64.4, yy), (65.1, yy), ms=5)
    box(ax, 65.3, yy - 1.1, 4.4, 2.2, "P(AD)", fc=PAL["out"], bold=True, fs=6.2)
E.save(fig, "Fig3_architecture_v2")
