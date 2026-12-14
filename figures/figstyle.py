"""
Common style of the figures of the revised article (JMI-260582).

Keeps the style of the submitted version: blue #6E9BC9 for the multi-tracer model (now pooled) and red #CD6975
for the single-tracer models; DejaVu Sans; axes without top/right spines; brain maps over the MNI152 T1 template
with a black background; pastel palette of the architecture diagram.
JMI requirements: white background, no shaded grid, 300–600 ppi, lines ≥ 0.5 pt, text ≥ 8 pt at final size,
no figure number or caption inside the file, ≤ 3 MB, and symbols/textures in addition to colour.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.environ.get("DATA_ROOT", os.path.expanduser("~/data_v2")), "figures/out")
os.makedirs(OUT, exist_ok=True)

# colours of the submitted version
POOLED = "#6E9BC9"       # multi-tracer model -> pooled (proposed model)
SINGLE = "#CD6975"       # single-tracer models
EDGE_P, EDGE_S = "#4F7AA8", "#A94D59"
# models with a tracer indicator (ablations): neutral/complementary tones, distinguishable in grey by marker
LATE, FEAT, FILM = "#8C8C8C", "#E0A458", "#7FB48F"
BASE_SUVR, BASE_REG = "#B9B9B9", "#5E5E5E"
COL = {"pooled": POOLED, "fdg": SINGLE, "amy": SINGLE, "late_fusion": LATE, "feature_fusion": FEAT, "film": FILM}
MARK = {"pooled": "o", "fdg": "s", "amy": "s", "late_fusion": "^", "feature_fusion": "D", "film": "v"}
NAME = {"pooled": "Pooled (proposed)", "fdg": "Single-tracer", "amy": "Single-tracer", "late_fusion": "Late fusion",
        "feature_fusion": "Feature fusion", "film": "FiLM"}
TRACER = {"FDG": "FDG", "AV45": "Florbetapir"}
# pastel palette of the diagram (original Fig. 2)
PASTEL = dict(input="#F6D6D1", backbone="#F3EDC8", head="#DCE3F4", mlp="#B8D2F6", conv="#EFE7B2", norm="#DCE8C8",
              relu="#D9D9D9", pool="#CFE3EC", drop="#EAD7D7", gap="#EEDCFC", flat="#C1DDF5", out="#FF8E8E",
              inp="#FFCFB1", fdg="#FF914D", amy="#1F3FA6")

W1, W2 = 3.4, 7.0   # one- and two-column widths (inches)
DPI = 600


def setup():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "axes.linewidth": 0.8,
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "lines.linewidth": 1.0, "axes.spines.top": False,
        "axes.spines.right": False, "savefig.dpi": DPI, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "figure.facecolor": "white", "axes.facecolor": "white", "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.default": "regular", "hatch.linewidth": 0.5})


def hgrid(ax):
    """Thin dashed guide lines, as in the original Fig. 3 (not a shaded background)."""
    ax.yaxis.grid(True, ls=(0, (4, 3)), lw=0.5, color="#BDBDBD")
    ax.set_axisbelow(True)


def panel(ax, letter, x=-0.12, y=1.04, color="black"):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left",
            color=color)


def save(fig, name, dpi=DPI):
    """Saves PDF (vector) and PNG; warns if the PNG exceeds 3 MB."""
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    p = os.path.join(OUT, f"{name}.png")
    fig.savefig(p, dpi=dpi)
    mb = os.path.getsize(p) / 2**20
    if mb > 3:
        fig.savefig(p, dpi=300)
        mb = os.path.getsize(p) / 2**20
    print(f"{name}: {mb:.2f} MB")
    plt.close(fig)

# tracer identity colours (diagrams only): orange FDG, purple florbetapir; they do not clash with the colours
# of the models (blue pooled, red single-tracer, grey/gold/green ablations)
TRACER_C = {"FDG": "#D9702B", "AV45": "#7B5EA7"}
