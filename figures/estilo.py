"""
Estilo común de las figuras del artículo revisado (JMI-260582).

Conserva el estilo de la versión enviada: azul #6E9BC9 para el modelo multi-trazador (ahora pooled) y rojo #CD6975
para los modelos de un solo trazador; DejaVu Sans; ejes sin borde superior/derecho; mapas cerebrales sobre la
plantilla MNI152 T1 con fondo negro; paleta pastel del diagrama de arquitectura.
Requisitos de JMI: fondo blanco, sin cuadrícula sombreada, 300–600 ppi, líneas ≥ 0.5 pt, texto ≥ 8 pt al tamaño
final, sin número ni leyenda dentro del archivo, ≤ 3 MB, y símbolos/texturas además del color.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.expanduser("~/data_v2/figuras/out")
os.makedirs(OUT, exist_ok=True)

# colores de la versión enviada
POOLED = "#6E9BC9"       # modelo multi-trazador -> pooled (modelo propuesto)
SINGLE = "#CD6975"       # modelos de un solo trazador
EDGE_P, EDGE_S = "#4F7AA8", "#A94D59"
# modelos con indicador (ablaciones): tonos neutros/complementarios, distinguibles en gris por marcador
LATE, FEAT, FILM = "#8C8C8C", "#E0A458", "#7FB48F"
BASE_SUVR, BASE_REG = "#B9B9B9", "#5E5E5E"
COL = {"pooled": POOLED, "fdg": SINGLE, "amy": SINGLE, "late_fusion": LATE, "feature_fusion": FEAT, "film": FILM}
MARK = {"pooled": "o", "fdg": "s", "amy": "s", "late_fusion": "^", "feature_fusion": "D", "film": "v"}
NAME = {"pooled": "Pooled (proposed)", "fdg": "Single-tracer", "amy": "Single-tracer", "late_fusion": "Late fusion",
        "feature_fusion": "Feature fusion", "film": "FiLM"}
TRACER = {"FDG": "FDG", "AV45": "Florbetapir"}
# paleta pastel del diagrama (Fig. 2 original)
PASTEL = dict(input="#F6D6D1", backbone="#F3EDC8", head="#DCE3F4", mlp="#B8D2F6", conv="#EFE7B2", norm="#DCE8C8",
              relu="#D9D9D9", pool="#CFE3EC", drop="#EAD7D7", gap="#EEDCFC", flat="#C1DDF5", out="#FF8E8E",
              inp="#FFCFB1", fdg="#FF914D", amy="#1F3FA6")

W1, W2 = 3.4, 7.0   # ancho de una y dos columnas (pulgadas)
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
    """Líneas guía discontinuas finas, como en la Fig. 3 original (no es un fondo sombreado)."""
    ax.yaxis.grid(True, ls=(0, (4, 3)), lw=0.5, color="#BDBDBD")
    ax.set_axisbelow(True)


def panel(ax, letter, x=-0.12, y=1.04, color="black"):
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left",
            color=color)


def save(fig, name, dpi=DPI):
    """Guarda PDF (vectorial) y PNG; avisa si el PNG pasa de 3 MB."""
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    p = os.path.join(OUT, f"{name}.png")
    fig.savefig(p, dpi=dpi)
    mb = os.path.getsize(p) / 2**20
    if mb > 3:
        fig.savefig(p, dpi=300)
        mb = os.path.getsize(p) / 2**20
    print(f"{name}: {mb:.2f} MB")
    plt.close(fig)

# colores de identidad del trazador (solo en esquemas): naranja FDG, morado florbetapir; no chocan con los colores
# de modelo (azul pooled, rojo single, gris/dorado/verde ablaciones)
TRACER_C = {"FDG": "#D9702B", "AV45": "#7B5EA7"}
