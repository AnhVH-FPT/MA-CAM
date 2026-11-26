"""
fig_style.py - one publication style for every figure of the project (journal submission, English only).

  * sans-serif (Arial, fallback DejaVu Sans), 9 pt body / 10 pt titles, white background, no top / right spines
  * Okabe-Ito colour-blind-safe palette with a FIXED role per method:
        Baseline = blue, MA-CAM (proposed) = vermillion, RRR = bluish green, Deep Ensemble = black, explanation-aware = purple
    and per class: Meningioma = blue, Glioma = orange, Pituitary = bluish green
  * save(fig, path) writes <stem>.png (300 DPI) AND <stem>.pdf (vector, TrueType fonts embedded) and REFUSES to
    save a figure that still contains Vietnamese text (any Vietnamese-specific letter in any text artist)
  * one vocabulary for every label (TERMS, model_label)
Import from any plotting script:  from fig_style import apply, save, style_axes, C, model_label, TERMS
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402

DPI = 300
INK, INK2, MUTED, GRID = "#000000", "#404040", "#8c8c8c", "#e6e6e6"
# Okabe & Ito (2008) colour-blind-safe palette
OI = {"blue": "#0072B2", "vermillion": "#D55E00", "green": "#009E73", "orange": "#E69F00", "sky": "#56B4E9",
      "purple": "#CC79A7", "yellow": "#F0E442", "black": "#000000"}
C = {"baseline": OI["blue"], "h2": OI["vermillion"], "rrr": OI["green"], "ensemble": OI["black"],
     "ea": OI["purple"], "control": MUTED,
     "Meningioma": OI["blue"], "Glioma": OI["orange"], "Pituitary": OI["green"]}
SEQ = [OI["blue"], OI["vermillion"], OI["green"], OI["orange"], OI["purple"], OI["sky"]]

BACKBONE = {"resnet50": "ResNet-50", "convnext_tiny": "ConvNeXt-Tiny", "efficientnet_b0": "EfficientNet-B0",
            "mobilenetv3_large": "MobileNetV3-Large", "shufflenet_v2_x1_0": "ShuffleNetV2 ×1.0"}
METHOD = {"baselines_4090": "Baseline", "baseline": "Baseline", "h2": "MA-CAM (proposed)", "rrr": "RRR",
          "ensemble": "Deep Ensemble"}
TERMS = {"slice": "Slice-level", "patient": "Patient-level", "tumor": "Tumor Core Inpainting",
         "rim": "Peritumoral Rim Deletion (8–30 px)", "tumor_rim": "Tumor + Rim Deletion",
         "control": "Matched Background Control", "cam": "CAM (main head, 8×8)",
         "gradcam": "Grad-CAM (stride 16)", "gradcampp": "Grad-CAM++ (stride 16)", "ig": "Integrated Gradients"}

_VI = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
                 "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ]")


def model_label(group: str, backbone: str | None = None, short: bool = False) -> str:
    """'MA-CAM (proposed) – MobileNetV3-Large'; short=True drops the backbone."""
    m = METHOD.get(group, group)
    return m if short or backbone is None else f"{m} – {BACKBONE.get(backbone, backbone)}"


def model_color(name: str) -> str:
    n = name.lower()
    return C["h2"] if n.startswith("h2") else C["rrr"] if n.startswith("rrr") else \
        C["ensemble"] if "ensemble" in n else C["baseline"]


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 9,
        "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.dpi": DPI, "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": False,
        "lines.linewidth": 1.5, "errorbar.capsize": 0,
    })


def style_axes(ax, grid: str = "x"):
    """Recessive grid on one axis, no top / right spines."""
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6)
        ax.set_axisbelow(True)


def check_english(fig):
    bad = [t.get_text() for t in fig.findobj(Text) if _VI.search(t.get_text() or "")]
    if bad:
        raise ValueError(f"Vietnamese text left in figure: {bad[:5]}")


def save(fig, path, tight: bool = True):
    """Write <path>.png (300 DPI) and <path>.pdf; refuses Vietnamese text."""
    path = Path(path).with_suffix(".png")
    path.parent.mkdir(parents=True, exist_ok=True)
    check_english(fig)
    kw = {"bbox_inches": "tight", "pad_inches": 0.03} if tight else {}
    fig.savefig(path, dpi=DPI, **kw)
    fig.savefig(path.with_suffix(".pdf"), **kw)
    plt.close(fig)
    return path


apply()
