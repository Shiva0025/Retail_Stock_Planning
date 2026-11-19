"""Shared matplotlib style: fixed-order categorical palette, recessive axes, thin marks."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT2 = "#52514e"
GRID = "#e4e3df"
NEUTRAL = "#9a9890"
SEQ = "Blues"
DIV = "RdBu_r"

# model families -> one hue each (color follows the family, never the rank)
FAMILY = {"baseline": NEUTRAL, "tree": SERIES[0], "boosting": SERIES[1], "linear": SERIES[2], "pca": SERIES[6]}


def family_of(model: str) -> str:
    if model.startswith("baseline"):
        return "baseline"
    if model in ("decision_tree", "random_forest"):
        return "tree"
    if model.startswith("pca"):
        return "pca"
    if model == "ridge":
        return "linear"
    return "boosting"


def apply_style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "axes.titlecolor": TEXT, "axes.titleweight": "bold",
        "axes.titlesize": 11, "axes.labelsize": 9, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.prop_cycle": matplotlib.cycler(color=SERIES),
        "lines.linewidth": 1.6, "legend.frameon": False, "legend.fontsize": 8, "font.size": 9,
        "figure.dpi": 110, "savefig.dpi": 140, "savefig.bbox": "tight",
    })


def family_legend(ax, families=("baseline", "tree", "boosting", "linear", "pca"), outside=False):
    from matplotlib.patches import Patch
    names = {"baseline": "Naive baseline", "tree": "Single tree / forest", "boosting": "Boosting",
             "linear": "Linear (no PCA)", "pca": "PCA pipeline"}
    h = [Patch(color=FAMILY[f], label=names[f]) for f in families]
    if outside:
        ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(h))
    else:
        ax.legend(handles=h, loc="lower right")


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


apply_style()
