"""Matplotlib settings shared by the figures: serif STIX text, sizes 10/9/8 pt, 400 dpi.

Figures are drawn at the ICML text width (6.75 in) and saved with a tight bounding box.
"""
import matplotlib.pyplot as plt

plt.switch_backend("Agg")  # the same pixels on every system; a Mac's own backend makes the dice figure 2 pixels wider

TEXT_WIDTH_IN = 6.75

STYLE = {
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "axes.labelsize": 10.0, "axes.titlesize": 10.0, "axes.titlelocation": "left", "axes.linewidth": 0.6,
    "axes.spines.right": False, "axes.spines.top": False,
    "legend.fontsize": 9.0, "legend.frameon": False,
    "xtick.labelsize": 8.0, "ytick.labelsize": 8.0, "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "patch.linewidth": 0.6,
    "figure.dpi": 200.0, "savefig.dpi": 400.0, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def apply_style() -> None:
    plt.rcdefaults()
    plt.rcParams.update(STYLE)


def save(fig, path, margin_in: float = 0.01) -> None:
    """margin_in: white border in inches. A y label with a superscript at the left edge needs 0.04: the tight box
    does not count the superscript."""
    fig.savefig(path, bbox_inches="tight", pad_inches=margin_in)
