"""Dice figure: (a) readability of the belief over which of the K dice, (b) residual-stream directions for 95% of
the variance, as functions of K.

Reads dice_figure_data.json (made by extract_figure_data.py). Every model is trained for 300,000 steps and read with
the number of sequences set there, 16000 for the saved readouts (experiments/dice_long_runs.py). Final-layer residual
stream; (a) held-out R² of an affine probe shared across positions 8-63, positions whose largest belief exceeds 0.99
left out; (b) principal components holding 95% of the variance (each position's mean removed). Null model: mean ±
s.d. over 5 seeds.
Open markers in (a): the same probe fitted and tested on sequences rolled with dice outside the pool, the target still
the belief over the K dice (experiments/unseen_dice.py).
Usage: python dice_figure.py [output.png]
"""
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper_style import TEXT_WIDTH_IN, apply_style, save

VIRIDIS = plt.get_cmap("viridis")
WIDTH_COLOURS = {128: VIRIDIS(0.12), 256: VIRIDIS(0.42), 512: VIRIDIS(0.66)}
NULL_COLOUR, UNTRAINED_COLOUR = "#7a7a7a", "#b8b8b8"
WIDTHS = [128, 256, 512]
MARKER_OF_WIDTH = {128: "o", 256: "s", 512: "s"}
MARKER_SIZE_OF_WIDTH = {128: 3, 256: 4, 512: 4}
LINE_WIDTH_OF_WIDTH = {128: 1.5, 256: 1.3, 512: 1.3}
INFINITE_K_AT = 20000  # where K = infinity is drawn on the log axis of (b)
AXIS_BREAK_AT = [8500, 9500]  # between K = 5000 and K = infinity


def as_array(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def draw(data):
    belief, dims = data["belief_r_squared"], data["directions_95"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.75))

    # (a) belief readability
    for width in WIDTHS:
        ax_a.plot(belief["K"], belief["trained"][str(width)], color=WIDTH_COLOURS[width], ls="-",
                  marker=MARKER_OF_WIDTH[width], ms=MARKER_SIZE_OF_WIDTH[width], lw=LINE_WIDTH_OF_WIDTH[width],
                  zorder=3)
    ax_a.plot(belief["K"], belief["trained_128_unseen_dice"], "--^", color=WIDTH_COLOURS[128], ms=4, lw=1,
              markerfacecolor="white", zorder=4)
    null = belief["null_model"]
    ax_a.errorbar(null["K"], null["mean"], yerr=null["sd"], fmt="D", color=NULL_COLOUR, ms=4, capsize=2, lw=1, zorder=2)
    null_unseen = belief["null_model_unseen_dice"]
    ax_a.errorbar(null_unseen["K"], null_unseen["mean"], yerr=null_unseen["sd"], fmt="v", color=NULL_COLOUR, ms=5,
                  markerfacecolor="white", capsize=2, lw=1, zorder=2)
    ax_a.plot(belief["K"], belief["untrained"], ":", color=UNTRAINED_COLOUR, lw=1.5, zorder=1)
    ax_a.plot(belief["K"], as_array(belief["counts_only"]), "--", color="black", lw=1, zorder=1)
    ax_a.set_xscale("log")
    ax_a.set_xlim(1.7, 7000)
    ax_a.set_ylim(0, 1.03)
    ax_a.set_xticks([2, 10, 100, 1000, 5000])
    ax_a.set_xticklabels(["2", "10", "100", "1000", "5000"])
    ax_a.xaxis.set_minor_locator(plt.NullLocator())
    ax_a.set_xlabel("number of dice $K$")
    ax_a.set_ylabel("belief $R^2$")
    ax_a.set_title("Belief readability", loc="left")

    # (b) residual-stream dimension
    for width in WIDTHS:
        ax_b.plot(dims["K"], dims["trained"][str(width)], color=WIDTH_COLOURS[width], ls="-",
                  marker=MARKER_OF_WIDTH[width], ms=MARKER_SIZE_OF_WIDTH[width], lw=LINE_WIDTH_OF_WIDTH[width],
                  zorder=3)
        ax_b.plot([INFINITE_K_AT], [dims["infinite_K"][str(width)]], color=WIDTH_COLOURS[width],
                  marker=MARKER_OF_WIDTH[width], ms=MARKER_SIZE_OF_WIDTH[width] + 1, zorder=3)
    null = dims["null_model"]
    ax_b.errorbar(null["K"], null["mean"], yerr=null["sd"], fmt="D", color=NULL_COLOUR, ms=4, capsize=2, lw=1, zorder=2)
    ax_b.plot(dims["K"], dims["untrained"], ":", color=UNTRAINED_COLOUR, lw=1.5, zorder=1)
    ax_b.plot(dims["exact_log_belief"]["K"], dims["exact_log_belief"]["directions"], "--", color="black", lw=1, zorder=1)
    ax_b.set_xscale("log")
    ax_b.set_xlim(1.7, 35000)
    ax_b.set_ylim(0, 62)
    ax_b.set_xticks([2, 10, 100, 1000, 5000, INFINITE_K_AT])
    ax_b.set_xticklabels(["2", "10", "100", "1000", "5000", "$\\infty$"])
    ax_b.xaxis.set_minor_locator(plt.NullLocator())
    for x_break in AXIS_BREAK_AT:
        ax_b.plot([x_break / 1.05, x_break * 1.05], [-1.6, 1.6], color="black", lw=0.8, clip_on=False, zorder=5)
    ax_b.set_xlabel("number of dice $K$")
    ax_b.set_ylabel("directions for 95% variance")
    ax_b.set_title("Residual-stream dimension", loc="left")

    handles = [Line2D([], [], color=WIDTH_COLOURS[128], marker="o", ms=3, lw=1.5, label="trained, width 128"),
               Line2D([], [], color=WIDTH_COLOURS[256], marker="s", ms=4, lw=1.3, label="trained, width 256"),
               Line2D([], [], color=WIDTH_COLOURS[512], marker="s", ms=4, lw=1.3, label="trained, width 512"),
               Line2D([], [], color=NULL_COLOUR, marker="D", ms=4, lw=0, label="null model"),
               Line2D([], [], color=UNTRAINED_COLOUR, ls=":", lw=1.5, label="untrained"),
               Line2D([], [], color="black", ls="--", lw=1, label="counts only (a) / exact log belief (b)"),
               Line2D([], [], color=WIDTH_COLOURS[128], marker="^", ms=4, lw=1, ls="--", markerfacecolor="white",
                      label="width 128, unseen dice (a)"),
               Line2D([], [], color=NULL_COLOUR, marker="v", ms=5, lw=0, markerfacecolor="white",
                      label="null model, unseen dice (a)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02),
               handlelength=2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fig.tight_layout(pad=0.3, rect=[0, 0.24, 1, 1], w_pad=1.5)
    fig.canvas.draw()
    to_figure = fig.transFigure.inverted()
    for ax, letter in ((ax_a, "a"), (ax_b, "b")):
        y = ax.title.get_window_extent().transformed(to_figure).y0 + 0.004
        fig.text(ax.get_position().x0 - 0.075, y, letter, fontweight="bold", fontsize=11, ha="left", va="baseline")
    return fig


if __name__ == "__main__":
    apply_style()
    data = json.loads((Path(__file__).parent / "dice_figure_data.json").read_text())
    figure = draw(data)
    save(figure, sys.argv[1] if len(sys.argv) > 1 else "dice_figure.png")
