"""Dice figure: (a) readability of the belief over which of the K dice, (b) residual-stream directions for 95% of
the variance, as functions of K.

Reads dice_figure_data.json (made by extract_figure_data.py). Every model is trained for 300,000 steps
(experiments/dice_long_runs.py). Everything is read on sequences rolled with dice outside the pool, one new die per
sequence, the same sequences for every K; the belief is still the one over the K dice of the pool. Final-layer
residual stream; (a) held-out R² of an affine probe shared across positions 8-63, fitted and tested on these
sequences, positions whose largest belief exceeds 0.99 left out; (b) principal components holding 95% of the variance
on these sequences (each position's mean removed), on a logarithmic axis. Untrained: the models of widths 128 and
512 before training. Null model: random networks of width 128, mean ± s.d. over 5 seeds.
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
NULL_COLOUR = "#7a7a7a"
WIDTHS = [128, 256, 512]
WIDTHS_OF_UNTRAINED_MODELS = [128, 512]
MARKER_OF_WIDTH = {128: "o", 256: "s", 512: "s"}
MARKER_SIZE_OF_WIDTH = {128: 3, 256: 4, 512: 4}
LINE_WIDTH_OF_WIDTH = {128: 1.5, 256: 1.3, 512: 1.3}
UNTRAINED_LINE_WIDTH = 1.3
INFINITE_K_AT = 20000  # where K = infinity is drawn on the log axis of (b)
AXIS_BREAK_AT = [8500, 9500]  # between K = 5000 and K = infinity
DIRECTION_TICKS = [1, 2, 5, 10, 20, 50, 100, 200]


def draw_models(axis, series: dict) -> None:
    """The lines both panels share: the trained models of every width (solid, with markers), the untrained models
    (dotted, in the colour of their width) and the null model (grey diamonds with error bars).
    series: {"K": [...], "trained": {"128": [...], ...}, "untrained": {"128": [...], "512": [...]},
    "null_model": {"K": [...], "mean": [...], "sd": [...]}}."""
    for width in WIDTHS:
        axis.plot(series["K"], series["trained"][str(width)], color=WIDTH_COLOURS[width], ls="-",
                  marker=MARKER_OF_WIDTH[width], ms=MARKER_SIZE_OF_WIDTH[width], lw=LINE_WIDTH_OF_WIDTH[width],
                  zorder=3)
    for width in WIDTHS_OF_UNTRAINED_MODELS:
        axis.plot(series["K"], series["untrained"][str(width)], ":", color=WIDTH_COLOURS[width],
                  lw=UNTRAINED_LINE_WIDTH, zorder=1)
    null_model = series["null_model"]
    axis.errorbar(null_model["K"], null_model["mean"], yerr=null_model["sd"], fmt="D", color=NULL_COLOUR, ms=4,
                  capsize=2, lw=1, zorder=4)


def as_array(values):
    return np.array([np.nan if v is None else v for v in values], dtype=float)


def draw(data):
    belief = data["belief_r_squared"]
    directions = data["directions_95"]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TEXT_WIDTH_IN, 2.75))

    # (a) belief readability
    draw_models(ax_a, belief)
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
    draw_models(ax_b, directions)
    for width in WIDTHS:
        ax_b.plot([INFINITE_K_AT], [directions["infinite_K"][str(width)]], color=WIDTH_COLOURS[width],
                  marker=MARKER_OF_WIDTH[width], ms=MARKER_SIZE_OF_WIDTH[width] + 1, zorder=3)
    exact_log_belief = directions["exact_log_belief"]
    ax_b.plot(exact_log_belief["K"], exact_log_belief["directions"], "--", color="black", lw=1, zorder=1)
    ax_b.set_xscale("log")
    ax_b.set_xlim(1.7, 35000)
    ax_b.set_yscale("log")  # from 1 direction to the 140 of the untrained model of width 512
    ax_b.set_ylim(0.8, 220)
    ax_b.set_yticks(DIRECTION_TICKS)
    ax_b.set_yticklabels([str(tick) for tick in DIRECTION_TICKS])
    ax_b.yaxis.set_minor_locator(plt.NullLocator())
    ax_b.set_xticks([2, 10, 100, 1000, 5000, INFINITE_K_AT])
    ax_b.set_xticklabels(["2", "10", "100", "1000", "5000", "$\\infty$"])
    ax_b.xaxis.set_minor_locator(plt.NullLocator())
    for x_break in AXIS_BREAK_AT:
        ax_b.plot([x_break / 1.05, x_break * 1.05], [-0.026, 0.026], color="black", lw=0.8, clip_on=False, zorder=5,
                  transform=ax_b.get_xaxis_transform())
    ax_b.set_xlabel("number of dice $K$")
    ax_b.set_ylabel("directions for 95% variance")
    ax_b.set_title("Residual-stream dimension", loc="left")

    handles = []
    for width in WIDTHS:
        handles.append(Line2D([], [], color=WIDTH_COLOURS[width], marker=MARKER_OF_WIDTH[width],
                              ms=MARKER_SIZE_OF_WIDTH[width], lw=LINE_WIDTH_OF_WIDTH[width],
                              label=f"trained, width {width}"))
    for width in WIDTHS_OF_UNTRAINED_MODELS:
        handles.append(Line2D([], [], color=WIDTH_COLOURS[width], ls=":", lw=UNTRAINED_LINE_WIDTH,
                              label=f"untrained, width {width}"))
    handles.append(Line2D([], [], color=NULL_COLOUR, marker="D", ms=4, lw=0,
                          label=f"null model, width {belief['null_model']['width']}"))
    handles.append(Line2D([], [], color="black", ls="--", lw=1, label="counts only (a) / exact log belief (b)"))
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
    if data.get("sequences_read") != "unseen dice":
        sys.exit("dice_figure_data.json is not from the unseen-dice readouts; make it with extract_figure_data.py")
    figure = draw(data)
    save(figure, sys.argv[1] if len(sys.argv) > 1 else "dice_figure.png")
