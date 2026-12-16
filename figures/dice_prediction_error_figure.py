"""How much worse than Bayes the next roll is predicted from each way of representing the belief, against the number of
dice K. One panel per width, one shared logarithmic axis.

The error is the mean KL(Bayes over the K dice ‖ prediction) in nats per roll (experiments/dice_prediction_error.py).
Solid with markers: the trained model's own prediction. Dashed: the prediction from the belief that the affine probe
reads from its residual stream. Dash-dotted with small markers: the same with a probe that sees only the principal
components that hold 95% of the residual stream's variance. Dotted: the prediction from the exact belief projected onto
its top `width` principal components, only for K - 1 > width (with fewer dice the projection is exact). Grey: the
infinite-dice rule. Light grey, dash-dotted: uniform guessing, 1/6 for every face. These two are the same in every
panel. Sequences rolled with the K training dice, input positions 8-63, held-out sequences.

Reads readouts/dice_prediction_error.
Usage: python dice_prediction_error_figure.py [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dice_figure import LINE_WIDTH_OF_WIDTH, MARKER_OF_WIDTH, MARKER_SIZE_OF_WIDTH, NULL_COLOUR, WIDTH_COLOURS, WIDTHS
from paper_style import TEXT_WIDTH_IN, apply_style, save

READOUTS = Path(__file__).parent / "readouts" / "dice_prediction_error"
READOUT = "64000-sequences-all-positions"
DICE_COUNTS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
LABELLED_DICE_COUNTS = [2, 10, 100, 1000, 5000]
LABELLED_ERRORS = [1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1]
MODEL = "model"
LINEARLY_READ_OUT_BELIEF = "linearly read-out belief"
HIGH_VARIANCE_BELIEF = "high-variance belief"
BEST_LINEAR_BELIEF = "best linear belief"
INFINITE_DICE_RULE = "infinite-dice rule"
UNIFORM_GUESSING = "uniform guessing"
UNIFORM_COLOUR = "#b5b5b5"  # lighter than the grey of the infinite-dice rule
DASHED_LINE_WIDTH = 1.3
DASH_DOTTED_LINE_WIDTH = 1.0
SMALL_MARKER_SIZE = 2
DOTTED_LINE_WIDTH = 1.6
GREY_LINE_WIDTH = 1.2


def readouts_of_dice_counts() -> dict[int, dict]:
    """{K: the content of K-<K>-64000-sequences-all-positions.json}."""
    readouts = {}
    for number_of_dice in DICE_COUNTS:
        path = READOUTS / f"K-{number_of_dice}-{READOUT}.json"
        readouts[number_of_dice] = json.loads(path.read_text())
    return readouts


def line_of(prediction: str, width: int, readouts: dict[int, dict]) -> tuple[list[int], list[float]]:
    """(the K at which this prediction was read, its errors there)."""
    dice_counts = []
    errors = []
    for number_of_dice, readout in readouts.items():
        errors_of_width = readout["widths"][str(width)]
        if prediction in errors_of_width:
            dice_counts.append(number_of_dice)
            errors.append(errors_of_width[prediction]["KL"])
    return dice_counts, errors


def draw_panel(ax, width: int, readouts: dict[int, dict]) -> None:
    colour = WIDTH_COLOURS[width]
    errors_of_uniform_guessing = [readout[UNIFORM_GUESSING]["KL"] for readout in readouts.values()]
    ax.plot(list(readouts), errors_of_uniform_guessing, "-.", color=UNIFORM_COLOUR, lw=GREY_LINE_WIDTH, zorder=1)
    errors_of_rule = [readout[INFINITE_DICE_RULE]["KL"] for readout in readouts.values()]
    ax.plot(list(readouts), errors_of_rule, color=NULL_COLOUR, lw=GREY_LINE_WIDTH, zorder=1)
    ax.plot(*line_of(BEST_LINEAR_BELIEF, width, readouts), ":", color=colour, lw=DOTTED_LINE_WIDTH, zorder=2)
    ax.plot(*line_of(LINEARLY_READ_OUT_BELIEF, width, readouts), "--", color=colour, lw=DASHED_LINE_WIDTH, zorder=2)
    ax.plot(*line_of(HIGH_VARIANCE_BELIEF, width, readouts), "-.", color=colour, marker=MARKER_OF_WIDTH[width],
            ms=SMALL_MARKER_SIZE, lw=DASH_DOTTED_LINE_WIDTH, zorder=2)
    ax.plot(*line_of(MODEL, width, readouts), color=colour, marker=MARKER_OF_WIDTH[width],
            ms=MARKER_SIZE_OF_WIDTH[width], lw=LINE_WIDTH_OF_WIDTH[width], zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1.7, 7000)
    ax.set_ylim(4e-9, 1)
    ax.set_xticks(LABELLED_DICE_COUNTS, [str(number_of_dice) for number_of_dice in LABELLED_DICE_COUNTS])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_yticks(LABELLED_ERRORS)
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("number of dice $K$")
    ax.set_title(f"Width {width}", loc="left")


def legend_handles() -> list[Line2D]:
    """The line styles mean the same in every panel, so the legend shows them in black; the colour is the panel's."""
    return [
        Line2D([], [], color="black", marker="o", ms=3, lw=1.5, label="trained model"),
        Line2D([], [], color="black", ls="--", lw=DASHED_LINE_WIDTH, label="linearly read-out belief"),
        Line2D([], [], color="black", ls="-.", marker="o", ms=SMALL_MARKER_SIZE, lw=DASH_DOTTED_LINE_WIDTH,
               label="read out from 95%-variance directions"),
        Line2D([], [], color="black", ls=":", lw=DOTTED_LINE_WIDTH, label="best linear belief of that width"),
        Line2D([], [], color=NULL_COLOUR, lw=GREY_LINE_WIDTH, label="infinite-dice rule"),
        Line2D([], [], color=UNIFORM_COLOUR, ls="-.", lw=GREY_LINE_WIDTH, label="uniform guessing"),
    ]


def draw():
    readouts = readouts_of_dice_counts()
    figure, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.75), sharey=True)
    for ax, width in zip(axes, WIDTHS):
        draw_panel(ax, width, readouts)
    axes[0].set_ylabel("KL from Bayes (nats per roll)")
    figure.legend(handles=legend_handles(), loc="lower center", ncol=3, frameon=False, fontsize=9,
                  bbox_to_anchor=(0.5, -0.02), handlelength=2.4)
    figure.tight_layout(pad=0.3, rect=[0, 0.17, 1, 1], w_pad=1.2)
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), sys.argv[1] if len(sys.argv) > 1 else "dice_prediction_error.png", margin_in=0.04)
