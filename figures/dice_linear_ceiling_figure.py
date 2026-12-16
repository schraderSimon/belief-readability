"""The trained models' belief R² against the number of dice K, next to the best that any affine probe on a residual
stream of the same width could have.

Solid lines with markers: the trained models of panel (a) of the dice figure. Dashed lines in the same colours: the
ceiling of that width, the held-out R² of the exact beliefs projected onto their top `width` principal components
(experiments/dice_linear_ceiling.py); it is 1 as long as K - 1 <= width. Both on the same 64000 sequences rolled with
dice outside the pool, input positions 8-63.

Reads dice_figure_data.json and readouts/dice_linear_ceiling.
Usage: python dice_linear_ceiling_figure.py [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from dice_figure import LINE_WIDTH_OF_WIDTH, MARKER_OF_WIDTH, MARKER_SIZE_OF_WIDTH, WIDTH_COLOURS, WIDTHS
from paper_style import TEXT_WIDTH_IN, apply_style, save

FIGURES = Path(__file__).parent
KIND_OF_DICE = "unseen dice"
READOUT = "64000-sequences-all-positions"
LABELLED_DICE_COUNTS = [2, 10, 100, 1000, 5000]


def ceilings_of(width: int, dice_counts: list[int]) -> list[float]:
    """E.g. width 256, K = 500 -> K-500-64000-sequences-all-positions.json, {"unseen dice": {"256": ...}}."""
    ceilings = []
    for number_of_dice in dice_counts:
        path = FIGURES / "readouts" / "dice_linear_ceiling" / f"K-{number_of_dice}-{READOUT}.json"
        ceilings.append(json.loads(path.read_text())[KIND_OF_DICE][str(width)])
    return ceilings


def draw():
    belief = json.loads((FIGURES / "dice_figure_data.json").read_text())["belief_r_squared"]
    dice_counts = belief["K"]
    figure, ax = plt.subplots(figsize=(0.62 * TEXT_WIDTH_IN, 3.1))
    for width in WIDTHS:
        colour = WIDTH_COLOURS[width]
        ax.plot(dice_counts, ceilings_of(width, dice_counts), "--", color=colour, lw=1.3, zorder=2)
        ax.plot(dice_counts, belief["trained"][str(width)], color=colour, marker=MARKER_OF_WIDTH[width],
                ms=MARKER_SIZE_OF_WIDTH[width], lw=LINE_WIDTH_OF_WIDTH[width], zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(1.7, 7000)
    ax.set_ylim(0, 1.03)
    ax.set_xticks(LABELLED_DICE_COUNTS, [str(number_of_dice) for number_of_dice in LABELLED_DICE_COUNTS])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("number of dice $K$")
    ax.set_ylabel("belief $R^2$")

    trained_handles = []
    ceiling_handles = []
    for width in WIDTHS:
        colour = WIDTH_COLOURS[width]
        trained_handles.append(Line2D([], [], color=colour, marker=MARKER_OF_WIDTH[width],
                                      ms=MARKER_SIZE_OF_WIDTH[width], lw=LINE_WIDTH_OF_WIDTH[width],
                                      label=f"trained, width {width}"))
        ceiling_handles.append(Line2D([], [], color=colour, ls="--", lw=1.3, label=f"best linear, width {width}"))
    figure.legend(handles=trained_handles + ceiling_handles, loc="lower center", ncol=2, frameon=False, fontsize=9,
                  bbox_to_anchor=(0.5, -0.02), handlelength=2.4)
    figure.tight_layout(pad=0.3, rect=[0, 0.2, 1, 1])
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), sys.argv[1] if len(sys.argv) > 1 else "dice_linear_ceiling.png", margin_in=0.04)
