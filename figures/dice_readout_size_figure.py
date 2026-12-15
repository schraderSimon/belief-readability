"""Panel (a) of the dice figure with 16000 and with 2000 readout sequences.

Belief R² against the number of dice K, for the models of the dice figure (trained for 300,000 steps): held-out R² of
an affine probe shared across positions 8-63 on the final-layer residual stream, positions whose largest belief exceeds
0.99 left out. Filled markers and thick lines: the dice figure's values, the probe fitted on 12800 sequences and
tested on 3200. Open markers and thin lines: fitted on 1600 sequences and tested on 400. The untrained models and
the counts are drawn with 16000 sequences only. Null model: mean ± s.d. over 5 seeds.

Reads readouts/dice_long_runs (made by experiments/dice_long_runs.py, with and without --sequences 2000).
Usage: python dice_readout_size_figure.py [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dice_figure import MARKER_OF_WIDTH, NULL_COLOUR, UNTRAINED_COLOUR, WIDTH_COLOURS, WIDTHS
from paper_style import TEXT_WIDTH_IN, apply_style, save

READOUTS = Path(__file__).parent / "readouts" / "dice_long_runs"
DICE_COUNTS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
DICE_COUNTS_OF_NULL_MODEL = [4, 10, 100, 1000, 5000]
FEW_SEQUENCES = 2000
MANY_SEQUENCES = 16000
FIT_AND_TEST_ON_TRAINING_DICE = "fit and test on training dice"  # the probe's name in experiments/unseen_dice.py


def size_part_of(number_of_sequences: int) -> str:
    """What a file's name says about its readout sequences: nothing for 16000, "-2000-sequences" for 2000."""
    return "" if number_of_sequences == MANY_SEQUENCES else f"-{number_of_sequences}-sequences"


def series_of_reader(width: int, reader: str, number_of_sequences: int) -> list[float]:
    """One held-out belief R² per number of dice, of a reader ("trained", "untrained" or "counts only") of the
    models of this width. E.g. width 256, K = 100, 2000 sequences ->
    unseen_dice/K-100-width-256-steps-300000-seed-1-2000-sequences.json."""
    values = []
    for number_of_dice in DICE_COUNTS:
        width_part = "" if width == 128 else f"-width-{width}"
        file_name = f"K-{number_of_dice}{width_part}-steps-300000-seed-1{size_part_of(number_of_sequences)}.json"
        readouts = json.loads((READOUTS / "unseen_dice" / file_name).read_text())
        values.append(readouts["belief R²"][reader][FIT_AND_TEST_ON_TRAINING_DICE])
    return values


def null_model_mean_and_deviation(number_of_sequences: int) -> tuple[list[float], list[float]]:
    """(mean, standard deviation) over the 5 random networks, per number of dice."""
    means = []
    deviations = []
    for number_of_dice in DICE_COUNTS_OF_NULL_MODEL:
        file_name = f"K-{number_of_dice}{size_part_of(number_of_sequences)}.json"
        scores_of_seeds = json.loads((READOUTS / "null_model" / file_name).read_text())["seeds"].values()
        values_of_seeds = [scores[FIT_AND_TEST_ON_TRAINING_DICE] for scores in scores_of_seeds]
        means.append(float(np.mean(values_of_seeds)))
        deviations.append(float(np.std(values_of_seeds)))
    return means, deviations


def draw():
    figure, ax = plt.subplots(figsize=(0.62 * TEXT_WIDTH_IN, 3.4))
    for width in WIDTHS:
        colour = WIDTH_COLOURS[width]
        marker = MARKER_OF_WIDTH[width]
        few = series_of_reader(width, "trained", FEW_SEQUENCES)
        many = series_of_reader(width, "trained", MANY_SEQUENCES)
        ax.plot(DICE_COUNTS, few, marker=marker, color=colour, ms=4, lw=0.8, markerfacecolor="white", zorder=3)
        ax.plot(DICE_COUNTS, many, marker=marker, color=colour, ms=3.5, lw=1.5, zorder=4)

    few_means, few_deviations = null_model_mean_and_deviation(FEW_SEQUENCES)
    many_means, many_deviations = null_model_mean_and_deviation(MANY_SEQUENCES)
    ax.errorbar(DICE_COUNTS_OF_NULL_MODEL, few_means, yerr=few_deviations, fmt="D", color=NULL_COLOUR, ms=4.5,
                markerfacecolor="white", capsize=2, lw=0.8, zorder=2)
    ax.errorbar(DICE_COUNTS_OF_NULL_MODEL, many_means, yerr=many_deviations, fmt="D", color=NULL_COLOUR, ms=3.5,
                capsize=2, lw=1, zorder=2)

    untrained = series_of_reader(128, "untrained", MANY_SEQUENCES)
    counts_only = series_of_reader(128, "counts only", MANY_SEQUENCES)
    ax.plot(DICE_COUNTS, untrained, ":", color=UNTRAINED_COLOUR, lw=1.5, zorder=1)
    ax.plot(DICE_COUNTS, counts_only, "--", color="black", lw=1, zorder=1)

    ax.set_xscale("log")
    ax.set_xlim(1.7, 7000)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([2, 10, 100, 1000, 5000])
    ax.set_xticklabels(["2", "10", "100", "1000", "5000"])
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlabel("number of dice $K$")
    ax.set_ylabel("belief $R^2$")
    ax.set_title("Belief readability, 16000 and 2000 readout sequences", loc="left")

    handles = [Line2D([], [], color=WIDTH_COLOURS[128], marker="o", ms=3.5, lw=1.5, label="trained, width 128"),
               Line2D([], [], color=WIDTH_COLOURS[256], marker="s", ms=3.5, lw=1.5, label="trained, width 256"),
               Line2D([], [], color=WIDTH_COLOURS[512], marker="s", ms=3.5, lw=1.5, label="trained, width 512"),
               Line2D([], [], color=NULL_COLOUR, marker="D", ms=3.5, lw=0, label="null model"),
               Line2D([], [], color=UNTRAINED_COLOUR, ls=":", lw=1.5, label="untrained"),
               Line2D([], [], color="black", ls="--", lw=1, label="counts only"),
               Line2D([], [], color="#444444", marker="o", ms=3.5, lw=1.5, label="16000 sequences (dice figure)"),
               Line2D([], [], color="#444444", marker="o", ms=4, lw=0.8, markerfacecolor="white",
                      label="2000 sequences")]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02),
                  handlelength=2)
    figure.tight_layout(pad=0.3, rect=[0, 0.27, 1, 1])
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), sys.argv[1] if len(sys.argv) > 1 else "dice_readout_size.png")
