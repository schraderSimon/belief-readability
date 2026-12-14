"""Panel (a) of the dice figure, redrawn with 16000 readout sequences instead of 2000.

Belief R² against the number of dice K, for the models of the dice figure: held-out R² of an affine probe shared
across positions 8-63 on the final-layer residual stream, positions whose largest belief exceeds 0.99 left out. Filled
markers and thick lines: the probe fitted on 12800 sequences and tested on 3200. Open markers and thin lines: the
dice figure's values, fitted on 1600 sequences and tested on 400. The untrained models and the counts are drawn with
16000 sequences only; they change by at most 0.03. Null model: mean ± s.d. over 5 seeds.

Reads readouts/dice_readout_size (made by experiments/dice_readout_size.py).
Usage: python dice_readout_size_figure.py [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from dice_figure import NULL_COLOUR, UNTRAINED_COLOUR, WIDTH_COLOURS
from paper_style import TEXT_WIDTH_IN, apply_style, save

READOUTS = Path(__file__).parent / "readouts" / "dice_readout_size"
DICE_COUNTS = [2, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200, 500, 1000]
DICE_COUNTS_OF_WIDER_MODELS = [100, 500, 1000]
DICE_COUNTS_OF_NULL_MODEL = [4, 10, 100, 1000]
FEW_SEQUENCES, MANY_SEQUENCES = "2000", "16000"


def held_out_r_squared(file_name: str, reader: str, number_of_sequences: str) -> float:
    readouts = json.loads((READOUTS / file_name).read_text())
    return readouts["belief R²"][reader][number_of_sequences]["held out"]


def trained_series(dice_counts: list[int], width: int, reader: str, number_of_sequences: str) -> list[float]:
    """One value per number of dice, of the seed-0 model of this width. E.g. width 256, K = 100 ->
    K-100-width-256-seed-0.json."""
    values = []
    for number_of_dice in dice_counts:
        width_part = "" if width == 128 else f"-width-{width}"
        file_name = f"K-{number_of_dice}{width_part}-seed-0.json"
        values.append(held_out_r_squared(file_name, reader, number_of_sequences))
    return values


def null_model_mean_and_deviation(number_of_sequences: str) -> tuple[list[float], list[float]]:
    """(mean, standard deviation) over the 5 random networks, per number of dice."""
    means, deviations = [], []
    for number_of_dice in DICE_COUNTS_OF_NULL_MODEL:
        readouts = json.loads((READOUTS / f"null-model-K-{number_of_dice}.json").read_text())
        values_of_seeds = [scores[number_of_sequences]["held out"] for scores in readouts["belief R²"].values()]
        means.append(float(np.mean(values_of_seeds)))
        deviations.append(float(np.std(values_of_seeds)))
    return means, deviations


def draw():
    figure, ax = plt.subplots(figsize=(0.62 * TEXT_WIDTH_IN, 3.4))
    dice_counts_of_width = {128: DICE_COUNTS, 256: DICE_COUNTS_OF_WIDER_MODELS, 512: DICE_COUNTS_OF_WIDER_MODELS}
    marker_of_width = {128: "o", 256: "s", 512: "s"}
    for width, dice_counts in dice_counts_of_width.items():
        colour, marker = WIDTH_COLOURS[width], marker_of_width[width]
        few = trained_series(dice_counts, width, "trained", FEW_SEQUENCES)
        many = trained_series(dice_counts, width, "trained", MANY_SEQUENCES)
        ax.plot(dice_counts, few, marker=marker, color=colour, ms=4, lw=0.8, markerfacecolor="white", zorder=3)
        ax.plot(dice_counts, many, marker=marker, color=colour, ms=3.5, lw=1.5, zorder=4)

    few_means, few_deviations = null_model_mean_and_deviation(FEW_SEQUENCES)
    many_means, many_deviations = null_model_mean_and_deviation(MANY_SEQUENCES)
    ax.errorbar(DICE_COUNTS_OF_NULL_MODEL, few_means, yerr=few_deviations, fmt="D", color=NULL_COLOUR, ms=4.5,
                markerfacecolor="white", capsize=2, lw=0.8, zorder=2)
    ax.errorbar(DICE_COUNTS_OF_NULL_MODEL, many_means, yerr=many_deviations, fmt="D", color=NULL_COLOUR, ms=3.5,
                capsize=2, lw=1, zorder=2)

    untrained = trained_series(DICE_COUNTS, 128, "untrained", MANY_SEQUENCES)
    counts_only = trained_series(DICE_COUNTS, 128, "counts only", MANY_SEQUENCES)
    ax.plot(DICE_COUNTS, untrained, ":", color=UNTRAINED_COLOUR, lw=1.5, zorder=1)
    ax.plot(DICE_COUNTS, counts_only, "--", color="black", lw=1, zorder=1)

    ax.set_xscale("log")
    ax.set_xlim(1.7, 1400)
    ax.set_ylim(0, 1.03)
    ax.set_xticks([2, 10, 100, 1000])
    ax.set_xticklabels(["2", "10", "100", "1000"])
    ax.set_xlabel("number of dice $K$")
    ax.set_ylabel("belief $R^2$")
    ax.set_title("Belief readability, 16000 and 2000 readout sequences", loc="left")

    handles = [Line2D([], [], color=WIDTH_COLOURS[128], marker="o", ms=3.5, lw=1.5, label="trained, width 128"),
               Line2D([], [], color=WIDTH_COLOURS[256], marker="s", ms=3.5, lw=1.5, label="trained, width 256"),
               Line2D([], [], color=WIDTH_COLOURS[512], marker="s", ms=3.5, lw=1.5, label="trained, width 512"),
               Line2D([], [], color=NULL_COLOUR, marker="D", ms=3.5, lw=0, label="null model"),
               Line2D([], [], color=UNTRAINED_COLOUR, ls=":", lw=1.5, label="untrained"),
               Line2D([], [], color="black", ls="--", lw=1, label="counts only"),
               Line2D([], [], color="#444444", marker="o", ms=3.5, lw=1.5, label="16000 sequences"),
               Line2D([], [], color="#444444", marker="o", ms=4, lw=0.8, markerfacecolor="white",
                      label="2000 sequences (dice figure)")]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.02),
                  handlelength=2)
    figure.tight_layout(pad=0.3, rect=[0, 0.27, 1, 1])
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), sys.argv[1] if len(sys.argv) > 1 else "dice_readout_size.png")
