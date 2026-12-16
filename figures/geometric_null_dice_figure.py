"""Belief R² on the dice against the number of dice K: the trained models (width 128) and the three null models, which get
the exact next-roll probabilities before every block. Everything as in the dice figure: 64000 sequences rolled with dice
outside the pool, all input positions 8-63, the affine probe fitted and tested on these sequences.

Reads readouts/dice_long_runs/unseen_dice (trained for 300,000 steps) and readouts/geometric_null_dice (made by
experiments/geometric_null_dice.py; mean over 5 random networks).
Usage: python geometric_null_dice_figure.py [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_style import TEXT_WIDTH_IN, apply_style, save

READOUTS = Path(__file__).parent / "readouts"
DICE_COUNTS_OF_NULL_MODELS = [2, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
DICE_COUNTS_OF_TRAINED_MODELS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
READOUT = "64000-sequences-all-positions"  # the default of experiments/dice_long_runs.py
FIT_AND_TEST_ON_UNSEEN_DICE = "fit and test on unseen dice"  # the probe's name in experiments/unseen_dice.py
LABELLED_DICE_COUNTS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
STYLE_OF_RULE = {  # rule: label, colour, marker
    "covariance": ("null, covariance rule", "#0072B2", "s"),
    "geometric": ("null, geometric attention $2^{-(t-s)}$", "#D55E00", "^"),
    "no attention": ("null, no attention", "#888888", "D"),
}


def trained_r_squared(number_of_dice):
    file_name = f"K-{number_of_dice}-steps-300000-seed-1-{READOUT}.json"
    path = READOUTS / "dice_long_runs" / "unseen_dice" / file_name
    readouts = json.loads(path.read_text())
    return readouts["belief R²"]["trained"][FIT_AND_TEST_ON_UNSEEN_DICE]


def null_r_squared(rule, number_of_dice):
    path = READOUTS / "geometric_null_dice" / f"K-{number_of_dice}-{READOUT}.json"
    scores_of_seeds = json.loads(path.read_text())[rule].values()
    return np.mean([scores[FIT_AND_TEST_ON_UNSEEN_DICE] for scores in scores_of_seeds])


def draw():
    figure, ax = plt.subplots(figsize=(0.75 * TEXT_WIDTH_IN, 3.1))
    trained = [trained_r_squared(number_of_dice) for number_of_dice in DICE_COUNTS_OF_TRAINED_MODELS]
    ax.plot(DICE_COUNTS_OF_TRAINED_MODELS, trained, color="#222222", marker="o", markersize=4.5, linewidth=1.5,
            label="trained model")
    for rule, (label, colour, marker) in STYLE_OF_RULE.items():
        values = [null_r_squared(rule, number_of_dice) for number_of_dice in DICE_COUNTS_OF_NULL_MODELS]
        ax.plot(DICE_COUNTS_OF_NULL_MODELS, values, color=colour, marker=marker, markersize=4, linewidth=1.3,
                label=label)
    ax.set_xscale("log")
    ax.set_xticks(LABELLED_DICE_COUNTS, [str(number_of_dice) for number_of_dice in LABELLED_DICE_COUNTS])
    ax.minorticks_off()
    ax.set_ylim(0, 1.03)
    ax.set_xlabel("number of dice $K$")
    ax.set_ylabel("belief $R^2$")
    ax.grid(axis="y", linewidth=0.4, color="#dddddd")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=2)
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), sys.argv[1] if len(sys.argv) > 1 else "geometric_null_dice.png", margin_in=0.04)
