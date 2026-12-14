"""Belief R² on the dice against the number of dice K: the trained models (width 128) and the three null models, which get
the exact next-roll probabilities before every block. Affine probe, as in the dice figure.

Reads results/dice (trained, K up to 1000), results/dice_over_training (trained for 300k steps, K = 2000 and 5000) and
results/geometric_null/dice (made by experiments/geometric_null_dice.py; mean over 5 random networks). Writes
results/geometric_null/geometric_null_dice.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from paper_style import TEXT_WIDTH_IN, apply_style, save

RESULTS = Path(__file__).parents[1] / "results"
DICE_COUNTS = [2, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200, 500, 1000]
DICE_COUNTS_OF_LONG_RUNS = [2000, 5000]
LABELLED_DICE_COUNTS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
STYLE_OF_RULE = {  # rule: label, colour, marker
    "covariance": ("null, covariance rule", "#0072B2", "s"),
    "geometric": ("null, geometric attention $2^{-(t-s)}$", "#D55E00", "^"),
    "no attention": ("null, no attention", "#888888", "D"),
}


def trained_r_squared(number_of_dice):
    if number_of_dice in DICE_COUNTS_OF_LONG_RUNS:
        path = RESULTS / f"dice_over_training/K-{number_of_dice}-steps-300000-seed-1.json"
        return json.loads(path.read_text())["models"][-1]["belief R²"]
    return json.loads((RESULTS / f"dice/K-{number_of_dice}.json").read_text())["trained"]["belief R²"]


def null_r_squared(rule, number_of_dice):
    path = RESULTS / f"geometric_null/dice/K-{number_of_dice}.json"
    return np.mean(json.loads(path.read_text())[rule])


def draw():
    figure, ax = plt.subplots(figsize=(0.75 * TEXT_WIDTH_IN, 3.1))
    every_dice_count = DICE_COUNTS + DICE_COUNTS_OF_LONG_RUNS
    trained = [trained_r_squared(number_of_dice) for number_of_dice in every_dice_count]
    ax.plot(every_dice_count, trained, color="#222222", marker="o", markersize=4.5, linewidth=1.5, label="trained model")
    for rule, (label, colour, marker) in STYLE_OF_RULE.items():
        values = [null_r_squared(rule, number_of_dice) for number_of_dice in every_dice_count]
        ax.plot(every_dice_count, values, color=colour, marker=marker, markersize=4, linewidth=1.3, label=label)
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
    save(draw(), RESULTS / "geometric_null/geometric_null_dice.png")
