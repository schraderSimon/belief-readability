"""Next-roll loss on sequences rolled with dice outside the pool, against the input position (= the number of rolls
seen), for K = 10, 100, 1000 and 5000 training dice.

Three predictions: the trained model (width 128), Bayes over the K dice (exact if the die were one of the K), and the
infinite-dice rule (3 + c_j) / (18 + n), which is exact for a new die. Top row: the loss, the mean of -log P(next roll)
over 2000 sequences. Bottom row: the same loss minus the infinite-dice rule's, on the same rolls, which removes most
of the noise of the 2000 rolls per position.

Reads readouts/unseen_dice/losses (made by experiments/unseen_dice.py).
Usage: python unseen_dice_loss_figure.py [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper_style import TEXT_WIDTH_IN, apply_style, save

LOSSES = Path(__file__).parent / "readouts" / "unseen_dice" / "losses"
# The seed-0 runs stop when the excess loss falls below 1e-4: K = 10 at 48k steps, K = 100 at 99k, K = 1000 never.
SHORT_RUN = "model, at most 100k steps (seed 0)"
LONG_RUN = "model, 300k steps (seed 1)"
BAYES_OVER_THE_DICE = "Bayes over the K dice"
INFINITE_DICE_RULE = "infinite-dice rule"
FILE_OF_RUN = {SHORT_RUN: "K-{}-seed-0.json", LONG_RUN: "K-{}-steps-300000-seed-1.json"}
RUNS_OF_DICE_COUNT = {10: [SHORT_RUN], 100: [SHORT_RUN, LONG_RUN], 1000: [SHORT_RUN, LONG_RUN], 5000: [LONG_RUN]}
# line: colour, width, dashes
STYLE = {
    BAYES_OVER_THE_DICE: ("#9a9a9a", 2.6, "-"),
    SHORT_RUN: ("#0072B2", 1.1, "-"),
    LONG_RUN: ("#D55E00", 1.1, "-"),
    INFINITE_DICE_RULE: ("black", 1.0, "--"),
}


def losses_of(number_of_dice: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(input positions, {line: its loss at every position}) of one number of dice."""
    losses = {}
    for run in RUNS_OF_DICE_COUNT[number_of_dice]:
        saved = json.loads((LOSSES / FILE_OF_RUN[run].format(number_of_dice)).read_text())
        losses[run] = np.array(saved["next-roll loss"]["model"])
        losses[BAYES_OVER_THE_DICE] = np.array(saved["next-roll loss"][BAYES_OVER_THE_DICE])
        losses[INFINITE_DICE_RULE] = np.array(saved["next-roll loss"][INFINITE_DICE_RULE])
    return np.array(saved["input positions"]), losses


def draw():
    dice_counts = list(RUNS_OF_DICE_COUNT)
    figure, all_axes = plt.subplots(2, len(dice_counts), figsize=(TEXT_WIDTH_IN, 3.6), sharex=True)
    for column, number_of_dice in enumerate(dice_counts):
        positions, losses = losses_of(number_of_dice)
        loss_axes, difference_axes = all_axes[:, column]
        for line in STYLE:  # the order in which the lines are drawn: Bayes over the K dice below the models
            if line not in losses:
                continue
            colour, width, dashes = STYLE[line]
            loss_axes.plot(positions, losses[line], color=colour, lw=width, ls=dashes)
            difference = losses[line] - losses[INFINITE_DICE_RULE]
            difference_axes.plot(positions, difference, color=colour, lw=width, ls=dashes)
        loss_axes.set_title(f"$K = {number_of_dice}$", loc="center")
        loss_axes.set_ylim(1.66, 1.82)
        loss_axes.label_outer()
        difference_axes.set_xlabel("rolls seen")
        difference_axes.set_xticks([8, 20, 40, 63])
        difference_axes.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2), useMathText=True)
    all_axes[0, 0].set_ylabel("next-roll loss (nats)")
    all_axes[1, 0].set_ylabel("loss $-$ infinite-dice rule's")
    handles = [Line2D([], [], color=colour, lw=width, ls=dashes, label=line)
               for line, (colour, width, dashes) in STYLE.items()]
    figure.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    figure.tight_layout(pad=0.3, rect=[0, 0.13, 1, 1], w_pad=0.8)
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), sys.argv[1] if len(sys.argv) > 1 else "unseen_dice_loss.png")
