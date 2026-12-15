"""Next-roll loss on sequences rolled with dice outside the pool, against the input position (= the number of rolls
seen), for K = 10, 100, 1000 and 5000 training dice.

Three predictions: the trained model (width 128, 300,000 steps), Bayes over the K dice (exact if the die were one of
the K), and the infinite-dice rule (3 + c_j) / (18 + n), which is exact for a new die. Top row: the loss, the mean of
-log P(next roll) over the readout sequences (16000 for the saved readouts). Bottom row: the same loss minus the
infinite-dice rule's, on the same rolls, which removes most of the noise of the rolls.

Reads readouts/dice_long_runs/losses (made by experiments/dice_long_runs.py).
Usage: python unseen_dice_loss_figure.py [output.png]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from paper_style import TEXT_WIDTH_IN, apply_style, save

LOSSES = Path(__file__).parent / "readouts" / "dice_long_runs" / "losses"
READOUT_SEQUENCES = 16000  # of the saved readouts; experiments/dice_long_runs.py now reads with 64000 by default
MODEL = "model"
BAYES_OVER_THE_DICE = "Bayes over the K dice"
INFINITE_DICE_RULE = "infinite-dice rule"
DICE_COUNTS = [10, 100, 1000, 5000]
# line: colour, width, dashes
STYLE = {
    BAYES_OVER_THE_DICE: ("#9a9a9a", 2.6, "-"),
    MODEL: ("#D55E00", 1.1, "-"),
    INFINITE_DICE_RULE: ("black", 1.0, "--"),
}


def losses_of(number_of_dice: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """(input positions, {line: its loss at every position}) of one number of dice."""
    file_name = f"K-{number_of_dice}-steps-300000-seed-1-{READOUT_SEQUENCES}-sequences.json"
    saved = json.loads((LOSSES / file_name).read_text())
    losses = {line: np.array(saved["next-roll loss"][line]) for line in STYLE}
    return np.array(saved["input positions"]), losses


def draw():
    figure, all_axes = plt.subplots(2, len(DICE_COUNTS), figsize=(TEXT_WIDTH_IN, 3.6), sharex=True)
    for column, number_of_dice in enumerate(DICE_COUNTS):
        positions, losses = losses_of(number_of_dice)
        loss_axes, difference_axes = all_axes[:, column]
        for line in STYLE:  # the order in which the lines are drawn: Bayes over the K dice below the model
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
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.01))
    figure.tight_layout(pad=0.3, rect=[0, 0.08, 1, 1], w_pad=0.8)
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), sys.argv[1] if len(sys.argv) > 1 else "unseen_dice_loss.png")
