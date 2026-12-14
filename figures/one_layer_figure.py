"""Heatmaps of belief R² on the interleaving process: one row per λ; columns: the trained one-layer model, and the trained
four-layer model after its first layer and after its last. Same colours and scale as figures/geometric_null_figure.py.

Reads results/one_layer (experiments/one_layer.py) and results/geometric_null (experiments/geometric_null.py): rows of a
grid = the process that speaks next, columns = the process whose belief is read. The one-layer models were trained for
100k steps; the four-layer models for 100k at λ = 0 and 300k at the other λ. Writes results/one_layer/one_layer.png.
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from interleaving_figure import VIRIDIS, cell_text_colour, tag
from paper_style import TEXT_WIDTH_IN, apply_style, save

RESULTS = Path(__file__).parents[1] / "results"
FOUR_LAYERS = RESULTS / "geometric_null"
STRENGTHS = ["0", "0.03", "0.1", "0.5"]
COLUMN_TITLES = ["1 layer,\nfinal", "4 layers,\nafter layer 1", "4 layers,\nfinal"]


def grids_of(strength):
    """The three grids of a row, in the order of COLUMN_TITLES."""
    one_layer = json.loads((RESULTS / f"one_layer/final-lambda-{strength}.json").read_text())
    grids = [np.array(one_layer)]
    for readout in ["per-position-from-position-3-after-block-1", "per-position-from-position-3"]:
        four_layers = json.loads((FOUR_LAYERS / readout / f"trained-lambda-{strength}.json").read_text())
        grids.append(np.array(four_layers["mean"]))
    return grids


def draw_grid(ax, grid):
    image = ax.imshow(grid, cmap=VIRIDIS, vmin=0, vmax=1)
    for speaks_next in range(3):
        for read in range(3):
            value = round(grid[speaks_next, read], 2) + 0.0  # + 0.0 turns -0.0 into 0.0
            ax.text(read, speaks_next, f"{value:.2f}", ha="center", va="center", fontsize=9,
                    color=cell_text_colour(value))
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def draw():
    figure, axes = plt.subplots(len(STRENGTHS), len(COLUMN_TITLES), figsize=(0.8 * TEXT_WIDTH_IN, 6.0))
    figure.subplots_adjust(left=0.2, right=0.86, top=0.925, bottom=0.08, wspace=0.12, hspace=0.12)
    for row, strength in enumerate(STRENGTHS):
        for column, grid in enumerate(grids_of(strength)):
            ax = axes[row, column]
            image = draw_grid(ax, grid)
            if row == 0:
                ax.set_title(COLUMN_TITLES[column], loc="center", fontsize=10)
            if row == len(STRENGTHS) - 1:
                for index, process in enumerate("xyz"):
                    tag(ax, index, 2.85, process)
                ax.text(1, 3.2, "belief of", ha="center", va="top", fontsize=10)
            if column == 0:
                for index, process in enumerate("xyz"):
                    tag(ax, -0.85, index, process)
                ax.text(-1.5, 1, f"$\\lambda = {strength}$\nnext to speak", ha="center", va="center", rotation=90,
                        fontsize=10)
    colourbar_axes = figure.add_axes([0.89, 0.35, 0.02, 0.3])
    colourbar = figure.colorbar(image, cax=colourbar_axes, ticks=[0, 0.5, 1])
    colourbar.set_label("belief $R^2$", fontsize=10)
    colourbar.outline.set_visible(False)
    return figure


if __name__ == "__main__":
    apply_style()
    save(draw(), RESULTS / "one_layer/one_layer.png")
