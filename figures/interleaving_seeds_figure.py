"""Panel (b) of the interleaving figure over six training seeds: belief readability for λ = 0, 0.03, 0.05, 0.1.

Every cell: the mean or the median over the seeds, and below it either the standard deviation or the smallest and the
largest value. The median and the range show better that at λ = 0 one seed differs from the other five. Held-out R² of
the per-position probe, final layer, input positions from 16 on; rows = the process that speaks next, columns = the
process whose belief is read.

Reads readouts/interleaving_seeds (experiments/interleaving_seeds.py).
Usage: python interleaving_seeds_figure.py [output.png] [mean or median] [deviation or range]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from interleaving_figure import VIRIDIS, cell_text, cell_text_colour, tag
from paper_style import TEXT_WIDTH_IN, apply_style, save

READOUTS = Path(__file__).parent / "readouts" / "interleaving_seeds"
STRENGTHS = [0, 0.03, 0.05, 0.1]
PROCESSES = "xyz"
MEAN = "mean"
MEDIAN = "median"
DEVIATION = "deviation"
RANGE = "range"
SPREAD_SIZE = {DEVIATION: 7, RANGE: 6}

# In inches
FIGURE_HEIGHT = 2.1
GRID_SIDE = 1.2
GAP_BETWEEN_GRIDS = 0.13
LEFT_OF_FIRST_GRID = 0.62
BOTTOM_OF_GRIDS = 0.5


def centre_of(values: np.ndarray, centre: str) -> float:
    """Of one cell over the seeds. E.g. (0.1, 0.2, 0.6): "mean" -> 0.3, "median" -> 0.2."""
    if centre == MEAN:
        return float(values.mean())
    return float(np.median(values))


def spread_text(values: np.ndarray, spread: str) -> str:
    """E.g. (0.1, 0.2, 0.6): "deviation" -> "± 0.26", "range" -> "0.10–0.60"."""
    if spread == DEVIATION:
        return f"± {values.std(ddof=1):.2f}"
    return f"{cell_text(values.min())}–{cell_text(values.max())}"


def draw_grid(ax, grids_of_seeds: np.ndarray, title: str, centre: str, spread: str):
    """grids_of_seeds [seed, generator that comes next, generator read]."""
    centres = np.empty((3, 3))
    for row in range(3):
        for column in range(3):
            values_of_seeds = grids_of_seeds[:, row, column]
            centres[row, column] = centre_of(values_of_seeds, centre)
            colour = cell_text_colour(centres[row, column])
            ax.text(column, row - 0.12, cell_text(centres[row, column]), ha="center", va="center", fontsize=10,
                    color=colour)
            ax.text(column, row + 0.24, spread_text(values_of_seeds, spread), ha="center", va="center",
                    fontsize=SPREAD_SIZE[spread], color=colour)
    image = ax.imshow(centres, cmap=VIRIDIS, vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title(title, loc="center", fontsize=10, pad=4)
    for column, process in enumerate(PROCESSES):
        tag(ax, column, 2.75, process)
    ax.text(1, 3.02, "belief of", ha="center", va="top", fontsize=10)
    return image


def draw(centre: str, spread: str):
    figure = plt.figure(figsize=(TEXT_WIDTH_IN, FIGURE_HEIGHT))
    height = GRID_SIDE / FIGURE_HEIGHT
    bottom = BOTTOM_OF_GRIDS / FIGURE_HEIGHT
    left_in_inches = LEFT_OF_FIRST_GRID
    for strength in STRENGTHS:
        grid_of_seed = json.loads((READOUTS / f"lambda-{strength:g}.json").read_text())
        ax = figure.add_axes([left_in_inches / TEXT_WIDTH_IN, bottom, GRID_SIDE / TEXT_WIDTH_IN, height])
        image = draw_grid(ax, np.array(list(grid_of_seed.values())), f"$\\lambda = {strength:g}$", centre, spread)
        if strength == STRENGTHS[0]:
            for row, process in enumerate(PROCESSES):
                tag(ax, -0.75, row, process)
            ax.text(-1.2, 1, "next to speak", ha="center", va="center", rotation=90, fontsize=10)
        left_in_inches += GRID_SIDE + GAP_BETWEEN_GRIDS
    colourbar_axes = figure.add_axes([(left_in_inches - 0.03) / TEXT_WIDTH_IN, bottom, 0.09 / TEXT_WIDTH_IN, height])
    colourbar = figure.colorbar(image, cax=colourbar_axes, ticks=[0, 0.5, 1])
    colourbar.ax.set_yticklabels(["0.0", "0.5", "1.0"])
    colourbar.set_label("belief $R^2$", fontsize=10)
    colourbar.outline.set_visible(False)
    return figure


if __name__ == "__main__":
    apply_style()
    output = sys.argv[1] if len(sys.argv) > 1 else "interleaving_seeds_figure.png"
    centre = sys.argv[2] if len(sys.argv) > 2 else MEAN
    spread = sys.argv[3] if len(sys.argv) > 3 else DEVIATION
    if centre not in [MEAN, MEDIAN] or spread not in SPREAD_SIZE:
        sys.exit(__doc__)
    save(draw(centre, spread), output, margin_in=0.04)
