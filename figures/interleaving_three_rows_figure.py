"""Interleaving figure in three rows: (a) the setup; (b) belief readability for λ = 0, 0.03, 0.05, 0.1, 0.5; (c) three
null models at λ = 0.1 and (d) the model trained on both λ = 0 and λ = 0.1, told λ = 0 and told λ = 0.1.

With (b) in a row of its own the grids are large enough for a second number in every cell: below the mean over the
training seeds (in (c): over the random networks) either the standard deviation or the smallest and the largest value.
Held-out R² of the per-position probe, final layer, input positions from 16 on; rows = the process that speaks next,
columns = the process whose belief is read.

Reads readouts/interleaving_seeds/interleaving_three_rows_figure_data.json, which is made by
experiments/interleaving_seeds_overnight.py.
Usage: python interleaving_three_rows_figure.py [output.png] [range or deviation or none]
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from interleaving_figure import VIRIDIS, cell_text, cell_text_colour, deviation_text, draw_setup, tag
from matplotlib.transforms import Bbox

from paper_style import TEXT_WIDTH_IN, apply_style

DATA = Path(__file__).parent / "readouts" / "interleaving_seeds" / "interleaving_three_rows_figure_data.json"
RANGE = "range"
DEVIATION = "deviation"
NO_SPREAD = "none"
WIDTH = TEXT_WIDTH_IN
SETUP_HEIGHT = 0.835  # inches, as in interleaving_figure.py
SIDE = 1.06  # inches: side of one 3 x 3 grid
CELL = SIDE / 3
LEFT = 0.50  # inches: left edge of the first grid of a row
LEFT_OF_PANEL_LETTERS = 0.02  # inches from the left edge of the figure: where interleaving_figure.py puts "a"
STEP = SIDE + 0.09  # from one grid of a row to the next
BOTTOM_OF_LOWER_ROW = 0.45
BOTTOM_OF_UPPER_ROW = 2.44
HEIGHT = BOTTOM_OF_UPPER_ROW + SIDE + 0.30 + SETUP_HEIGHT
FIRST_SLOT_OF_D = 3  # (c) fills the slots 0-2 of the lower row, (d) the slots 3 and 4
MEAN_SIZE = 9
SPREAD_SIZE = 6
MARGIN = 0.01  # inches of white around the drawing
HEADING_OF_D = "Trained on non-ergodic mixture, $\\lambda \\in \\{0, 0.1\\}$"


def without_leading_zero(value: float) -> str:
    """The form that fits twice into one cell. E.g. 0.042 -> ".04", -0.012 -> "-.01", 0.004 -> ".00"."""
    return cell_text(value).replace("0.", ".", 1)


def spread_text(values: np.ndarray, spread: str) -> str:
    """Of one cell over the seeds. E.g. (0.1, 0.2, 0.6): "deviation" -> "±.26", "range" -> ".10–.60"."""
    if spread == DEVIATION:
        return deviation_text(values.std(ddof=1))
    return f"{without_leading_zero(values.min())}–{without_leading_zero(values.max())}"


def below_the_grid(inches: float) -> float:
    """A height below the bottom edge of a grid, in the grid's own coordinates (cells, counted downwards)."""
    return 2.5 + inches / CELL


def above_the_grid(inches: float) -> float:
    return -0.5 - inches / CELL


def left_of_the_grid(inches: float) -> float:
    return -0.5 - inches / CELL


LETTER_LEFT_OF_FIRST_GRID = left_of_the_grid(LEFT - LEFT_OF_PANEL_LETTERS)  # in cells of the first grid of a row


def draw_grid(fig, slot: int, bottom: float, panel: dict, spread: str, has_row_labels: bool, has_axis_title: bool):
    """One 3 x 3 grid with the mean over panel["grids"] in every cell and, unless spread is "none", the spread below."""
    grids_of_seeds = np.array(panel["grids"])
    means = grids_of_seeds.mean(axis=0)
    left = LEFT + slot * STEP
    ax = fig.add_axes([left / WIDTH, bottom / HEIGHT, SIDE / WIDTH, SIDE / HEIGHT])
    image = ax.imshow(means, cmap=VIRIDIS, vmin=0, vmax=1)
    mean_above_centre = 0 if spread == NO_SPREAD else 0.13  # in cells
    for row in range(3):
        for column in range(3):
            colour = cell_text_colour(means[row, column])
            ax.text(column, row - mean_above_centre, cell_text(means[row, column]), ha="center", va="center",
                    fontsize=MEAN_SIZE, color=colour)
            if spread != NO_SPREAD:
                text = spread_text(grids_of_seeds[:, row, column], spread)
                ax.text(column, row + 0.25, text, ha="center", va="center", fontsize=SPREAD_SIZE, color=colour)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.text(1, above_the_grid(0.04), panel["title"], ha="center", va="bottom", fontsize=10)
    for index, process in enumerate("xyz"):
        tag(ax, index, below_the_grid(0.11), process)
    ax.text(1, below_the_grid(0.22), "belief of", ha="center", va="top", fontsize=10)
    if has_row_labels:
        for index, process in enumerate("xyz"):
            tag(ax, left_of_the_grid(0.11), index, process)
    if has_axis_title:
        ax.text(left_of_the_grid(0.31), 1, "next to speak", ha="center", va="center", rotation=90, fontsize=10)
    return ax, image


def draw(figure_data: dict, spread: str):
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    bottom_of_setup = HEIGHT - SETUP_HEIGHT
    ax_setup = fig.add_axes([0, bottom_of_setup / HEIGHT, 1, SETUP_HEIGHT / HEIGHT])
    draw_setup(ax_setup, WIDTH, SETUP_HEIGHT)

    for slot, panel in enumerate(figure_data["b"]):
        is_first = slot == 0
        ax, image = draw_grid(fig, slot, BOTTOM_OF_UPPER_ROW, panel, spread, is_first, is_first)
        if is_first:
            ax.text(LETTER_LEFT_OF_FIRST_GRID, above_the_grid(0.04), "b", ha="left", va="bottom", fontsize=11,
                    fontweight="bold")

    for slot, panel in enumerate(figure_data["c"]):
        is_first = slot == 0
        ax, image = draw_grid(fig, slot, BOTTOM_OF_LOWER_ROW, panel, spread, is_first, is_first)
        if is_first:
            ax.text(LETTER_LEFT_OF_FIRST_GRID, above_the_grid(0.25), "c", ha="left", va="bottom", fontsize=11,
                    fontweight="bold")
            ax.text(left_of_the_grid(0.22), above_the_grid(0.25), "Null models, $\\lambda = 0.1$", ha="left",
                    va="bottom", fontsize=10)

    for panel_number, panel in enumerate(figure_data["d"]):
        is_first = panel_number == 0
        ax, image = draw_grid(fig, FIRST_SLOT_OF_D + panel_number, BOTTOM_OF_LOWER_ROW, panel, spread, False, False)
        if is_first:
            ax.text(-0.5, above_the_grid(0.25), "d", ha="left", va="bottom", fontsize=11, fontweight="bold")
            ax.text(-0.5 + 0.20 / CELL, above_the_grid(0.25), HEADING_OF_D, ha="left", va="bottom", fontsize=10)

    left_of_colourbar = LEFT + 4 * STEP + SIDE + 0.08
    for bottom in [BOTTOM_OF_LOWER_ROW, BOTTOM_OF_UPPER_ROW]:
        colourbar_axes = fig.add_axes([left_of_colourbar / WIDTH, bottom / HEIGHT, 0.09 / WIDTH, SIDE / HEIGHT])
        colourbar = fig.colorbar(image, cax=colourbar_axes, ticks=[0, 0.5, 1])
        colourbar.ax.set_yticklabels(["0.0", "0.5", "1.0"])
        colourbar.set_label("belief $R^2$", fontsize=10)
        colourbar.outline.set_visible(False)
    return fig


def box_of_the_drawing(fig) -> Bbox:
    """The smallest box, in inches from the lower left corner of the figure, that holds everything drawn.

    Matplotlib's own tight box leaves white space around text, because it counts the full line height of every label.
    This one looks at the pixels instead: the figure is drawn once, and the box spans the pixels that are not white,
    plus 0.01 inches on every side (the saved file has finer pixels, which can reach a little further). E.g. a 2 x 1
    inch figure at 100 dpi whose only mark fills the pixel columns 20-119 and the pixel rows 10-59, counted from the
    top: Bbox [[0.19, 0.39], [1.21, 0.91]]."""
    fig.canvas.draw()
    pixels = np.asarray(fig.canvas.buffer_rgba())
    colours = pixels[:, :, :3]
    is_drawn = (colours < 255).any(axis=2)
    rows_drawn = np.flatnonzero(is_drawn.any(axis=1))
    columns_drawn = np.flatnonzero(is_drawn.any(axis=0))
    number_of_rows = pixels.shape[0]
    left = columns_drawn[0] / fig.dpi - MARGIN
    right = (columns_drawn[-1] + 1) / fig.dpi + MARGIN
    bottom = (number_of_rows - rows_drawn[-1] - 1) / fig.dpi - MARGIN
    top = (number_of_rows - rows_drawn[0]) / fig.dpi + MARGIN
    return Bbox([[left, bottom], [right, top]])


if __name__ == "__main__":
    apply_style()
    output = sys.argv[1] if len(sys.argv) > 1 else "interleaving_three_rows_figure.png"
    spread = sys.argv[2] if len(sys.argv) > 2 else RANGE
    if spread not in [RANGE, DEVIATION, NO_SPREAD]:
        sys.exit(__doc__)
    figure = draw(json.loads(DATA.read_text()), spread)
    figure.savefig(output, bbox_inches=box_of_the_drawing(figure))
