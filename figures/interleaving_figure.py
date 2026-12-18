"""Interleaving figure: (a) the setup, (b) belief readability for λ = 0, 0.03, 0.05, 0.1, (c) the null model at
λ = 0.1, (d) the model trained on both λ = 0 and λ = 0.1 and told λ = 0.

Reads interleaving_figure_data.json (made by extract_figure_data.py): held-out R² of the per-position probe, final
layer, rows = the process that speaks next, columns = the process whose belief is read.
Usage: python interleaving_figure.py [output.png] [data.json]
The second argument draws other readouts in the same format, e.g. those of experiments/interleaving_from_position_16.py.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

from paper_style import TEXT_WIDTH_IN, apply_style, save

VIRIDIS = plt.get_cmap("viridis")
TOKEN_COLOURS = {"x": "#f28b82", "y": "#f8a072", "z": "#fdc15f"}
DEVIATION_SIZE = 6
ROUNDS = [("x", "y", "z"), ("x", "y", "z"), ("y", "x", "z"), ("x", "y", "z")]  # round 3 is swapped


def cell_text_colour(value):
    return "white" if value < 0.6 else "black"


def cell_text(value):
    """Two decimals, without a minus sign in front of zero. E.g. 0.958 -> "0.96", -0.003 -> "0.00"."""
    rounded = round(value, 2)
    if rounded == 0:
        rounded = 0.0
    return f"{rounded:.2f}"


def deviation_text(deviation):
    """Without the leading zero, which would not fit into a cell. E.g. 0.273 -> "±.27"."""
    return "±" + f"{deviation:.2f}".removeprefix("0")


def tag(ax, x, y, process):
    """A small coloured label X, Y or Z, in data coordinates of a grid."""
    ax.text(x, y, process.upper(), ha="center", va="center", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.15", fc=TOKEN_COLOURS[process], ec="none"), clip_on=False)


def draw_setup(ax_setup, width, height):
    """Panel (a): four rounds of tokens, the third one swapped. width, height: of the axes, in inches."""
    ax_setup.set_xlim(0, width)
    ax_setup.set_ylim(0, height)
    ax_setup.axis("off")
    tw, tg, rg, tx0, ty, th = 0.4, 0.04, 0.3, 0.2, 0.3, 0.2
    for r, order in enumerate(ROUNDS):
        rx = tx0 + r * (3 * tw + 2 * tg + rg)
        for j, process in enumerate(order):
            x = rx + j * (tw + tg)
            ax_setup.add_patch(FancyBboxPatch((x, ty), tw, th, boxstyle="round,pad=0,rounding_size=0.03",
                                              fc=TOKEN_COLOURS[process], ec="none"))
            ax_setup.text(x + tw / 2, ty + th / 2, f"${process}_{r + 1}$", ha="center", va="center", fontsize=10)
        rw = 3 * tw + 2 * tg
        ax_setup.plot([rx, rx, rx + rw, rx + rw], [ty + th + 0.05, ty + th + 0.09, ty + th + 0.09, ty + th + 0.05],
                      color="#444444", lw=0.7)
        ax_setup.text(rx + rw / 2, ty + th + 0.11, "round 3 (swapped)" if r == 2 else f"round {r + 1}",
                      ha="center", va="bottom", fontsize=9)
    ax_setup.text(rx + rw + 0.15, ty + th / 2, "…", ha="left", va="center", fontsize=10)
    ax_setup.text(tx0, ty - 0.06, "Each round: order X, Y, Z with probability $1-\\lambda$; "
                  "each of the 5 other orders with probability $\\lambda/5$.", ha="left", va="top", fontsize=9)
    ax_setup.text(0.02, ty + th / 2, "a", ha="left", va="center", fontsize=11, fontweight="bold")


def draw(panels):
    """panels: the grids of (b), any number of them, then (c) and (d). A panel with a "deviation" grid gets these
    numbers in small type below those of its "grid" (experiments/interleaving_seeds.py). With five grids in (b)
    everything is a little smaller, so that the figure keeps the text width."""
    number_of_grids_in_b = len(panels) - 2
    index_of_c = number_of_grids_in_b
    index_of_d = number_of_grids_in_b + 1
    is_crowded = number_of_grids_in_b > 4
    W, H = TEXT_WIDTH_IN, 2.40
    y0 = 0.42  # inches: bottom of the grids
    side = 0.62 if is_crowded else 0.725  # inches: side of one 3 x 3 grid
    number_size = 7 if is_crowded else 8
    title_size = 9 if is_crowded else 10
    letter_of_c_at = -2.05 if is_crowded else -1.6  # in cells; the title of (c) is wider than its grid
    xs = [0.47 + i * (side + 0.06) for i in range(number_of_grids_in_b)]
    xs.append(xs[-1] + side + 0.55)  # c: null model
    xs.append(xs[-1] + side + 0.62)  # d: announced
    colourbar_x = xs[-1] + side + 0.08
    fig = plt.figure(figsize=(W, H))

    def inches(x, y, w, h):
        return [x / W, y / H, w / W, h / H]

    top = y0 + side + 0.42
    ax_setup = fig.add_axes(inches(0, top, W, H - top))
    draw_setup(ax_setup, W, H - top)

    # (b)-(d) grids
    axes = []
    for i, (panel, x) in enumerate(zip(panels, xs)):
        grid = np.array(panel["grid"])
        ax = fig.add_axes(inches(x, y0, side, side))
        axes.append(ax)
        image = ax.imshow(grid, cmap=VIRIDIS, vmin=0, vmax=1)
        has_deviation = "deviation" in panel
        number_above_centre = 0.15 if has_deviation else 0  # in cells
        for r in range(3):
            for c in range(3):
                colour = cell_text_colour(grid[r, c])
                ax.text(c, r - number_above_centre, cell_text(grid[r, c]), ha="center", va="center",
                        fontsize=number_size, color=colour)
                if has_deviation:
                    ax.text(c, r + 0.27, deviation_text(panel["deviation"][r][c]), ha="center", va="center",
                            fontsize=DEVIATION_SIZE, color=colour)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.text(1, -0.68, panel["title"], ha="center", va="bottom", fontsize=title_size)
        for k, process in enumerate("xyz"):
            tag(ax, k, 2.95, process)
        ax.text(1, 3.4, "belief of", ha="center", va="top", fontsize=10)
        if i in (0, index_of_c, index_of_d):
            for k, process in enumerate("xyz"):
                tag(ax, -0.95, k, process)
        if i == 0:
            ax.text(-1.75, 1, "next to speak", ha="center", va="center", rotation=90, fontsize=title_size)
    for i, letter, letter_at in ((0, "b", -2.3), (index_of_c, "c", letter_of_c_at), (index_of_d, "d", -1.6)):
        axes[i].text(letter_at, -0.68, letter, ha="left", va="bottom", fontsize=11, fontweight="bold")
    colourbar_axes = fig.add_axes(inches(colourbar_x, y0, 0.09, side))
    colourbar = fig.colorbar(image, cax=colourbar_axes, ticks=[0, 0.5, 1])
    colourbar.ax.set_yticklabels(["0.0", "0.5", "1.0"])
    colourbar.set_label("belief $R^2$", fontsize=10)
    colourbar.outline.set_visible(False)
    return fig


if __name__ == "__main__":
    apply_style()
    data_of_the_paper = Path(__file__).parent / "interleaving_figure_data.json"
    data_path = Path(sys.argv[2]) if len(sys.argv) > 2 else data_of_the_paper
    data = json.loads(data_path.read_text())
    figure = draw(data["panels"])
    save(figure, sys.argv[1] if len(sys.argv) > 1 else "interleaving_figure.png")
