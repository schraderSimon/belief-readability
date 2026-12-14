"""Heatmaps of belief R² on the interleaving process: one row per λ, one column per model (trained model, null model with
the covariance rule, with geometric attention, without attention). Same colours and scale as the interleaving figure.

Reads results/geometric_null (made by experiments/geometric_null.py): rows of a grid = the process that speaks next,
columns = the process whose belief is read; null models: mean over 5 random networks. The argument says what the null
models get: the log next-token probabilities (before every block but the first), or the probabilities before every block.
With first-block the null models get the probabilities too, but every model is read after its first block, not its last.
Usage: python geometric_null_figure.py [logs | probabilities | first-block]; writes geometric_null.png,
geometric_null_probabilities.png or geometric_null_first_block.png into results/geometric_null.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from interleaving_figure import VIRIDIS, cell_text_colour, tag
from paper_style import TEXT_WIDTH_IN, apply_style, save

RESULTS = Path(__file__).parents[1] / "results/geometric_null"
READOUT = "per-position-from-position-3"
FIRST_BLOCK_READOUT = "per-position-from-position-3-after-block-1"
STRENGTHS = ["0", "0.03", "0.05", "0.1", "0.5"]
TITLE_OF_MODEL = {
    "trained": "Trained\nmodel",
    "covariance": "Null, covariance\nrule",
    "geometric": "Null, geometric\nattention $2^{-(t-s)}$",
    "no-attention": "Null, no\nattention",
}


# version of the figure: (folder of the grids, suffix of the null models' files, file of the figure)
VERSIONS = {
    "logs": (READOUT, "", "geometric_null.png"),
    "probabilities": (READOUT, "-probabilities-every-block", "geometric_null_probabilities.png"),
    "first-block": (FIRST_BLOCK_READOUT, "-probabilities-every-block", "geometric_null_first_block.png"),
}


def grid_of(readout, model_name, strength):
    """The mean grid; NaN everywhere (drawn white) if this model has not been read yet."""
    path = RESULTS / readout / f"{model_name}-lambda-{strength}.json"
    if not path.exists():
        return np.full((3, 3), np.nan)
    return np.array(json.loads(path.read_text())["mean"])


def draw(version):
    readout, null_model_suffix, _ = VERSIONS[version]
    figure, axes = plt.subplots(len(STRENGTHS), len(TITLE_OF_MODEL), figsize=(TEXT_WIDTH_IN, 7.3))
    figure.subplots_adjust(left=0.17, right=0.88, top=0.935, bottom=0.065, wspace=0.12, hspace=0.12)
    for row, strength in enumerate(STRENGTHS):
        for column, (model_name, title) in enumerate(TITLE_OF_MODEL.items()):
            ax = axes[row, column]
            suffix = "" if model_name == "trained" else null_model_suffix
            grid = grid_of(readout, model_name + suffix, strength)
            image = ax.imshow(grid, cmap=VIRIDIS, vmin=0, vmax=1)
            if np.isnan(grid).all():
                ax.text(1, 1, "not read yet", ha="center", va="center", fontsize=9, color="#777777")
            for speaks_next in range(3):
                for read in range(3):
                    value = round(grid[speaks_next, read], 2) + 0.0  # + 0.0 turns -0.0 into 0.0
                    if np.isnan(value):
                        continue
                    ax.text(read, speaks_next, f"{value:.2f}", ha="center", va="center", fontsize=9,
                            color=cell_text_colour(value))
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(title, loc="center", fontsize=10)
            if row == len(STRENGTHS) - 1:
                for index, process in enumerate("xyz"):
                    tag(ax, index, 2.85, process)
                ax.text(1, 3.2, "belief of", ha="center", va="top", fontsize=10)
            if column == 0:
                for index, process in enumerate("xyz"):
                    tag(ax, -0.85, index, process)
                ax.text(-1.5, 1, f"$\\lambda = {strength}$\nnext to speak", ha="center", va="center", rotation=90,
                        fontsize=10)
    colourbar_axes = figure.add_axes([0.905, 0.35, 0.018, 0.3])
    colourbar = figure.colorbar(image, cax=colourbar_axes, ticks=[0, 0.5, 1])
    colourbar.set_label("belief $R^2$", fontsize=10)
    colourbar.outline.set_visible(False)
    return figure


if __name__ == "__main__":
    apply_style()
    chosen_version = sys.argv[1] if len(sys.argv) > 1 else "logs"
    save(draw(chosen_version), RESULTS / VERSIONS[chosen_version][2])
