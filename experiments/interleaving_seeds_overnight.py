"""Six training seeds for λ = 0.5 and for the model trained on both λ = 0 and λ = 0.1, added to the six-seed figure.

These eleven models were trained on a rented server (schedule big-run-long, 300,000 steps): λ = 0.5 with seeds 1-5, and
the model trained on both λ with seeds 0-5. The server read each model's belief grids itself; this script only sorts
those files into the format of experiments/interleaving_seeds.py. Seed 0 of λ = 0.5 is the model read by
experiments/interleaving_from_position_16.py. The model trained on both λ in the paper figure is a 100,000-step run;
here all six seeds, seed 0 included, are 300,000-step runs.

    uv run python -m experiments.interleaving_seeds_overnight <folder with <model>-seed-<seed>.json>

Each file of that folder: {"excess loss": ..., "grids": {told λ: {"from position 16": 3 x 3 grid, ...}}}. Writes into
results/interleaving_seeds: lambda-0.5.json, trained-on-both-told-0.json, trained-on-both-told-0.1.json (each
{"seed 0": grid, ..., "seed 5": grid}) and interleaving_figure_data_all_mean.json: the figure from position 16 with
λ = 0.5 as a fifth grid of panel (b) and the mean over the six seeds in every grid of (b) and in (d). Draw it with
    uv run python figures/interleaving_figure.py <output.png> \
        results/interleaving_seeds/interleaving_figure_data_all_mean.json
Also writes interleaving_three_rows_figure_data.json for figures/interleaving_three_rows_figure.py: every grid of every
seed, {"b": panels, "c": panels, "d": panels}, a panel being {"title", "model", "grids": [seed][next][read]}. Its (c)
holds three null models at λ = 0.1, each with five random networks in place of seeds; they must have been read from
position 16 before (experiments/geometric_null.py: read_null_variant with LATE_READOUT). Its (d) holds the model trained
on both λ twice: told λ = 0 and told λ = 0.1.
"""

import json
import sys
from pathlib import Path

import numpy as np

from experiments.geometric_null import DIRECTORY as GEOMETRIC_NULL_DIRECTORY
from experiments.geometric_null import COVARIANCE, GEOMETRIC, OWN_POSITION, NullVariant, mean_grid, result_path
from experiments.interleaving_from_position_16 import LATE_READOUT, STRENGTH_OUTSIDE_THE_FIGURE, TOLD_STRENGTH, TRAINED
from experiments.interleaving_seeds import DIRECTORY, STRENGTHS, grids_of_seeds

MODEL_WITH_HALF = "n3-lambda-0.5-width-128-rope"
MODEL_TRAINED_ON_BOTH = "n3-announced-width-128-rope"
TOLD_STRENGTHS = [0.0, 0.1]
SEEDS = [0, 1, 2, 3, 4, 5]
POSITIONS = f"from position {LATE_READOUT.first_position}"
NULL_MODEL_STRENGTH = 0.1
TITLE_OF_NULL_MODEL = {COVARIANCE: "Covariance rule", GEOMETRIC: "Geometric rule", OWN_POSITION: "No attention"}


def grid_read_on_the_server(folder: Path, model_name: str, seed: int, told_strength: float) -> list[list[float]]:
    results = json.loads((folder / f"{model_name}-seed-{seed}.json").read_text())
    return results["grids"][f"{told_strength:g}"][POSITIONS]


def sort_the_grids(folder: Path) -> None:
    grid_of_seed = {"seed 0": mean_grid(LATE_READOUT, TRAINED, STRENGTH_OUTSIDE_THE_FIGURE).tolist()}
    for seed in SEEDS[1:]:
        grid_of_seed[f"seed {seed}"] = grid_read_on_the_server(folder, MODEL_WITH_HALF, seed, 0.5)
    (DIRECTORY / "lambda-0.5.json").write_text(json.dumps(grid_of_seed, indent=1))
    for told_strength in TOLD_STRENGTHS:
        grid_of_seed = {}
        for seed in SEEDS:
            grid_of_seed[f"seed {seed}"] = grid_read_on_the_server(folder, MODEL_TRAINED_ON_BOTH, seed, told_strength)
        path = DIRECTORY / f"trained-on-both-told-{told_strength:g}.json"
        path.write_text(json.dumps(grid_of_seed, indent=1))


def write_figure_data() -> None:
    name_of_data = f"interleaving_figure_data_with_lambda_{STRENGTH_OUTSIDE_THE_FIGURE:g}.json"
    figure_data = json.loads((GEOMETRIC_NULL_DIRECTORY / LATE_READOUT.name / name_of_data).read_text())
    strengths_of_panel_b = STRENGTHS + [STRENGTH_OUTSIDE_THE_FIGURE]
    for panel_number, strength in enumerate(strengths_of_panel_b):  # the first panels of the figure are those of (b)
        grids = grids_of_seeds(strength)
        panel = figure_data["panels"][panel_number]
        panel["model"] += f", mean over {len(grids)} seeds"
        panel["grid"] = grids.mean(axis=0).tolist()
    grids_of_both = json.loads((DIRECTORY / f"trained-on-both-told-{TOLD_STRENGTH:g}.json").read_text())
    panel_d = figure_data["panels"][-1]
    panel_d["model"] += f", 300,000 steps, mean over {len(grids_of_both)} seeds"
    panel_d["grid"] = np.array(list(grids_of_both.values())).mean(axis=0).tolist()
    path = DIRECTORY / "interleaving_figure_data_all_mean.json"
    path.write_text(json.dumps(figure_data, indent=1, ensure_ascii=False))


def write_three_rows_figure_data() -> None:
    panels_of_b = []
    for strength in STRENGTHS + [STRENGTH_OUTSIDE_THE_FIGURE]:
        panel = {"title": f"$\\lambda = {strength:g}$", "model": f"trained, λ = {strength:g}",
                 "grids": grids_of_seeds(strength).tolist()}
        panels_of_b.append(panel)
    panels_of_c = []
    for rule, title in TITLE_OF_NULL_MODEL.items():
        results = json.loads(result_path(LATE_READOUT, NullVariant(rule).name, NULL_MODEL_STRENGTH).read_text())
        panel = {"title": title, "model": f"null model, {rule}, λ = {NULL_MODEL_STRENGTH:g}", "grids": results["grids"]}
        panels_of_c.append(panel)
    panels_of_d = []
    for told_strength in TOLD_STRENGTHS:
        grids_of_both = json.loads((DIRECTORY / f"trained-on-both-told-{told_strength:g}.json").read_text())
        panel = {"title": f"told $\\lambda = {told_strength:g}$",
                 "model": f"trained on λ = 0 and λ = 0.1 for 300,000 steps, told λ = {told_strength:g}",
                 "grids": list(grids_of_both.values())}
        panels_of_d.append(panel)
    figure_data = {"b": panels_of_b, "c": panels_of_c, "d": panels_of_d}
    path = DIRECTORY / "interleaving_three_rows_figure_data.json"
    path.write_text(json.dumps(figure_data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sort_the_grids(Path(sys.argv[1]))
    write_figure_data()
    write_three_rows_figure_data()
