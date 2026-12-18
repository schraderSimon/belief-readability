"""Panel (b) of the interleaving figure for six training seeds instead of one.

Seed 0 is the model of the figure. Artemy Kolchinsky trained seeds 1-5; their checkpoints are in checkpoints/interleaved
on the main branch, <model>/<schedule>/seed-<seed>/step_<step>.pt. A seed changes the initial weights and the training
sequences; the readout sequences are the same for all. λ = 0 is read after 100,000 steps, λ > 0 after 300,000.

    uv run python -m experiments.interleaving_seeds checkpoints/interleaved

Per-position probe, final layer, input positions from 16 on (experiments/interleaving_from_position_16.py, which must
have read seed 0 before). Runs on the CPU, in about two minutes. Writes results/interleaving_seeds/lambda-<λ>.json:
{"seed 0": 3 x 3 grid, ..., "seed 5": ...}, with R² [generator that comes next, generator read], and
interleaving_figure_data.json: the figure's panels from position 16, with the mean and the standard deviation over the
seeds in panel (b); interleaving_figure_data_mean.json and interleaving_figure_data_median.json: the mean or the median
alone. (c) and (d) stay as they are. The whole figure from any of these files, and panel (b) alone:
    uv run python figures/interleaving_figure.py <output.png> results/interleaving_seeds/interleaving_figure_data.json
    uv run python figures/interleaving_seeds_figure.py <output.png> mean deviation
    uv run python figures/interleaving_seeds_figure.py <output.png> median range
"""

import argparse
import json
from pathlib import Path

import numpy as np

from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import load_model
from experiments.geometric_null import DEVICE, SCHEDULE_OF_STRENGTH, condition_of, mean_grid
from experiments.geometric_null import DIRECTORY as GEOMETRIC_NULL_DIRECTORY
from experiments.interleaving import SCHEDULES, ReadoutData, readout_grids
from experiments.interleaving_from_position_16 import LATE_READOUT, TRAINED

DIRECTORY = RESULTS_DIRECTORY / "interleaving_seeds"
STRENGTHS = [0.0, 0.03, 0.05, 0.1]
ADDITIONAL_SEEDS = [1, 2, 3, 4, 5]


def read_seeds(strength: float, checkpoints: Path) -> None:
    condition = condition_of(strength)
    schedule_name = SCHEDULE_OF_STRENGTH[strength]
    last_step = SCHEDULES[schedule_name].steps
    data = ReadoutData(condition, LATE_READOUT.first_position)
    grid_of_seed = {"seed 0": mean_grid(LATE_READOUT, TRAINED, strength).tolist()}
    for seed in ADDITIONAL_SEEDS:
        saved_models = checkpoints / condition.name / schedule_name / f"seed-{seed}"
        model = load_model(condition.model_config, saved_models, last_step, DEVICE)
        grids = readout_grids(model, data, strength, [LATE_READOUT.probe], DEVICE)
        grid_of_seed[f"seed {seed}"] = grids[LATE_READOUT.probe].tolist()
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    (DIRECTORY / f"lambda-{strength:g}.json").write_text(json.dumps(grid_of_seed, indent=1))
    print(f"λ = {strength:g}: {len(grid_of_seed)} seeds read", flush=True)


def grids_of_seeds(strength: float) -> np.ndarray:
    """[seed, generator that comes next, generator read]."""
    grid_of_seed = json.loads((DIRECTORY / f"lambda-{strength:g}.json").read_text())
    return np.array(list(grid_of_seed.values()))


def write_figure_data() -> None:
    data_of_seed_0 = GEOMETRIC_NULL_DIRECTORY / LATE_READOUT.name / "interleaving_figure_data.json"
    file_names = {"mean and deviation": "interleaving_figure_data.json", "mean": "interleaving_figure_data_mean.json",
                  "median": "interleaving_figure_data_median.json"}
    for summary, file_name in file_names.items():
        figure_data = json.loads(data_of_seed_0.read_text())
        for panel_number, strength in enumerate(STRENGTHS):  # the first panels of the figure are those of (b)
            grids = grids_of_seeds(strength)
            panel = figure_data["panels"][panel_number]
            panel["model"] += f", {summary.split()[0]} over {len(grids)} seeds"
            if summary == "median":
                panel["grid"] = np.median(grids, axis=0).tolist()
            else:
                panel["grid"] = grids.mean(axis=0).tolist()
            if summary == "mean and deviation":
                panel["deviation"] = grids.std(axis=0, ddof=1).tolist()
        (DIRECTORY / file_name).write_text(json.dumps(figure_data, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoints", type=Path)
    checkpoints = parser.parse_args().checkpoints
    for strength in STRENGTHS:
        read_seeds(strength, checkpoints)
    write_figure_data()


if __name__ == "__main__":
    main()
