"""Collect the numbers shown in the interleaving and dice figures into two small JSON files.

Sources: the readouts that the experiments write, in the same folders as in `results`:
    interleaving/<schedule>/<model>/step_<last step>.json    per-position-probe R² of the trained models
    null_model/interleaving.json                             the null model, covariance rule, 5 seeds
    dice_long_runs/over_training/<model>-seed-1-<size>.json  belief R² and directions of the dice models trained for
                                                             300,000 steps, at every saved step (0: untrained)
    dice_long_runs/unseen_dice/<model>-seed-1-<size>.json    belief R² on sequences rolled with dice outside the pool,
                                                             and of the six face counts
    dice_long_runs/null_model/K-<K>-<size>.json              the null model on the dice, 5 seeds
    dice_long_runs/exact_log_belief-<size>.json              directions of the exact log belief
The saved readouts are in figures/readouts. <size> is e.g. "16000-sequences": the dice readouts are taken with
DICE_READOUT_SEQUENCES sequences (experiments/dice_long_runs.py).

Usage: python figures/extract_figure_data.py [folder of the readouts, e.g. results]
Writes interleaving_figure_data.json and dice_figure_data.json next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NULL_RULE = "covariance rule"
DICE_COUNTS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
WIDTHS = [128, 256, 512]
NULL_MODEL_DICE_COUNTS = [4, 10, 100, 1000, 5000]
LAST_STEP = 300_000
# The saved dice readouts were made with 16000 sequences. experiments/dice_long_runs.py now reads with 64000 by
# default; set this to 64000 once those readouts are in the folder.
DICE_READOUT_SEQUENCES = 16000
# The probes' names in experiments/unseen_dice.py
FIT_AND_TEST_ON_TRAINING_DICE = "fit and test on training dice"
FIT_AND_TEST_ON_UNSEEN_DICE = "fit and test on unseen dice"

# (panel title, name of the model, its readouts, the λ it is told)
TRAINED_PANELS = [
    ("$\\lambda = 0$", "trained, λ = 0", "big-run/n3-lambda-0-width-128-rope/step_100000.json", 0.0),
    ("$\\lambda = 0.03$", "trained, λ = 0.03", "big-run-long/n3-lambda-0.03-width-128-rope/step_300000.json", 0.03),
    ("$\\lambda = 0.05$", "trained, λ = 0.05", "big-run-long/n3-lambda-0.05-width-128-rope/step_300000.json", 0.05),
    ("$\\lambda = 0.1$", "trained, λ = 0.1", "big-run-long/n3-lambda-0.1-width-128-rope/step_300000.json", 0.1),
    ("Both, told $\\lambda = 0$", "trained, announced, read with λ = 0",
     "big-run/n3-announced-width-128-rope/step_100000.json", 0.0),
]


def trained_grid(path: Path, told_strength: float) -> list[list[float]]:
    """R² of the per-position probe [generator that comes next][generator read]."""
    grid = np.empty((3, 3))
    for row in json.loads(path.read_text()):
        if row["probe"] == "per position" and row["readout_strength"] == told_strength:
            grid[row["position_class"], row["generator"]] = row["r_squared"]
    return grid.tolist()


def interleaving_data(readouts: Path) -> dict:
    panels = []
    for title, name, path, told_strength in TRAINED_PANELS:
        panels.append({"title": title, "model": name, "grid": trained_grid(readouts / "interleaving" / path, told_strength)})
    grids_of_seeds = json.loads((readouts / "null_model" / "interleaving.json").read_text())["per position"]
    null_panel = {"title": "Null model, $\\lambda = 0.1$", "model": f"null model, {NULL_RULE}, λ = 0.1",
                  "grid": np.mean(grids_of_seeds, axis=0).tolist()}
    panels.insert(4, null_panel)  # panel (c), before the announced model
    return {"panels": panels, "rows": "process that speaks next (x, y, z)",
            "columns": "process whose belief is read (x, y, z)"}


def name_of_dice_model(dice_count: int | None, width: int) -> str:
    """The file name, without ".json", of the readouts of a dice model trained for 300,000 steps; None is K = ∞.
    E.g. (100, 128) -> "K-100-steps-300000-seed-1-16000-sequences",
    (None, 256) -> "continuous-width-256-steps-300000-seed-1-16000-sequences"."""
    dice_part = "continuous" if dice_count is None else f"K-{dice_count}"
    width_part = "" if width == 128 else f"-width-{width}"
    return f"{dice_part}{width_part}-steps-{LAST_STEP}-seed-1-{DICE_READOUT_SEQUENCES}-sequences"


def dice_model_at(readouts: Path, dice_count: int | None, width: int, step: int) -> dict:
    """The readout of one saved model of a run: {"belief R²": ..., "directions": ..., ...}."""
    path = readouts / "dice_long_runs" / "over_training" / f"{name_of_dice_model(dice_count, width)}.json"
    for model in json.loads(path.read_text())["models"]:
        if model["step"] == step:
            return model
    raise KeyError(f"{path.name} has no model at step {step}")


def unseen_dice_scores(readouts: Path, dice_count: int, reader: str) -> dict[str, float]:
    """{probe: belief R²} of one reader ("trained", "untrained" or "counts only") of the width-128 model."""
    path = readouts / "dice_long_runs" / "unseen_dice" / f"{name_of_dice_model(dice_count, 128)}.json"
    return json.loads(path.read_text())["belief R²"][reader]


def null_model_summary(readouts: Path, quantity: str) -> dict:
    """The mean and the standard deviation over the seeds, per number of dice."""
    means = []
    deviations = []
    for dice_count in NULL_MODEL_DICE_COUNTS:
        file_name = f"K-{dice_count}-{DICE_READOUT_SEQUENCES}-sequences.json"
        path = readouts / "dice_long_runs" / "null_model" / file_name
        scores_of_seeds = json.loads(path.read_text())["seeds"].values()
        values = [scores[quantity] for scores in scores_of_seeds]
        means.append(float(np.mean(values)))
        deviations.append(float(np.std(values)))
    return {"rule": NULL_RULE, "K": NULL_MODEL_DICE_COUNTS, "mean": means, "sd": deviations}


def dice_data(readouts: Path) -> dict:
    belief = {"K": DICE_COUNTS, "trained": {}}
    directions = {"K": DICE_COUNTS, "trained": {}, "infinite_K": {}}
    for width in WIDTHS:
        trained_models = [dice_model_at(readouts, dice_count, width, LAST_STEP) for dice_count in DICE_COUNTS]
        belief["trained"][str(width)] = [float(model["belief R²"]) for model in trained_models]
        directions["trained"][str(width)] = [int(model["directions"]) for model in trained_models]
        directions["infinite_K"][str(width)] = int(dice_model_at(readouts, None, width, LAST_STEP)["directions"])

    untrained_models = [dice_model_at(readouts, dice_count, 128, 0) for dice_count in DICE_COUNTS]
    belief["untrained"] = [float(model["belief R²"]) for model in untrained_models]
    directions["untrained"] = [int(model["directions"]) for model in untrained_models]

    belief["counts_only"] = []
    belief["trained_128_unseen_dice"] = []
    for dice_count in DICE_COUNTS:
        scores_of_counts = unseen_dice_scores(readouts, dice_count, "counts only")
        scores_of_trained_model = unseen_dice_scores(readouts, dice_count, "trained")
        belief["counts_only"].append(float(scores_of_counts[FIT_AND_TEST_ON_TRAINING_DICE]))
        belief["trained_128_unseen_dice"].append(float(scores_of_trained_model[FIT_AND_TEST_ON_UNSEEN_DICE]))

    exact_log_belief_path = readouts / "dice_long_runs" / f"exact_log_belief-{DICE_READOUT_SEQUENCES}-sequences.json"
    exact_log_belief = json.loads(exact_log_belief_path.read_text())["directions"]
    directions["exact_log_belief"] = {"K": DICE_COUNTS,
                                      "directions": [exact_log_belief[str(dice_count)] for dice_count in DICE_COUNTS]}

    belief["null_model"] = null_model_summary(readouts, FIT_AND_TEST_ON_TRAINING_DICE)
    belief["null_model_unseen_dice"] = null_model_summary(readouts, FIT_AND_TEST_ON_UNSEEN_DICE)
    directions["null_model"] = null_model_summary(readouts, "directions")
    return {"belief_r_squared": belief, "directions_95": directions}


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "readouts"
    for name, data in [("interleaving", interleaving_data(folder)), ("dice", dice_data(folder))]:
        text = json.dumps(data, indent=1, ensure_ascii=False)
        (HERE / f"{name}_figure_data.json").write_text(text)
