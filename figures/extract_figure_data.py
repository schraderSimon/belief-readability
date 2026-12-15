"""Collect the numbers shown in the interleaving and dice figures into two small JSON files.

Sources: the readouts that the experiments write, in the same folders as in `results`:
    interleaving/<schedule>/<model>/step_<last step>.json    per-position-probe R² of the trained models
    null_model/interleaving.json                             the null model, covariance rule, 5 seeds
    dice_long_runs/unseen_dice/<model>-seed-1-<size>.json    the dice models trained for 300,000 steps, untrained
                                                             (step 0) and the six face counts
    dice_long_runs/null_model/K-<K>-<size>.json              the null model on the dice, width 128, 5 seeds
    dice_long_runs/exact_log_belief-<size>.json              directions of the exact log belief
The saved readouts are in figures/readouts. <size> is e.g. "64000-sequences": the dice readouts are taken with
DICE_READOUT_SEQUENCES sequences (experiments/dice_long_runs.py).

Every dice number is read on sequences rolled with dice outside the pool ("unseen dice"), the same sequences for every
K: the belief R² of the probe fitted and tested on them, and the directions of the residual stream on them. The
belief is the one over the K training dice.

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
WIDTHS_OF_UNTRAINED_MODELS = [128, 512]
NULL_MODEL_DICE_COUNTS = [4, 10, 100, 1000, 5000]
NULL_MODEL_WIDTH = 128
LAST_STEP = 300_000
# The default of experiments/dice_long_runs.py. The readouts saved so far were made with 16000 sequences and have no
# directions on unseen dice, so the dice data cannot be extracted from them.
DICE_READOUT_SEQUENCES = 64000
UNSEEN_DICE = "unseen dice"
# Names in experiments/unseen_dice.py and experiments/dice_long_runs.py
FIT_AND_TEST_ON_UNSEEN_DICE = "fit and test on unseen dice"
DIRECTIONS_ON_UNSEEN_DICE = "directions on unseen dice"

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
    E.g. (100, 128) -> "K-100-steps-300000-seed-1-64000-sequences",
    (None, 256) -> "continuous-width-256-steps-300000-seed-1-64000-sequences"."""
    dice_part = "continuous" if dice_count is None else f"K-{dice_count}"
    width_part = "" if width == 128 else f"-width-{width}"
    return f"{dice_part}{width_part}-steps-{LAST_STEP}-seed-1-{DICE_READOUT_SEQUENCES}-sequences"


def unseen_dice_readout(readouts: Path, dice_count: int | None, width: int) -> dict:
    """What experiments/dice_long_runs.py wrote for one model: {"belief R²": {reader: {probe: R²}}, "directions on
    unseen dice": {reader: directions}, ...}, with the readers "trained", "untrained" and (belief R² only) "counts
    only". K = ∞ has only the directions."""
    path = readouts / "dice_long_runs" / "unseen_dice" / f"{name_of_dice_model(dice_count, width)}.json"
    return json.loads(path.read_text())


def series_of_reader(readouts: Path, width: int, reader: str) -> tuple[list[float], list[int]]:
    """(belief R² on unseen dice, directions on unseen dice) of a reader, one value per number of dice."""
    belief_r_squared = []
    directions = []
    for dice_count in DICE_COUNTS:
        readout = unseen_dice_readout(readouts, dice_count, width)
        belief_r_squared.append(float(readout["belief R²"][reader][FIT_AND_TEST_ON_UNSEEN_DICE]))
        directions.append(int(readout[DIRECTIONS_ON_UNSEEN_DICE][reader]))
    return belief_r_squared, directions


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
    return {"rule": NULL_RULE, "width": NULL_MODEL_WIDTH, "K": NULL_MODEL_DICE_COUNTS, "mean": means,
            "sd": deviations}


def dice_data(readouts: Path) -> dict:
    belief = {"K": DICE_COUNTS, "trained": {}, "untrained": {}}
    directions = {"K": DICE_COUNTS, "trained": {}, "untrained": {}, "infinite_K": {}}
    for width in WIDTHS:
        belief["trained"][str(width)], directions["trained"][str(width)] = series_of_reader(readouts, width, "trained")
        readout_of_infinite_k = unseen_dice_readout(readouts, None, width)
        directions["infinite_K"][str(width)] = int(readout_of_infinite_k[DIRECTIONS_ON_UNSEEN_DICE]["trained"])
    for width in WIDTHS_OF_UNTRAINED_MODELS:
        untrained_belief, untrained_directions = series_of_reader(readouts, width, "untrained")
        belief["untrained"][str(width)] = untrained_belief
        directions["untrained"][str(width)] = untrained_directions

    belief["counts_only"] = []
    for dice_count in DICE_COUNTS:
        scores_of_counts = unseen_dice_readout(readouts, dice_count, 128)["belief R²"]["counts only"]
        belief["counts_only"].append(float(scores_of_counts[FIT_AND_TEST_ON_UNSEEN_DICE]))

    exact_log_belief_path = readouts / "dice_long_runs" / f"exact_log_belief-{DICE_READOUT_SEQUENCES}-sequences.json"
    exact_log_belief = json.loads(exact_log_belief_path.read_text())[DIRECTIONS_ON_UNSEEN_DICE]
    directions["exact_log_belief"] = {"K": DICE_COUNTS,
                                      "directions": [exact_log_belief[str(dice_count)] for dice_count in DICE_COUNTS]}

    belief["null_model"] = null_model_summary(readouts, FIT_AND_TEST_ON_UNSEEN_DICE)
    directions["null_model"] = null_model_summary(readouts, DIRECTIONS_ON_UNSEEN_DICE)
    return {"sequences_read": UNSEEN_DICE, "readout_sequences": DICE_READOUT_SEQUENCES,
            "belief_r_squared": belief, "directions_95": directions}


def write_figure_data(name: str, data: dict) -> None:
    (HERE / f"{name}_figure_data.json").write_text(json.dumps(data, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "readouts"
    write_figure_data("interleaving", interleaving_data(folder))
    write_figure_data("dice", dice_data(folder))
