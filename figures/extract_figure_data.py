"""Collect the numbers shown in the interleaving and dice figures into two small JSON files.

Sources: the readouts that the experiments write, in the same folders as in `results`:
    interleaving/<schedule>/<model>/step_<last step>.json    per-position-probe R² of the trained models
    dice/<model>.json                                        belief R² and directions of the trained models
    null_model/interleaving.json, null_model/dice.json       the null model, covariance rule, 5 seeds
    unseen_dice/<model>.json                                 belief R² on sequences rolled with dice outside the pool
The saved readouts are in figures/readouts.

Usage: python figures/extract_figure_data.py [folder of the readouts, e.g. results]
Writes interleaving_figure_data.json and dice_figure_data.json next to this script.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NULL_RULE = "covariance rule"
DICE_COUNTS = [2, 4, 5, 6, 7, 8, 9, 10, 20, 50, 100, 200, 500, 1000]
WIDER_MODELS = {256: [100, 500, 1000], 512: [100, 500, 1000]}  # width: numbers of dice
FIT_AND_TEST_ON_UNSEEN_DICE = "fit and test on unseen dice"  # the probe's name in experiments/unseen_dice.py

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


def null_model_summary(readouts: Path, quantity: str) -> dict:
    """The mean and the standard deviation over the seeds, per number of dice."""
    scores_of_dice_count = json.loads((readouts / "null_model" / "dice.json").read_text())
    values = [[scores[quantity] for scores in seeds] for seeds in scores_of_dice_count.values()]
    return {"rule": NULL_RULE, "K": [int(dice_count) for dice_count in scores_of_dice_count],
            "mean": [float(np.mean(of_seeds)) for of_seeds in values],
            "sd": [float(np.std(of_seeds)) for of_seeds in values]}


def unseen_dice_scores(readouts: Path, model: str) -> dict[str, float]:
    """{reader: belief R² of the probe that is fitted and tested on unseen dice} of one model's file."""
    scores_of_readers = json.loads((readouts / "unseen_dice" / f"{model}.json").read_text())["belief R²"]
    return {reader: float(scores[FIT_AND_TEST_ON_UNSEEN_DICE]) for reader, scores in scores_of_readers.items()}


def null_model_summary_on_unseen_dice(readouts: Path, dice_counts: list[int]) -> dict:
    """The mean and the standard deviation over the seeds, per number of dice."""
    values = [list(unseen_dice_scores(readouts, f"null-model-K-{dice_count}").values()) for dice_count in dice_counts]
    return {"rule": NULL_RULE, "K": dice_counts,
            "mean": [float(np.mean(of_seeds)) for of_seeds in values],
            "sd": [float(np.std(of_seeds)) for of_seeds in values]}


def dice_data(readouts: Path) -> dict:
    def values(source: str, quantity: str, models: list[str]) -> list[float]:
        """source: "trained", "untrained", "counts only" or "exact log belief"."""
        results = [json.loads((readouts / "dice" / f"{model}.json").read_text()) for model in models]
        return [float(result[source][quantity]) for result in results]

    models = [f"K-{dice_count}" for dice_count in DICE_COUNTS]
    belief = {
        "K": DICE_COUNTS,
        "trained_128": values("trained", "belief R²", models),
        "untrained": values("untrained", "belief R²", models),
        "counts_only": values("counts only", "belief R²", models),
        "widths": {},
    }
    directions = {
        "K": DICE_COUNTS,
        "trained_128": values("trained", "directions", models),
        "untrained": values("untrained", "directions", models),
        "exact_log_belief": {"K": DICE_COUNTS, "directions": values("exact log belief", "directions", models)},
        "infinite_K": values("trained", "directions", ["continuous"])[0],
        "widths": {},
    }
    for width, dice_counts in WIDER_MODELS.items():
        wider_models = [f"K-{dice_count}-width-{width}" for dice_count in dice_counts]
        belief["widths"][str(width)] = {"K": dice_counts, "r_squared": values("trained", "belief R²", wider_models)}
        directions["widths"][str(width)] = {"K": dice_counts, "directions": values("trained", "directions", wider_models)}
    belief["null_model"] = null_model_summary(readouts, "belief R²")
    belief["trained_128_unseen_dice"] = [unseen_dice_scores(readouts, f"K-{dice_count}-seed-0")["trained"]
                                         for dice_count in DICE_COUNTS]
    belief["null_model_unseen_dice"] = null_model_summary_on_unseen_dice(readouts, belief["null_model"]["K"])
    directions["null_model"] = null_model_summary(readouts, "directions")
    return {"belief_r_squared": belief, "directions_95": directions}


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "readouts"
    for name, data in [("interleaving", interleaving_data(folder)), ("dice", dice_data(folder))]:
        text = json.dumps(data, indent=1, ensure_ascii=False)
        (HERE / f"{name}_figure_data.json").write_text(text)
