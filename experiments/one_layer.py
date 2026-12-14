"""One-layer transformers on the interleaved generators: the belief grids of the trained models at λ = 0, 0.03, 0.1, 0.5
(100k steps, seed 0), read from the token embedding alone and from the final residual stream.

    uv run python -m experiments.interleaving train big-run n3-lambda-0-width-128-rope-layers-1     (one run per λ)
    uv run python -m experiments.one_layer

Per-position probe, rounds 2-32, as in the grids of experiments/geometric_null.py. The embedding holds nothing but the
last token, so its grid says how much of every belief the last token alone gives away. Writes
results/one_layer/<embedding or final>-lambda-<λ>.json: the grid [process that speaks next][process whose belief is read].
"""

import json

import numpy as np

from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import load_model
from experiments.geometric_null import DEVICE
from experiments.interleaving import (
    PER_POSITION_PROBE,
    SCHEDULES,
    Condition,
    ReadoutData,
    readout_grids,
    run_directory_of,
)

DIRECTORY = RESULTS_DIRECTORY / "one_layer"
SCHEDULE_NAME = "big-run"
STRENGTHS = [0.0, 0.03, 0.1, 0.5]
BLOCKS_BEFORE_READOUT = {"embedding": 0, "final": 1}  # place in the model: how many blocks have run


def condition_of(strength: float) -> Condition:
    return Condition(number_of_generators=3, strength=strength, number_of_layers=1)


def read_grid(strength: float, place: str) -> np.ndarray:
    condition = condition_of(strength)
    snapshots = run_directory_of(SCHEDULE_NAME, condition) / "snapshots"
    model = load_model(condition.model_config, snapshots, SCHEDULES[SCHEDULE_NAME].steps, DEVICE)
    model.blocks = model.blocks[:BLOCKS_BEFORE_READOUT[place]]
    grids = readout_grids(model, ReadoutData(condition), strength, [PER_POSITION_PROBE], DEVICE)
    return grids[PER_POSITION_PROBE]


def main() -> None:
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    for strength in STRENGTHS:
        for place in BLOCKS_BEFORE_READOUT:
            grid = read_grid(strength, place)
            path = DIRECTORY / f"{place}-lambda-{strength:g}.json"
            path.write_text(json.dumps(grid.tolist(), indent=1))
            print(f"λ = {strength:g}, {place}\n{grid.round(3)}", flush=True)


if __name__ == "__main__":
    main()
