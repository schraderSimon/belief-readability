"""The three null models of experiments/geometric_null.py on the dice: attention by the covariance rule, attention that
halves with every position back, and no attention. All of them get the exact next-roll probabilities before every block.

    uv run python -m experiments.geometric_null_dice             every K of the dice runs, 2 to 5000
    uv run python -m experiments.geometric_null_dice 100 1000    only these K

Belief R² of the affine probe at the positions and samples of the dice figure, on the CPU. Writes
results/geometric_null/dice/K-<K>.json: {rule: one R² per seed of the random network}. A rule that is already in the file
is not computed again.
"""

import argparse
import json

from belief_readability.null_model.null_model import (
    SEEDS,
    geometric_attention,
    own_position_attention,
    random_network,
)
from belief_readability.probes import activations
from belief_readability.processes.dice import ROLLS
from experiments.dice import READOUT_POSITIONS, SEED_OF_DICE_COUNT, Condition, ReadoutData, null_model_of
from experiments.geometric_null import COVARIANCE, DEVICE, DIRECTORY, GEOMETRIC, OWN_POSITION

ATTENTION_OF_RULE = {
    GEOMETRIC: geometric_attention(ROLLS),
    OWN_POSITION: own_position_attention(ROLLS),
    COVARIANCE: None,  # computed by the null model, from the process
}


def read_null_models(number_of_dice: int) -> None:
    path = DIRECTORY / "dice" / f"K-{number_of_dice}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(path.read_text()) if path.exists() else {}
    data = ReadoutData(number_of_dice)
    for rule, attention in ATTENTION_OF_RULE.items():
        if rule in results:
            continue
        null_model = null_model_of(number_of_dice, attention, injects_probabilities=True,
                                   injects_before_first_block=True)
        predictions = null_model.predictions(data.inputs)
        scores = []
        for seed in SEEDS:
            network = random_network(Condition(number_of_dice).model_config, seed, DEVICE)
            fixed = null_model.fixed_attention(network, seed, predictions, DEVICE)
            residual_stream = activations(network, data.inputs, READOUT_POSITIONS, DEVICE, fixed)
            scores.append(data.belief_r_squared(residual_stream))
        results[rule] = scores
        path.write_text(json.dumps(results, indent=1))
        print(f"K = {number_of_dice}, {rule}: {sum(scores) / len(scores):.3f}", flush=True)


def main() -> None:
    every_dice_count = sorted(number_of_dice for number_of_dice in SEED_OF_DICE_COUNT if number_of_dice is not None)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dice_counts", nargs="*", type=int, default=every_dice_count)
    for number_of_dice in parser.parse_args().dice_counts:
        read_null_models(number_of_dice)


if __name__ == "__main__":
    main()
