"""The three null models of experiments/geometric_null.py on the dice: attention by the covariance rule, attention that
halves with every position back, and no attention. All of them get the exact next-roll probabilities before every block.

    uv run python -m experiments.geometric_null_dice             every K of the dice runs, 2 to 5000
    uv run python -m experiments.geometric_null_dice 100 1000    only these K

Belief R² of the affine probe as in the dice figure: 64000 sequences, all input positions 8-63, on the training dice and
on dice outside the pool (experiments/dice_long_runs.py). Writes
results/geometric_null/dice/K-<K>-64000-sequences-all-positions.json: {rule: {"seed 0": {probe: R²}, ...}}, one seed per
random network. A network that is already in the file is not read again.
"""

import argparse
import json

import torch

from belief_readability.null_model.null_model import (
    SEEDS,
    geometric_attention,
    own_position_attention,
    random_network,
)
from belief_readability.processes.dice import ROLLS
from belief_readability.training import choose_device
from experiments.dice import SEED_OF_DICE_COUNT, Condition, null_model_of
from experiments.dice_long_runs import (
    ReadoutSettings,
    affine_probe_on_both_kinds_of_dice,
    exact_next_token_on_device,
    features_of_null_model,
    sums_device_of,
    unseen_dice_rolls,
)
from experiments.dice_readout_size import readout_rolls
from experiments.geometric_null import COVARIANCE, DIRECTORY, GEOMETRIC, OWN_POSITION

ATTENTION_OF_RULE = {
    GEOMETRIC: geometric_attention(ROLLS),
    OWN_POSITION: own_position_attention(ROLLS),
    COVARIANCE: None,  # computed by the null model, from the process
}


@torch.no_grad()
def read_null_models(number_of_dice: int, settings: ReadoutSettings) -> None:
    model_device = choose_device()
    sums_device = sums_device_of(model_device)
    path = DIRECTORY / "dice" / f"K-{number_of_dice}{settings.file_name_part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {rule: {} for rule in ATTENTION_OF_RULE}
    if path.exists():
        results = json.loads(path.read_text())
    training_dice_rolls = readout_rolls(number_of_dice, settings.number_of_sequences)
    unseen_rolls = unseen_dice_rolls(settings.number_of_sequences)
    for rule, attention in ATTENTION_OF_RULE.items():
        if len(results[rule]) == len(SEEDS):
            continue
        null_model = null_model_of(number_of_dice, attention, injects_probabilities=True,
                                   injects_before_first_block=True)
        null_model.next_token_of = lambda inputs: exact_next_token_on_device(inputs, number_of_dice, sums_device)
        for seed in SEEDS:
            name = f"seed {seed}"
            if name in results[rule]:
                continue
            network = random_network(Condition(number_of_dice).model_config, seed, model_device)
            features_of = features_of_null_model(null_model, network, seed, model_device, sums_device)
            scores = affine_probe_on_both_kinds_of_dice(features_of, number_of_dice, training_dice_rolls,
                                                        unseen_rolls, sums_device,
                                                        largest_belief_read=settings.largest_belief_read)
            results[rule][name] = scores
            path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
            print(f"K = {number_of_dice}, {rule}, {name}: {scores}", flush=True)


def main() -> None:
    every_dice_count = sorted(number_of_dice for number_of_dice in SEED_OF_DICE_COUNT if number_of_dice is not None)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dice_counts", nargs="*", type=int, default=every_dice_count)
    for number_of_dice in parser.parse_args().dice_counts:
        read_null_models(number_of_dice, ReadoutSettings())


if __name__ == "__main__":
    main()
