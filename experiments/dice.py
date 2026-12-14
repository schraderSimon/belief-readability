"""The dice experiment: train transformers on sequences of rolls of one of K dice, read the belief over the dice from the
final-layer residual stream, count the directions the stream uses, and do the same with the null model.

    uv run python -m experiments.dice list
    uv run python -m experiments.dice train K-4
    uv run python -m experiments.dice readout K-4          (or: readout --all)
    uv run python -m experiments.dice null-model

Readout: 2000 new sequences per process, input positions 8-63 (8 to 63 rolls seen).
    belief R²    one affine map for all positions (belief_readability/probes.py), fitted on 80% of the sequences; only
                 positions at which no die has a belief above 0.99. Reference "counts only": the same map from the six
                 exact face counts instead of the residual stream.
    directions   the number of principal components that hold 95% of the residual stream's variance, after the mean at
                 every position is removed. Reference "exact log belief": the same count for the centred log belief.
Read at step 0 ("untrained") and at the last step ("trained"). For K = ∞ there is no belief over finitely many dice, so
only the directions are counted. Writes results/dice/<condition>.json.

Null model: the same readout of the null model for K = 4, 10, 100, 1000, width 128. Writes results/null_model/dice.json:
{K: [seed] {"belief R²", "directions"}}.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from belief_readability.null_model.null_model import (
    HISTORIES,
    HISTORY_SEED,
    SEEDS,
    NullModel,
    alternatives_by_generator,
    random_network,
)
from belief_readability.probes import activations, directions_used, least_squares_probe_r_squared, split_sequences
from belief_readability.processes.dice import (
    DIRICHLET_CONCENTRATION,
    FACES,
    INFINITELY_MANY,
    POOL_SEED,
    POOL_SIZE,
    ROLLS,
    VOCABULARY_SIZE,
    counts_seen,
    dice_pool,
    exact_next_token,
    exact_next_token_of_inputs,
    log_beliefs,
    model_inputs,
    sample_rolls,
)
from belief_readability.settings import (
    BATCH_SIZE,
    EVALUATION_SEED,
    EVALUATION_SEQUENCES,
    RESULTS_DIRECTORY,
    RUNS_DIRECTORY,
    SEED,
)
from belief_readability.training import (
    Schedule,
    TrainingTask,
    add_fast_option,
    choose_device,
    every,
    final_step_of,
    load_model,
    train,
    transformer_config,
)

# Part of the seeds of a process's training, evaluation and readout sequences, as used for the saved readouts.
SEED_OF_DICE_COUNT = {
    2: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8, 20: 9, 50: 10, INFINITELY_MANY: 11, 100: 12, 200: 13, 500: 14,
    1000: 15,
}
TRAINING_SEED = 1
STOP_BELOW = 1e-4  # nats per roll of excess loss, measured every 1000 steps

READOUT_SEED = 54321
READOUT_SEQUENCES = 2000
READOUT_POSITIONS = np.arange(8, 64)  # input positions, = the number of rolls seen
LARGEST_BELIEF_READ = 0.99  # positions at which one die is more certain than this are left out of the belief probe

NULL_MODEL_DICE_COUNTS = [4, 10, 100, 1000]


@dataclass(frozen=True)
class Condition:
    """One trained model. number_of_dice is K; INFINITELY_MANY for K = ∞."""
    number_of_dice: int | None
    width: int = 128

    @property
    def name(self) -> str:
        """E.g. "K-4", "K-500-width-256", "continuous" (K = ∞)."""
        dice_part = "continuous" if self.number_of_dice is INFINITELY_MANY else f"K-{self.number_of_dice}"
        width_part = "" if self.width == 128 else f"-width-{self.width}"
        return dice_part + width_part

    @property
    def model_config(self) -> dict:
        return transformer_config(self.width, ROLLS, VOCABULARY_SIZE, rotary_positions=False)

    @property
    def run_directory(self) -> Path:
        return RUNS_DIRECTORY / f"dice-{self.name}" / f"seed-{SEED}"

    @property
    def schedule(self) -> Schedule:
        """At most 100k steps for K >= 100 and 50k otherwise, the last 10% of them the cooldown; ends early at the
        first evaluation below STOP_BELOW."""
        has_many_dice = self.number_of_dice is not INFINITELY_MANY and self.number_of_dice >= 100
        steps = 100_000 if has_many_dice else 50_000
        return Schedule(steps=steps, cooldown_steps=steps // 10, evaluation_steps=every(1000, steps),
                        snapshot_steps=[], stop_below=STOP_BELOW)


def all_conditions() -> list[Condition]:
    """The 21 models of the dice figure: every K at width 128, and K = 100, 500, 1000 at widths 256 and 512."""
    conditions = [Condition(number_of_dice) for number_of_dice in SEED_OF_DICE_COUNT]
    for width in [256, 512]:
        for number_of_dice in [100, 500, 1000]:
            conditions.append(Condition(number_of_dice, width))
    return conditions


def condition_named(name: str) -> Condition:
    by_name = {condition.name: condition for condition in all_conditions()}
    return by_name[name]


def task_of(condition: Condition) -> TrainingTask:
    number_of_dice = condition.number_of_dice
    seed_of_process = SEED_OF_DICE_COUNT[number_of_dice]

    def batch(step: int) -> tuple[np.ndarray, np.ndarray]:
        rolls = sample_rolls(number_of_dice, BATCH_SIZE, [TRAINING_SEED, seed_of_process, step])
        return model_inputs(rolls), rolls

    evaluation_rolls = sample_rolls(number_of_dice, EVALUATION_SEQUENCES, [EVALUATION_SEED, seed_of_process])
    return TrainingTask(
        run_directory=condition.run_directory,
        model_config=condition.model_config,
        schedule=condition.schedule,
        batch=batch,
        evaluation_inputs=model_inputs(evaluation_rolls),
        evaluation_exact=exact_next_token(evaluation_rolls, number_of_dice),
        description={"condition": condition.name, "dirichlet_concentration": DIRICHLET_CONCENTRATION,
                     "pool_size": POOL_SIZE, "pool_seed": POOL_SEED,
                     "dice": dice_pool()[:number_of_dice].tolist() if number_of_dice is not None else None},
    )


class ReadoutData:
    """The readout sequences of a process. counts and belief are at READOUT_POSITIONS; belief, log_belief and kept (the
    samples the belief probe uses [sequence, position]) are None for K = ∞."""

    def __init__(self, number_of_dice: int | None):
        rolls = sample_rolls(number_of_dice, READOUT_SEQUENCES, [READOUT_SEED, SEED_OF_DICE_COUNT[number_of_dice]])
        self.inputs = model_inputs(rolls)
        self.counts = counts_seen(rolls)[:, READOUT_POSITIONS]
        self.fitting_sequences, self.test_sequences = split_sequences(READOUT_SEQUENCES)
        self.log_belief = None
        self.belief = None
        self.kept = None
        if number_of_dice is not INFINITELY_MANY:
            self.log_belief = log_beliefs(self.counts, number_of_dice)
            self.belief = np.exp(self.log_belief)
            self.kept = self.belief.max(axis=-1) <= LARGEST_BELIEF_READ

    def belief_r_squared(self, features: np.ndarray) -> float | None:
        """features [sequence, readout position, feature]."""
        if self.belief is None:
            return None
        return least_squares_probe_r_squared(features, self.belief, self.fitting_sequences, self.test_sequences,
                                             map_per_position=False, kept=self.kept)

    def scores_of(self, residual_stream: np.ndarray) -> dict[str, float | int | None]:
        return {"belief R²": self.belief_r_squared(residual_stream), "directions": directions_used(residual_stream)}


def readout_of(condition: Condition, device: str) -> dict:
    data = ReadoutData(condition.number_of_dice)
    results = {}
    for name, step in [("untrained", 0), ("trained", final_step_of(condition.run_directory))]:
        model = load_model(condition.model_config, condition.run_directory / "checkpoints", step, device)
        residual_stream = activations(model, data.inputs, READOUT_POSITIONS, device)
        results[name] = data.scores_of(residual_stream)
    if data.belief is not None:
        centred_log_belief = data.log_belief - data.log_belief.mean(axis=-1, keepdims=True)
        results["counts only"] = {"belief R²": data.belief_r_squared(data.counts)}
        results["exact log belief"] = {"directions": directions_used(centred_log_belief)}
    return results


def read_models(conditions: list[Condition]) -> None:
    device = choose_device()
    results_directory = RESULTS_DIRECTORY / "dice"
    results_directory.mkdir(parents=True, exist_ok=True)
    for condition in conditions:
        results = readout_of(condition, device)
        path = results_directory / f"{condition.name}.json"
        path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"{condition.name}: {results}", flush=True)


def null_model_of(number_of_dice: int) -> NullModel:
    """Every roll of a history can be replaced by each of the other five faces."""
    def next_token_of(inputs: np.ndarray) -> np.ndarray:
        return exact_next_token_of_inputs(inputs, number_of_dice)

    histories = model_inputs(sample_rolls(number_of_dice, HISTORIES, HISTORY_SEED))
    alternatives = alternatives_by_generator([list(range(FACES))], VOCABULARY_SIZE)
    return NullModel(histories, next_token_of, alternatives)


def read_null_model() -> None:
    device = choose_device()
    results = {}
    for number_of_dice in NULL_MODEL_DICE_COUNTS:
        null_model = null_model_of(number_of_dice)
        data = ReadoutData(number_of_dice)
        predictions = null_model.predictions(data.inputs)
        results[str(number_of_dice)] = []
        for seed in SEEDS:
            network = random_network(Condition(number_of_dice).model_config, seed, device)
            fixed = null_model.fixed_attention(network, seed, predictions, device)
            residual_stream = activations(network, data.inputs, READOUT_POSITIONS, device, fixed)
            scores = data.scores_of(residual_stream)
            results[str(number_of_dice)].append(scores)
            print(f"null model, K = {number_of_dice}, seed {seed}: {scores}", flush=True)
    path = RESULTS_DIRECTORY / "null_model" / "dice.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print every condition")
    commands.add_parser("null-model")
    training_parser = commands.add_parser("train")
    add_fast_option(training_parser)
    training_parser.add_argument("condition")
    readout_parser = commands.add_parser("readout")
    readout_parser.add_argument("condition", nargs="?")
    readout_parser.add_argument("--all", action="store_true", help="every condition")
    arguments = parser.parse_args()
    if arguments.command == "list":
        print("\n".join(condition.name for condition in all_conditions()))
    elif arguments.command == "null-model":
        read_null_model()
    elif arguments.command == "train":
        train(task_of(condition_named(arguments.condition)), choose_device(), fast=arguments.fast)
    elif arguments.all:
        read_models(all_conditions())
    elif arguments.condition is not None:
        read_models([condition_named(arguments.condition)])
    else:
        parser.error("name a condition, or use --all")


if __name__ == "__main__":
    main()
