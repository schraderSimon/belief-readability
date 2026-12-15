"""The dice experiment: train transformers on sequences of rolls of one of K dice, read the belief over the dice from the
final-layer residual stream, count the directions the stream uses, and do the same with the null model.

    uv run python -m experiments.dice list
    uv run python -m experiments.dice train K-4
    uv run python -m experiments.dice readout K-4          (or: readout --all)
    uv run python -m experiments.dice null-model           (or: null-model 2000 5000)

Longer training and other seeds, with the same options for train and readout-over-training:
    uv run python -m experiments.dice train K-5000 --steps 300000 --seed 1
    uv run python -m experiments.dice readout-over-training K-5000 --steps 300000 --seed 1
--steps trains for exactly that many steps, the last 10% of them the cooldown, without stopping early, and saves
snapshots on the way. Batch b of seed s is drawn from seed 1,000,000 s + b, so different seeds never share a batch. The
dice, the evaluation sequences and the readout sequences are the same for every seed.

The dice figure and the dice tables show the models trained with --steps 300000 --seed 1 (every K at widths 128, 256
and 512), read with 16000 sequences by experiments/dice_long_runs.py. `list`, `readout` and `readout --all` are for
the earlier models (seed 0, stopped early, at most 100k steps), which are no longer shown; K = 2000 and 5000 were not
among them.

Readout: 2000 new sequences per process, input positions 8-63 (8 to 63 rolls seen).
    belief R²    one affine map for all positions (belief_readability/probes.py), fitted on 80% of the sequences; only
                 positions at which no die has a belief above 0.99. Reference "counts only": the same map from the six
                 exact face counts instead of the residual stream.
    directions   the number of principal components that hold 95% of the residual stream's variance, after the mean at
                 every position is removed. Reference "exact log belief": the same count for the centred log belief.
Read at step 0 ("untrained") and at the last step ("trained"). For K = ∞ there is no belief over finitely many dice, so
only the directions are counted. Writes results/dice/<condition>.json.

Readout over training: at every saved model, on the same sequences and positions, the belief R² of four probes (one map
for all positions or one per position, onto the belief or onto the log belief) and the directions; and from the training
evaluations the excess loss and
    share of the gain    1 - (the model's excess loss) / (the infinite-dice rule's excess loss)
The infinite-dice rule predicts as if there were infinitely many dice, (3 + c_j) / (18 + n). A model that has learned
only the distribution of the dice, not the K dice themselves, has share 0; the exact prediction has share 1. Writes
results/dice_over_training/<condition>-seed-<seed>.json.

Null model: the same readout of the null model for K = 4, 10, 100, 1000, width 128. Writes results/null_model/dice.json:
{K: [seed] {"belief R²", "directions"}}. With numbers of dice as arguments it reads those instead, with all four probes,
and writes results/null_model/dice-<K>.json.
"""

import argparse
import json
from dataclasses import dataclass, replace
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
    exact_next_roll,
    exact_next_token,
    exact_next_token_after_one_change,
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
    Optimisation,
    Schedule,
    TrainingTask,
    add_fast_option,
    choose_device,
    every,
    excess_losses_of,
    final_step_of,
    load_model,
    log_spaced_steps,
    mean_divergence,
    saved_steps,
    train,
    transformer_config,
)

# Part of the seeds of a process's training, evaluation and readout sequences, as used for the saved readouts.
SEED_OF_DICE_COUNT = {
    2: 1, 4: 2, 5: 3, 6: 4, 7: 5, 8: 6, 9: 7, 10: 8, 20: 9, 50: 10, INFINITELY_MANY: 11, 100: 12, 200: 13, 500: 14,
    1000: 15, 2000: 16, 5000: 17,
}
DICE_COUNTS_OUTSIDE_THE_FIGURE = [2000, 5000]
WIDTHS = [128, 256, 512]
TRAINING_SEED = 1
BATCH_SEEDS_PER_SEED = 1_000_000  # more than the steps of any schedule
STOP_BELOW = 1e-4  # nats per roll of excess loss, measured every 1000 steps

READOUT_SEED = 54321
READOUT_SEQUENCES = 2000
READOUT_POSITIONS = np.arange(8, 64)  # input positions, = the number of rolls seen
LARGEST_BELIEF_READ = 0.99  # positions at which one die is more certain than this are left out of the belief probe

NULL_MODEL_DICE_COUNTS = [4, 10, 100, 1000]


@dataclass(frozen=True)
class Condition:
    """One trained model. number_of_dice is K; INFINITELY_MANY for K = ∞. fixed_steps: train for exactly this many steps
    (None: the schedule of the earlier models, which may stop early). seed: of the initialisation and the batches."""
    number_of_dice: int | None
    width: int = 128
    fixed_steps: int | None = None
    seed: int = SEED

    @property
    def name(self) -> str:
        """E.g. "K-4", "K-500-width-256", "continuous" (K = ∞), "K-5000-steps-300000". The seed is not part of it."""
        dice_part = "continuous" if self.number_of_dice is INFINITELY_MANY else f"K-{self.number_of_dice}"
        width_part = "" if self.width == 128 else f"-width-{self.width}"
        steps_part = "" if self.fixed_steps is None else f"-steps-{self.fixed_steps}"
        return dice_part + width_part + steps_part

    @property
    def model_config(self) -> dict:
        return transformer_config(self.width, ROLLS, VOCABULARY_SIZE, rotary_positions=False)

    @property
    def run_directory(self) -> Path:
        return RUNS_DIRECTORY / f"dice-{self.name}" / f"seed-{self.seed}"

    @property
    def schedule(self) -> Schedule:
        """At most 100k steps for K >= 100 and 50k otherwise, the last 10% of them the cooldown; ends early at the
        first evaluation below STOP_BELOW. With fixed_steps: see fixed_length_schedule."""
        if self.fixed_steps is not None:
            return fixed_length_schedule(self.fixed_steps)
        has_many_dice = self.number_of_dice is not INFINITELY_MANY and self.number_of_dice >= 100
        steps = 100_000 if has_many_dice else 50_000
        return Schedule(steps=steps, cooldown_steps=steps // 10, evaluation_steps=every(1000, steps),
                        snapshot_steps=[], stop_below=STOP_BELOW)


def fixed_length_schedule(steps: int) -> Schedule:
    """Never stops early; the last 10% of the steps are the cooldown. Snapshots at step 0, at 30 steps equally spaced in
    log(step), every 25,000 steps from 100,000 on and where the cooldown starts. The excess loss is measured at every
    snapshot and every 1000 steps."""
    cooldown_steps = steps // 10
    cooldown_start = steps - cooldown_steps
    snapshot_steps = sorted({0, cooldown_start, *log_spaced_steps(steps, 30), *range(100_000, steps + 1, 25_000)})
    evaluation_steps = sorted({*snapshot_steps, *every(1000, steps)})
    return Schedule(steps=steps, cooldown_steps=cooldown_steps, evaluation_steps=evaluation_steps,
                    snapshot_steps=snapshot_steps, stop_below=None)


def all_conditions() -> list[Condition]:
    """The 21 earlier models (seed 0, stopped early): every K at width 128, and K = 100, 500, 1000 at widths 256
    and 512. The models of the dice figure are experiments/dice_long_runs.long_runs()."""
    conditions = []
    for number_of_dice in SEED_OF_DICE_COUNT:
        if number_of_dice not in DICE_COUNTS_OUTSIDE_THE_FIGURE:
            conditions.append(Condition(number_of_dice))
    for width in [256, 512]:
        for number_of_dice in [100, 500, 1000]:
            conditions.append(Condition(number_of_dice, width))
    return conditions


def condition_named(name: str) -> Condition:
    """The model with this name, for every number of dice that has a seed and every width in WIDTHS.
    E.g. "K-4", "K-5000-width-512", "continuous-width-256"."""
    for number_of_dice in SEED_OF_DICE_COUNT:
        for width in WIDTHS:
            condition = Condition(number_of_dice, width)
            if condition.name == name:
                return condition
    raise KeyError(name)


def evaluation_rolls_of(number_of_dice: int | None) -> np.ndarray:
    """The sequences on which the excess loss is measured [sequence, roll]."""
    return sample_rolls(number_of_dice, EVALUATION_SEQUENCES, [EVALUATION_SEED, SEED_OF_DICE_COUNT[number_of_dice]])


def infinite_dice_rule_excess_loss(number_of_dice: int) -> float:
    """KL(exact prediction for K dice ‖ prediction for infinitely many dice) on the evaluation sequences, in nats per
    roll: the excess loss of a model that does not know the K dice."""
    rolls = evaluation_rolls_of(number_of_dice)
    exact = exact_next_roll(rolls, number_of_dice)
    infinite_dice_rule = exact_next_roll(rolls, INFINITELY_MANY)
    return mean_divergence(exact, np.log(infinite_dice_rule))


def task_of(condition: Condition) -> TrainingTask:
    number_of_dice = condition.number_of_dice
    seed_of_process = SEED_OF_DICE_COUNT[number_of_dice]

    def batch(step: int) -> tuple[np.ndarray, np.ndarray]:
        batch_seed = BATCH_SEEDS_PER_SEED * condition.seed + step
        rolls = sample_rolls(number_of_dice, BATCH_SIZE, [TRAINING_SEED, seed_of_process, batch_seed])
        return model_inputs(rolls), rolls

    evaluation_rolls = evaluation_rolls_of(number_of_dice)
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
        optimisation=Optimisation(seed=condition.seed),
    )


class ReadoutData:
    """The readout sequences of a process. counts and belief are at READOUT_POSITIONS; belief, log_belief and kept (the
    samples the belief probe uses [sequence, position]) are None for K = ∞.

    rolls [sequence, roll]: the sequences to read (None: 2000 new sequences rolled with the K dice). The belief is over
    the K dice whatever die the rolls come from, so rolls of other dice give the belief of a learner who assumes that
    the die is one of the K (experiments/unseen_dice.py)."""

    def __init__(self, number_of_dice: int | None, rolls: np.ndarray | None = None):
        if rolls is None:
            rolls = sample_rolls(number_of_dice, READOUT_SEQUENCES, [READOUT_SEED, SEED_OF_DICE_COUNT[number_of_dice]])
        self.inputs = model_inputs(rolls)
        self.counts = counts_seen(rolls)[:, READOUT_POSITIONS]
        self.fitting_sequences, self.test_sequences = split_sequences(len(rolls))
        self.log_belief = None
        self.belief = None
        self.kept = None
        if number_of_dice is not INFINITELY_MANY:
            self.log_belief = log_beliefs(self.counts, number_of_dice)
            self.belief = np.exp(self.log_belief)
            self.kept = self.belief.max(axis=-1) <= LARGEST_BELIEF_READ

    def belief_r_squared(self, features: np.ndarray, map_per_position: bool = False,
                         through_log_belief: bool = False) -> float | None:
        """features [sequence, readout position, feature]. The default is the probe of the dice figure."""
        if self.belief is None:
            return None
        log_belief = self.log_belief if through_log_belief else None
        return least_squares_probe_r_squared(features, self.belief, self.fitting_sequences, self.test_sequences,
                                             map_per_position, self.kept, log_belief)

    def scores_of(self, residual_stream: np.ndarray) -> dict[str, float | int | None]:
        return {"belief R²": self.belief_r_squared(residual_stream), "directions": directions_used(residual_stream)}

    def scores_of_every_probe(self, residual_stream: np.ndarray) -> dict[str, float | int | None]:
        """scores_of and the belief R² of the other three probes."""
        return {
            **self.scores_of(residual_stream),
            "belief R², per position": self.belief_r_squared(residual_stream, map_per_position=True),
            "belief R², log belief": self.belief_r_squared(residual_stream, through_log_belief=True),
            "belief R², log belief, per position": self.belief_r_squared(residual_stream, map_per_position=True,
                                                                         through_log_belief=True),
        }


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


def read_over_training(condition: Condition) -> None:
    """Every saved model of a run, in float32 from the checkpoints where there is one, otherwise from the snapshots.
    The file is written again after every model, and models that are already in it are skipped."""
    device = choose_device()
    results_directory = RESULTS_DIRECTORY / "dice_over_training"
    results_directory.mkdir(parents=True, exist_ok=True)
    path = results_directory / f"{condition.name}-seed-{condition.seed}.json"
    rule_excess_loss = infinite_dice_rule_excess_loss(condition.number_of_dice)
    results = {"infinite-dice rule's excess loss": rule_excess_loss, "models": []}
    if path.exists():
        results = json.loads(path.read_text())
    steps_read = [row["step"] for row in results["models"]]
    checkpoints = condition.run_directory / "checkpoints"
    snapshots = condition.run_directory / "snapshots"
    checkpoint_steps = saved_steps(checkpoints)
    all_steps = sorted({*checkpoint_steps, *saved_steps(snapshots)})
    excess_losses = excess_losses_of(condition.run_directory)
    data = ReadoutData(condition.number_of_dice)
    for step in all_steps:
        if step in steps_read:
            continue
        saved_models = checkpoints if step in checkpoint_steps else snapshots
        model = load_model(condition.model_config, saved_models, step, device)
        residual_stream = activations(model, data.inputs, READOUT_POSITIONS, device)
        row = {"step": step, "excess loss": None, "share of the gain": None}
        if step in excess_losses:
            row["excess loss"] = excess_losses[step]
            row["share of the gain"] = 1 - excess_losses[step] / rule_excess_loss
        row.update(data.scores_of_every_probe(residual_stream))
        results["models"].append(row)
        path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"{condition.name}, seed {condition.seed}: {row}", flush=True)


def null_model_of(number_of_dice: int, attention: np.ndarray | None = None, injects_probabilities: bool = False,
                  injects_before_first_block: bool = False) -> NullModel:
    """Every roll of a history can be replaced by each of the other five faces. The options are those of NullModel."""
    def next_token_of(inputs: np.ndarray) -> np.ndarray:
        return exact_next_token_of_inputs(inputs, number_of_dice)

    histories = model_inputs(sample_rolls(number_of_dice, HISTORIES, HISTORY_SEED))
    alternatives = alternatives_by_generator([list(range(FACES))], VOCABULARY_SIZE)
    after_change = None
    if attention is None:  # the covariance rule, the only one that changes rolls
        after_change = exact_next_token_after_one_change(histories, number_of_dice)
    return NullModel(histories, next_token_of, alternatives, after_change, attention=attention,
                     injects_probabilities=injects_probabilities,
                     injects_before_first_block=injects_before_first_block)


def null_model_scores(number_of_dice: int, every_probe: bool) -> list[dict]:
    """The scores of the null model, one entry per seed of the random network."""
    device = choose_device()
    null_model = null_model_of(number_of_dice)
    data = ReadoutData(number_of_dice)
    predictions = null_model.predictions(data.inputs)
    scores_of_seeds = []
    for seed in SEEDS:
        network = random_network(Condition(number_of_dice).model_config, seed, device)
        fixed = null_model.fixed_attention(network, seed, predictions, device)
        residual_stream = activations(network, data.inputs, READOUT_POSITIONS, device, fixed)
        scores = data.scores_of_every_probe(residual_stream) if every_probe else data.scores_of(residual_stream)
        scores_of_seeds.append(scores)
        print(f"null model, K = {number_of_dice}, seed {seed}: {scores}", flush=True)
    return scores_of_seeds


def read_null_model() -> None:
    results = {}
    for number_of_dice in NULL_MODEL_DICE_COUNTS:
        results[str(number_of_dice)] = null_model_scores(number_of_dice, every_probe=False)
    path = RESULTS_DIRECTORY / "null_model" / "dice.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))


def read_null_model_with_every_probe(number_of_dice: int) -> None:
    results = null_model_scores(number_of_dice, every_probe=True)
    path = RESULTS_DIRECTORY / "null_model" / f"dice-{number_of_dice}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print every condition")
    null_model_parser = commands.add_parser("null-model")
    null_model_parser.add_argument("dice_counts", nargs="*", type=int, help="default: those of the dice figure")
    readout_parser = commands.add_parser("readout")
    readout_parser.add_argument("condition", nargs="?")
    readout_parser.add_argument("--all", action="store_true", help="every condition")
    for command in ["train", "readout-over-training"]:
        command_parser = commands.add_parser(command)
        command_parser.add_argument("condition")
        command_parser.add_argument("--steps", type=int, help="train for exactly this many steps, with snapshots")
        command_parser.add_argument("--seed", type=int, default=SEED)
        if command == "train":
            add_fast_option(command_parser)
    arguments = parser.parse_args()
    if arguments.command == "list":
        print("\n".join(condition.name for condition in all_conditions()))
    elif arguments.command == "null-model":
        if not arguments.dice_counts:
            read_null_model()
        for number_of_dice in arguments.dice_counts:
            read_null_model_with_every_probe(number_of_dice)
    elif arguments.command == "readout":
        if arguments.all:
            read_models(all_conditions())
        elif arguments.condition is not None:
            read_models([condition_named(arguments.condition)])
        else:
            parser.error("name a condition, or use --all")
    else:
        condition = replace(condition_named(arguments.condition), fixed_steps=arguments.steps, seed=arguments.seed)
        if arguments.command == "train":
            train(task_of(condition), choose_device(), fast=arguments.fast)
        else:
            read_over_training(condition)


if __name__ == "__main__":
    main()
