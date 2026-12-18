"""The interleaving experiment: train transformers on interleaved MRRXOR generators, read every generator's belief from the
final-layer residual stream, and do the same with the null model.

    uv run python -m experiments.interleaving list
    uv run python -m experiments.interleaving train big-run n3-lambda-0-width-128-rope
    uv run python -m experiments.interleaving readout big-run n3-lambda-0-width-128-rope --last
    uv run python -m experiments.interleaving null-model

Control runs change one training setting, with the same options for train and readout, e.g.
    uv run python -m experiments.interleaving train big-run n3-lambda-0-width-128-rope --weight-decay 0
The options are --weight-decay, --batch-size, --initialisation (default or gpt2) and --seed. The readout sequences are
the same for all of them.

Training: batch b of seed s is drawn from seed 1,000,000 s + b, so different seeds never share a batch. By default
training uses a compiled forward pass, scaled dot-product attention and fused AdamW. Pass --no-fast to disable
compilation and fused AdamW. Both modes train in float32. Rounding can change the learned weights.

Readout: the sequences are in the fixed order, whatever λ the model was trained on. The input positions are grouped by
which generator comes next: class c holds the positions N r + c of rounds r = 1, ..., 31, at which the model has read the
rounds before r and generators 0, ..., c-1 of round r. Every class gets its own probes (belief_readability/probes.py):
    shared         one map for the class's 31 positions (Artemy Kolchinsky's probe)
    per position   one map for each of its 31 positions; only for the last snapshot
Every snapshot is read, or with --last the last one only; snapshots already read are skipped. With
--per-position-at-every-snapshot the per-position probe is fitted at every snapshot, not only the last. Writes
results/interleaving/<schedule>/<condition>/step_<step>.json: a list of rows {readout_strength (the λ the model is told),
position_class, generator, can_emit_next, probe, r_squared}.

Null model: the same readout of the null model at λ = 0.1, its attention computed from fixed-order histories. Writes
results/null_model/interleaving.json: {probe: [seed][generator that comes next][generator read]}.
"""

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from belief_readability.null_model.null_model import (
    HISTORIES,
    HISTORY_SEED,
    PROBABILITY_FLOOR,
    SEEDS,
    NullModel,
    alternatives_by_generator,
    random_network,
)
from belief_readability.probes import (
    FixedAttention,
    activations,
    held_out_r_squared,
    least_squares_predictions,
    positions_before,
    shared_probe_r_squared,
    shared_probe_test_mask,
)
from belief_readability.processes.interleaving import (
    EPSILON,
    ROUNDS,
    Interleaving,
    bits_seen,
    can_emit_next,
    exact_next_token,
    exact_next_token_of_inputs,
    fixed_order_alternatives,
    fixed_order_sequences,
    generator_beliefs,
    model_inputs,
    sample_sequences,
)
from belief_readability.settings import (
    EVALUATION_SEED,
    EVALUATION_SEQUENCES,
    NUMBER_OF_LAYERS,
    RESULTS_DIRECTORY,
    RUNS_DIRECTORY,
)
from belief_readability.training import (
    DEFAULT_INITIALISATION,
    GPT2_INITIALISATION,
    Optimisation,
    Schedule,
    TrainingTask,
    add_fast_option,
    choose_device,
    load_model,
    log_spaced_steps,
    train,
    transformer_config,
)
from belief_readability.transformer import Transformer

# 100k steps: λ = 0, 0.001, 0.01, 0.1 with rotary and learned positions (width 128), λ = 0 and 0.1 at widths 64 and 256,
# the announced model, and one-layer models with λ = 0, 0.03, 0.1, 0.5. 300k steps: λ = 0.1 at several widths, λ = 0.03
# and 0.05, and λ = 0.5 and the announced model with 3 generators.
SCHEDULES = {
    "big-run": Schedule(
        steps=100_000,
        cooldown_steps=10_000,
        evaluation_steps=[0] + log_spaced_steps(100_000, 100),
        snapshot_steps=[0] + log_spaced_steps(100_000, 30),
    ),
    "big-run-long": Schedule(
        steps=300_000,
        cooldown_steps=30_000,
        evaluation_steps=[0] + log_spaced_steps(300_000, 150),
        snapshot_steps=sorted({0} | set(log_spaced_steps(300_000, 30)) | set(range(100_000, 300_001, 25_000))),
    ),
}

READOUT_SEQUENCES = 8192
READOUT_SEED = 0
BATCH_SEEDS_PER_SEED = 1_000_000  # more than the steps of any schedule
FIRST_READOUT_ROUND = 1  # the first round (0) is left out: at its start nothing is known yet

SHARED_PROBE = "shared"
PER_POSITION_PROBE = "per position"


@dataclass(frozen=True)
class Condition(Interleaving):
    """One trained model: the process it is trained on, its width, its kind of positions, its training settings and its
    number of layers."""
    width: int = 128
    rotary_positions: bool = True
    optimisation: Optimisation = Optimisation()
    number_of_layers: int = NUMBER_OF_LAYERS

    @property
    def name(self) -> str:
        """E.g. "n3-lambda-0.01-width-128-rope", "n6-lambda-0-width-128-learned", "n3-announced-width-128-rope"; with
        weight decay 0 "n3-lambda-0-width-128-rope-weight-decay-0"; with one layer "n3-lambda-0-width-128-rope-layers-1".
        The seed is not part of the name."""
        strength_part = "announced" if self.announced else f"lambda-{self.strength:g}"
        positions_part = "rope" if self.rotary_positions else "learned"
        name = f"n{self.number_of_generators}-{strength_part}-width-{self.width}-{positions_part}"
        if self.number_of_layers != NUMBER_OF_LAYERS:
            name += f"-layers-{self.number_of_layers}"
        defaults = Optimisation()
        if self.optimisation.weight_decay != defaults.weight_decay:
            name += f"-weight-decay-{self.optimisation.weight_decay:g}"
        if self.optimisation.batch_size != defaults.batch_size:
            name += f"-batch-{self.optimisation.batch_size}"
        if self.optimisation.initialisation != defaults.initialisation:
            name += f"-{self.optimisation.initialisation}-init"
        return name

    @property
    def model_config(self) -> dict:
        return transformer_config(self.width, self.sequence_length, self.vocabulary_size, self.rotary_positions,
                                  self.number_of_layers)


NULL_MODEL_CONDITION = Condition(number_of_generators=3, strength=0.1)  # the null model of the interleaving figure


def conditions_of(schedule_name: str) -> list[Condition]:
    """The models trained with a schedule: 29 for "big-run", 11 for "big-run-long"."""
    if schedule_name == "big-run-long":
        conditions = [Condition(3, 0.1, width) for width in [64, 128, 256]]
        conditions += [Condition(6, 0.1, width) for width in [128, 256]]
        for number_of_generators in [3, 6]:
            for strength in [0.03, 0.05]:
                conditions.append(Condition(number_of_generators, strength))
        conditions.append(Condition(3, 0.5))
        conditions.append(Condition(3, None))
        return conditions
    conditions = []
    for number_of_generators in [3, 6]:
        for strength in [0.0, 0.001, 0.01, 0.1]:
            for rotary_positions in [True, False]:
                conditions.append(Condition(number_of_generators, strength, 128, rotary_positions))
    for width in [64, 256]:
        for number_of_generators in [3, 6]:
            for strength in [0.0, 0.1]:
                conditions.append(Condition(number_of_generators, strength, width))
    conditions.append(Condition(3, None))
    for strength in [0.0, 0.03, 0.1, 0.5]:
        conditions.append(Condition(3, strength, number_of_layers=1))
    return conditions


def condition_named(schedule_name: str, condition_name: str) -> Condition:
    by_name = {condition.name: condition for condition in conditions_of(schedule_name)}
    return by_name[condition_name]


def run_directory_of(schedule_name: str, condition: Condition) -> Path:
    return RUNS_DIRECTORY / schedule_name / condition.name / f"seed-{condition.optimisation.seed}"


def readouts_directory_of(schedule_name: str, condition: Condition) -> Path:
    """E.g. results/interleaving/big-run/n3-lambda-0-width-128-rope for seed 0, ...-rope-seed-1 for seed 1."""
    seed = condition.optimisation.seed
    seed_part = "" if seed == Optimisation().seed else f"-seed-{seed}"
    return RESULTS_DIRECTORY / "interleaving" / schedule_name / f"{condition.name}{seed_part}"


def task_of(schedule_name: str, condition: Condition) -> TrainingTask:
    optimisation = condition.optimisation

    def batch(step: int) -> tuple[np.ndarray, np.ndarray]:
        batch_seed = BATCH_SEEDS_PER_SEED * optimisation.seed + step
        tokens, strengths = sample_sequences(condition, optimisation.batch_size, batch_seed)
        return model_inputs(condition, tokens, strengths), tokens

    evaluation_tokens, evaluation_strengths = sample_sequences(condition, EVALUATION_SEQUENCES, EVALUATION_SEED)
    return TrainingTask(
        run_directory=run_directory_of(schedule_name, condition),
        model_config=condition.model_config,
        schedule=SCHEDULES[schedule_name],
        batch=batch,
        evaluation_inputs=model_inputs(condition, evaluation_tokens, evaluation_strengths),
        evaluation_exact=exact_next_token(condition, evaluation_tokens, evaluation_strengths),
        description={"condition": condition.name, "epsilon": EPSILON, "rounds": ROUNDS},
        optimisation=optimisation,
    )


class ReadoutData:
    """The readout sequences of a condition: its model inputs {λ the model is told: inputs}, the positions of every
    class, and every generator's belief there, beliefs[position class][generator] [sequence, position, state].
    Positions before first_position are left out (None: the first FIRST_READOUT_ROUND rounds are)."""

    def __init__(self, condition: Condition, first_position: int | None = None):
        self.number_of_generators = condition.number_of_generators
        tokens = fixed_order_sequences(self.number_of_generators, READOUT_SEQUENCES, READOUT_SEED)
        self.inputs = {}
        for strength in condition.told_strengths:
            self.inputs[strength] = model_inputs(condition, tokens, np.full(READOUT_SEQUENCES, strength))
        beliefs_after_bits = generator_beliefs(tokens, self.number_of_generators)
        self.positions = []
        self.beliefs = []
        for position_class in range(self.number_of_generators):
            if first_position is None:
                positions = positions_before(position_class, self.number_of_generators, FIRST_READOUT_ROUND,
                                             condition.sequence_length)
            else:
                positions = positions_before(position_class, self.number_of_generators, 0, condition.sequence_length)
                positions = positions[positions >= first_position]
            beliefs = []
            for generator in range(self.number_of_generators):
                seen = bits_seen(positions, generator, self.number_of_generators)
                beliefs.append(beliefs_after_bits[generator][:, seen])
            self.positions.append(positions)
            self.beliefs.append(beliefs)
        self.is_test_sequence = shared_probe_test_mask(READOUT_SEQUENCES)
        self.fitting_sequences = np.flatnonzero(~self.is_test_sequence.numpy())
        self.test_sequences = np.flatnonzero(self.is_test_sequence.numpy())


def readout_grids(model: Transformer, data: ReadoutData, strength: float, probes: list[str], device: str,
                  fixed: FixedAttention | None = None) -> dict[str, np.ndarray]:
    """One pass over the inputs for all probes and position classes at the given announced strength."""
    count = data.number_of_generators
    if set(probes) - {SHARED_PROBE, PER_POSITION_PROBE}:
        raise ValueError(f"Unknown probe in {probes}")
    grids = {probe: np.empty((count, count)) for probe in probes}
    residual = activations(model, data.inputs[strength], slice(None), device, fixed, dtype=np.float32)
    for position_class, positions in enumerate(data.positions):
        # positions_before selects every count-th position. A strided view avoids a second float32 copy.
        features = residual[:, positions[0]::count].astype(np.float64)
        beliefs = data.beliefs[position_class]
        if SHARED_PROBE in grids:
            targets = {str(generator): belief for generator, belief in enumerate(beliefs)}
            scores = shared_probe_r_squared(features, targets, data.is_test_sequence)
            grids[SHARED_PROBE][position_class] = list(scores.values())
        if PER_POSITION_PROBE in grids:
            # All generators share the design and penalty, but each has its own held-out R².
            actual, predicted = least_squares_predictions(features, np.concatenate(beliefs, axis=-1),
                                                          data.fitting_sequences, data.test_sequences,
                                                          map_per_position=True)
            grids[PER_POSITION_PROBE][position_class] = [
                held_out_r_squared(y, estimate)
                for y, estimate in zip(np.split(actual, count, axis=1), np.split(predicted, count, axis=1))
            ]
    return grids


def readout_rows(model: Transformer, data: ReadoutData, probes: list[str], device: str) -> list[dict]:
    rows = []
    for strength in data.inputs:
        for probe, grid in readout_grids(model, data, strength, probes, device).items():
            for position_class in range(data.number_of_generators):
                for generator in range(data.number_of_generators):
                    rows.append({"readout_strength": strength, "position_class": position_class,
                                 "generator": generator,
                                 "can_emit_next": can_emit_next(position_class, generator, strength),
                                 "probe": probe, "r_squared": float(grid[position_class, generator])})
    return rows


def read_snapshots(schedule_name: str, condition: Condition, last_only: bool,
                   per_position_at_every_snapshot: bool) -> None:
    schedule = SCHEDULES[schedule_name]
    device = choose_device()
    data = ReadoutData(condition)
    readouts_directory = readouts_directory_of(schedule_name, condition)
    readouts_directory.mkdir(parents=True, exist_ok=True)
    snapshots = run_directory_of(schedule_name, condition) / "snapshots"
    steps = [schedule.steps] if last_only else schedule.snapshot_steps
    for step in steps:
        path = readouts_directory / f"step_{step:06d}.json"
        if path.exists():
            continue
        fits_per_position = per_position_at_every_snapshot or step == schedule.steps
        probes = [SHARED_PROBE, PER_POSITION_PROBE] if fits_per_position else [SHARED_PROBE]
        model = load_model(condition.model_config, snapshots, step, device)
        path.write_text(json.dumps(readout_rows(model, data, probes, device), indent=1))
        print(f"{condition.name}: step {step} read", flush=True)


def null_model_of(condition: Condition, attention: np.ndarray | None = None,
                  probability_floor: float = PROBABILITY_FLOOR, injects_probabilities: bool = False,
                  injects_before_first_block: bool = False) -> NullModel:
    """From histories in the fixed order. Every token's alternative is the other bit of its generator. The options are
    those of NullModel."""
    def next_token_of(inputs: np.ndarray) -> np.ndarray:
        return exact_next_token_of_inputs(condition, inputs)

    tokens = fixed_order_sequences(condition.number_of_generators, HISTORIES, HISTORY_SEED)
    histories = model_inputs(condition, tokens, np.full(HISTORIES, condition.strength))
    letters = [[2 * generator, 2 * generator + 1] for generator in range(condition.number_of_generators)]
    alternatives = alternatives_by_generator(letters, condition.vocabulary_size)
    return NullModel(histories, next_token_of, alternatives, fixed_order_alternatives(condition, tokens), attention,
                     probability_floor, injects_probabilities, injects_before_first_block)


def read_null_model() -> None:
    condition = NULL_MODEL_CONDITION
    device = choose_device()
    null_model = null_model_of(condition)
    data = ReadoutData(condition)
    predictions = null_model.predictions(data.inputs[condition.strength])
    results = {SHARED_PROBE: [], PER_POSITION_PROBE: []}
    for seed in SEEDS:
        network = random_network(condition.model_config, seed, device)
        fixed = null_model.fixed_attention(network, seed, predictions, device)
        for probe, grid in readout_grids(network, data, condition.strength, list(results), device, fixed).items():
            results[probe].append(grid.tolist())
        print(f"null model, seed {seed}: read", flush=True)
    path = RESULTS_DIRECTORY / "null_model" / "interleaving.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="print every schedule and condition")
    commands.add_parser("null-model")
    for command in ["train", "readout"]:
        command_parser = commands.add_parser(command)
        command_parser.add_argument("schedule", choices=list(SCHEDULES))
        command_parser.add_argument("condition")
        defaults = Optimisation()
        command_parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
        command_parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
        command_parser.add_argument("--initialisation", default=defaults.initialisation,
                                    choices=[DEFAULT_INITIALISATION, GPT2_INITIALISATION])
        command_parser.add_argument("--seed", type=int, default=defaults.seed)
        if command == "readout":
            command_parser.add_argument("--last", action="store_true", help="only the last snapshot")
            command_parser.add_argument("--per-position-at-every-snapshot", action="store_true")
        else:
            add_fast_option(command_parser)
    arguments = parser.parse_args()
    if arguments.command == "list":
        for schedule_name in SCHEDULES:
            for condition in conditions_of(schedule_name):
                print(schedule_name, condition.name)
    elif arguments.command == "null-model":
        read_null_model()
    else:
        optimisation = Optimisation(arguments.weight_decay, arguments.batch_size, arguments.initialisation,
                                    arguments.seed)
        condition = replace(condition_named(arguments.schedule, arguments.condition), optimisation=optimisation)
        if arguments.command == "train":
            train(task_of(arguments.schedule, condition), choose_device(), fast=arguments.fast)
        else:
            read_snapshots(arguments.schedule, condition, arguments.last,
                           arguments.per_position_at_every_snapshot)


if __name__ == "__main__":
    main()
