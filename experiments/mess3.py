"""The Mess3 control: the interleaving experiment with three Mess3 speakers instead of MRRXOR generators.

    uv run python -m experiments.mess3 train lambda-0
    uv run python -m experiments.mess3 train lambda-0.1-per-round
    uv run python -m experiments.mess3 readout

Models: λ = 0 and λ = 0.1, width 128, learned positions, 100k steps.

Readout: every speaker's belief from the final-layer residual stream (affine probe of belief_readability/probes.py), on
2000 sequences in the fixed order, rounds 10-39, split by which speaker comes next. Reference "latest token only": the
belief from the uniform distribution and the speaker's latest symbol alone, no fit. Writes results/mess3.json: rows
{model, step, position_class (the speaker that comes next), speaker, r_squared}.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from belief_readability.probes import affine_probe_grid, reference_grid
from belief_readability.processes.mess3 import (
    ALPHA,
    NUMBER_OF_POSITIONS,
    REGIME_TOKENS,
    VOCABULARY_SIZE,
    X,
    exact_filter,
    last_token_beliefs,
    sample_sequences,
)
from belief_readability.settings import BATCH_SIZE, EVALUATION_SEED, RESULTS_DIRECTORY, RUNS_DIRECTORY, SEED
from belief_readability.training import (
    Schedule,
    TrainingTask,
    add_fast_option,
    choose_device,
    every,
    load_model,
    train,
    transformer_config,
)

STRENGTHS = {"lambda-0": 0.0, "lambda-0.1-per-round": 0.1}  # model name -> λ
MODEL_CONFIG = transformer_config(128, NUMBER_OF_POSITIONS, VOCABULARY_SIZE, rotary_positions=False)
SCHEDULE = Schedule(
    steps=100_000,
    cooldown_steps=10_000,
    evaluation_steps=every(1000, 100_000),
    snapshot_steps=[],
)
EVALUATION_SEQUENCES = 512
READOUT_SEQUENCES = 2000
FIRST_READOUT_ROUND = 10


def run_directory_of(model_name: str) -> Path:
    return RUNS_DIRECTORY / f"regime-token-{model_name}" / f"seed-{SEED}"


def task_of(model_name: str) -> TrainingTask:
    strength = STRENGTHS[model_name]

    def batch(step: int) -> tuple[np.ndarray, np.ndarray]:
        tokens = sample_sequences(np.full(BATCH_SIZE, strength), np.random.default_rng([SEED, step]))
        return tokens[:, :-1], tokens[:, 1:]

    evaluation_generator = np.random.default_rng([EVALUATION_SEED, REGIME_TOKENS[strength]])
    evaluation_tokens = sample_sequences(np.full(EVALUATION_SEQUENCES, strength), evaluation_generator)
    _, exact_next_token = exact_filter(evaluation_tokens)
    return TrainingTask(
        run_directory=run_directory_of(model_name),
        model_config=MODEL_CONFIG,
        schedule=SCHEDULE,
        batch=batch,
        evaluation_inputs=evaluation_tokens[:, :-1],
        evaluation_exact=exact_next_token,
        description={"model": model_name, "strength": strength, "x": X, "alpha": ALPHA},
    )


def rows_of(model_name: str, step: int | None, grid: np.ndarray) -> list[dict]:
    """grid [speaker that comes next, speaker read]."""
    return [{"model": model_name, "step": step, "position_class": position_class, "speaker": speaker,
             "r_squared": float(r_squared)} for (position_class, speaker), r_squared in np.ndenumerate(grid)]


def read_models() -> None:
    device = choose_device()
    tokens = sample_sequences(np.zeros(READOUT_SEQUENCES), np.random.default_rng([EVALUATION_SEED, 1]))
    beliefs, _ = exact_filter(tokens)
    rows = rows_of("latest token only", None, reference_grid(last_token_beliefs(tokens), beliefs, FIRST_READOUT_ROUND))
    for model_name, strength in STRENGTHS.items():
        inputs = tokens[:, :-1].copy()
        inputs[:, 0] = REGIME_TOKENS[strength]
        for step in [0, SCHEDULE.steps]:
            model = load_model(MODEL_CONFIG, run_directory_of(model_name) / "checkpoints", step, device)
            rows += rows_of(model_name, step, affine_probe_grid(model, inputs, beliefs, FIRST_READOUT_ROUND, device))
    RESULTS_DIRECTORY.mkdir(exist_ok=True)
    (RESULTS_DIRECTORY / "mess3.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        print(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    training_parser = commands.add_parser("train")
    add_fast_option(training_parser)
    training_parser.add_argument("model_name", choices=list(STRENGTHS))
    commands.add_parser("readout")
    arguments = parser.parse_args()
    if arguments.command == "train":
        train(task_of(arguments.model_name), choose_device(), fast=arguments.fast)
    else:
        read_models()


if __name__ == "__main__":
    main()
