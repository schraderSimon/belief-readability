"""A ring of four agents that read each other's outputs.

    uv run python -m experiments.agents train
    uv run python -m experiments.agents readout

Model: λ = 0, width 128, learned positions, 240k steps.

Readout: every agent's belief from the final-layer residual stream (affine probe of belief_readability/probes.py), on
2000 sequences, rounds 10-39, split by which agent comes next. Reference "latest step only": the belief from the agent's
average belief and its latest input and output alone, no fit. Writes results/agents.json: rows {model, position_class
(the agent that comes next), agent, r_squared}.
"""

import argparse
import json

import numpy as np
from einops import reduce

from belief_readability.probes import affine_probe_grid, reference_grid, split_sequences
from belief_readability.processes.agents import (
    EMISSION_PARAMETERS,
    FIRST_TOKEN,
    MOVE_PARAMETERS,
    NUMBER_OF_AGENTS,
    NUMBER_OF_POSITIONS,
    VOCABULARY_SIZE,
    exact_filter,
    last_step_beliefs,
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

RUN_DIRECTORY = RUNS_DIRECTORY / "regime-token-ring-four-per-input-lambda-0" / f"seed-{SEED}"
MODEL_CONFIG = transformer_config(128, NUMBER_OF_POSITIONS, VOCABULARY_SIZE, rotary_positions=False)
SCHEDULE = Schedule(
    steps=240_000,
    cooldown_steps=24_000,
    evaluation_steps=every(2400, 240_000),
    snapshot_steps=[],
)
EVALUATION_SEQUENCES = 512
READOUT_SEQUENCES = 2000
FIRST_READOUT_ROUND = 10


def training_task() -> TrainingTask:
    def batch(step: int) -> tuple[np.ndarray, np.ndarray]:
        tokens = sample_sequences(BATCH_SIZE, np.random.default_rng([SEED, step]))
        return tokens[:, :-1], tokens[:, 1:]

    evaluation_generator = np.random.default_rng([EVALUATION_SEED, FIRST_TOKEN])
    evaluation_tokens = sample_sequences(EVALUATION_SEQUENCES, evaluation_generator)
    _, exact_next_token = exact_filter(evaluation_tokens)
    return TrainingTask(
        run_directory=RUN_DIRECTORY,
        model_config=MODEL_CONFIG,
        schedule=SCHEDULE,
        batch=batch,
        evaluation_inputs=evaluation_tokens[:, :-1],
        evaluation_exact=exact_next_token,
        description={"move_parameters": MOVE_PARAMETERS, "emission_parameters": EMISSION_PARAMETERS},
    )


def rows_of(name: str, grid: np.ndarray) -> list[dict]:
    """grid [agent that comes next, agent read]."""
    return [{"model": name, "position_class": position_class, "agent": agent, "r_squared": float(r_squared)}
            for (position_class, agent), r_squared in np.ndenumerate(grid)]


def read_models() -> None:
    device = choose_device()
    tokens = sample_sequences(READOUT_SEQUENCES, np.random.default_rng([EVALUATION_SEED, 1]))
    beliefs, _ = exact_filter(tokens)
    fitting_sequences, _ = split_sequences(READOUT_SEQUENCES)
    read_positions = np.arange(NUMBER_OF_AGENTS * FIRST_READOUT_ROUND, NUMBER_OF_POSITIONS)
    average_belief = reduce(beliefs[fitting_sequences][:, read_positions],
                            "sequence position agent state -> agent state", "mean")
    latest_step_only = last_step_beliefs(tokens, average_belief)
    rows = rows_of("latest step only", reference_grid(latest_step_only, beliefs, FIRST_READOUT_ROUND))
    for name, step in [("untrained", 0), ("trained", SCHEDULE.steps)]:
        model = load_model(MODEL_CONFIG, RUN_DIRECTORY / "checkpoints", step, device)
        rows += rows_of(name, affine_probe_grid(model, tokens[:, :-1], beliefs, FIRST_READOUT_ROUND, device))
    RESULTS_DIRECTORY.mkdir(exist_ok=True)
    (RESULTS_DIRECTORY / "agents.json").write_text(json.dumps(rows, indent=1))
    for row in rows:
        print(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["train", "readout"])
    add_fast_option(parser)
    arguments = parser.parse_args()
    if arguments.command == "train":
        train(training_task(), choose_device(), fast=arguments.fast)
    else:
        read_models()


if __name__ == "__main__":
    main()
