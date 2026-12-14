"""The two processes of the learned-attention experiment: the dice with K = 4, and one MRRXOR generator on its own
(the interleaving process with N = 1: 32 tokens). Training batches, evaluation set and readout are those of the fully
trained models they are compared with.

The fully trained models: dice K-4 (experiments/dice.py), and the single MRRXOR with rotary positions, trained here.

    uv run python -m experiments.learned_attention.processes      trains the single-MRRXOR comparison model
"""

import argparse
from dataclasses import dataclass, replace
from functools import cache

from belief_readability.null_model.null_model import NullModel
from belief_readability.settings import RUNS_DIRECTORY, SEED
from belief_readability.training import Schedule, TrainingTask, add_fast_option, choose_device, every, train
from experiments import dice, interleaving

DICE = "dice"
MRRXOR = "mrrxor"
PROCESSES = [DICE, MRRXOR]
DICE_CONDITION = dice.Condition(4)
MRRXOR_CONDITION = interleaving.Condition(number_of_generators=1, strength=0.0)
MRRXOR_SCHEDULE = Schedule(
    steps=100_000,
    cooldown_steps=10_000,
    evaluation_steps=every(1000, 100_000),
    snapshot_steps=[],
    stop_below=1e-4,
)


@dataclass(frozen=True)
class Process:
    """task: the training task of the fully trained model; null_model: its attention [key, query] is the covariance
    rule's alpha."""
    task: TrainingTask
    null_model: NullModel


def mrrxor_task() -> TrainingTask:
    """The interleaving task with one generator, in a run folder and with a schedule of its own."""
    return replace(interleaving.task_of("big-run", MRRXOR_CONDITION), schedule=MRRXOR_SCHEDULE,
                   run_directory=RUNS_DIRECTORY / "mrrxor-single-rope" / f"seed-{SEED}")


@cache
def process_named(name: str) -> Process:
    if name == DICE:
        return Process(dice.task_of(DICE_CONDITION), dice.null_model_of(DICE_CONDITION.number_of_dice))
    return Process(mrrxor_task(), interleaving.null_model_of(MRRXOR_CONDITION))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_fast_option(parser)
    train(mrrxor_task(), choose_device(), fast=parser.parse_args().fast)
