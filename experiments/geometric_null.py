"""Artemy Kolchinsky's simpler null models on the interleaving process: attention that decays geometrically with the
distance, and no attention, next to the covariance rule and the trained models (3 generators, width 128).

    uv run python -m experiments.geometric_null calibrate     which probe and positions reproduce his trained grid
    uv run python -m experiments.geometric_null grids         λ = 0, 0.03, 0.05, 0.1, 0.5: trained model and three null models
    uv run python -m experiments.geometric_null floors        geometric null at λ = 0 with lower probability floors
    uv run python -m experiments.geometric_null probabilities  the three null models with the probabilities injected instead
                                                              of their logs, with and without an injection before block 1
    uv run python -m experiments.geometric_null first-block   as probabilities, every block; read after block 1 of 4
    uv run python -m experiments.geometric_null bases         geometric null at λ = 0 and 0.1 with bases 1/4 and 3/4

Everything runs on the CPU. Writes results/geometric_null/<readout>/<model>-lambda-<λ>.json: {"grids": one 3 x 3 grid per
seed of the null model (one grid for a trained model), "mean": their mean}, with R² [generator that comes next, generator
read] on sequences in the fixed order. A file that exists is not computed again.
"""

import argparse
import json
from dataclasses import dataclass

import numpy as np

from belief_readability.null_model.null_model import (
    PROBABILITY_FLOOR,
    SEEDS,
    geometric_attention,
    own_position_attention,
    random_network,
)
from belief_readability.settings import NUMBER_OF_LAYERS, RESULTS_DIRECTORY
from belief_readability.training import load_model
from experiments.interleaving import (
    PER_POSITION_PROBE,
    SCHEDULES,
    SHARED_PROBE,
    Condition,
    ReadoutData,
    null_model_of,
    readout_grids,
    run_directory_of,
)

DEVICE = "cpu"
DIRECTORY = RESULTS_DIRECTORY / "geometric_null"

STRENGTHS = [0.0, 0.03, 0.05, 0.1, 0.5]
SCHEDULE_OF_STRENGTH = {0.0: "big-run", 0.03: "big-run-long", 0.05: "big-run-long", 0.1: "big-run-long",
                        0.5: "big-run-long"}

COVARIANCE = "covariance"
GEOMETRIC = "geometric"
OWN_POSITION = "no attention"

# The grids in Artemy's message, λ = 0.1.
HIS_TRAINED_GRID = np.array([[0.854, 0.815, 0.771], [0.765, 0.926, 0.705], [0.545, 0.510, 0.853]])
HIS_GEOMETRIC_GRID = np.array([[0.834, 0.689, 0.674], [0.560, 0.829, 0.678], [0.582, 0.557, 0.841]])


@dataclass(frozen=True)
class Readout:
    """A probe, the first input position that is read, and after how many of the model's blocks. E.g. from position 3:
    rounds 2-32, counted from 1."""
    probe: str
    first_position: int
    number_of_blocks: int = NUMBER_OF_LAYERS

    @property
    def name(self) -> str:
        name = f"{self.probe.replace(' ', '-')}-from-position-{self.first_position}"
        if self.number_of_blocks != NUMBER_OF_LAYERS:
            name += f"-after-block-{self.number_of_blocks}"
        return name


PAPER_READOUT = Readout(PER_POSITION_PROBE, 3)
FIRST_BLOCK_READOUT = Readout(PER_POSITION_PROBE, 3, number_of_blocks=1)
READOUTS = [Readout(probe, first_position) for probe in [PER_POSITION_PROBE, SHARED_PROBE]
            for first_position in [3, 6, 16]]


@dataclass(frozen=True)
class NullVariant:
    """One null model: its attention rule, the base of the geometric rule, the floor of the injected probabilities, and
    what is injected where."""
    rule: str
    base: float = 0.5
    probability_floor: float = PROBABILITY_FLOOR
    injects_probabilities: bool = False
    injects_before_first_block: bool = False

    @property
    def name(self) -> str:
        """E.g. "covariance", "geometric-base-0.25", "geometric-floor-1e-10", "geometric-probabilities-every-block"."""
        name = self.rule.replace(" ", "-")
        if self.base != 0.5:
            name += f"-base-{self.base:g}"
        if self.probability_floor != PROBABILITY_FLOOR:
            name += f"-floor-{self.probability_floor:.0e}"
        if self.injects_probabilities:
            name += "-probabilities"
        if self.injects_before_first_block:
            name += "-every-block"
        return name

    def attention(self, number_of_positions: int) -> np.ndarray | None:
        """alpha [key, query]; None for the covariance rule, which the null model computes itself."""
        if self.rule == GEOMETRIC:
            return geometric_attention(number_of_positions, self.base)
        if self.rule == OWN_POSITION:
            return own_position_attention(number_of_positions)
        return None


def condition_of(strength: float) -> Condition:
    return Condition(number_of_generators=3, strength=strength)


def result_path(readout: Readout, model_name: str, strength: float):
    return DIRECTORY / readout.name / f"{model_name}-lambda-{strength:g}.json"


def save_grids(readout: Readout, model_name: str, strength: float, grids: list[np.ndarray]) -> None:
    path = result_path(readout, model_name, strength)
    path.parent.mkdir(parents=True, exist_ok=True)
    mean = np.mean(grids, axis=0)
    path.write_text(json.dumps({"grids": [grid.tolist() for grid in grids], "mean": mean.tolist()}, indent=1))
    print(f"{readout.name}, {model_name}, λ = {strength:g}\n{mean.round(3)}", flush=True)


def mean_grid(readout: Readout, model_name: str, strength: float) -> np.ndarray:
    return np.array(json.loads(result_path(readout, model_name, strength).read_text())["mean"])


def read_trained_model(strength: float, readout: Readout) -> None:
    if result_path(readout, "trained", strength).exists():
        return
    condition = condition_of(strength)
    schedule_name = SCHEDULE_OF_STRENGTH[strength]
    snapshots = run_directory_of(schedule_name, condition) / "snapshots"
    model = load_model(condition.model_config, snapshots, SCHEDULES[schedule_name].steps, DEVICE)
    model.blocks = model.blocks[:readout.number_of_blocks]
    data = ReadoutData(condition, readout.first_position)
    grids = readout_grids(model, data, strength, [readout.probe], DEVICE)
    save_grids(readout, "trained", strength, [grids[readout.probe]])


def read_null_variant(variant: NullVariant, strength: float, readout: Readout) -> None:
    if result_path(readout, variant.name, strength).exists():
        return
    condition = condition_of(strength)
    attention = variant.attention(condition.sequence_length)
    null_model = null_model_of(condition, attention, variant.probability_floor, variant.injects_probabilities,
                               variant.injects_before_first_block)
    data = ReadoutData(condition, readout.first_position)
    predictions = null_model.predictions(data.inputs[strength])
    grids = []
    for seed in SEEDS:
        network = random_network(condition.model_config, seed, DEVICE)
        fixed = null_model.fixed_attention(network, seed, predictions, DEVICE)
        network.blocks = network.blocks[:readout.number_of_blocks]
        grids_of_probes = readout_grids(network, data, strength, [readout.probe], DEVICE, fixed)
        grids.append(grids_of_probes[readout.probe])
    save_grids(readout, variant.name, strength, grids)


def read_probability_variants(strength: float) -> None:
    for rule in [COVARIANCE, GEOMETRIC, OWN_POSITION]:
        for injects_before_first_block in [False, True]:
            variant = NullVariant(rule, injects_probabilities=True, injects_before_first_block=injects_before_first_block)
            read_null_variant(variant, strength, PAPER_READOUT)


def read_after_the_first_block(strength: float) -> None:
    read_trained_model(strength, FIRST_BLOCK_READOUT)
    for rule in [COVARIANCE, GEOMETRIC, OWN_POSITION]:
        variant = NullVariant(rule, injects_probabilities=True, injects_before_first_block=True)
        read_null_variant(variant, strength, FIRST_BLOCK_READOUT)


def calibrate() -> None:
    """Both models of his message with every readout, and the largest difference in a cell from his grid."""
    for readout in READOUTS:
        read_trained_model(0.1, readout)
        read_null_variant(NullVariant(GEOMETRIC), 0.1, readout)
    for model_name, his_grid in [("trained", HIS_TRAINED_GRID), ("geometric", HIS_GEOMETRIC_GRID)]:
        for readout in READOUTS:
            difference = mean_grid(readout, model_name, 0.1) - his_grid
            print(f"{model_name:10s} {readout.name:32s} largest difference {np.abs(difference).max():.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["calibrate", "grids", "floors", "bases", "probabilities", "first-block"])
    command = parser.parse_args().command
    if command == "calibrate":
        calibrate()
    elif command == "grids":
        for strength in STRENGTHS:
            read_trained_model(strength, PAPER_READOUT)
            for rule in [COVARIANCE, GEOMETRIC, OWN_POSITION]:
                read_null_variant(NullVariant(rule), strength, PAPER_READOUT)
    elif command == "floors":
        for probability_floor in [1e-6, 1e-10, 1e-14]:
            read_null_variant(NullVariant(GEOMETRIC, probability_floor=probability_floor), 0.0, PAPER_READOUT)
    elif command == "first-block":
        for strength in STRENGTHS:
            read_after_the_first_block(strength)
    elif command == "probabilities":
        for strength in STRENGTHS:
            read_probability_variants(strength)
    else:
        for strength in [0.0, 0.1]:
            for base in [0.25, 0.75]:
                read_null_variant(NullVariant(GEOMETRIC, base=base), strength, PAPER_READOUT)


if __name__ == "__main__":
    main()
