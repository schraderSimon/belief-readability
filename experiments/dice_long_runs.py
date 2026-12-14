"""The readouts of the 300k-step dice runs (seed 1, no early stopping), with 16000 readout sequences.

With many dice the held-out R² of the belief probes depends on the number of readout sequences
(experiments/dice_readout_size.py), so these runs are read with 16000 sequences (12800 to fit, 3200 to test) instead of
the 2000 of experiments/dice.py. Everything else is as there: final-layer residual stream, input positions 8-63,
samples at which one die has a belief above 0.99 left out, the same four probes and the same count of directions.

    over-training <model>   every saved model of the run: excess loss and share of the gain (from the run's own
                            evaluations), the four belief R², the R² of the affine probe on its fitting sequences,
                            and the directions that hold 95% of the variance
    unseen-dice <model>     the trained model, the untrained model (step 0) and the six face counts, read with the
                            affine probe on training-dice sequences and on sequences rolled with dice outside the pool
                            (A, B, C of experiments/unseen_dice.py), and the next-roll loss on the unseen-dice sequences

    uv run python -m experiments.dice_long_runs over-training K-100-width-512
    uv run python -m experiments.dice_long_runs unseen-dice K-100-width-512

Writes results/dice_long_runs/over_training/<model>-seed-1.json, unseen_dice/<model>-seed-1.json and
losses/<model>-seed-1.json. With --sequences 2000 the sequences are those of experiments/dice.py and
experiments/unseen_dice.py, the results reproduce theirs, and the files get "-2000-sequences" in their names.

The beliefs of 16000 sequences over 5000 dice take 35 GB, so nothing is held for all sequences at once. A probe is
fitted from sums over batches of the fitting sequences (FittingSums) and scored by a second pass over the test
sequences. The sums and the beliefs are in float64, on the GPU if there is one.
"""

import argparse
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from einops import einsum, reduce

from belief_readability.probes import (
    CONSTANT_BELIEF_TOLERANCE,
    RIDGE_PENALTY,
    VARIANCE_SHARE,
    activations,
    split_sequences,
)
from belief_readability.processes.dice import (
    FACES,
    INFINITELY_MANY,
    counts_seen,
    dice_pool,
    exact_next_roll,
    model_inputs,
    sample_rolls,
)
from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import choose_device, excess_losses_of, load_model, saved_steps
from belief_readability.transformer import Transformer
from experiments.dice import (
    LARGEST_BELIEF_READ,
    READOUT_POSITIONS,
    READOUT_SEQUENCES,
    Condition,
    condition_named,
    infinite_dice_rule_excess_loss,
)
from experiments.dice_readout_size import MANY_READOUT_SEQUENCES, readout_rolls
from experiments.unseen_dice import (
    BAYES_OVER_THE_DICE,
    COUNTS_ONLY,
    FIT_AND_TEST_ON_TRAINING_DICE,
    FIT_AND_TEST_ON_UNSEEN_DICE,
    FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE,
    INFINITE_DICE_RULE,
    MODEL,
    TRAINED,
    TRAINING_DICE,
    UNSEEN_DICE,
    UNSEEN_DICE_READOUT_SEED,
    UNTRAINED,
    loss_at_readout_positions,
)

DIRECTORY = RESULTS_DIRECTORY / "dice_long_runs"
LONG_RUN_STEPS = 300_000
LONG_RUN_SEED = 1
SEQUENCES_PER_BATCH = 250  # their beliefs over 5000 dice take 0.6 GB
SEQUENCES_PER_FORWARD_PASS = 500

AFFINE = "belief R²"
AFFINE_PER_POSITION = "belief R², per position"
LOG_BELIEF = "belief R², log belief"
LOG_BELIEF_PER_POSITION = "belief R², log belief, per position"
AFFINE_ON_FITTING_SEQUENCES = "belief R², fitting sequences"
FITTING_SEQUENCES_OF_TRAINING_DICE = "fitting sequences of training dice"
FITTING_SEQUENCES_OF_UNSEEN_DICE = "fitting sequences of unseen dice"

BELIEF = "belief"
CENTRED_LOG_BELIEF = "log belief minus its mean over the dice"


@dataclass
class Batch:
    """Some readout sequences and what the probes need of them, on the device of the sums. belief,
    centred_log_belief and is_kept are None for K = ∞."""
    inputs: np.ndarray  # [sequence, input position]
    counts: torch.Tensor  # [sequence, readout position, face]
    belief: torch.Tensor | None  # [sequence, readout position, die]
    centred_log_belief: torch.Tensor | None  # [sequence, readout position, die]
    is_kept: torch.Tensor | None  # [sequence, readout position]: 1.0 where no die has a belief above 0.99, else 0.0


# The features [sequence, readout position, feature] of a batch, in float64 on the device of the sums.
FeaturesOf = Callable[[Batch], torch.Tensor]


def batches_of(rolls: np.ndarray, sequences: np.ndarray, number_of_dice: int | None, device: str) -> Iterator[Batch]:
    """The given sequences of rolls [sequence, roll], SEQUENCES_PER_BATCH at a time. The belief over the K dice is
    that of processes.dice.log_beliefs, computed on the device."""
    log_dice = None
    if number_of_dice is not INFINITELY_MANY:
        log_dice = torch.as_tensor(np.log(dice_pool()[:number_of_dice]), device=device)  # [die, face]
    for start in range(0, len(sequences), SEQUENCES_PER_BATCH):
        rolls_of_batch = rolls[sequences[start: start + SEQUENCES_PER_BATCH]]
        counts = torch.as_tensor(counts_seen(rolls_of_batch)[:, READOUT_POSITIONS], device=device)
        batch = Batch(inputs=model_inputs(rolls_of_batch), counts=counts, belief=None, centred_log_belief=None,
                      is_kept=None)
        if log_dice is not None:
            unnormalised = einsum(counts, log_dice, "sequence position face, die face -> sequence position die")
            log_belief = unnormalised - torch.logsumexp(unnormalised, dim=-1, keepdim=True)
            batch.belief = torch.exp(log_belief)
            batch.centred_log_belief = log_belief - log_belief.mean(dim=-1, keepdim=True)
            largest_belief = reduce(batch.belief, "sequence position die -> sequence position", "max")
            batch.is_kept = (largest_belief <= LARGEST_BELIEF_READ).to(torch.float64)
        yield batch


def features_of_model(model: Transformer, model_device: str, sums_device: str) -> FeaturesOf:
    def features_of(batch: Batch) -> torch.Tensor:
        residual_stream = activations(model, batch.inputs, READOUT_POSITIONS, model_device)
        return torch.as_tensor(residual_stream, device=sums_device)
    return features_of


def counts_as_features(batch: Batch) -> torch.Tensor:
    return batch.counts


class FittingSums:
    """Sums over the kept samples of the fitting sequences, separately for every readout position, from which the
    least-squares maps onto each target are fitted without holding the samples. With x the features of a sample and
    y a target of it, a position has: its number of samples, Σ x, Σ x xᵀ, and for every target Σ y and Σ x yᵀ.
    The sums over all positions together give the map that is shared by the positions.

    E.g. one position with the samples x = (1, 2), y = (0.25, 0.75) and x = (3, 4), y = (0.5, 0.5): 2 samples,
    Σ x = (4, 6), Σ x xᵀ = [[10, 14], [14, 20]], Σ y = (0.75, 1.25), Σ x yᵀ = [[1.75, 2.25], [2.5, 3.5]]."""

    def __init__(self, number_of_features: int, number_of_states: int, targets: list[str], device: str):
        number_of_positions = len(READOUT_POSITIONS)

        def zeros(*shape: int) -> torch.Tensor:
            return torch.zeros(shape, dtype=torch.float64, device=device)

        self.number_of_samples = zeros(number_of_positions)
        self.sum_of_features = zeros(number_of_positions, number_of_features)
        self.features_times_features = zeros(number_of_positions, number_of_features, number_of_features)
        self.sum_of_targets = {target: zeros(number_of_positions, number_of_states) for target in targets}
        self.features_times_targets = {target: zeros(number_of_positions, number_of_features, number_of_states)
                                       for target in targets}

    def add(self, features: torch.Tensor, is_kept: torch.Tensor, targets: dict[str, torch.Tensor]) -> None:
        """features [sequence, position, feature], is_kept [sequence, position], each target [sequence, position,
        state]. A sample that is not kept has is_kept 0 and adds nothing."""
        kept_features = einsum(features, is_kept,
                               "sequence position feature, sequence position -> sequence position feature")
        self.number_of_samples += reduce(is_kept, "sequence position -> position", "sum")
        self.sum_of_features += reduce(kept_features, "sequence position feature -> position feature", "sum")
        self.features_times_features += einsum(
            kept_features, features, "sequence position feature, sequence position other -> position feature other")
        for name in self.sum_of_targets:
            target = targets[name]
            self.sum_of_targets[name] += einsum(
                is_kept, target, "sequence position, sequence position state -> position state")
            self.features_times_targets[name] += einsum(
                kept_features, target, "sequence position feature, sequence position state -> position feature state")


@dataclass
class AffineMaps:
    """Least-squares maps target ≈ target_mean + (features - feature_mean) @ weights, one for every group of
    positions: one group that holds all positions (the shared map), or one group per position."""
    feature_mean: torch.Tensor  # [group, feature]
    target_mean: torch.Tensor  # [group, state]
    weights: torch.Tensor  # [group, feature, state]
    is_fitted: torch.Tensor  # [group]: False where the group had fewer than 2 samples; its samples are not scored

    def predictions(self, features: torch.Tensor) -> torch.Tensor:
        """features [sequence, position, feature] -> [sequence, position, state]. A single group is used for all
        positions; otherwise every position has the weights of its own group."""
        centred_features = features - self.feature_mean
        if len(self.weights) == 1:
            weighted = einsum(centred_features, self.weights[0],
                              "sequence position feature, feature state -> sequence position state")
        else:
            weighted = einsum(centred_features, self.weights,
                              "sequence position feature, position feature state -> sequence position state")
        return self.target_mean + weighted


def affine_maps(number_of_samples: torch.Tensor, sum_of_features: torch.Tensor, features_times_features: torch.Tensor,
                sum_of_targets: torch.Tensor, features_times_targets: torch.Tensor) -> AffineMaps:
    """The maps that probes.fit_affine_map fits on the samples of every group, from the groups' sums (each argument
    has the group as its first axis). The sums of products are of the features as they are; those of the centred
    features follow from Σ (x - mean)(x - mean)ᵀ = Σ x xᵀ - n mean meanᵀ and Σ (x - mean) yᵀ = Σ x yᵀ - mean (Σ y)ᵀ.
    E.g. one group with the samples (x, y) = (0, 1), (1, 3), (2, 5) -> feature mean 1, target mean 3, weight 2."""
    is_fitted = number_of_samples >= 2
    samples = torch.clamp(number_of_samples, min=1)
    feature_mean = sum_of_features / samples[:, None]
    target_mean = sum_of_targets / samples[:, None]
    square_of_feature_mean = einsum(feature_mean, feature_mean, "group feature, group other -> group feature other")
    gram = features_times_features - samples[:, None, None] * square_of_feature_mean
    number_of_features = gram.shape[-1]
    trace = torch.diagonal(gram, dim1=-2, dim2=-1).sum(dim=-1)  # [group]
    penalty = RIDGE_PENALTY * trace / number_of_features
    identity = torch.eye(number_of_features, dtype=gram.dtype, device=gram.device)
    penalised_gram = gram + penalty[:, None, None] * identity
    penalised_gram[~is_fitted] = identity  # any matrix that can be solved: these groups' maps are not used
    feature_mean_times_targets = einsum(feature_mean, sum_of_targets,
                                        "group feature, group state -> group feature state")
    centred_features_times_targets = features_times_targets - feature_mean_times_targets
    weights = torch.linalg.solve(penalised_gram, centred_features_times_targets)
    return AffineMaps(feature_mean, target_mean, weights, is_fitted)


def shared_maps(sums: FittingSums, target: str) -> AffineMaps:
    """One map for all positions: the sums of the positions are added up to a single group."""
    def over_positions(sums_of_positions: torch.Tensor) -> torch.Tensor:
        return sums_of_positions.sum(dim=0, keepdim=True)

    return affine_maps(over_positions(sums.number_of_samples), over_positions(sums.sum_of_features),
                       over_positions(sums.features_times_features), over_positions(sums.sum_of_targets[target]),
                       over_positions(sums.features_times_targets[target]))


def maps_per_position(sums: FittingSums, target: str) -> AffineMaps:
    return affine_maps(sums.number_of_samples, sums.sum_of_features, sums.features_times_features,
                       sums.sum_of_targets[target], sums.features_times_targets[target])


@dataclass
class Probe:
    """A fitted probe: its maps, and whether they predict the log belief (a softmax then gives the belief)."""
    maps: AffineMaps
    through_log_belief: bool

    def predicted_belief(self, features: torch.Tensor) -> torch.Tensor:
        predictions = self.maps.predictions(features)
        if self.through_log_belief:
            return torch.softmax(predictions, dim=-1)
        return predictions


def fitted_probes(sums: FittingSums) -> dict[str, Probe]:
    """The probes that the targets of the sums allow: the two affine probes, and with the log belief the other two."""
    probes = {
        AFFINE: Probe(shared_maps(sums, BELIEF), through_log_belief=False),
        AFFINE_PER_POSITION: Probe(maps_per_position(sums, BELIEF), through_log_belief=False),
    }
    if CENTRED_LOG_BELIEF in sums.sum_of_targets:
        probes[LOG_BELIEF] = Probe(shared_maps(sums, CENTRED_LOG_BELIEF), through_log_belief=True)
        probes[LOG_BELIEF_PER_POSITION] = Probe(maps_per_position(sums, CENTRED_LOG_BELIEF), through_log_belief=True)
    return probes


class DirectionSums:
    """Sums over all samples (kept or not) from which probes.directions_used follows: Σ x at every position and
    Σ x xᵀ over all positions."""

    def __init__(self, number_of_features: int, device: str):
        self.number_of_sequences = 0
        self.sum_of_features = torch.zeros((len(READOUT_POSITIONS), number_of_features), dtype=torch.float64,
                                           device=device)
        self.features_times_features = torch.zeros((number_of_features, number_of_features), dtype=torch.float64,
                                                   device=device)

    def add(self, features: torch.Tensor) -> None:
        self.number_of_sequences += len(features)
        self.sum_of_features += reduce(features, "sequence position feature -> position feature", "sum")
        self.features_times_features += einsum(
            features, features, "sequence position feature, sequence position other -> feature other")

    def directions_used(self) -> int:
        """How many principal components hold 95% of the variance, after the mean at every position is removed:
        Σ (x - mean of its position)(x - that mean)ᵀ = Σ x xᵀ - Σ over positions of (Σ x)(Σ x)ᵀ / sequences."""
        squares_of_sums = einsum(self.sum_of_features, self.sum_of_features,
                                 "position feature, position other -> feature other")
        centred_products = self.features_times_features - squares_of_sums / self.number_of_sequences
        eigenvalues = torch.linalg.eigvalsh(centred_products).cpu().numpy()
        largest_first = np.sort(eigenvalues)[::-1]
        cumulative_share = np.cumsum(largest_first) / largest_first.sum()
        return int(np.searchsorted(cumulative_share, VARIANCE_SHARE) + 1)


def sums_of_fitting_sequences(features_of: FeaturesOf, rolls: np.ndarray, fitting_sequences: np.ndarray,
                              number_of_dice: int, targets: list[str], device: str,
                              direction_sums: DirectionSums | None = None) -> tuple[FittingSums, float, float]:
    """(the sums, the sum of the squared beliefs of the kept samples, the number of kept samples)."""
    sums = None
    sum_of_squared_beliefs = 0.0
    for batch in batches_of(rolls, fitting_sequences, number_of_dice, device):
        features = features_of(batch)
        if sums is None:
            sums = FittingSums(features.shape[-1], number_of_dice, targets, device)
        sums.add(features, batch.is_kept, {BELIEF: batch.belief, CENTRED_LOG_BELIEF: batch.centred_log_belief})
        squared_beliefs = einsum(batch.belief, batch.belief,
                                 "sequence position die, sequence position die -> sequence position")
        sum_of_squared_beliefs += float((squared_beliefs * batch.is_kept).sum())
        if direction_sums is not None:
            direction_sums.add(features)
    return sums, sum_of_squared_beliefs, float(sums.number_of_samples.sum())


def r_squared(squared_errors: torch.Tensor, number_of_samples: torch.Tensor, sum_of_beliefs: torch.Tensor,
              sum_of_squared_beliefs: torch.Tensor, positions_scored: torch.Tensor) -> float | None:
    """probes.held_out_r_squared from sums at every position: squared_errors [position] (summed over samples and
    dice), number_of_samples [position], sum_of_beliefs [position, die], sum_of_squared_beliefs [position];
    positions_scored [position] says which positions count. None when the beliefs do not vary."""
    samples = float(number_of_samples[positions_scored].sum())
    if samples == 0:
        return None
    sum_of_beliefs_scored = sum_of_beliefs[positions_scored].sum(dim=0)  # [die]
    squared_sum = float(sum_of_beliefs_scored @ sum_of_beliefs_scored)
    total_sum_of_squares = float(sum_of_squared_beliefs[positions_scored].sum()) - squared_sum / samples
    number_of_values = samples * len(sum_of_beliefs_scored)
    root_mean_square_deviation = np.sqrt(max(total_sum_of_squares, 0.0) / number_of_values)
    if root_mean_square_deviation < CONSTANT_BELIEF_TOLERANCE:
        return None
    return 1 - float(squared_errors[positions_scored].sum()) / total_sum_of_squares


def held_out_r_squared_of_probes(probes: dict[str, Probe], features_of: FeaturesOf, rolls: np.ndarray,
                                 test_sequences: np.ndarray, number_of_dice: int, device: str,
                                 direction_sums: DirectionSums | None = None) -> dict[str, float | None]:
    """{probe: R² on the kept samples of the test sequences}, over all positions together. A probe with a map per
    position leaves out the positions whose map could not be fitted, as probes.least_squares_predictions does."""
    number_of_positions = len(READOUT_POSITIONS)
    number_of_samples = torch.zeros(number_of_positions, dtype=torch.float64, device=device)
    sum_of_beliefs = torch.zeros((number_of_positions, number_of_dice), dtype=torch.float64, device=device)
    sum_of_squared_beliefs = torch.zeros(number_of_positions, dtype=torch.float64, device=device)
    squared_errors = {name: torch.zeros(number_of_positions, dtype=torch.float64, device=device) for name in probes}
    for batch in batches_of(rolls, test_sequences, number_of_dice, device):
        features = features_of(batch)
        if direction_sums is not None:
            direction_sums.add(features)
        number_of_samples += reduce(batch.is_kept, "sequence position -> position", "sum")
        sum_of_beliefs += einsum(batch.is_kept, batch.belief,
                                 "sequence position, sequence position die -> position die")
        sum_of_squared_beliefs += einsum(batch.is_kept, batch.belief, batch.belief,
                                         "sequence position, sequence position die, sequence position die -> position")
        for name, probe in probes.items():
            errors = batch.belief - probe.predicted_belief(features)
            squared_errors[name] += einsum(
                batch.is_kept, errors, errors,
                "sequence position, sequence position die, sequence position die -> position")
    scores = {}
    for name, probe in probes.items():
        every_position = torch.ones(number_of_positions, dtype=torch.bool, device=device)
        is_fitted = probe.maps.is_fitted
        positions_scored = every_position if len(is_fitted) == 1 else is_fitted
        scores[name] = r_squared(squared_errors[name], number_of_samples, sum_of_beliefs, sum_of_squared_beliefs,
                                 positions_scored)
    return scores


def r_squared_on_fitting_sequences(probe: Probe, sums: FittingSums, sum_of_squared_beliefs: float) -> float | None:
    """The R² of the shared affine probe on the samples it was fitted on, from their sums (the map is linear, so the
    squared errors follow from the sums: experiments/dice_readout_size.r_squared_from_sums)."""
    from experiments.dice_readout_size import ProbeSums, r_squared_from_sums

    def over_positions(sums_of_positions: torch.Tensor) -> np.ndarray:
        return sums_of_positions.sum(dim=0).cpu().numpy()

    pooled = ProbeSums(
        number_of_samples=float(sums.number_of_samples.sum()),
        sum_of_features=over_positions(sums.sum_of_features),
        sum_of_beliefs=over_positions(sums.sum_of_targets[BELIEF]),
        sum_of_squared_beliefs=sum_of_squared_beliefs,
        features_times_features=over_positions(sums.features_times_features),
        features_times_beliefs=over_positions(sums.features_times_targets[BELIEF]),
    )
    maps = probe.maps
    affine_map = (maps.feature_mean[0].cpu().numpy(), maps.target_mean[0].cpu().numpy(), maps.weights[0].cpu().numpy())
    return r_squared_from_sums(affine_map, pooled)


def sums_device_of(model_device: str) -> str:
    """Where the float64 sums are kept: on the GPU if it is an NVIDIA one (Apple's does not have float64)."""
    return "cuda" if model_device == "cuda" else "cpu"


def long_run(name: str) -> Condition:
    """E.g. "K-100-width-512" -> that model trained for 300k steps with seed 1."""
    return replace(condition_named(name), fixed_steps=LONG_RUN_STEPS, seed=LONG_RUN_SEED)


def unseen_dice_rolls(number_of_sequences: int) -> np.ndarray:
    """rolls [sequence, roll], each sequence rolled with a die of its own that is not in the pool. 2000 sequences:
    those of experiments/unseen_dice.py."""
    return sample_rolls(INFINITELY_MANY, number_of_sequences, UNSEEN_DICE_READOUT_SEED)


def file_name(condition: Condition, number_of_sequences: int) -> str:
    size_part = "" if number_of_sequences == MANY_READOUT_SEQUENCES else f"-{number_of_sequences}-sequences"
    return f"{condition.name}-seed-{condition.seed}{size_part}.json"


def scores_on_training_dice(features_of: FeaturesOf, number_of_dice: int | None, rolls: np.ndarray,
                            device: str) -> dict[str, float | int | None]:
    """The four belief R², the affine probe's R² on its fitting sequences, and the directions, of one model."""
    fitting_sequences, test_sequences = split_sequences(len(rolls))
    every_sequence = np.arange(len(rolls))
    if number_of_dice is INFINITELY_MANY:
        direction_sums = None
        for batch in batches_of(rolls, every_sequence, number_of_dice, device):
            features = features_of(batch)
            if direction_sums is None:
                direction_sums = DirectionSums(features.shape[-1], device)
            direction_sums.add(features)
        scores = {name: None for name in [AFFINE, AFFINE_PER_POSITION, LOG_BELIEF, LOG_BELIEF_PER_POSITION,
                                          AFFINE_ON_FITTING_SEQUENCES]}
        return {**scores, "directions": direction_sums.directions_used()}
    first_batch = next(batches_of(rolls, every_sequence[:1], number_of_dice, device))
    direction_sums = DirectionSums(features_of(first_batch).shape[-1], device)
    sums, sum_of_squared_beliefs, _ = sums_of_fitting_sequences(
        features_of, rolls, fitting_sequences, number_of_dice, [BELIEF, CENTRED_LOG_BELIEF], device, direction_sums)
    probes = fitted_probes(sums)
    on_fitting_sequences = r_squared_on_fitting_sequences(probes[AFFINE], sums, sum_of_squared_beliefs)
    del sums
    scores = held_out_r_squared_of_probes(probes, features_of, rolls, test_sequences, number_of_dice, device,
                                          direction_sums)
    return {**scores, AFFINE_ON_FITTING_SEQUENCES: on_fitting_sequences, "directions": direction_sums.directions_used()}


@torch.no_grad()
def read_over_training(condition: Condition, number_of_sequences: int) -> None:
    """Every saved model of a run, in float32 from the checkpoints where there is one, otherwise from the snapshots.
    The file is written again after every model, and models that are already in it are skipped."""
    model_device = choose_device()
    device = sums_device_of(model_device)
    path = DIRECTORY / "over_training" / file_name(condition, number_of_sequences)
    path.parent.mkdir(parents=True, exist_ok=True)
    rule_excess_loss = infinite_dice_rule_excess_loss(condition.number_of_dice)
    results = {"infinite-dice rule's excess loss": rule_excess_loss, "readout sequences": number_of_sequences,
               "models": []}
    if path.exists():
        results = json.loads(path.read_text())
    steps_read = [row["step"] for row in results["models"]]
    checkpoints = condition.run_directory / "checkpoints"
    snapshots = condition.run_directory / "snapshots"
    checkpoint_steps = saved_steps(checkpoints)
    all_steps = sorted({*checkpoint_steps, *saved_steps(snapshots)})
    excess_losses = excess_losses_of(condition.run_directory)
    rolls = readout_rolls(condition.number_of_dice, number_of_sequences)
    for step in all_steps:
        if step in steps_read:
            continue
        saved_models = checkpoints if step in checkpoint_steps else snapshots
        model = load_model(condition.model_config, saved_models, step, model_device)
        row = {"step": step, "excess loss": None, "share of the gain": None}
        if step in excess_losses:
            row["excess loss"] = excess_losses[step]
            row["share of the gain"] = 1 - excess_losses[step] / rule_excess_loss
        features_of = features_of_model(model, model_device, device)
        row.update(scores_on_training_dice(features_of, condition.number_of_dice, rolls, device))
        results["models"].append(row)
        path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"{condition.name}, seed {condition.seed}: {row}", flush=True)


def affine_probe_on_both_kinds_of_dice(features_of: FeaturesOf, number_of_dice: int, training_dice_rolls: np.ndarray,
                                       unseen_rolls: np.ndarray, device: str) -> dict[str, float | None]:
    """A, B and C of experiments/unseen_dice.py for one reader, and the R² of the two maps on their fitting
    sequences."""
    scores = {}
    maps_of_training_dice = None
    held_out_names = {TRAINING_DICE: FIT_AND_TEST_ON_TRAINING_DICE, UNSEEN_DICE: FIT_AND_TEST_ON_UNSEEN_DICE}
    fitting_names = {TRAINING_DICE: FITTING_SEQUENCES_OF_TRAINING_DICE, UNSEEN_DICE: FITTING_SEQUENCES_OF_UNSEEN_DICE}
    for kind_of_dice, rolls in [(TRAINING_DICE, training_dice_rolls), (UNSEEN_DICE, unseen_rolls)]:
        fitting_sequences, test_sequences = split_sequences(len(rolls))
        sums, sum_of_squared_beliefs, _ = sums_of_fitting_sequences(features_of, rolls, fitting_sequences,
                                                                    number_of_dice, [BELIEF], device)
        probe = Probe(shared_maps(sums, BELIEF), through_log_belief=False)
        scores[fitting_names[kind_of_dice]] = r_squared_on_fitting_sequences(probe, sums, sum_of_squared_beliefs)
        del sums
        probes = {held_out_names[kind_of_dice]: probe}
        if kind_of_dice == TRAINING_DICE:
            maps_of_training_dice = probe
        else:
            probes[FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE] = maps_of_training_dice
        scores.update(held_out_r_squared_of_probes(probes, features_of, rolls, test_sequences, number_of_dice, device))
    return scores


def fraction_dropped(rolls: np.ndarray, number_of_dice: int, device: str) -> float:
    """The share of the samples [sequence, position] at which one die has a belief above 0.99."""
    number_of_kept_samples = 0.0
    for batch in batches_of(rolls, np.arange(len(rolls)), number_of_dice, device):
        number_of_kept_samples += float(batch.is_kept.sum())
    return 1 - number_of_kept_samples / (len(rolls) * len(READOUT_POSITIONS))


@torch.no_grad()
def model_log_predictions(model: Transformer, rolls: np.ndarray, device: str) -> np.ndarray:
    """The model's log probabilities of the six faces [sequence, position, face], out of its whole vocabulary."""
    inputs = model_inputs(rolls)
    log_probabilities_of_passes = []
    for start in range(0, len(inputs), SEQUENCES_PER_FORWARD_PASS):
        logits = model(torch.as_tensor(inputs[start: start + SEQUENCES_PER_FORWARD_PASS], device=device))
        log_probabilities = torch.log_softmax(logits.cpu().double(), dim=-1).numpy()
        log_probabilities_of_passes.append(log_probabilities[:, :, :FACES])
    return np.concatenate(log_probabilities_of_passes)


@torch.no_grad()
def read_unseen_dice(condition: Condition, number_of_sequences: int) -> None:
    """The trained model, the untrained model and the counts on both kinds of dice; the next-roll losses."""
    model_device = choose_device()
    device = sums_device_of(model_device)
    number_of_dice = condition.number_of_dice
    checkpoints = condition.run_directory / "checkpoints"
    trained_model = load_model(condition.model_config, checkpoints, LONG_RUN_STEPS, model_device)
    untrained_model = load_model(condition.model_config, checkpoints, 0, model_device)
    training_dice_rolls = readout_rolls(number_of_dice, number_of_sequences)
    unseen_rolls = unseen_dice_rolls(number_of_sequences)

    losses_path = DIRECTORY / "losses" / file_name(condition, number_of_sequences)
    losses_path.parent.mkdir(parents=True, exist_ok=True)
    log_predictions = {
        MODEL: model_log_predictions(trained_model, unseen_rolls, model_device),
        BAYES_OVER_THE_DICE: np.log(exact_next_roll(unseen_rolls, number_of_dice)),
        INFINITE_DICE_RULE: np.log(exact_next_roll(unseen_rolls, INFINITELY_MANY)),
    }
    losses = {prediction: loss_at_readout_positions(unseen_rolls, log_prediction)
              for prediction, log_prediction in log_predictions.items()}
    losses_path.write_text(json.dumps(
        {"number of dice": number_of_dice, "readout sequences": number_of_sequences,
         "input positions": READOUT_POSITIONS.tolist(), "next-roll loss": losses}, indent=1, ensure_ascii=False))

    features_of_readers = {
        TRAINED: features_of_model(trained_model, model_device, device),
        UNTRAINED: features_of_model(untrained_model, model_device, device),
        COUNTS_ONLY: counts_as_features,
    }
    readouts = {
        "number of dice": number_of_dice,
        "readout sequences": number_of_sequences,
        "fraction dropped": {TRAINING_DICE: fraction_dropped(training_dice_rolls, number_of_dice, device),
                             UNSEEN_DICE: fraction_dropped(unseen_rolls, number_of_dice, device)},
        "belief R²": {},
    }
    for reader, features_of in features_of_readers.items():
        readouts["belief R²"][reader] = affine_probe_on_both_kinds_of_dice(features_of, number_of_dice,
                                                                           training_dice_rolls, unseen_rolls, device)
    path = DIRECTORY / "unseen_dice" / file_name(condition, number_of_sequences)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(readouts, indent=1, ensure_ascii=False))
    print(f"{path.stem}: {readouts}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["over-training", "unseen-dice"])
    parser.add_argument("model", help='e.g. "K-100-width-512" or "continuous"')
    parser.add_argument("--sequences", type=int, default=MANY_READOUT_SEQUENCES,
                        help=f"readout sequences (default {MANY_READOUT_SEQUENCES}; {READOUT_SEQUENCES}: those of the "
                             "readouts with 2000 sequences)")
    arguments = parser.parse_args()
    condition = long_run(arguments.model)
    if arguments.command == "over-training":
        read_over_training(condition, arguments.sequences)
    elif condition.number_of_dice is INFINITELY_MANY:
        parser.error("the unseen-dice readout needs a finite number of dice")
    else:
        read_unseen_dice(condition, arguments.sequences)


if __name__ == "__main__":
    main()
