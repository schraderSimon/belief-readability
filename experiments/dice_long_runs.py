"""The readouts of the 300k-step dice runs (seed 1, no early stopping), with 64000 readout sequences by default.

With many dice the held-out R² of the belief probes depends on the number of readout sequences
(experiments/dice_readout_size.py), so these runs are read with 64000 sequences (51200 to fit, 12800 to test) instead of
the 2000 of experiments/dice.py. Every K is scored on the same positions: all input positions 8-63. The earlier
readouts left out the positions at which one die has a belief above 0.99, which are many for small K and few for large
K; --leave-out-certain-positions brings that rule back. Everything else is as in experiments/dice.py: final-layer
residual stream, the same four probes and the same count of directions.

    over-training <model>   every saved model of the run: excess loss and share of the gain (from the run's own
                            evaluations), the four belief R², the R² of the affine probe on its fitting sequences,
                            and the directions that hold 95% of the variance. With --checkpoints-only only steps 0
                            and 300,000
    unseen-dice <model>     the trained model, the untrained model (step 0) and the six face counts, read with the
                            affine probe on training-dice sequences and on sequences rolled with dice outside the pool
                            (A, B, C of experiments/unseen_dice.py), the directions of the two models on the
                            unseen-dice sequences, and the next-roll loss on them. For K = ∞ only the directions.
    null-model [K ...]      the null model (covariance rule, 5 random networks of width 128): A, B, C and the
                            directions on both kinds of sequences; default K = 4, 10, 100, 1000, 5000
    exact-log-belief        the directions of the exact log belief minus its mean over the dice, for every K, on
                            both kinds of sequences
    table                   the numbers of all the files that are there
    compare                 the belief R² with the 0.99 rule and with all positions, side by side

    uv run python -m experiments.dice_long_runs over-training K-100-width-512
    uv run python -m experiments.dice_long_runs unseen-dice K-100-width-512
    uv run python -m experiments.dice_long_runs null-model
    uv run python -m experiments.dice_long_runs exact-log-belief
    uv run python -m experiments.dice_long_runs table

The dice figure shows the unseen-dice numbers only: B, and the directions on the unseen-dice sequences, which are the
same sequences for every K. The belief is always the one over the K training dice.

The models: K = 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000 and K = ∞ ("continuous"), each at widths 128, 256
and 512. Every file name ends with the number of readout sequences and the positions: writes
results/dice_long_runs/over_training/<model>-seed-1-64000-sequences-all-positions.json, unseen_dice/<the same>,
losses/<the same>, null_model/K-<K>-<the same ending>.json, exact_log_belief-<...>.json, table-<...>.md and
comparison-of-positions.md. With the 0.99 rule the names end with "-64000-sequences".

--sequences <number> before the command reads with another number of sequences. With --sequences 2000 and
--leave-out-certain-positions the sequences and the rule are those of experiments/dice.py and
experiments/unseen_dice.py, and the results reproduce theirs.

The beliefs of 64000 sequences over 5000 dice take 140 GB, so nothing is held for all sequences at once. A probe is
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

from belief_readability.null_model.null_model import SEEDS, NullModel, random_network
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
    rolls_of_inputs,
    sample_rolls,
)
from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import choose_device, excess_losses_of, load_model, saved_steps
from belief_readability.transformer import Transformer
from experiments.dice import (
    LARGEST_BELIEF_READ,
    READOUT_POSITIONS,
    READOUT_SEQUENCES,
    WIDTHS,
    Condition,
    condition_named,
    infinite_dice_rule_excess_loss,
    null_model_of,
)
from experiments.dice_readout_size import NULL_MODEL_DICE_COUNTS_READ, readout_rolls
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
READOUT_SEQUENCES_BY_DEFAULT = 64_000
DICE_COUNTS = [2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]  # and INFINITELY_MANY
SEQUENCES_PER_BATCH = 250  # their beliefs over 5000 dice take 0.6 GB
SEQUENCES_PER_FORWARD_PASS = 500

AFFINE = "belief R²"
AFFINE_PER_POSITION = "belief R², per position"
LOG_BELIEF = "belief R², log belief"
LOG_BELIEF_PER_POSITION = "belief R², log belief, per position"
AFFINE_ON_FITTING_SEQUENCES = "belief R², fitting sequences"
FITTING_SEQUENCES_OF_TRAINING_DICE = "fitting sequences of training dice"
FITTING_SEQUENCES_OF_UNSEEN_DICE = "fitting sequences of unseen dice"
DIRECTIONS = "directions"
DIRECTIONS_ON_UNSEEN_DICE = "directions on unseen dice"
NULL_MODEL = "null model"
NOTABLE_CHANGE = 0.01  # of a belief R², marked in the comparison of the two choices of positions

BELIEF = "belief"
CENTRED_LOG_BELIEF = "log belief minus its mean over the dice"


@dataclass(frozen=True)
class ReadoutSettings:
    """How many readout sequences, and which positions the belief probes use. largest_belief_read: None for all readout
    positions, the same for every K; 0.99 for the earlier rule, which left out the positions at which one die has a
    larger belief than that. The rule concerns the belief R² only: the directions always use all positions."""
    number_of_sequences: int = READOUT_SEQUENCES_BY_DEFAULT
    largest_belief_read: float | None = None

    @property
    def file_name_part(self) -> str:
        """E.g. "-64000-sequences-all-positions"; with the 0.99 rule "-64000-sequences", as the earlier files."""
        positions_part = "-all-positions" if self.largest_belief_read is None else ""
        return f"-{self.number_of_sequences}-sequences{positions_part}"


EARLIER_READOUT = ReadoutSettings(16_000, LARGEST_BELIEF_READ)
WITH_THE_RULE = ReadoutSettings(READOUT_SEQUENCES_BY_DEFAULT, LARGEST_BELIEF_READ)


@dataclass
class Batch:
    """Some readout sequences and what the probes need of them, on the device of the sums. belief,
    centred_log_belief and is_kept are None for K = ∞."""
    inputs: np.ndarray  # [sequence, input position]
    counts: torch.Tensor  # [sequence, readout position, face]
    belief: torch.Tensor | None  # [sequence, readout position, die]
    centred_log_belief: torch.Tensor | None  # [sequence, readout position, die]
    is_kept: torch.Tensor | None  # [sequence, readout position]: 1.0 where the belief probes use the position, else 0.0


# The features [sequence, readout position, feature] of a batch, in float64 on the device of the sums.
FeaturesOf = Callable[[Batch], torch.Tensor]


def batches_of(rolls: np.ndarray, sequences: np.ndarray, number_of_dice: int | None, device: str,
               largest_belief_read: float | None = None) -> Iterator[Batch]:
    """The given sequences of rolls [sequence, roll], SEQUENCES_PER_BATCH at a time. The belief over the K dice is
    that of processes.dice.log_beliefs, computed on the device. largest_belief_read: see ReadoutSettings."""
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
            if largest_belief_read is None:
                batch.is_kept = torch.ones_like(largest_belief)
            else:
                batch.is_kept = (largest_belief <= largest_belief_read).to(torch.float64)
        yield batch


def exact_next_roll_on_device(rolls: np.ndarray, number_of_dice: int, device: str) -> np.ndarray:
    """processes.dice.exact_next_roll [sequence, position, face], computed on the device: with 5000 dice and 64000
    sequences the original takes half an hour on one CPU core, and the null model needs it for every random network."""
    dice = torch.tensor(dice_pool()[:number_of_dice], device=device)  # [die, face]
    log_dice = torch.log(dice)
    next_roll_of_batches = []
    for start in range(0, len(rolls), SEQUENCES_PER_BATCH):
        counts = torch.as_tensor(counts_seen(rolls[start: start + SEQUENCES_PER_BATCH]), device=device)
        unnormalised = einsum(counts, log_dice, "sequence position face, die face -> sequence position die")
        belief = torch.softmax(unnormalised, dim=-1)
        next_roll = einsum(belief, dice, "sequence position die, die face -> sequence position face")
        next_roll_of_batches.append(next_roll.cpu().numpy())
    return np.concatenate(next_roll_of_batches)


def exact_next_token_on_device(inputs: np.ndarray, number_of_dice: int, device: str) -> np.ndarray:
    """processes.dice.exact_next_token_of_inputs [sequence, position, token], computed on the device."""
    next_roll = exact_next_roll_on_device(rolls_of_inputs(inputs), number_of_dice, device)
    beginning_token = np.zeros((*next_roll.shape[:2], 1))
    return np.concatenate([next_roll, beginning_token], axis=-1)


def features_of_model(model: Transformer, model_device: str, sums_device: str) -> FeaturesOf:
    def features_of(batch: Batch) -> torch.Tensor:
        residual_stream = activations(model, batch.inputs, READOUT_POSITIONS, model_device)
        return torch.as_tensor(residual_stream, device=sums_device)
    return features_of


def counts_as_features(batch: Batch) -> torch.Tensor:
    return batch.counts


def centred_log_belief_as_features(batch: Batch) -> torch.Tensor:
    return batch.centred_log_belief


def features_of_null_model(null_model: NullModel, network: Transformer, seed: int, model_device: str,
                           sums_device: str) -> FeaturesOf:
    """The residual stream of the random network with the null model's attention and injected predictions, which are
    the exact predictions for the K dice on the sequences of the batch."""
    def features_of(batch: Batch) -> torch.Tensor:
        predictions = null_model.predictions(batch.inputs)
        fixed = null_model.fixed_attention(network, seed, predictions, model_device)
        residual_stream = activations(network, batch.inputs, READOUT_POSITIONS, model_device, fixed)
        return torch.as_tensor(residual_stream, device=sums_device)
    return features_of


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
                              direction_sums: DirectionSums | None = None,
                              largest_belief_read: float | None = None) -> tuple[FittingSums, float, float]:
    """(the sums, the sum of the squared beliefs of the kept samples, the number of kept samples)."""
    sums = None
    sum_of_squared_beliefs = 0.0
    for batch in batches_of(rolls, fitting_sequences, number_of_dice, device, largest_belief_read):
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
                                 direction_sums: DirectionSums | None = None,
                                 largest_belief_read: float | None = None) -> dict[str, float | None]:
    """{probe: R² on the kept samples of the test sequences}, over all positions together. A probe with a map per
    position leaves out the positions whose map could not be fitted, as probes.least_squares_predictions does."""
    number_of_positions = len(READOUT_POSITIONS)
    number_of_samples = torch.zeros(number_of_positions, dtype=torch.float64, device=device)
    sum_of_beliefs = torch.zeros((number_of_positions, number_of_dice), dtype=torch.float64, device=device)
    sum_of_squared_beliefs = torch.zeros(number_of_positions, dtype=torch.float64, device=device)
    squared_errors = {name: torch.zeros(number_of_positions, dtype=torch.float64, device=device) for name in probes}
    for batch in batches_of(rolls, test_sequences, number_of_dice, device, largest_belief_read):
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


def long_runs() -> list[Condition]:
    """The 36 runs, width by width: K-2, ..., K-5000, continuous, K-2-width-256, ..."""
    conditions = []
    for width in WIDTHS:
        for number_of_dice in [*DICE_COUNTS, INFINITELY_MANY]:
            conditions.append(Condition(number_of_dice, width, fixed_steps=LONG_RUN_STEPS, seed=LONG_RUN_SEED))
    return conditions


def unseen_dice_rolls(number_of_sequences: int) -> np.ndarray:
    """rolls [sequence, roll], each sequence rolled with a die of its own that is not in the pool. 2000 sequences:
    those of experiments/unseen_dice.py."""
    return sample_rolls(INFINITELY_MANY, number_of_sequences, UNSEEN_DICE_READOUT_SEED)


def file_name(condition: Condition, settings: ReadoutSettings) -> str:
    return f"{condition.name}-seed-{condition.seed}{settings.file_name_part}.json"


def scores_on_training_dice(features_of: FeaturesOf, number_of_dice: int | None, rolls: np.ndarray, device: str,
                            largest_belief_read: float | None = None) -> dict[str, float | int | None]:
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
        return {**scores, DIRECTIONS: direction_sums.directions_used()}
    first_batch = next(batches_of(rolls, every_sequence[:1], number_of_dice, device))
    direction_sums = DirectionSums(features_of(first_batch).shape[-1], device)
    sums, sum_of_squared_beliefs, _ = sums_of_fitting_sequences(
        features_of, rolls, fitting_sequences, number_of_dice, [BELIEF, CENTRED_LOG_BELIEF], device, direction_sums,
        largest_belief_read)
    probes = fitted_probes(sums)
    on_fitting_sequences = r_squared_on_fitting_sequences(probes[AFFINE], sums, sum_of_squared_beliefs)
    del sums
    scores = held_out_r_squared_of_probes(probes, features_of, rolls, test_sequences, number_of_dice, device,
                                          direction_sums, largest_belief_read)
    return {**scores, AFFINE_ON_FITTING_SEQUENCES: on_fitting_sequences, DIRECTIONS: direction_sums.directions_used()}


@torch.no_grad()
def read_over_training(condition: Condition, settings: ReadoutSettings, checkpoints_only: bool) -> None:
    """Every saved model of a run, in float32 from the checkpoints where there is one, otherwise from the snapshots;
    with checkpoints_only only the checkpoints, which are the untrained model (step 0) and the trained one (300,000).
    The file is written again after every model, and models that are already in it are skipped."""
    model_device = choose_device()
    device = sums_device_of(model_device)
    path = DIRECTORY / "over_training" / file_name(condition, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    rule_excess_loss = infinite_dice_rule_excess_loss(condition.number_of_dice)
    results = {"infinite-dice rule's excess loss": rule_excess_loss, "readout sequences": settings.number_of_sequences,
               "models": []}
    if path.exists():
        results = json.loads(path.read_text())
    steps_read = [row["step"] for row in results["models"]]
    checkpoints = condition.run_directory / "checkpoints"
    snapshots = condition.run_directory / "snapshots"
    checkpoint_steps = saved_steps(checkpoints)
    all_steps = sorted(checkpoint_steps)
    if not checkpoints_only:
        all_steps = sorted({*checkpoint_steps, *saved_steps(snapshots)})
    excess_losses = excess_losses_of(condition.run_directory)
    rolls = readout_rolls(condition.number_of_dice, settings.number_of_sequences)
    for step in all_steps:
        if step in steps_read:
            continue
        saved_models = checkpoints if step in checkpoint_steps else snapshots
        model = load_model(condition.model_config, saved_models, step, model_device)
        row = {"step": step, "excess loss": None, "share of the gain": None}
        if step in excess_losses:
            row["excess loss"] = excess_losses[step]
            if rule_excess_loss > 0:  # for K = ∞ the infinite-dice rule is exact: there is no gain to share
                row["share of the gain"] = 1 - excess_losses[step] / rule_excess_loss
        features_of = features_of_model(model, model_device, device)
        row.update(scores_on_training_dice(features_of, condition.number_of_dice, rolls, device,
                                           settings.largest_belief_read))
        results["models"].append(row)
        path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"{condition.name}, seed {condition.seed}: {row}", flush=True)


def affine_probe_on_both_kinds_of_dice(features_of: FeaturesOf, number_of_dice: int, training_dice_rolls: np.ndarray,
                                       unseen_rolls: np.ndarray, device: str,
                                       direction_sums_of_training_dice: DirectionSums | None = None,
                                       direction_sums_of_unseen_dice: DirectionSums | None = None,
                                       largest_belief_read: float | None = None) -> dict[str, float | None]:
    """A, B and C of experiments/unseen_dice.py for one reader, and the R² of the two maps on their fitting
    sequences. Each of the direction sums, if given, gets the features of every sequence of its kind of dice."""
    scores = {}
    maps_of_training_dice = None
    held_out_names = {TRAINING_DICE: FIT_AND_TEST_ON_TRAINING_DICE, UNSEEN_DICE: FIT_AND_TEST_ON_UNSEEN_DICE}
    fitting_names = {TRAINING_DICE: FITTING_SEQUENCES_OF_TRAINING_DICE, UNSEEN_DICE: FITTING_SEQUENCES_OF_UNSEEN_DICE}
    for kind_of_dice, rolls in [(TRAINING_DICE, training_dice_rolls), (UNSEEN_DICE, unseen_rolls)]:
        fitting_sequences, test_sequences = split_sequences(len(rolls))
        direction_sums = direction_sums_of_unseen_dice
        if kind_of_dice == TRAINING_DICE:
            direction_sums = direction_sums_of_training_dice
        sums, sum_of_squared_beliefs, _ = sums_of_fitting_sequences(
            features_of, rolls, fitting_sequences, number_of_dice, [BELIEF], device, direction_sums,
            largest_belief_read)
        probe = Probe(shared_maps(sums, BELIEF), through_log_belief=False)
        scores[fitting_names[kind_of_dice]] = r_squared_on_fitting_sequences(probe, sums, sum_of_squared_beliefs)
        del sums
        probes = {held_out_names[kind_of_dice]: probe}
        if kind_of_dice == TRAINING_DICE:
            maps_of_training_dice = probe
        else:
            probes[FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE] = maps_of_training_dice
        scores.update(held_out_r_squared_of_probes(probes, features_of, rolls, test_sequences, number_of_dice, device,
                                                   direction_sums, largest_belief_read))
    return scores


def fraction_dropped(rolls: np.ndarray, number_of_dice: int, device: str, largest_belief_read: float | None) -> float:
    """The share of the samples [sequence, position] that the belief probes leave out (0 when all are used)."""
    number_of_kept_samples = 0.0
    for batch in batches_of(rolls, np.arange(len(rolls)), number_of_dice, device, largest_belief_read):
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


def directions_of(features_of: FeaturesOf, number_of_features: int, number_of_dice: int | None, rolls: np.ndarray,
                  device: str) -> int:
    """How many principal components hold 95% of the features' variance on all these sequences, after the mean at
    every position is removed (probes.directions_used, from sums over batches)."""
    direction_sums = DirectionSums(number_of_features, device)
    for batch in batches_of(rolls, np.arange(len(rolls)), number_of_dice, device):
        direction_sums.add(features_of(batch))
    return direction_sums.directions_used()


@torch.no_grad()
def read_unseen_dice(condition: Condition, settings: ReadoutSettings) -> None:
    """The trained model, the untrained model and the counts on both kinds of dice, the two models' directions on
    the unseen-dice sequences, and the next-roll losses. For K = ∞ there is no belief over finitely many dice and
    every die is new, so only the directions on the unseen-dice sequences are written."""
    model_device = choose_device()
    device = sums_device_of(model_device)
    number_of_dice = condition.number_of_dice
    checkpoints = condition.run_directory / "checkpoints"
    trained_model = load_model(condition.model_config, checkpoints, LONG_RUN_STEPS, model_device)
    untrained_model = load_model(condition.model_config, checkpoints, 0, model_device)
    unseen_rolls = unseen_dice_rolls(settings.number_of_sequences)
    features_of_models = {
        TRAINED: features_of_model(trained_model, model_device, device),
        UNTRAINED: features_of_model(untrained_model, model_device, device),
    }
    path = DIRECTORY / "unseen_dice" / file_name(condition, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    if number_of_dice is INFINITELY_MANY:
        readouts = {"number of dice": None, "readout sequences": settings.number_of_sequences,
                    DIRECTIONS_ON_UNSEEN_DICE: {}}
        for reader, features_of in features_of_models.items():
            readouts[DIRECTIONS_ON_UNSEEN_DICE][reader] = directions_of(features_of, condition.width, number_of_dice,
                                                                         unseen_rolls, device)
        path.write_text(json.dumps(readouts, indent=1, ensure_ascii=False))
        print(f"{path.stem}: {readouts}", flush=True)
        return
    training_dice_rolls = readout_rolls(number_of_dice, settings.number_of_sequences)

    losses_path = DIRECTORY / "losses" / file_name(condition, settings)
    losses_path.parent.mkdir(parents=True, exist_ok=True)
    log_predictions = {
        MODEL: model_log_predictions(trained_model, unseen_rolls, model_device),
        BAYES_OVER_THE_DICE: np.log(exact_next_roll_on_device(unseen_rolls, number_of_dice, device)),
        INFINITE_DICE_RULE: np.log(exact_next_roll(unseen_rolls, INFINITELY_MANY)),
    }
    losses = {prediction: loss_at_readout_positions(unseen_rolls, log_prediction)
              for prediction, log_prediction in log_predictions.items()}
    losses_path.write_text(json.dumps(
        {"number of dice": number_of_dice, "readout sequences": settings.number_of_sequences,
         "input positions": READOUT_POSITIONS.tolist(), "next-roll loss": losses}, indent=1, ensure_ascii=False))

    readouts = {
        "number of dice": number_of_dice,
        "readout sequences": settings.number_of_sequences,
        "fraction dropped": {
            TRAINING_DICE: fraction_dropped(training_dice_rolls, number_of_dice, device, settings.largest_belief_read),
            UNSEEN_DICE: fraction_dropped(unseen_rolls, number_of_dice, device, settings.largest_belief_read)},
        "belief R²": {},
        DIRECTIONS_ON_UNSEEN_DICE: {},
    }
    for reader, features_of in features_of_models.items():
        direction_sums = DirectionSums(condition.width, device)
        readouts["belief R²"][reader] = affine_probe_on_both_kinds_of_dice(
            features_of, number_of_dice, training_dice_rolls, unseen_rolls, device,
            direction_sums_of_unseen_dice=direction_sums, largest_belief_read=settings.largest_belief_read)
        readouts[DIRECTIONS_ON_UNSEEN_DICE][reader] = direction_sums.directions_used()
    readouts["belief R²"][COUNTS_ONLY] = affine_probe_on_both_kinds_of_dice(
        counts_as_features, number_of_dice, training_dice_rolls, unseen_rolls, device,
        largest_belief_read=settings.largest_belief_read)
    path.write_text(json.dumps(readouts, indent=1, ensure_ascii=False))
    print(f"{path.stem}: {readouts}", flush=True)


def path_of_null_model(number_of_dice: int, settings: ReadoutSettings) -> Path:
    return DIRECTORY / "null_model" / f"K-{number_of_dice}{settings.file_name_part}.json"


def path_of_exact_log_belief(settings: ReadoutSettings) -> Path:
    return DIRECTORY / f"exact_log_belief{settings.file_name_part}.json"


@torch.no_grad()
def read_null_model(number_of_dice: int, settings: ReadoutSettings) -> None:
    """The null model of the dice figure (covariance rule) with each of its 5 random networks: A, B, C and the
    directions on the training-dice sequences and on the unseen-dice sequences. The file is written again after
    every seed, and seeds that are already in it are skipped."""
    model_device = choose_device()
    device = sums_device_of(model_device)
    path = path_of_null_model(number_of_dice, settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {"number of dice": number_of_dice, "readout sequences": settings.number_of_sequences, "seeds": {}}
    if path.exists():
        results = json.loads(path.read_text())
    null_model = null_model_of(number_of_dice)
    null_model.next_token_of = lambda inputs: exact_next_token_on_device(inputs, number_of_dice, device)
    model_config = Condition(number_of_dice).model_config
    training_dice_rolls = readout_rolls(number_of_dice, settings.number_of_sequences)
    unseen_rolls = unseen_dice_rolls(settings.number_of_sequences)
    for seed in SEEDS:
        name = f"seed {seed}"
        if name in results["seeds"]:
            continue
        network = random_network(model_config, seed, model_device)
        features_of = features_of_null_model(null_model, network, seed, model_device, device)
        width = Condition(number_of_dice).width
        direction_sums_of_training_dice = DirectionSums(width, device)
        direction_sums_of_unseen_dice = DirectionSums(width, device)
        scores = affine_probe_on_both_kinds_of_dice(features_of, number_of_dice, training_dice_rolls, unseen_rolls,
                                                    device, direction_sums_of_training_dice,
                                                    direction_sums_of_unseen_dice, settings.largest_belief_read)
        results["seeds"][name] = {**scores, DIRECTIONS: direction_sums_of_training_dice.directions_used(),
                                  DIRECTIONS_ON_UNSEEN_DICE: direction_sums_of_unseen_dice.directions_used()}
        path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"null model, K = {number_of_dice}, {name}: {results['seeds'][name]}", flush=True)


def read_exact_log_belief(settings: ReadoutSettings) -> None:
    """For every K, the directions that hold 95% of the variance of the exact log belief over the K dice minus its
    mean over the dice, on the training-dice sequences and on the unseen-dice sequences (the reference line of the
    figure's panel (b)). Writes {"directions": {K: directions}, "directions on unseen dice": {K: directions}}."""
    device = sums_device_of(choose_device())
    path = path_of_exact_log_belief(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    results = {"readout sequences": settings.number_of_sequences, DIRECTIONS: {}, DIRECTIONS_ON_UNSEEN_DICE: {}}
    if path.exists():
        results = json.loads(path.read_text())
    if DIRECTIONS_ON_UNSEEN_DICE not in results:  # a file from before the unseen-dice directions were counted
        results[DIRECTIONS_ON_UNSEEN_DICE] = {}
    unseen_rolls = unseen_dice_rolls(settings.number_of_sequences)
    for number_of_dice in DICE_COUNTS:
        rolls_of_quantity = {DIRECTIONS: readout_rolls(number_of_dice, settings.number_of_sequences),
                             DIRECTIONS_ON_UNSEEN_DICE: unseen_rolls}
        for quantity, rolls in rolls_of_quantity.items():
            if str(number_of_dice) in results[quantity]:
                continue
            directions = directions_of(centred_log_belief_as_features, number_of_dice, number_of_dice, rolls, device)
            results[quantity][str(number_of_dice)] = directions
            path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
            print(f"exact log belief, K = {number_of_dice}, {quantity}: {directions}", flush=True)


def saved(path: Path) -> dict | None:
    """The file's content, or None if the file is not there."""
    if not path.exists():
        return None
    return json.loads(path.read_text())


def formatted(score: float | None) -> str:
    return "–" if score is None else f"{score:.3f}"


def mean_and_deviation(values: list[float], decimals: int) -> str:
    """E.g. ([0.25, 0.75], 3) -> "0.500 ± 0.250"."""
    return f"{np.mean(values):.{decimals}f} ± {np.std(values):.{decimals}f}"


def k_of(condition: Condition) -> str:
    return "∞" if condition.number_of_dice is INFINITELY_MANY else str(condition.number_of_dice)


def markdown_table(title: str, columns: list[str], rows: list[list[str]]) -> list[str]:
    """E.g. ("Counts only", ["K", "A"], [["2", "0.716"]]) ->
    ["## Counts only", "", "| K | A |", "|---|---|", "| 2 | 0.716 |", ""]."""
    lines = [f"## {title}", "", "| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return lines + [""]


def rows_of_training(step: int, settings: ReadoutSettings) -> list[list[str]]:
    """A row per run that has been read over training, from its model at this step."""
    rows = []
    for condition in long_runs():
        results = saved(DIRECTORY / "over_training" / file_name(condition, settings))
        if results is None:
            continue
        rows_of_step = [row for row in results["models"] if row["step"] == step]
        if not rows_of_step:
            continue
        row = rows_of_step[0]
        excess_loss = "–" if row["excess loss"] is None else f"{row['excess loss']:.2e}"
        share_of_the_gain = formatted(row["share of the gain"])
        cells = [condition.name, k_of(condition), str(condition.width), excess_loss, share_of_the_gain]
        for probe in [AFFINE, AFFINE_ON_FITTING_SEQUENCES, AFFINE_PER_POSITION, LOG_BELIEF, LOG_BELIEF_PER_POSITION]:
            cells.append(formatted(row[probe]))
        cells.append(str(row[DIRECTIONS]))
        rows.append(cells)
    return rows


def rows_of_unseen_dice(reader: str, settings: ReadoutSettings) -> list[list[str]]:
    """A row per run that has been read on unseen dice: the dropped shares, A, B, C, and the directions on the
    unseen-dice sequences ("–" where a file has none: the counts, and files from before they were counted). The
    counts are the same for every width, so they are only shown once per K. K = ∞ has only the directions."""
    rows = []
    for condition in long_runs():
        if reader == COUNTS_ONLY and condition.width != WIDTHS[0]:
            continue
        results = saved(DIRECTORY / "unseen_dice" / file_name(condition, settings))
        if results is None:
            continue
        directions = "–"
        if DIRECTIONS_ON_UNSEEN_DICE in results and reader in results[DIRECTIONS_ON_UNSEEN_DICE]:
            directions = str(results[DIRECTIONS_ON_UNSEEN_DICE][reader])
        model = "six face counts" if reader == COUNTS_ONLY else condition.name
        if condition.number_of_dice is INFINITELY_MANY:
            if reader != COUNTS_ONLY:
                rows.append([model, k_of(condition), "–", "–", "–", "–", "–", directions])
            continue
        dropped = results["fraction dropped"]
        scores = results["belief R²"][reader]
        cells = [model, k_of(condition), f"{dropped[TRAINING_DICE]:.3f}", f"{dropped[UNSEEN_DICE]:.3f}"]
        for probe in [FIT_AND_TEST_ON_TRAINING_DICE, FIT_AND_TEST_ON_UNSEEN_DICE, FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE]:
            cells.append(formatted(scores[probe]))
        cells.append(directions)
        rows.append(cells)
    return rows


def rows_of_null_model(settings: ReadoutSettings) -> list[list[str]]:
    rows = []
    for number_of_dice in NULL_MODEL_DICE_COUNTS_READ:
        results = saved(path_of_null_model(number_of_dice, settings))
        if results is None:
            continue
        scores_of_seeds = list(results["seeds"].values())
        cells = [str(number_of_dice), str(len(scores_of_seeds))]
        for probe in [FIT_AND_TEST_ON_TRAINING_DICE, FIT_AND_TEST_ON_UNSEEN_DICE, FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE]:
            cells.append(mean_and_deviation([scores[probe] for scores in scores_of_seeds], decimals=3))
        for quantity in [DIRECTIONS, DIRECTIONS_ON_UNSEEN_DICE]:
            if quantity in scores_of_seeds[0]:
                cells.append(mean_and_deviation([scores[quantity] for scores in scores_of_seeds], decimals=1))
            else:  # a file from before the unseen-dice directions were counted
                cells.append("–")
        rows.append(cells)
    return rows


def rows_of_exact_log_belief(settings: ReadoutSettings) -> list[list[str]]:
    results = saved(path_of_exact_log_belief(settings))
    if results is None:
        return []
    rows = []
    for number_of_dice, directions in results[DIRECTIONS].items():
        on_unseen_dice = "–"
        if DIRECTIONS_ON_UNSEEN_DICE in results and number_of_dice in results[DIRECTIONS_ON_UNSEEN_DICE]:
            on_unseen_dice = str(results[DIRECTIONS_ON_UNSEEN_DICE][number_of_dice])
        rows.append([number_of_dice, str(directions), on_unseen_dice])
    return rows


def rows_of_losses(settings: ReadoutSettings) -> list[list[str]]:
    """The next-roll loss on unseen dice of every run that has been read, averaged over the readout positions."""
    rows = []
    for condition in long_runs():
        results = saved(DIRECTORY / "losses" / file_name(condition, settings))
        if results is None:
            continue
        cells = [condition.name, k_of(condition)]
        for prediction in [MODEL, BAYES_OVER_THE_DICE, INFINITE_DICE_RULE]:
            cells.append(f"{np.mean(results['next-roll loss'][prediction]):.4f}")
        rows.append(cells)
    return rows


def belief_r_squared_of(reader: str, condition: Condition, probe: str, settings: ReadoutSettings) -> list[float]:
    """The belief R² of one probe (A, B or C) with these settings: one value for a trained model, an untrained model or
    the counts, one per random network for the null model; [] where it has not been read."""
    if reader == NULL_MODEL:
        results = saved(path_of_null_model(condition.number_of_dice, settings))
        return [] if results is None else [scores[probe] for scores in results["seeds"].values()]
    results = saved(DIRECTORY / "unseen_dice" / file_name(condition, settings))
    return [] if results is None else [results["belief R²"][reader][probe]]


def rows_of_comparison(reader: str, probe: str) -> list[list[str]]:
    """A row per model and K: the belief R² with the 0.99 rule and 16000 sequences (the earlier numbers), with the rule
    and 64000, with all positions and 64000, and the last difference, in bold where it is more than 0.01."""
    if reader == NULL_MODEL:
        conditions = [Condition(number_of_dice) for number_of_dice in NULL_MODEL_DICE_COUNTS_READ]
    else:
        conditions = [condition for condition in long_runs() if condition.number_of_dice is not INFINITELY_MANY]
    rows = []
    for condition in conditions:
        if reader == COUNTS_ONLY and condition.width != WIDTHS[0]:
            continue
        means = []
        for settings in [EARLIER_READOUT, WITH_THE_RULE, ReadoutSettings()]:
            values = belief_r_squared_of(reader, condition, probe, settings)
            means.append(np.mean(values) if values else None)
        if None in means:
            continue
        change = means[2] - means[1]
        shown_change = f"{change:+.3f}"
        if abs(change) > NOTABLE_CHANGE:
            shown_change = f"**{shown_change}**"
        width = "–" if reader == COUNTS_ONLY else str(condition.width)
        rows.append([width, k_of(condition), *[formatted(mean) for mean in means], shown_change])
    return rows


def write_comparison() -> None:
    """results/dice_long_runs/comparison-of-positions.md: the belief R² before and after all positions were used."""
    columns = ["width", "K", "0.99 rule, 16000 sequences (before)", "0.99 rule, 64000 sequences",
               "all positions, 64000 sequences (after)", "change by the rule alone"]
    lines = [
        "# Belief R² with and without the positions at which one die is almost certain",
        "",
        "Before: positions at which one die has a belief above 0.99 left out. After: all input positions 8-63, the same"
        f" for every K. Last column: after minus the 0.99 rule, both with {READOUT_SEQUENCES_BY_DEFAULT} sequences; in"
        f" bold where it is more than {NOTABLE_CHANGE}. Affine probe, held-out R²; null model: mean over 5 random"
        " networks.",
        "",
    ]
    titles_of_probes = {FIT_AND_TEST_ON_UNSEEN_DICE: "B, fit and test on unseen dice (the dice figure)",
                        FIT_AND_TEST_ON_TRAINING_DICE: "A, fit and test on training dice",
                        FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE: "C, fit on training dice, test on unseen dice"}
    for probe, title in titles_of_probes.items():
        for reader in [TRAINED, UNTRAINED, NULL_MODEL, COUNTS_ONLY]:
            lines += markdown_table(f"{title}: {reader}", columns, rows_of_comparison(reader, probe))
    (DIRECTORY / "comparison-of-positions.md").write_text("\n".join(lines))
    print("\n".join(lines))


def write_table(settings: ReadoutSettings) -> None:
    """results/dice_long_runs/table<file name part of the settings>.md, from every readout with these settings that is
    there."""
    fitting_sequences, test_sequences = split_sequences(settings.number_of_sequences)
    positions_used = "all of them"
    if settings.largest_belief_read is not None:
        positions_used = f"samples at which one die has a belief above {settings.largest_belief_read} left out"
    unseen_dice_columns = ["model", "K", "dropped, training dice", "dropped, unseen dice", "A", "B", "C",
                           "directions, unseen dice"]
    training_columns = ["model", "K", "width", "excess loss", "share of the gain", "belief R²",
                        "belief R², fitting sequences", "per position", "log belief", "log belief, per position",
                        "directions"]
    lines = [
        "# The dice models trained for 300,000 steps",
        "",
        f"Seed 1, no early stopping. Read with {settings.number_of_sequences} sequences ({len(fitting_sequences)} to"
        f" fit the probes, {len(test_sequences)} to test them), final-layer residual stream, input positions 8-63,"
        f" {positions_used}. See experiments/dice_long_runs.py.",
        "",
        "Excess loss: nats per roll above the exact prediction, at the last step. Share of the gain: 1 - excess loss /"
        " the infinite-dice rule's excess loss. Belief R²: held-out R² of one affine map for all positions (the dice"
        " figure's number); then the same map on its fitting sequences, a map per position, and the two maps onto the"
        " log belief. Directions: principal components that hold 95% of the residual stream's variance.",
        "",
        *markdown_table("Trained models (step 300,000)", training_columns,
                        rows_of_training(LONG_RUN_STEPS, settings)),
        "A: fit and test on training dice (the belief R² above). B: fit and test on sequences rolled with dice outside"
        " the pool. C: fit on training dice, test on unseen dice. Dropped: the share of samples that the belief probes"
        " leave out. The dice figure shows B and the directions on the unseen-dice sequences.",
        "",
        *markdown_table("Trained models on training dice and on unseen dice", unseen_dice_columns,
                        rows_of_unseen_dice(TRAINED, settings)),
        *markdown_table("Untrained models (step 0 of the runs)", training_columns,
                        rows_of_training(0, settings)),
        *markdown_table("Untrained models on training dice and on unseen dice", unseen_dice_columns,
                        rows_of_unseen_dice(UNTRAINED, settings)),
        *markdown_table("Counts only", unseen_dice_columns, rows_of_unseen_dice(COUNTS_ONLY, settings)),
        *markdown_table("Null model, width 128 (mean ± s.d. over its random networks)",
                        ["K", "random networks", "A", "B", "C", "directions", "directions, unseen dice"],
                        rows_of_null_model(settings)),
        *markdown_table("Exact log belief minus its mean over the dice",
                        ["K", "directions", "directions, unseen dice"],
                        rows_of_exact_log_belief(settings)),
        *markdown_table("Next-roll loss on unseen dice (nats per roll, mean over input positions 8-63)",
                        ["model", "K", "model", "Bayes over the K dice", "infinite-dice rule"],
                        rows_of_losses(settings)),
    ]
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    (DIRECTORY / f"table{settings.file_name_part}.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sequences", type=int, default=READOUT_SEQUENCES_BY_DEFAULT,
                        help=f"readout sequences (default {READOUT_SEQUENCES_BY_DEFAULT}; {READOUT_SEQUENCES}: those "
                             "of the readouts with 2000 sequences)")
    parser.add_argument("--leave-out-certain-positions", action="store_true",
                        help=f"the earlier rule: no belief probe at positions with a belief above {LARGEST_BELIEF_READ}")
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ["over-training", "unseen-dice"]:
        command_parser = commands.add_parser(command)
        command_parser.add_argument("model", help='e.g. "K-100-width-512" or "continuous"')
        if command == "over-training":
            command_parser.add_argument("--checkpoints-only", action="store_true", help="only steps 0 and 300,000")
    null_model_parser = commands.add_parser("null-model")
    null_model_parser.add_argument("dice_counts", nargs="*", type=int, default=NULL_MODEL_DICE_COUNTS_READ)
    commands.add_parser("exact-log-belief")
    commands.add_parser("table")
    commands.add_parser("compare")
    arguments = parser.parse_args()
    largest_belief_read = LARGEST_BELIEF_READ if arguments.leave_out_certain_positions else None
    settings = ReadoutSettings(arguments.sequences, largest_belief_read)
    if arguments.command == "null-model":
        for number_of_dice in arguments.dice_counts:
            read_null_model(number_of_dice, settings)
    elif arguments.command == "exact-log-belief":
        read_exact_log_belief(settings)
    elif arguments.command == "table":
        write_table(settings)
    elif arguments.command == "compare":
        write_comparison()
    elif arguments.command == "over-training":
        read_over_training(long_run(arguments.model), settings, arguments.checkpoints_only)
    else:
        read_unseen_dice(long_run(arguments.model), settings)


if __name__ == "__main__":
    main()
