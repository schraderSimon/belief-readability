"""The activations of a trained model and the linear probes: an affine map from the residual stream to an exact belief,
fitted on 80% of the sequences and scored by its R² on the other 20%.

    shared probe         one map for all positions, ridge penalty chosen by leaving out one position at a time
                         (Artemy Kolchinsky's probing.py)
    affine probe         one map for all positions, least squares with a tiny fixed ridge penalty
    per-position probe   one such least-squares map for every position, one R² over all positions together
    log-belief probe     a least-squares map onto the centred log belief, turned into a belief by a softmax; its R² is
                         that of the belief. Shared or per position, like the two above

R² = 1 - (sum of squared errors) / (sum of squared deviations of the test beliefs from their mean), both summed over the
belief's coordinates (held_out_r_squared). The shared probe is scored by weighted_r2 in probing.py: the same formula, with
a rounding of its own.
"""

from dataclasses import dataclass

import numpy as np
import torch
from einops import rearrange
from scipy.special import softmax

from belief_readability.third_party.belief_state import probing
from belief_readability.transformer import Transformer

RIDGE_PENALTY = 1e-8  # of the least-squares maps, as a fraction of the features' mean variance
CONSTANT_BELIEF_TOLERANCE = 1e-9  # R² is undefined if the test beliefs deviate less than this from their mean
PROBE_SPLIT_SEED = 0
PROBE_TEST_FRACTION = 0.2
VARIANCE_SHARE = 0.95  # of the residual stream that "directions used" counts
FORWARD_CHUNK = 500  # sequences per forward pass


@dataclass(frozen=True)
class FixedAttention:
    """One attention pattern for every layer, optionally with the null model's predictions and projections."""
    weights: torch.Tensor  # [query, key]
    injection: tuple[np.ndarray, torch.Tensor] | None = None


@torch.no_grad()
def activations(model: Transformer, inputs: np.ndarray, positions: np.ndarray | slice, device: str,
                fixed: FixedAttention | None = None, *, dtype=np.float64) -> np.ndarray:
    """Final residual stream at the requested positions [sequence, position, feature].
    Store all positions in float32 when several probes reuse them, converting each subset to float64 before fitting.
    """
    if not len(inputs):
        raise ValueError("At least one input sequence is required")
    attention = None if fixed is None else fixed.weights
    for start in range(0, len(inputs), FORWARD_CHUNK):
        sequences = slice(start, start + FORWARD_CHUNK)
        tokens = torch.as_tensor(inputs[sequences], device=device)
        injection = None
        if fixed is not None and fixed.injection is not None:
            predictions, matrices = fixed.injection
            injection = (torch.as_tensor(predictions[sequences], dtype=matrices.dtype, device=device), matrices)
        chunk = model.residual(tokens, attention, injection)[:, positions].cpu().numpy()
        if start == 0:
            output = np.empty((len(inputs), *chunk.shape[1:]), dtype=dtype)
        output[sequences] = chunk
    return output


def positions_before(generator: int, number_of_generators: int, first_round: int,
                     number_of_positions: int) -> np.ndarray:
    """In fixed-order sequences, the input positions from round first_round on at which `generator` comes next.
    E.g. generator 1 of 3, from round 10, 120 positions -> 31, 34, ..., 118."""
    return np.arange(number_of_generators * first_round + generator, number_of_positions, number_of_generators)


def split_sequences(number_of_sequences: int) -> tuple[np.ndarray, np.ndarray]:
    """(fitting sequence numbers, test sequence numbers): a random permutation cut in two, each part sorted.
    E.g. 10 sequences -> 8 to fit and 2 to test, together 0, ..., 9 once each."""
    random_generator = np.random.default_rng(PROBE_SPLIT_SEED)
    shuffled = random_generator.permutation(number_of_sequences)
    number_of_test_sequences = round(PROBE_TEST_FRACTION * number_of_sequences)
    test_sequences = np.sort(shuffled[:number_of_test_sequences])
    fitting_sequences = np.sort(shuffled[number_of_test_sequences:])
    return fitting_sequences, test_sequences


def fit_affine_map(features: np.ndarray, beliefs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """features [sample, feature], beliefs [sample, state] -> feature_mean [feature], belief_mean [state] and weights
    [feature, state] of the map beliefs ≈ belief_mean + (features - feature_mean) @ weights.

    Least squares plus a penalty on the size of the weights: RIDGE_PENALTY times the features' mean variance. It is
    tiny on purpose: it only removes directions without real variance, in which plain least squares would fit rounding
    noise with huge weights."""
    feature_mean = features.mean(axis=0)
    belief_mean = beliefs.mean(axis=0)
    centred_features = features - feature_mean
    gram = centred_features.T @ centred_features  # [feature, feature]
    penalty = RIDGE_PENALTY * np.trace(gram) / len(gram)
    # The beliefs need no centring here: the centred features sum to zero over the samples, so the beliefs' mean drops
    # out of this product. Centring them would copy them, and the beliefs over thousands of dice take gigabytes.
    features_times_beliefs = centred_features.T @ beliefs  # [feature, state]
    weights = np.linalg.solve(gram + penalty * np.eye(len(gram)), features_times_beliefs)
    return feature_mean, belief_mean, weights


def held_out_r_squared(test_beliefs: np.ndarray, predictions: np.ndarray) -> float | None:
    """test_beliefs and predictions [sample, state] -> R². Negative when the predictions are worse than the test
    beliefs' mean; None when the test beliefs do not vary.
    E.g. beliefs (0, 1), (1, 0) predicted as (1, 0), (0, 1) -> 1 - 4 / 1 = -3."""
    deviations = test_beliefs - test_beliefs.mean(axis=0)
    total_sum_of_squares = (deviations**2).sum()
    root_mean_square_deviation = np.sqrt(total_sum_of_squares / deviations.size)
    if root_mean_square_deviation < CONSTANT_BELIEF_TOLERANCE:
        return None
    residual_sum_of_squares = ((test_beliefs - predictions) ** 2).sum()
    return float(1 - residual_sum_of_squares / total_sum_of_squares)


def samples_of(values: np.ndarray, sequences: np.ndarray, kept: np.ndarray | None) -> np.ndarray:
    """values [sequence, position, coordinate] at the given sequences -> [sample, coordinate]; kept [sequence,
    position] marks the samples to use (None: all). The samples are ordered by sequence, then by position.
    E.g. sequences (0, 2), kept only at position 1 of sequence 0 and position 0 of sequence 2 -> values[0, 1] and
    values[2, 0]."""
    if kept is None:
        return rearrange(values[sequences], "sequence position coordinate -> (sequence position) coordinate")
    # The kept samples are picked from `values` in one step, so that they are copied once. Picking the sequences
    # first and the kept samples after would copy them twice, and the beliefs over thousands of dice take gigabytes.
    place_in_sequences, position_of_sample = np.nonzero(kept[sequences])
    sequence_of_sample = sequences[place_in_sequences]
    return values[sequence_of_sample, position_of_sample]


def least_squares_predictions(features: np.ndarray, beliefs: np.ndarray, fitting_sequences: np.ndarray,
                              test_sequences: np.ndarray, map_per_position: bool, kept: np.ndarray | None = None,
                              log_beliefs: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return held-out targets and predictions, pooled over positions. Fit one map or one map per position.

    features [sequence, position, feature], beliefs [sequence, position, state]; kept [sequence, position]: only these
    samples are fitted and scored (None: all). With log_beliefs [sequence, position, state] it is the log-belief probe:
    the map is fitted onto the log beliefs minus their mean over the states, and a softmax turns its output into the
    predicted belief.
    E.g. 31 positions -> one map fitted on all of them, or 31 maps that each see one position."""
    number_of_positions = features.shape[1]
    if map_per_position:
        positions_of_maps = [slice(position, position + 1) for position in range(number_of_positions)]
    else:
        positions_of_maps = [slice(0, number_of_positions)]
    test_beliefs = []
    test_predictions = []
    for positions in positions_of_maps:
        kept_here = None if kept is None else kept[:, positions]
        fitting_features = samples_of(features[:, positions], fitting_sequences, kept_here)
        test_features = samples_of(features[:, positions], test_sequences, kept_here)
        if len(fitting_features) < 2 or len(test_features) == 0:
            continue
        if log_beliefs is None:
            fitting_targets = samples_of(beliefs[:, positions], fitting_sequences, kept_here)
        else:
            fitting_log_beliefs = samples_of(log_beliefs[:, positions], fitting_sequences, kept_here)
            fitting_targets = fitting_log_beliefs - fitting_log_beliefs.mean(axis=-1, keepdims=True)
        feature_mean, target_mean, weights = fit_affine_map(fitting_features, fitting_targets)
        predictions = target_mean + (test_features - feature_mean) @ weights
        if log_beliefs is not None:
            predictions = softmax(predictions, axis=-1)
        test_predictions.append(predictions)
        test_beliefs.append(samples_of(beliefs[:, positions], test_sequences, kept_here))
    return np.concatenate(test_beliefs), np.concatenate(test_predictions)


def least_squares_probe_r_squared(features: np.ndarray, beliefs: np.ndarray, fitting_sequences: np.ndarray,
                                  test_sequences: np.ndarray, map_per_position: bool,
                                  kept: np.ndarray | None = None,
                                  log_beliefs: np.ndarray | None = None) -> float | None:
    """The R² of least_squares_predictions, over the test samples of all positions together."""
    targets, predictions = least_squares_predictions(features, beliefs, fitting_sequences, test_sequences,
                                                      map_per_position, kept, log_beliefs)
    return held_out_r_squared(targets, predictions)


def affine_probe_grid(model: Transformer, inputs: np.ndarray, beliefs: np.ndarray, first_round: int,
                      device: str) -> np.ndarray:
    """R² [generator that comes next, generator read] of the affine probe on the final-layer residual stream, one probe
    for every class of positions. inputs [sequence, position] in the fixed order; beliefs [sequence, position,
    generator, state]; positions from round first_round on."""
    number_of_sequences, number_of_positions, number_of_generators, _ = beliefs.shape
    fitting_sequences, test_sequences = split_sequences(number_of_sequences)
    grid = np.empty((number_of_generators, number_of_generators))
    for position_class in range(number_of_generators):
        positions = positions_before(position_class, number_of_generators, first_round, number_of_positions)
        features = activations(model, inputs, positions, device)
        for generator in range(number_of_generators):
            grid[position_class, generator] = least_squares_probe_r_squared(
                features, beliefs[:, positions, generator], fitting_sequences, test_sequences, map_per_position=False)
    return grid


def reference_grid(reference_beliefs: np.ndarray, beliefs: np.ndarray, first_round: int) -> np.ndarray:
    """R² [generator that comes next, generator read] of reference_beliefs taken as the prediction of beliefs (both
    [sequence, position, generator, state]), without a fit, on the sequences and positions of affine_probe_grid."""
    number_of_sequences, number_of_positions, number_of_generators, _ = beliefs.shape
    _, test_sequences = split_sequences(number_of_sequences)
    grid = np.empty((number_of_generators, number_of_generators))
    for position_class in range(number_of_generators):
        positions = positions_before(position_class, number_of_generators, first_round, number_of_positions)
        for generator in range(number_of_generators):
            test_beliefs = samples_of(beliefs[:, positions, generator], test_sequences, None)
            predictions = samples_of(reference_beliefs[:, positions, generator], test_sequences, None)
            grid[position_class, generator] = held_out_r_squared(test_beliefs, predictions)
    return grid


def shared_probe_test_mask(number_of_sequences: int) -> torch.Tensor:
    """Artemy Kolchinsky's split [sequence]: True for the test sequences."""
    return probing.split(number_of_sequences, PROBE_TEST_FRACTION, PROBE_SPLIT_SEED)


def shared_probe_r_squared(features: np.ndarray, targets: dict[str, np.ndarray],
                           is_test_sequence: torch.Tensor) -> dict[str, float | None]:
    """Artemy Kolchinsky's probe: one ridge map for all positions, its penalty chosen per target by leaving out one
    position at a time. features [sequence, position, feature], each target [sequence, position, coordinate];
    returns the R² of every target."""
    feature_tensor = torch.from_numpy(features)
    target_tensors = {name: torch.from_numpy(target) for name, target in targets.items()}
    all_targets = torch.cat(list(target_tensors.values()), dim=-1)
    target_sizes = [target.shape[-1] for target in target_tensors.values()]
    is_fitting_sequence = ~is_test_sequence
    sequence_weights = torch.ones(int(is_fitting_sequence.sum()), dtype=torch.float64)
    grams = probing.position_grams(feature_tensor[is_fitting_sequence], all_targets[is_fitting_sequence],
                                   sequence_weights)
    coefficients, _ = probing.fit_ridge_cv(grams, feature_tensor.shape[-1], target_sizes)
    predictions = feature_tensor[is_test_sequence] @ coefficients[1:] + coefficients[0]
    sample_weights = torch.ones(predictions.shape[0] * predictions.shape[1], dtype=torch.float64)
    scores = {}
    for (name, target), prediction in zip(target_tensors.items(), predictions.split(target_sizes, dim=-1)):
        test_target = rearrange(target[is_test_sequence], "sequence position state -> (sequence position) state")
        test_prediction = rearrange(prediction, "sequence position state -> (sequence position) state")
        scores[name] = probing.weighted_r2(test_target, test_prediction, sample_weights)
    return scores


def directions_used(values: np.ndarray) -> int:
    """values [sequence, position, coordinate] -> how many principal components hold 95% of their variance, after the
    mean at every position is removed. E.g. points spread along one line -> 1."""
    centred = values - values.mean(axis=0, keepdims=True)
    samples = rearrange(centred, "sequence position coordinate -> (sequence position) coordinate")
    eigenvalues = np.linalg.eigvalsh(samples.T @ samples)
    largest_first = np.sort(eigenvalues)[::-1]
    cumulative_share = np.cumsum(largest_first) / largest_first.sum()
    return int(np.searchsorted(cumulative_share, VARIANCE_SHARE) + 1)
