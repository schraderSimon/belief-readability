"""How much worse than Bayes the next roll of a die is predicted from each way of representing the belief.

Six predictions of the next roll are compared with the exact one, which is Bayes over the K dice of the pool. The
error of a prediction is the mean KL(exact ‖ prediction), in nats per roll:

    model                        the trained model's own prediction: its softmax over the six faces, renormalised
                                 without the beginning token. This is the model's excess loss.
    linearly read-out belief     the output of the dice figure's affine probe, fitted on the fitting sequences, taken
                                 as a belief: Σ_k (probe's belief in die k) * (face probabilities of die k)
    high-variance belief         the same with a probe that sees the residual stream only along its top principal
                                 components, as many as hold 95% of its variance after each position's mean is removed
                                 (the directions of the dice figure's panel (b), here of the fitting sequences)
    best linear belief           the same, but the belief is not a probe's output: it is the exact belief projected onto
                                 its top d principal components, d the model's width
                                 (experiments/dice_linear_ceiling.py). Only for K - 1 > d; with fewer dice the
                                 projection is the exact belief and the error 0.
                                 "Best" is in the squared error of the belief, not in this KL: another linear belief
                                 can predict better.
    infinite-dice rule           (3 + c_j) / (18 + n) from the face counts c: a learner that does not know the K dice
    uniform guessing             1/6 for every face: a learner that does not even count the rolls

A linear belief can have negative entries, and so can its prediction. Predictions from linear beliefs are therefore
clipped at 1e-12 and renormalised; the share of predictions with a clipped face is saved next to the error.
The read-out belief's error depends on this floor, because a clipped face that Bayes expects costs up to log(1e12) = 28
nats. E.g. K = 200, width 128: 1% of the predictions are clipped and make up 78% of the error, 0.0071; a floor of 1e-3
gives 0.0022. The high-variance belief depends on it more: 3% clipped there, 0.026 and 0.0060. The best linear belief's
predictions are never clipped.

    uv run python -m experiments.dice_prediction_error read             every K of the dice figure, all three widths
    uv run python -m experiments.dice_prediction_error read 1000 5000   only these K
    uv run python -m experiments.dice_prediction_error read-references  only the last two, into the files of `read`
    uv run python -m experiments.dice_prediction_error table

Sequences rolled with the K training dice, the 64000 of experiments/dice_long_runs.py, input positions 8-63 and the same
split: probes and principal components come from the fitting sequences, every error from the test sequences. Models
trained for 300,000 steps. Writes results/dice_prediction_error/K-<K>-64000-sequences-all-positions.json and table.md.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from einops import einsum, rearrange

from belief_readability.probes import activations, split_sequences
from belief_readability.processes.dice import FACES, INFINITELY_MANY, dice_pool, exact_next_roll, rolls_of_inputs
from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import choose_device, load_model, mean_divergence
from belief_readability.transformer import Transformer
from experiments.dice import READOUT_POSITIONS, WIDTHS
from experiments.dice_linear_ceiling import PrincipalComponents, principal_components
from experiments.dice_long_runs import (
    DICE_COUNTS,
    LONG_RUN_STEPS,
    Batch,
    DirectionSums,
    ReadoutSettings,
    batches_of,
    long_run,
    markdown_table,
    model_log_predictions,
    sums_device_of,
)
from experiments.dice_readout_size import (
    AffineMap,
    ProbeSums,
    affine_map_from_sums,
    r_squared_from_sums,
    readout_rolls,
)

DIRECTORY = RESULTS_DIRECTORY / "dice_prediction_error"
SMALLEST_PROBABILITY = 1e-12  # predictions from linear beliefs are clipped here

MODEL = "model"
LINEARLY_READ_OUT_BELIEF = "linearly read-out belief"
HIGH_VARIANCE_BELIEF = "high-variance belief"
BEST_LINEAR_BELIEF = "best linear belief"
INFINITE_DICE_RULE = "infinite-dice rule"
UNIFORM_GUESSING = "uniform guessing"
WIDTHS_PART = "widths"
ERROR = "KL"
CLIPPED_SHARE = "share of predictions clipped"
PROBE_R_SQUARED = "belief R² of the probe"
HIGH_VARIANCE_PROBE_R_SQUARED = "belief R² of the high-variance probe"
HIGH_VARIANCE_DIRECTIONS = "high-variance directions"


def has_best_linear_belief(number_of_dice: int, width: int) -> bool:
    """K beliefs sum to 1, so they vary in K - 1 dimensions. Only if these are more than the width is something lost."""
    return number_of_dice - 1 > width


class PredictionError:
    """The mean KL(exact ‖ prediction) and the share of clipped predictions, added up over batches of sequences."""

    def __init__(self):
        self.number_of_sequences = 0
        self.sum_of_divergences = 0.0  # over the sequences, of the mean over the positions
        self.sum_of_clipped_shares = 0.0  # the same for the share of the positions at which a face was clipped

    def add(self, exact: np.ndarray, prediction: np.ndarray) -> None:
        """exact and prediction [sequence, position, face]. The prediction is clipped and renormalised here.
        E.g. prediction (1.2, -0.2, 0, 0, 0, 0) -> five faces clipped, (1, 1e-12, 1e-12, ...) up to rounding."""
        is_clipped = (prediction < SMALLEST_PROBABILITY).any(axis=-1)  # [sequence, position]
        clipped = np.maximum(prediction, SMALLEST_PROBABILITY)
        renormalised = clipped / clipped.sum(axis=-1, keepdims=True)
        number_of_sequences = len(exact)
        self.number_of_sequences += number_of_sequences
        self.sum_of_divergences += number_of_sequences * mean_divergence(exact, np.log(renormalised))
        self.sum_of_clipped_shares += number_of_sequences * float(is_clipped.mean())

    def summary(self) -> dict[str, float]:
        return {ERROR: self.sum_of_divergences / self.number_of_sequences,
                CLIPPED_SHARE: self.sum_of_clipped_shares / self.number_of_sequences}


def next_roll_of_belief(belief: np.ndarray, dice: np.ndarray) -> np.ndarray:
    """Σ over the dice of belief * face probabilities. belief [sequence, position, die], dice [die, face].
    E.g. belief (0.75, 0.25) over the dice (0.5, 0.1, 0.1, 0.1, 0.1, 0.1) and a fair one -> face 0 has 0.417."""
    return einsum(belief, dice, "sequence position die, die face -> sequence position face")


def belief_read_by_probe(probe: AffineMap, features: np.ndarray) -> np.ndarray:
    """features [sequence, position, feature] -> [sequence, position, die]."""
    feature_mean, belief_mean, weights = probe
    # A matrix product, not einsum: with thousands of dice numpy's einsum is much slower.
    return belief_mean + (features - feature_mean) @ weights


def projected_belief(principal: PrincipalComponents, width: int, belief: torch.Tensor) -> torch.Tensor:
    """The exact belief [sequence, position, die] projected onto its top `width` principal components."""
    components = principal.components[:, :width]
    coordinates = einsum(belief - principal.mean, components,
                         "sequence position die, die component -> sequence position component")
    deviations = einsum(coordinates, components,
                        "sequence position component, die component -> sequence position die")
    return principal.mean + deviations


def add_to_sums(sums: ProbeSums, features: np.ndarray, belief: np.ndarray) -> None:
    """features [sequence, position, feature], belief [sequence, position, die]: every position is a sample."""
    features_of_samples = rearrange(features, "sequence position feature -> (sequence position) feature")
    belief_of_samples = rearrange(belief, "sequence position die -> (sequence position) die")
    sums.add(features_of_samples, belief_of_samples)


def features_of(model: Transformer, batch: Batch, model_device: str) -> np.ndarray:
    return activations(model, batch.inputs, READOUT_POSITIONS, model_device)


def sums_along_directions(sums: ProbeSums, directions: np.ndarray) -> ProbeSums:
    """The sums that the features' coordinates along the directions [feature, direction] would have given: with the
    coordinates z = directionsᵀ x, Σ z = directionsᵀ Σ x, Σ z zᵀ = directionsᵀ (Σ x xᵀ) directions and
    Σ z yᵀ = directionsᵀ Σ x yᵀ. E.g. the single direction (1, 0): the sums of the first feature alone."""
    products_with_coordinates = einsum(sums.features_times_features, directions,
                                       "feature other, other direction -> feature direction")
    return ProbeSums(
        number_of_samples=sums.number_of_samples,
        sum_of_features=einsum(directions, sums.sum_of_features, "feature direction, feature -> direction"),
        sum_of_beliefs=sums.sum_of_beliefs,
        sum_of_squared_beliefs=sums.sum_of_squared_beliefs,
        features_times_features=einsum(directions, products_with_coordinates,
                                       "feature direction, feature other -> direction other"),
        features_times_beliefs=directions.T @ sums.features_times_beliefs,
    )


def probe_along_directions(sums: ProbeSums, directions: np.ndarray) -> AffineMap:
    """The affine probe fitted on the features' coordinates along the directions [feature, direction], written as a map
    from the features themselves: coordinates @ weights = features @ (directions @ weights)."""
    _, belief_mean, weights_of_coordinates = affine_map_from_sums(sums_along_directions(sums, directions))
    feature_mean = sums.sum_of_features / sums.number_of_samples
    return feature_mean, belief_mean, directions @ weights_of_coordinates


@dataclass
class ProbesOfModel:
    """Both map the residual stream onto the belief."""
    full: AffineMap
    high_variance: AffineMap  # sees the residual stream only along its high-variance directions
    number_of_directions: int


def fitted_probes(models: dict[int, Transformer], rolls: np.ndarray, fitting_sequences: np.ndarray,
                  number_of_dice: int, model_device: str) -> dict[int, ProbesOfModel]:
    """{width: the probes of that model}."""
    device = sums_device_of(model_device)
    sums_of_widths = {width: ProbeSums.of_no_samples(width, number_of_dice) for width in models}
    direction_sums_of_widths = {width: DirectionSums(width, device) for width in models}
    for batch in batches_of(rolls, fitting_sequences, number_of_dice, device):
        belief = batch.belief.cpu().numpy()
        for width, model in models.items():
            features = features_of(model, batch, model_device)
            add_to_sums(sums_of_widths[width], features, belief)
            direction_sums_of_widths[width].add(torch.as_tensor(features, device=device))
    probes = {}
    for width, sums in sums_of_widths.items():
        directions = direction_sums_of_widths[width].components_used().cpu().numpy()
        probes[width] = ProbesOfModel(full=affine_map_from_sums(sums),
                                      high_variance=probe_along_directions(sums, directions),
                                      number_of_directions=directions.shape[1])
    return probes


def reference_errors(rolls: np.ndarray, number_of_dice: int, device: str) -> dict[str, dict[str, float]]:
    """{"infinite-dice rule": {"KL": ...}, "uniform guessing": {"KL": ...}} on the test sequences. Neither needs a
    model. E.g. Bayes sure of the die (0.5, 0.1, 0.1, 0.1, 0.1, 0.1): uniform guessing has the error
    0.5 log(0.5 * 6) + 5 * 0.1 log(0.1 * 6) = 0.294."""
    dice = dice_pool()[:number_of_dice]
    _, test_sequences = split_sequences(len(rolls))
    error_of_infinite_dice_rule = PredictionError()
    error_of_uniform_guessing = PredictionError()
    for batch in batches_of(rolls, test_sequences, number_of_dice, device):
        exact = next_roll_of_belief(batch.belief.cpu().numpy(), dice)
        rolls_of_batch = rolls_of_inputs(batch.inputs)
        infinite_dice_rule = exact_next_roll(rolls_of_batch, INFINITELY_MANY)[:, READOUT_POSITIONS]
        error_of_infinite_dice_rule.add(exact, infinite_dice_rule)
        uniform_guessing = np.full(exact.shape, 1 / FACES)
        error_of_uniform_guessing.add(exact, uniform_guessing)
    return {INFINITE_DICE_RULE: error_of_infinite_dice_rule.summary(),
            UNIFORM_GUESSING: error_of_uniform_guessing.summary()}


@torch.no_grad()
def prediction_errors(models: dict[int, Transformer], rolls: np.ndarray, number_of_dice: int,
                      model_device: str) -> dict:
    """models {width: trained model}, rolls [sequence, roll] ->
    {"infinite-dice rule": {"KL": ...}, "uniform guessing": {"KL": ...},
    "widths": {width: {"model": {"KL": ...}, "linearly read-out belief": ...}}}.
    The probes' belief R² on the test sequences is there to check them against the dice tables (A, training dice)."""
    device = sums_device_of(model_device)
    dice = dice_pool()[:number_of_dice]
    fitting_sequences, test_sequences = split_sequences(len(rolls))
    probes = fitted_probes(models, rolls, fitting_sequences, number_of_dice, model_device)
    principal = None
    if has_best_linear_belief(number_of_dice, min(models)):
        principal = principal_components(rolls, fitting_sequences, number_of_dice, device)

    errors_of_widths = {}
    test_sums_of_widths = {}
    for width in models:
        errors_of_widths[width] = {MODEL: PredictionError(), LINEARLY_READ_OUT_BELIEF: PredictionError(),
                                   HIGH_VARIANCE_BELIEF: PredictionError()}
        if has_best_linear_belief(number_of_dice, width):
            errors_of_widths[width][BEST_LINEAR_BELIEF] = PredictionError()
        test_sums_of_widths[width] = ProbeSums.of_no_samples(width, number_of_dice)

    for batch in batches_of(rolls, test_sequences, number_of_dice, device):
        belief = batch.belief.cpu().numpy()
        exact = next_roll_of_belief(belief, dice)
        rolls_of_batch = rolls_of_inputs(batch.inputs)
        for width, model in models.items():
            errors = errors_of_widths[width]
            log_prediction = model_log_predictions(model, rolls_of_batch, model_device)[:, READOUT_POSITIONS]
            errors[MODEL].add(exact, np.exp(log_prediction))
            features = features_of(model, batch, model_device)
            belief_read = belief_read_by_probe(probes[width].full, features)
            errors[LINEARLY_READ_OUT_BELIEF].add(exact, next_roll_of_belief(belief_read, dice))
            high_variance_belief = belief_read_by_probe(probes[width].high_variance, features)
            errors[HIGH_VARIANCE_BELIEF].add(exact, next_roll_of_belief(high_variance_belief, dice))
            add_to_sums(test_sums_of_widths[width], features, belief)
            if BEST_LINEAR_BELIEF in errors:
                best_linear_belief = projected_belief(principal, width, batch.belief).cpu().numpy()
                errors[BEST_LINEAR_BELIEF].add(exact, next_roll_of_belief(best_linear_belief, dice))

    results = {**reference_errors(rolls, number_of_dice, device), WIDTHS_PART: {}}
    for width, errors in errors_of_widths.items():
        results_of_width = {prediction: error.summary() for prediction, error in errors.items()}
        test_sums = test_sums_of_widths[width]
        results_of_width[PROBE_R_SQUARED] = r_squared_from_sums(probes[width].full, test_sums)
        results_of_width[HIGH_VARIANCE_PROBE_R_SQUARED] = r_squared_from_sums(probes[width].high_variance, test_sums)
        results_of_width[HIGH_VARIANCE_DIRECTIONS] = probes[width].number_of_directions
        results[WIDTHS_PART][width] = results_of_width
    return results


def path_of(number_of_dice: int) -> Path:
    return DIRECTORY / f"K-{number_of_dice}{ReadoutSettings().file_name_part}.json"


def read_prediction_errors(number_of_dice: int) -> None:
    model_device = choose_device()
    models = {}
    for width in WIDTHS:
        width_part = "" if width == WIDTHS[0] else f"-width-{width}"
        condition = long_run(f"K-{number_of_dice}{width_part}")
        checkpoints = condition.run_directory / "checkpoints"
        models[width] = load_model(condition.model_config, checkpoints, LONG_RUN_STEPS, model_device)
    rolls = readout_rolls(number_of_dice, ReadoutSettings().number_of_sequences)
    results = prediction_errors(models, rolls, number_of_dice, model_device)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    path_of(number_of_dice).write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"K = {number_of_dice}: {results}", flush=True)


def read_reference_errors(number_of_dice: int) -> None:
    """Writes the two errors that need no model into the file that `read` has written, and keeps the rest of it."""
    rolls = readout_rolls(number_of_dice, ReadoutSettings().number_of_sequences)
    references = reference_errors(rolls, number_of_dice, sums_device_of(choose_device()))
    saved_results = json.loads(path_of(number_of_dice).read_text())
    results = {**references, WIDTHS_PART: saved_results[WIDTHS_PART]}
    path_of(number_of_dice).write_text(json.dumps(results, indent=1, ensure_ascii=False))
    print(f"K = {number_of_dice}: {references}", flush=True)


def formatted_error(error: dict[str, float] | None) -> str:
    """Three significant digits, because the errors span several powers of ten. E.g. 0.000123 -> "1.23e-04"."""
    return "–" if error is None else f"{error[ERROR]:.2e}"


def formatted_share(error: dict[str, float] | None) -> str:
    return "–" if error is None else f"{100 * error[CLIPPED_SHARE]:.2f}%"


def write_table() -> None:
    columns = ["K", MODEL, LINEARLY_READ_OUT_BELIEF, HIGH_VARIANCE_BELIEF, HIGH_VARIANCE_DIRECTIONS,
               BEST_LINEAR_BELIEF, INFINITE_DICE_RULE, UNIFORM_GUESSING, "clipped: read-out belief",
               "clipped: high-variance belief", "clipped: best linear belief"]
    lines = [
        "# The prediction error of each way of representing the belief",
        "",
        "Mean KL(exact next-roll distribution of Bayes over the K dice ‖ prediction), in nats per roll, on the test"
        f" sequences of {ReadoutSettings().number_of_sequences} rolled with the training dice, input positions 8-63;"
        " models trained for 300,000 steps. The high-variance belief is read from the residual stream's top principal"
        " components only, those that hold 95% of its variance (each position's mean removed, fitting sequences); their"
        " number is in the next column. The best linear belief is the exact belief projected onto its top"
        " principal components, as many as the width; – where K - 1 <= width, because it is then exact (error 0)."
        f" Clipped: the share of predictions in which a face had less than {SMALLEST_PROBABILITY}. See"
        " experiments/dice_prediction_error.py.",
        "",
    ]
    for width in WIDTHS:
        rows = []
        for number_of_dice in DICE_COUNTS:
            results = json.loads(path_of(number_of_dice).read_text())
            errors = results[WIDTHS_PART][str(width)]
            best_linear_belief = errors.get(BEST_LINEAR_BELIEF)
            row = [
                str(number_of_dice),
                formatted_error(errors[MODEL]),
                formatted_error(errors[LINEARLY_READ_OUT_BELIEF]),
                formatted_error(errors[HIGH_VARIANCE_BELIEF]),
                str(errors[HIGH_VARIANCE_DIRECTIONS]),
                formatted_error(best_linear_belief),
                formatted_error(results[INFINITE_DICE_RULE]),
                formatted_error(results[UNIFORM_GUESSING]),
                formatted_share(errors[LINEARLY_READ_OUT_BELIEF]),
                formatted_share(errors[HIGH_VARIANCE_BELIEF]),
                formatted_share(best_linear_belief),
            ]
            rows.append(row)
        lines.extend(markdown_table(f"Width {width}", columns, rows))
    (DIRECTORY / "table.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    read_parser = commands.add_parser("read")
    read_parser.add_argument("dice_counts", nargs="*", type=int, default=DICE_COUNTS)
    references_parser = commands.add_parser("read-references")
    references_parser.add_argument("dice_counts", nargs="*", type=int, default=DICE_COUNTS)
    commands.add_parser("table")
    arguments = parser.parse_args()
    if arguments.command == "table":
        write_table()
    elif arguments.command == "read-references":
        for number_of_dice in arguments.dice_counts:
            read_reference_errors(number_of_dice)
    else:
        for number_of_dice in arguments.dice_counts:
            read_prediction_errors(number_of_dice)


if __name__ == "__main__":
    main()
