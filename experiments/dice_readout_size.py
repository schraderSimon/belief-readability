"""Is the belief probe on the dice limited by the number of readout sequences?

The readout of experiments/dice.py fits its affine probe on 1600 readout sequences and tests it on the other 400.
With many dice the map has many outputs, and its R² on the sequences it was fitted on is well above its held-out R².
Then the held-out R² says something about the number of readout sequences too, not only about the model. This script
repeats the readout with 16000 sequences (12800 to fit, 3200 to test) and gives, for 2000 and for 16000 sequences:

    held out             R² on the test sequences, as in the dice figure
    fitting sequences    R² of the same map on the sequences it was fitted on

More sequences raise the first and lower the second; the R² that infinitely many sequences would give lies between
them. Everything else is as in the dice figure: final-layer residual stream, input positions 8-63, one affine map for
all positions, samples at which one die has a belief above 0.99 left out, 80% of the sequences to fit.

This check, on the earlier models (seed 0) and the first six runs of 300,000 steps, is why the dice figure is now read
with 16000 sequences (experiments/dice_long_runs.py, whose table compares both sizes for every 300,000-step run).

The 2000 sequences are those of experiments/dice.py; the 16000 are new ones with a seed of their own. The beliefs of
16000 sequences over 5000 dice take 35 GB, so the sequences are read in batches and only sums over the samples are kept
(ProbeSums), from which the map is fitted and scored.

    BELIEF_READABILITY_RUNS=<folder of the seed-0 runs> uv run python -m experiments.dice_readout_size trained
    BELIEF_READABILITY_RUNS=<folder of the seed-1 runs> uv run python -m experiments.dice_readout_size trained
    uv run python -m experiments.dice_readout_size null-model
    uv run python -m experiments.dice_readout_size table

`trained` reads every model whose run is in the runs folder and names the ones it does not find. Writes
results/dice_readout_size/<model>.json: {"number of dice", "fraction dropped": {number of sequences: share},
"belief R²": {reader: {number of sequences: {"held out", "fitting sequences"}}}}, with the readers "trained",
"untrained", "counts only", or "seed 0", ... for the null model. A file that exists is not computed again. `table`
writes results/dice_readout_size/table.md.
"""

import argparse
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from einops import einsum, reduce

from belief_readability.null_model.null_model import SEEDS, random_network
from belief_readability.probes import CONSTANT_BELIEF_TOLERANCE, RIDGE_PENALTY, activations, split_sequences
from belief_readability.processes.dice import sample_rolls
from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import choose_device, final_step_of, load_model
from experiments.dice import (
    NULL_MODEL_DICE_COUNTS,
    READOUT_POSITIONS,
    READOUT_SEED,
    READOUT_SEQUENCES,
    SEED_OF_DICE_COUNT,
    Condition,
    ReadoutData,
    null_model_of,
)
from experiments.unseen_dice import COUNTS_ONLY, TRAINED, UNTRAINED, AffineMap, has_run, trained_conditions

DIRECTORY = RESULTS_DIRECTORY / "dice_readout_size"
MANY_READOUT_SEQUENCES = 16000
SEED_OF_MANY_READOUT_SEQUENCES = 76543
READOUT_SIZES = [READOUT_SEQUENCES, MANY_READOUT_SEQUENCES]
SEQUENCES_PER_BATCH = 500  # their beliefs over 5000 dice take 1 GB
NULL_MODEL_DICE_COUNTS_READ = NULL_MODEL_DICE_COUNTS + [5000]

HELD_OUT = "held out"
FITTING_SEQUENCES = "fitting sequences"
SEQUENCE_SETS = [HELD_OUT, FITTING_SEQUENCES]

# The features [sequence, readout position, feature] that every reader of a model gives on readout sequences.
FeaturesOfReaders = Callable[[ReadoutData], dict[str, np.ndarray]]


@dataclass
class ProbeSums:
    """Sums over samples (features x, belief y) that are enough to fit the affine probe and to compute its R²,
    so that the samples themselves need not be kept. Batches of samples are added one after the other.

    E.g. the two samples x = (1, 2), y = (0.25, 0.75) and x = (3, 4), y = (0.5, 0.5): 2 samples, sum of features
    (4, 6), sum of beliefs (0.75, 1.25), sum of squared beliefs 0.0625 + 0.5625 + 0.25 + 0.25 = 1.125,
    features_times_features [[10, 14], [14, 20]], features_times_beliefs [[1.75, 2.25], [2.5, 3.5]]."""
    number_of_samples: int
    sum_of_features: np.ndarray  # [feature]
    sum_of_beliefs: np.ndarray  # [state]
    sum_of_squared_beliefs: float  # over the samples and the states
    features_times_features: np.ndarray  # [feature, feature]: the sum over the samples of x xᵀ
    features_times_beliefs: np.ndarray  # [feature, state]: the sum over the samples of x yᵀ

    @classmethod
    def of_no_samples(cls, number_of_features: int, number_of_states: int) -> "ProbeSums":
        return cls(
            number_of_samples=0,
            sum_of_features=np.zeros(number_of_features),
            sum_of_beliefs=np.zeros(number_of_states),
            sum_of_squared_beliefs=0.0,
            features_times_features=np.zeros((number_of_features, number_of_features)),
            features_times_beliefs=np.zeros((number_of_features, number_of_states)),
        )

    def add(self, features: np.ndarray, beliefs: np.ndarray) -> None:
        """features [sample, feature], beliefs [sample, state]."""
        self.number_of_samples += len(features)
        self.sum_of_features += reduce(features, "sample feature -> feature", "sum")
        self.sum_of_beliefs += reduce(beliefs, "sample state -> state", "sum")
        self.sum_of_squared_beliefs += float(einsum(beliefs, beliefs, "sample state, sample state ->"))
        # Matrix products, not einsum: with thousands of dice these two take most of the time, and numpy's einsum
        # is much slower for them.
        self.features_times_features += features.T @ features
        self.features_times_beliefs += features.T @ beliefs


def affine_map_from_sums(sums: ProbeSums) -> AffineMap:
    """The map that probes.fit_affine_map fits on the samples, from their sums: feature_mean [feature], belief_mean
    [state] and weights [feature, state] of beliefs ≈ belief_mean + (features - feature_mean) @ weights.

    The sums of products are of the features as they are; those of the centred features follow from
    Σ (x - mean)(x - mean)ᵀ = Σ x xᵀ - n mean meanᵀ   and   Σ (x - mean) yᵀ = Σ x yᵀ - mean (Σ y)ᵀ.
    E.g. the samples (x, y) = (0, 1), (1, 3), (2, 5) -> feature mean 1, belief mean 3, weight (13 - 9) / (5 - 3) = 2."""
    feature_mean = sums.sum_of_features / sums.number_of_samples
    belief_mean = sums.sum_of_beliefs / sums.number_of_samples
    square_of_feature_mean = einsum(feature_mean, feature_mean, "feature, other -> feature other")
    gram = sums.features_times_features - sums.number_of_samples * square_of_feature_mean
    penalty = RIDGE_PENALTY * np.trace(gram) / len(gram)
    feature_mean_times_beliefs = einsum(feature_mean, sums.sum_of_beliefs, "feature, state -> feature state")
    centred_features_times_beliefs = sums.features_times_beliefs - feature_mean_times_beliefs
    weights = np.linalg.solve(gram + penalty * np.eye(len(gram)), centred_features_times_beliefs)
    return feature_mean, belief_mean, weights


def r_squared_from_sums(affine_map: AffineMap, sums: ProbeSums) -> float | None:
    """What probes.held_out_r_squared gives for the map's predictions on the samples behind `sums`, which need not
    be the samples the map was fitted on. None when the beliefs do not vary.

    The prediction is constant + x @ weights, so the sum of squared errors is
    Σ |y|² - 2 Σ y · prediction + Σ |prediction|², and both sums with the prediction follow from the sums.
    E.g. the map of affine_map_from_sums' example on its own three samples: every error is 0 -> R² = 1."""
    feature_mean, belief_mean, weights = affine_map
    number_of_samples = sums.number_of_samples
    constant = belief_mean - feature_mean @ weights  # [state]
    sum_of_weighted_features = sums.sum_of_features @ weights  # [state]: Σ x @ weights

    beliefs_times_constant = sums.sum_of_beliefs @ constant
    beliefs_times_weighted_features = einsum(weights, sums.features_times_beliefs,
                                             "feature state, feature state ->")
    beliefs_times_predictions = beliefs_times_constant + beliefs_times_weighted_features

    squared_constant = number_of_samples * (constant @ constant)
    constant_times_weighted_features = constant @ sum_of_weighted_features
    features_times_weighted_features = sums.features_times_features @ weights  # [feature, state]
    squared_weighted_features = einsum(weights, features_times_weighted_features,
                                       "feature state, feature state ->")
    squared_predictions = squared_constant + 2 * constant_times_weighted_features + squared_weighted_features

    residual_sum_of_squares = sums.sum_of_squared_beliefs - 2 * beliefs_times_predictions + squared_predictions
    squared_sum_of_beliefs = sums.sum_of_beliefs @ sums.sum_of_beliefs
    total_sum_of_squares = sums.sum_of_squared_beliefs - squared_sum_of_beliefs / number_of_samples
    number_of_values = number_of_samples * len(sums.sum_of_beliefs)
    root_mean_square_deviation = np.sqrt(max(total_sum_of_squares, 0.0) / number_of_values)
    if root_mean_square_deviation < CONSTANT_BELIEF_TOLERANCE:
        return None
    return float(1 - residual_sum_of_squares / total_sum_of_squares)


def readout_rolls(number_of_dice: int, number_of_sequences: int) -> np.ndarray:
    """rolls [sequence, roll] with the K dice. 2000 sequences: those of the dice figure. 16000: new ones."""
    seed_of_dice_count = SEED_OF_DICE_COUNT[number_of_dice]
    if number_of_sequences == READOUT_SEQUENCES:
        return sample_rolls(number_of_dice, READOUT_SEQUENCES, [READOUT_SEED, seed_of_dice_count])
    return sample_rolls(number_of_dice, number_of_sequences, [SEED_OF_MANY_READOUT_SEQUENCES, seed_of_dice_count])


def belief_r_squared_of_readers(number_of_dice: int, rolls: np.ndarray,
                                features_of_readers: FeaturesOfReaders) -> tuple[dict[str, dict], float]:
    """({reader: {"held out": R², "fitting sequences": R²}}, the share of the samples that the 0.99 rule leaves out).

    The sequences are split as in the dice figure (probes.split_sequences) and read in batches. Every batch adds its
    kept samples to the sums of the fitting sequences or to those of the test sequences. One map per reader is fitted
    from the first sums and scored on both."""
    _, test_sequences = split_sequences(len(rolls))
    is_test_sequence = np.zeros(len(rolls), dtype=bool)
    is_test_sequence[test_sequences] = True

    sums_of_readers = {}
    number_of_samples = 0
    number_of_kept_samples = 0
    for start in range(0, len(rolls), SEQUENCES_PER_BATCH):
        batch = slice(start, start + SEQUENCES_PER_BATCH)
        data = ReadoutData(number_of_dice, rolls[batch])
        is_test_sample = data.kept & is_test_sequence[batch, None]  # [sequence, position]
        is_fitting_sample = data.kept & ~is_test_sequence[batch, None]
        test_beliefs = data.belief[is_test_sample]  # [sample, state]
        fitting_beliefs = data.belief[is_fitting_sample]
        number_of_samples += data.kept.size
        number_of_kept_samples += int(data.kept.sum())
        for reader, features in features_of_readers(data).items():
            if reader not in sums_of_readers:
                number_of_features = features.shape[-1]
                sums_of_readers[reader] = {
                    HELD_OUT: ProbeSums.of_no_samples(number_of_features, number_of_dice),
                    FITTING_SEQUENCES: ProbeSums.of_no_samples(number_of_features, number_of_dice),
                }
            sums_of_readers[reader][HELD_OUT].add(features[is_test_sample], test_beliefs)
            sums_of_readers[reader][FITTING_SEQUENCES].add(features[is_fitting_sample], fitting_beliefs)

    r_squared_of_readers = {}
    for reader, sums_of_sequence_sets in sums_of_readers.items():
        affine_map = affine_map_from_sums(sums_of_sequence_sets[FITTING_SEQUENCES])
        r_squared_of_readers[reader] = {}
        for sequence_set in SEQUENCE_SETS:
            r_squared_of_readers[reader][sequence_set] = r_squared_from_sums(affine_map,
                                                                             sums_of_sequence_sets[sequence_set])
    fraction_dropped = 1 - number_of_kept_samples / number_of_samples
    return r_squared_of_readers, fraction_dropped


def readouts_of_every_size(number_of_dice: int, features_of_readers: FeaturesOfReaders) -> dict:
    """What a model's file holds: the readout with 2000 and with 16000 sequences."""
    readouts = {"number of dice": number_of_dice, "fraction dropped": {}, "belief R²": {}}
    for number_of_sequences in READOUT_SIZES:
        rolls = readout_rolls(number_of_dice, number_of_sequences)
        r_squared_of_readers, fraction_dropped = belief_r_squared_of_readers(number_of_dice, rolls,
                                                                             features_of_readers)
        readouts["fraction dropped"][str(number_of_sequences)] = fraction_dropped
        for reader, r_squared in r_squared_of_readers.items():
            if reader not in readouts["belief R²"]:
                readouts["belief R²"][reader] = {}
            readouts["belief R²"][reader][str(number_of_sequences)] = r_squared
    return readouts


def path_of_condition(condition: Condition) -> Path:
    """E.g. K-4-seed-0.json, K-100-width-256-seed-0.json, K-5000-steps-300000-seed-1.json."""
    return DIRECTORY / f"{condition.name}-seed-{condition.seed}.json"


def path_of_null_model(number_of_dice: int) -> Path:
    return DIRECTORY / f"null-model-K-{number_of_dice}.json"


def write_readouts(path: Path, readouts: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(readouts, indent=1, ensure_ascii=False))
    print(f"{path.stem}: {readouts}", flush=True)


def read_trained_models() -> None:
    device = choose_device()
    for condition in trained_conditions():
        path = path_of_condition(condition)
        if path.exists() or not has_run(condition):
            continue
        checkpoints = condition.run_directory / "checkpoints"
        last_step = final_step_of(condition.run_directory)
        trained_model = load_model(condition.model_config, checkpoints, last_step, device)
        untrained_model = load_model(condition.model_config, checkpoints, 0, device)

        def features_of_readers(data: ReadoutData) -> dict[str, np.ndarray]:
            return {
                TRAINED: activations(trained_model, data.inputs, READOUT_POSITIONS, device),
                UNTRAINED: activations(untrained_model, data.inputs, READOUT_POSITIONS, device),
                COUNTS_ONLY: data.counts.astype(np.float64),
            }

        write_readouts(path, readouts_of_every_size(condition.number_of_dice, features_of_readers))


def read_null_models() -> None:
    """The null model of the dice figure (covariance rule, 5 random networks), also for K = 5000."""
    device = choose_device()
    for number_of_dice in NULL_MODEL_DICE_COUNTS_READ:
        path = path_of_null_model(number_of_dice)
        if path.exists():
            continue
        null_model = null_model_of(number_of_dice)
        model_config = Condition(number_of_dice).model_config

        def features_of_readers(data: ReadoutData) -> dict[str, np.ndarray]:
            predictions = null_model.predictions(data.inputs)
            features = {}
            for seed in SEEDS:
                network = random_network(model_config, seed, device)
                fixed = null_model.fixed_attention(network, seed, predictions, device)
                features[f"seed {seed}"] = activations(network, data.inputs, READOUT_POSITIONS, device, fixed)
            return features

        write_readouts(path, readouts_of_every_size(number_of_dice, features_of_readers))


def formatted(score: float | None) -> str:
    return "–" if score is None else f"{score:.3f}"


def table_of(title: str, rows: list[str]) -> list[str]:
    columns = ["model", "K"]
    for number_of_sequences in READOUT_SIZES:
        for sequence_set in SEQUENCE_SETS:
            columns.append(f"{sequence_set}, {number_of_sequences}")
    header = "| " + " | ".join(columns) + " |"
    separator = "|" + "---|" * len(columns)
    return [f"## {title}", "", header, separator, *rows, ""]


def table_row(model: str, number_of_dice: int, scores: dict[str, dict[str, str]]) -> str:
    """scores {number of sequences: {sequence set: the cell's text}}."""
    cells = [model, str(number_of_dice)]
    for number_of_sequences in READOUT_SIZES:
        for sequence_set in SEQUENCE_SETS:
            cells.append(scores[str(number_of_sequences)][sequence_set])
    return "| " + " | ".join(cells) + " |"


def formatted_scores(scores: dict[str, dict[str, float | None]]) -> dict[str, dict[str, str]]:
    return {number_of_sequences: {sequence_set: formatted(score) for sequence_set, score in of_sequence_sets.items()}
            for number_of_sequences, of_sequence_sets in scores.items()}


def mean_and_deviation_over_seeds(scores_of_seeds: dict[str, dict]) -> dict[str, dict[str, str]]:
    """{seed: {number of sequences: {sequence set: R²}}} -> the same without the seed, each cell "mean ± s.d."."""
    summary = {}
    for number_of_sequences in READOUT_SIZES:
        summary[str(number_of_sequences)] = {}
        for sequence_set in SEQUENCE_SETS:
            values = [scores[str(number_of_sequences)][sequence_set] for scores in scores_of_seeds.values()]
            summary[str(number_of_sequences)][sequence_set] = f"{np.mean(values):.3f} ± {np.std(values):.3f}"
    return summary


def write_table() -> None:
    """One table per reader, a row per model that has been read."""
    rows_of_reader = {TRAINED: [], UNTRAINED: [], COUNTS_ONLY: []}
    dice_counts_with_counts_only = set()
    for condition in trained_conditions():
        path = path_of_condition(condition)
        if not path.exists():
            continue
        readouts = json.loads(path.read_text())
        for reader in [TRAINED, UNTRAINED, COUNTS_ONLY]:
            if reader == COUNTS_ONLY:  # the same for every model with this K
                if condition.number_of_dice in dice_counts_with_counts_only:
                    continue
                dice_counts_with_counts_only.add(condition.number_of_dice)
            model = "six face counts" if reader == COUNTS_ONLY else path.stem
            scores = formatted_scores(readouts["belief R²"][reader])
            rows_of_reader[reader].append(table_row(model, condition.number_of_dice, scores))
    null_model_rows = []
    for number_of_dice in NULL_MODEL_DICE_COUNTS_READ:
        path = path_of_null_model(number_of_dice)
        if not path.exists():
            continue
        scores = mean_and_deviation_over_seeds(json.loads(path.read_text())["belief R²"])
        null_model_rows.append(table_row(path.stem, number_of_dice, scores))
    lines = [
        "# Belief R² on the dice with 2000 and with 16000 readout sequences",
        "",
        "Held out: R² on the test sequences (20%), as in the dice figure. Fitting sequences: R² of the same map on the"
        " sequences it was fitted on (80%). See experiments/dice_readout_size.py.",
        "",
        *table_of("Trained models", rows_of_reader[TRAINED]),
        *table_of("Null model (mean ± s.d. over 5 seeds)", null_model_rows),
        *table_of("Untrained models (step 0 of the runs)", rows_of_reader[UNTRAINED]),
        *table_of("Counts only", rows_of_reader[COUNTS_ONLY]),
    ]
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    (DIRECTORY / "table.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["trained", "null-model", "table"])
    command = parser.parse_args().command
    if command == "trained":
        read_trained_models()
    elif command == "null-model":
        read_null_models()
    else:
        write_table()


if __name__ == "__main__":
    main()
