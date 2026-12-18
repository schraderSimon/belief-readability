"""Unseen dice: is the belief over the K training dice still readable when the die is none of them?

The dice readout (experiments/dice.py) only reads sequences rolled with one of the K training dice. Here every readout
sequence is rolled with a new die, drawn from the Dirichlet distribution that the pool was drawn from: 2000 sequences,
the same for every K. The target stays the belief over the K training dice with a uniform prior, now computed from
these rolls: the belief of a learner who wrongly assumes that the die is one of the K.

Three belief R² per model, all with the probe of the dice figure (final-layer residual stream, input positions 8-63,
one affine map for all positions, fitted on 80% of the sequences and scored on the other 20%; positions at which one
die has a belief above 0.99 are left out):
    A   fit and test on training dice               the dice figure's number
    B   fit and test on unseen dice
    C   fit on training dice, test on unseen dice   the map of A, scored on the test samples of B
The residual stream of a model that holds the belief over the K dice as a linear function gives A = B = C = 1. The
fraction dropped is the share of all samples (sequence, position) that the 0.99 rule leaves out.

Next-roll loss on the unseen-dice sequences: the mean over the sequences of -log P(the roll that comes next), in
nats, at every input position 8-63, for three predictions:
    model                    the trained model
    Bayes over the K dice    the exact prediction if the die were one of the K
    infinite-dice rule       (3 + c_j) / (18 + n) from the face counts c: the exact prediction for a new die, so no
                             prediction has a lower expected loss on these sequences

Models: the 20 earlier models with finitely many dice (seed 0, stopped early, at most 100k steps), the runs of
300,000 steps (seed 1) at K = 100, ..., 5000 and width 128, each of them also untrained (step 0), the counts-only
reference (the same map from the six exact face counts), and the null model (covariance rule, 5 seeds; its injected
prediction is the exact prediction for K dice on the sequence it reads, also on unseen dice).

The dice figure and the dice tables show the same readouts of all the 300,000-step runs with 16000 sequences, made by
experiments/dice_long_runs.py, which reproduces this script's numbers when it is given these 2000 sequences.

    BELIEF_READABILITY_RUNS=<folder of the seed-0 runs> uv run python -m experiments.unseen_dice trained
    BELIEF_READABILITY_RUNS=<folder of the seed-1 runs> uv run python -m experiments.unseen_dice trained
    uv run python -m experiments.unseen_dice null-model
    BELIEF_READABILITY_RUNS=<folder of the runs> uv run python -m experiments.unseen_dice losses     (both folders)
    uv run python -m experiments.unseen_dice table

`trained` and `losses` read every model whose run is in the runs folder and name the ones they do not find. Writes
results/unseen_dice/<model>.json: {"number of dice", "fraction dropped": {training dice, unseen dice}, "belief R²":
{reader: {A, B, C by their long names}}}, with the readers "trained", "untrained", "counts only", or "seed 0", ... for
the null model; and results/unseen_dice/losses/<model>.json: {"number of dice", "input positions", "next-roll loss":
{prediction: one loss per position}}. A file that exists is not computed again. `table` writes
results/unseen_dice/table.md.
"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch

from belief_readability.null_model.null_model import SEEDS, random_network
from belief_readability.probes import activations, fit_affine_map, held_out_r_squared, samples_of
from belief_readability.processes.dice import FACES, INFINITELY_MANY, exact_next_roll, model_inputs, sample_rolls
from belief_readability.settings import RESULTS_DIRECTORY, RUNS_DIRECTORY
from belief_readability.training import choose_device, final_step_of, load_model
from belief_readability.transformer import Transformer
from experiments.dice import (
    NULL_MODEL_DICE_COUNTS,
    READOUT_POSITIONS,
    READOUT_SEQUENCES,
    Condition,
    ReadoutData,
    all_conditions,
    null_model_of,
)

DIRECTORY = RESULTS_DIRECTORY / "unseen_dice"
UNSEEN_DICE_READOUT_SEED = 65432

LONG_RUN_DICE_COUNTS = [100, 200, 500, 1000, 2000, 5000]
LONG_RUN_STEPS = 300_000
LONG_RUN_SEED = 1

TRAINING_DICE = "training dice"
UNSEEN_DICE = "unseen dice"
FIT_AND_TEST_ON_TRAINING_DICE = "fit and test on training dice"  # A
FIT_AND_TEST_ON_UNSEEN_DICE = "fit and test on unseen dice"  # B
FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE = "fit on training dice, test on unseen dice"  # C
PROBES = [FIT_AND_TEST_ON_TRAINING_DICE, FIT_AND_TEST_ON_UNSEEN_DICE, FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE]

TRAINED = "trained"
UNTRAINED = "untrained"
COUNTS_ONLY = "counts only"

MODEL = "model"
BAYES_OVER_THE_DICE = "Bayes over the K dice"
INFINITE_DICE_RULE = "infinite-dice rule"
PREDICTIONS = [MODEL, BAYES_OVER_THE_DICE, INFINITE_DICE_RULE]

AffineMap = tuple[np.ndarray, np.ndarray, np.ndarray]  # feature mean, belief mean, weights (probes.fit_affine_map)
# The features [sequence, readout position, feature] that every reader of a model gives on readout sequences.
FeaturesOfReaders = Callable[[ReadoutData], dict[str, np.ndarray]]


def unseen_dice_rolls() -> np.ndarray:
    """rolls [sequence, roll]: 2000 sequences, each rolled with a die of its own that is not in the pool."""
    return sample_rolls(INFINITELY_MANY, READOUT_SEQUENCES, UNSEEN_DICE_READOUT_SEED)


def unseen_dice_readout_data(number_of_dice: int) -> ReadoutData:
    """The unseen-dice sequences with the belief over the K dice. The rolls do not depend on K."""
    return ReadoutData(number_of_dice, unseen_dice_rolls())


def fitted_map(data: ReadoutData, features: np.ndarray) -> AffineMap:
    """The dice figure's probe: one affine map from the features to the belief, fitted on the kept samples of the
    fitting sequences."""
    fitting_features = samples_of(features, data.fitting_sequences, data.kept)
    fitting_beliefs = samples_of(data.belief, data.fitting_sequences, data.kept)
    return fit_affine_map(fitting_features, fitting_beliefs)


def r_squared_on_test_sequences(affine_map: AffineMap, data: ReadoutData, features: np.ndarray) -> float | None:
    """R² of a fitted map on the kept samples of the test sequences of `data`, which need not be the data it was
    fitted on."""
    feature_mean, belief_mean, weights = affine_map
    test_features = samples_of(features, data.test_sequences, data.kept)
    test_beliefs = samples_of(data.belief, data.test_sequences, data.kept)
    predictions = belief_mean + (test_features - feature_mean) @ weights
    return held_out_r_squared(test_beliefs, predictions)


def fraction_dropped(data: ReadoutData) -> float:
    """The share of the samples [sequence, position] at which one die has a belief above 0.99."""
    return float(1 - data.kept.mean())


def read_training_dice(number_of_dice: int, features_of_readers: FeaturesOfReaders) -> tuple[dict, dict, float]:
    """({reader: its map fitted on training dice}, {reader: A}, fraction dropped). The maps are kept for C; the
    beliefs of the training-dice sequences are not, because for thousands of dice they take gigabytes."""
    data = ReadoutData(number_of_dice)
    maps = {}
    scores = {}
    for reader, features in features_of_readers(data).items():
        maps[reader] = fitted_map(data, features)
        scores[reader] = r_squared_on_test_sequences(maps[reader], data, features)
    return maps, scores, fraction_dropped(data)


def read_unseen_dice(number_of_dice: int, features_of_readers: FeaturesOfReaders,
                     training_dice_maps: dict[str, AffineMap]) -> tuple[dict, dict, float]:
    """({reader: B}, {reader: C}, fraction dropped)."""
    data = unseen_dice_readout_data(number_of_dice)
    own_scores = {}
    transferred_scores = {}
    for reader, features in features_of_readers(data).items():
        own_scores[reader] = r_squared_on_test_sequences(fitted_map(data, features), data, features)
        transferred_scores[reader] = r_squared_on_test_sequences(training_dice_maps[reader], data, features)
    return own_scores, transferred_scores, fraction_dropped(data)


def belief_readouts(number_of_dice: int, features_of_readers: FeaturesOfReaders) -> dict:
    """What a model's file holds: the fractions dropped and A, B, C of every reader."""
    training_dice_maps, training_scores, dropped_on_training_dice = read_training_dice(number_of_dice,
                                                                                      features_of_readers)
    unseen_scores, transferred_scores, dropped_on_unseen_dice = read_unseen_dice(number_of_dice, features_of_readers,
                                                                                 training_dice_maps)
    scores_of_readers = {}
    for reader in training_scores:
        scores_of_readers[reader] = {
            FIT_AND_TEST_ON_TRAINING_DICE: training_scores[reader],
            FIT_AND_TEST_ON_UNSEEN_DICE: unseen_scores[reader],
            FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE: transferred_scores[reader],
        }
    return {
        "number of dice": number_of_dice,
        "fraction dropped": {TRAINING_DICE: dropped_on_training_dice, UNSEEN_DICE: dropped_on_unseen_dice},
        "belief R²": scores_of_readers,
    }


def loss_at_readout_positions(rolls: np.ndarray, log_predictions: np.ndarray) -> list[float]:
    """The mean over the sequences of -log P(the roll that comes next), at every readout position.
    rolls [sequence, roll]; log_predictions [sequence, position, face]: the log probability of every face of roll p
    at input position p. E.g. one sequence whose roll at position 8 got probability 1/6 -> log 6 = 1.79 there."""
    log_probability_of_the_roll = np.take_along_axis(log_predictions, rolls[:, :, None], axis=2)[:, :, 0]
    loss_of_position = -log_probability_of_the_roll.mean(axis=0)
    return loss_of_position[READOUT_POSITIONS].tolist()


@torch.no_grad()
def model_log_predictions(model: Transformer, rolls: np.ndarray, device: str) -> np.ndarray:
    """The model's log probabilities of the six faces [sequence, position, face], out of its whole vocabulary: the
    beginning token keeps the little probability the model gives it."""
    logits = model(torch.as_tensor(model_inputs(rolls), device=device))
    log_probabilities = torch.log_softmax(logits.cpu().double(), dim=-1).numpy()
    return log_probabilities[:, :, :FACES]


def next_roll_losses(model: Transformer, number_of_dice: int, device: str) -> dict:
    """What a model's loss file holds: the next-roll loss of the three predictions on the unseen-dice sequences."""
    rolls = unseen_dice_rolls()
    log_predictions = {
        MODEL: model_log_predictions(model, rolls, device),
        BAYES_OVER_THE_DICE: np.log(exact_next_roll(rolls, number_of_dice)),
        INFINITE_DICE_RULE: np.log(exact_next_roll(rolls, INFINITELY_MANY)),
    }
    losses = {}
    for prediction in PREDICTIONS:
        losses[prediction] = loss_at_readout_positions(rolls, log_predictions[prediction])
    return {"number of dice": number_of_dice, "input positions": READOUT_POSITIONS.tolist(), "next-roll loss": losses}


def trained_conditions() -> list[Condition]:
    """The earlier models with finitely many dice (seed 0), then the long runs of width 128 (seed 1)."""
    conditions = [condition for condition in all_conditions() if condition.number_of_dice is not INFINITELY_MANY]
    for number_of_dice in LONG_RUN_DICE_COUNTS:
        conditions.append(Condition(number_of_dice, fixed_steps=LONG_RUN_STEPS, seed=LONG_RUN_SEED))
    return conditions


def path_of_condition(condition: Condition) -> Path:
    """E.g. K-4-seed-0.json, K-100-width-256-seed-0.json, K-5000-steps-300000-seed-1.json."""
    return DIRECTORY / f"{condition.name}-seed-{condition.seed}.json"


def path_of_losses(condition: Condition) -> Path:
    return DIRECTORY / "losses" / path_of_condition(condition).name


def path_of_null_model(number_of_dice: int) -> Path:
    return DIRECTORY / f"null-model-K-{number_of_dice}.json"


def write_readouts(path: Path, readouts: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(readouts, indent=1, ensure_ascii=False))
    print(f"{path.stem}: {readouts}", flush=True)


def has_run(condition: Condition) -> bool:
    """Whether the condition's run is in the runs folder; says so if it is not."""
    found = (condition.run_directory / "checkpoints").exists()
    if not found:
        print(f"{path_of_condition(condition).stem}: no run in {RUNS_DIRECTORY}, not read", flush=True)
    return found


def read_losses() -> None:
    device = choose_device()
    for condition in trained_conditions():
        path = path_of_losses(condition)
        if path.exists() or not has_run(condition):
            continue
        checkpoints = condition.run_directory / "checkpoints"
        model = load_model(condition.model_config, checkpoints, final_step_of(condition.run_directory), device)
        losses = next_roll_losses(model, condition.number_of_dice, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(losses, indent=1, ensure_ascii=False))
        means = {prediction: round(float(np.mean(loss)), 4) for prediction, loss in losses["next-roll loss"].items()}
        print(f"{path.stem}: mean next-roll loss {means}", flush=True)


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
                COUNTS_ONLY: data.counts,
            }

        write_readouts(path, belief_readouts(condition.number_of_dice, features_of_readers))


def read_null_models() -> None:
    """The null model of the dice figure: the covariance rule's attention comes from histories rolled with the K dice,
    as before; only the sequences that are read change."""
    device = choose_device()
    for number_of_dice in NULL_MODEL_DICE_COUNTS:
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

        write_readouts(path, belief_readouts(number_of_dice, features_of_readers))


def table_row(model: str, readouts: dict, scores_of_probes: dict[str, str]) -> str:
    dropped = readouts["fraction dropped"]
    cells = [model, str(readouts["number of dice"]), f"{dropped[TRAINING_DICE]:.3f}", f"{dropped[UNSEEN_DICE]:.3f}"]
    cells += [scores_of_probes[probe] for probe in PROBES]
    return "| " + " | ".join(cells) + " |"


def table_of(title: str, rows: list[str]) -> list[str]:
    header = "| model | K | dropped, training dice | dropped, unseen dice | A | B | C |"
    return [f"## {title}", "", header, "|---|---|---|---|---|---|---|", *rows, ""]


def formatted(score: float | None) -> str:
    return "–" if score is None else f"{score:.3f}"


def loss_table() -> list[str]:
    """The next-roll loss of every model that has been read, averaged over the readout positions."""
    lines = ["## Next-roll loss on unseen dice (nats per roll, mean over input positions 8-63)", "",
             "| model | K | model | Bayes over the K dice | infinite-dice rule |", "|---|---|---|---|---|"]
    for condition in trained_conditions():
        path = path_of_losses(condition)
        if not path.exists():
            continue
        losses = json.loads(path.read_text())
        means = [f"{np.mean(losses['next-roll loss'][prediction]):.4f}" for prediction in PREDICTIONS]
        lines.append(f"| {path.stem} | {losses['number of dice']} | {' | '.join(means)} |")
    return lines + [""]


def write_table() -> None:
    """One table per reader, a row per model that has been read; then the losses."""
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
            scores = {probe: formatted(readouts["belief R²"][reader][probe]) for probe in PROBES}
            model = "six face counts" if reader == COUNTS_ONLY else path.stem
            rows_of_reader[reader].append(table_row(model, readouts, scores))
    null_model_rows = []
    for number_of_dice in NULL_MODEL_DICE_COUNTS:
        path = path_of_null_model(number_of_dice)
        if not path.exists():
            continue
        readouts = json.loads(path.read_text())
        scores = {}
        for probe in PROBES:
            scores_of_seeds = [scores_of_seed[probe] for scores_of_seed in readouts["belief R²"].values()]
            scores[probe] = f"{np.mean(scores_of_seeds):.3f} ± {np.std(scores_of_seeds):.3f}"
        null_model_rows.append(table_row(path.stem, readouts, scores))
    lines = [
        "# Belief R² on training dice and on unseen dice",
        "",
        "A: fit and test on training dice. B: fit and test on unseen dice. C: fit on training dice, test on unseen "
        "dice. Dropped: the share of samples at which one die has a belief above 0.99. See experiments/unseen_dice.py.",
        "",
        *table_of("Trained models", rows_of_reader[TRAINED]),
        *table_of(f"Null model (mean ± s.d. over {len(SEEDS)} seeds)", null_model_rows),
        *table_of("Untrained models (step 0 of the runs)", rows_of_reader[UNTRAINED]),
        *table_of("Counts only", rows_of_reader[COUNTS_ONLY]),
        *loss_table(),
    ]
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    (DIRECTORY / "table.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["trained", "null-model", "losses", "table"])
    command = parser.parse_args().command
    if command == "trained":
        read_trained_models()
    elif command == "null-model":
        read_null_models()
    elif command == "losses":
        read_losses()
    else:
        write_table()


if __name__ == "__main__":
    main()
