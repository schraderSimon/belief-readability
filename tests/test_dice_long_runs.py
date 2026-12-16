"""The batched readouts of the 300k-step dice runs (experiments/dice_long_runs.py) against the readouts that hold all
sequences at once."""

import numpy as np
import pytest
import torch

from belief_readability.null_model.null_model import random_network
from belief_readability.probes import activations, directions_used
from belief_readability.processes.dice import exact_next_token_of_inputs, model_inputs
from experiments import dice_long_runs
from experiments.dice import (
    LARGEST_BELIEF_READ,
    READOUT_POSITIONS,
    READOUT_SEQUENCES,
    Condition,
    ReadoutData,
    null_model_of,
)
from experiments.dice_long_runs import (
    AFFINE,
    AFFINE_ON_FITTING_SEQUENCES,
    EARLIER_READOUT,
    WITH_THE_RULE,
    DirectionSums,
    FittingSums,
    ReadoutSettings,
    affine_maps,
    affine_probe_on_both_kinds_of_dice,
    counts_as_features,
    directions_of,
    exact_next_token_on_device,
    features_of_model,
    features_of_null_model,
    file_name,
    fraction_dropped,
    long_run,
    long_runs,
    markdown_table,
    path_of_null_model,
    scores_on_training_dice,
    unseen_dice_rolls,
)
from experiments.dice_readout_size import readout_rolls
from experiments.unseen_dice import (
    FIT_AND_TEST_ON_TRAINING_DICE,
    FIT_AND_TEST_ON_UNSEEN_DICE,
    FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE,
    belief_readouts,
)


def test_sums_and_map_of_the_docstring_examples():
    sums = FittingSums(number_of_features=2, number_of_states=2, targets=["belief"], device="cpu")
    features = torch.zeros((2, len(READOUT_POSITIONS), 2), dtype=torch.float64)
    beliefs = torch.zeros((2, len(READOUT_POSITIONS), 2), dtype=torch.float64)
    features[:, 0] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    beliefs[:, 0] = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    is_kept = torch.zeros((2, len(READOUT_POSITIONS)), dtype=torch.float64)
    is_kept[:, 0] = 1
    sums.add(features, is_kept, {"belief": beliefs})
    assert sums.number_of_samples[0] == 2 and sums.number_of_samples[1:].sum() == 0
    np.testing.assert_allclose(sums.sum_of_features[0], [4, 6])
    np.testing.assert_allclose(sums.features_times_features[0], [[10, 14], [14, 20]])
    np.testing.assert_allclose(sums.sum_of_targets["belief"][0], [0.75, 1.25])
    np.testing.assert_allclose(sums.features_times_targets["belief"][0], [[1.75, 2.25], [2.5, 3.5]])

    as_tensor = lambda values: torch.tensor(values, dtype=torch.float64)  # noqa: E731
    maps = affine_maps(as_tensor([3.0]), as_tensor([[3.0]]), as_tensor([[[5.0]]]), as_tensor([[9.0]]),
                       as_tensor([[[13.0]]]))
    np.testing.assert_allclose(maps.feature_mean, [[1]])
    np.testing.assert_allclose(maps.target_mean, [[3]])
    np.testing.assert_allclose(maps.weights, [[[2]]], rtol=1e-6)


@pytest.mark.parametrize("largest_belief_read", [LARGEST_BELIEF_READ, None])
def test_batches_give_the_scores_of_the_readout_that_holds_all_sequences(monkeypatch, largest_belief_read):
    """An untrained network on the 2000 sequences of experiments/dice.py, K = 4: the four probes and the directions,
    with the 0.99 rule and at all positions."""
    monkeypatch.setattr(dice_long_runs, "SEQUENCES_PER_BATCH", 300)
    network = random_network(Condition(4).model_config, seed=0, device="cpu")
    data = ReadoutData(4)
    if largest_belief_read is None:
        data.kept = None  # experiments/dice.py then fits and scores every sample
    expected = data.scores_of_every_probe(activations(network, data.inputs, READOUT_POSITIONS, "cpu"))
    scores = scores_on_training_dice(features_of_model(network, "cpu", "cpu"), 4,
                                     readout_rolls(4, READOUT_SEQUENCES), "cpu", largest_belief_read)
    for name, value in expected.items():
        np.testing.assert_allclose(scores[name], value, rtol=1e-7, err_msg=name)
    assert scores[AFFINE_ON_FITTING_SEQUENCES] > scores[AFFINE] - 0.05


def test_no_beliefs_for_infinitely_many_dice():
    network = random_network(Condition(None).model_config, seed=0, device="cpu")
    rolls = readout_rolls(None, 300)
    scores = scores_on_training_dice(features_of_model(network, "cpu", "cpu"), None, rolls, "cpu")
    assert scores[AFFINE] is None and scores["directions"] > 1


def test_counts_on_both_kinds_of_dice_as_in_the_unseen_dice_readout():
    """A, B and C of the six face counts, K = 10, against experiments/unseen_dice.py."""
    def counts_of(data: ReadoutData) -> dict[str, np.ndarray]:
        return {"counts only": data.counts}

    expected = belief_readouts(10, counts_of)["belief R²"]["counts only"]
    scores = affine_probe_on_both_kinds_of_dice(counts_as_features, 10, readout_rolls(10, READOUT_SEQUENCES),
                                                unseen_dice_rolls(READOUT_SEQUENCES), "cpu",
                                                largest_belief_read=LARGEST_BELIEF_READ)
    for probe in [FIT_AND_TEST_ON_TRAINING_DICE, FIT_AND_TEST_ON_UNSEEN_DICE, FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE]:
        np.testing.assert_allclose(scores[probe], expected[probe], rtol=1e-8, err_msg=probe)


def test_long_runs_are_trained_for_300k_steps_with_seed_1():
    condition = long_run("K-5000-width-512")
    assert (condition.number_of_dice, condition.width, condition.fixed_steps, condition.seed) == (5000, 512, 300_000, 1)
    assert condition.run_directory.parts[-2:] == ("dice-K-5000-width-512-steps-300000", "seed-1")
    assert long_run("continuous-width-256").number_of_dice is None


def test_the_36_long_runs():
    names = [condition.name for condition in long_runs()]
    assert len(names) == 36 and len(set(names)) == 36
    assert names[:2] == ["K-2-steps-300000", "K-5-steps-300000"]
    assert names[11] == "continuous-steps-300000" and names[-1] == "continuous-width-512-steps-300000"
    assert {condition.seed for condition in long_runs()} == {1}


def test_fraction_dropped():
    """With few dice one of them is often nearly certain after 8 rolls or more; with all positions nothing is dropped."""
    rolls = readout_rolls(2, 300)
    assert fraction_dropped(rolls, 2, "cpu", LARGEST_BELIEF_READ) > 0.3
    assert fraction_dropped(rolls, 2, "cpu", None) == 0


def test_file_names_say_the_number_of_sequences_and_the_positions():
    condition = long_run("K-100-width-512")
    name = "K-100-width-512-steps-300000-seed-1"
    assert file_name(condition, ReadoutSettings()) == f"{name}-64000-sequences-all-positions.json"
    assert file_name(condition, EARLIER_READOUT) == f"{name}-16000-sequences.json"
    assert path_of_null_model(10, WITH_THE_RULE).name == "K-10-64000-sequences.json"


def test_markdown_table_of_the_docstring_example():
    lines = markdown_table("Counts only", ["K", "A"], [["2", "0.716"]])
    assert lines == ["## Counts only", "", "| K | A |", "|---|---|", "| 2 | 0.716 |", ""]


def test_null_model_features_give_the_scores_of_the_readout_that_holds_all_sequences():
    """The null model for K = 4 with one random network, 300 sequences of each kind of dice: A against
    experiments/dice.py, B against the same probe on all unseen-dice sequences at once, and the directions on
    either kind of sequences."""
    number_of_dice = 4
    seed = 0
    null_model = null_model_of(number_of_dice)
    network = random_network(Condition(number_of_dice).model_config, seed, "cpu")
    training_dice_rolls = readout_rolls(number_of_dice, READOUT_SEQUENCES)[:300]
    unseen_rolls = unseen_dice_rolls(300)
    direction_sums_of_training_dice = DirectionSums(128, "cpu")
    direction_sums_of_unseen_dice = DirectionSums(128, "cpu")
    features_of = features_of_null_model(null_model, network, seed, "cpu", "cpu")
    scores = affine_probe_on_both_kinds_of_dice(features_of, number_of_dice, training_dice_rolls, unseen_rolls, "cpu",
                                                direction_sums_of_training_dice, direction_sums_of_unseen_dice,
                                                LARGEST_BELIEF_READ)
    expected = {}
    rolls_of_probe = {FIT_AND_TEST_ON_TRAINING_DICE: training_dice_rolls, FIT_AND_TEST_ON_UNSEEN_DICE: unseen_rolls}
    for probe, rolls in rolls_of_probe.items():
        data = ReadoutData(number_of_dice, rolls)
        fixed = null_model.fixed_attention(network, seed, null_model.predictions(data.inputs), "cpu")
        residual_stream = activations(network, data.inputs, READOUT_POSITIONS, "cpu", fixed)
        expected[probe] = data.scores_of(residual_stream)
    for probe in expected:
        np.testing.assert_allclose(scores[probe], expected[probe]["belief R²"], rtol=1e-7, err_msg=probe)
    directions_on_training_dice = direction_sums_of_training_dice.directions_used()
    directions_on_unseen_dice = direction_sums_of_unseen_dice.directions_used()
    assert directions_on_training_dice == expected[FIT_AND_TEST_ON_TRAINING_DICE]["directions"]
    assert directions_on_unseen_dice == expected[FIT_AND_TEST_ON_UNSEEN_DICE]["directions"]


def test_predictions_on_the_device_are_the_exact_ones():
    """Against processes/dice.py, with 4 and with 5000 dice."""
    inputs = model_inputs(unseen_dice_rolls(30))
    for number_of_dice in [4, 5000]:
        expected = exact_next_token_of_inputs(inputs, number_of_dice)
        np.testing.assert_allclose(exact_next_token_on_device(inputs, number_of_dice, "cpu"), expected, rtol=1e-11)


def test_directions_on_unseen_dice_without_a_belief():
    """directions_of for a model of K = ∞, where there is no belief over finitely many dice: an untrained network of
    width 128 on 300 unseen-dice sequences, against probes.directions_used on all of its activations at once."""
    condition = long_run("continuous")
    network = random_network(condition.model_config, 0, "cpu")
    unseen_rolls = unseen_dice_rolls(300)
    features_of = features_of_model(network, "cpu", "cpu")
    directions = directions_of(features_of, condition.width, condition.number_of_dice, unseen_rolls, "cpu")
    residual_stream = activations(network, ReadoutData(4, unseen_rolls).inputs, READOUT_POSITIONS, "cpu")
    assert directions == directions_used(residual_stream)
