"""The batched readouts of the 300k-step dice runs (experiments/dice_long_runs.py) against the readouts that hold all
sequences at once."""

import numpy as np
import torch

from belief_readability.null_model.null_model import random_network
from belief_readability.probes import activations
from experiments import dice_long_runs
from experiments.dice import READOUT_POSITIONS, READOUT_SEQUENCES, Condition, ReadoutData
from experiments.dice_long_runs import (
    AFFINE,
    AFFINE_ON_FITTING_SEQUENCES,
    FittingSums,
    affine_maps,
    affine_probe_on_both_kinds_of_dice,
    counts_as_features,
    features_of_model,
    long_run,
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


def test_batches_give_the_scores_of_the_readout_that_holds_all_sequences(monkeypatch):
    """An untrained network on the 2000 sequences of the dice figure, K = 4: the four probes and the directions."""
    monkeypatch.setattr(dice_long_runs, "SEQUENCES_PER_BATCH", 300)
    network = random_network(Condition(4).model_config, seed=0, device="cpu")
    data = ReadoutData(4)
    expected = data.scores_of_every_probe(activations(network, data.inputs, READOUT_POSITIONS, "cpu"))
    scores = scores_on_training_dice(features_of_model(network, "cpu", "cpu"), 4,
                                     readout_rolls(4, READOUT_SEQUENCES), "cpu")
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
                                                unseen_dice_rolls(READOUT_SEQUENCES), "cpu")
    for probe in [FIT_AND_TEST_ON_TRAINING_DICE, FIT_AND_TEST_ON_UNSEEN_DICE, FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE]:
        np.testing.assert_allclose(scores[probe], expected[probe], rtol=1e-8, err_msg=probe)


def test_long_runs_are_trained_for_300k_steps_with_seed_1():
    condition = long_run("K-5000-width-512")
    assert (condition.number_of_dice, condition.width, condition.fixed_steps, condition.seed) == (5000, 512, 300_000, 1)
    assert condition.run_directory.parts[-2:] == ("dice-K-5000-width-512-steps-300000", "seed-1")
    assert long_run("continuous-width-256").number_of_dice is None
