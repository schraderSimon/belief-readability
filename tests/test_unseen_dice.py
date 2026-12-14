"""The readout on unseen dice (experiments/unseen_dice.py)."""

import numpy as np

from belief_readability.null_model.null_model import random_network
from belief_readability.probes import activations
from belief_readability.processes.dice import counts_seen, dice_pool, log_beliefs
from experiments.dice import LARGEST_BELIEF_READ, READOUT_POSITIONS, READOUT_SEQUENCES, Condition, ReadoutData
from experiments.unseen_dice import (
    BAYES_OVER_THE_DICE,
    FIT_AND_TEST_ON_TRAINING_DICE,
    FIT_AND_TEST_ON_UNSEEN_DICE,
    FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE,
    INFINITE_DICE_RULE,
    MODEL,
    PROBES,
    TRAINING_DICE,
    UNSEEN_DICE,
    belief_readouts,
    fitted_map,
    loss_at_readout_positions,
    next_roll_losses,
    path_of_condition,
    r_squared_on_test_sequences,
    trained_conditions,
    unseen_dice_readout_data,
    unseen_dice_rolls,
)


def test_unseen_dice_sequences_are_the_same_for_every_number_of_dice():
    four_dice = unseen_dice_readout_data(4)
    ten_dice = unseen_dice_readout_data(10)
    np.testing.assert_array_equal(four_dice.inputs, ten_dice.inputs)
    assert four_dice.inputs.shape == ReadoutData(4).inputs.shape == (READOUT_SEQUENCES, 64)
    assert not np.array_equal(four_dice.inputs, ReadoutData(4).inputs)
    assert four_dice.belief.shape[-1] == 4 and ten_dice.belief.shape[-1] == 10


def test_target_is_the_belief_over_the_training_dice():
    """Bayes' rule with a uniform prior over the first K dice of the pool, from the rolls of the unseen die."""
    data = unseen_dice_readout_data(5)
    rolls_read = data.inputs[:, 1:]
    for sequence, position in [(0, 0), (3, 20), (1999, 55)]:
        number_of_rolls_seen = READOUT_POSITIONS[position]
        likelihoods = np.prod(dice_pool()[:5][:, rolls_read[sequence, :number_of_rolls_seen]], axis=1)
        np.testing.assert_allclose(data.belief[sequence, position], likelihoods / likelihoods.sum(), rtol=1e-9)
    np.testing.assert_array_equal(data.kept, data.belief.max(axis=-1) <= LARGEST_BELIEF_READ)


def test_unseen_dice_are_less_like_one_of_the_training_dice():
    """Rolls of a training die are on average more probable under the K dice than rolls of an unseen die."""
    def mean_log_likelihood_of_the_best_die(data: ReadoutData) -> float:
        rolls = np.concatenate([data.inputs[:, 1:], np.zeros((len(data.inputs), 1), dtype=np.int64)], axis=1)
        counts_after_63_rolls = counts_seen(rolls)[:, -1]
        unnormalised = counts_after_63_rolls @ np.log(dice_pool()[:4]).T
        return float(unnormalised.max(axis=1).mean())

    assert mean_log_likelihood_of_the_best_die(ReadoutData(4)) > mean_log_likelihood_of_the_best_die(
        unseen_dice_readout_data(4))


def test_a_linear_belief_gives_one_for_every_probe():
    """Features that are an affine function of the belief over the K dice: A = B = C = 1."""
    mixing = np.random.default_rng(0).normal(size=(6, 9))

    def features_of_readers(data: ReadoutData) -> dict[str, np.ndarray]:
        return {"exact belief": 3.0 + data.belief @ mixing}

    readouts = belief_readouts(6, features_of_readers)
    for probe in PROBES:
        assert abs(readouts["belief R²"]["exact belief"][probe] - 1) < 1e-9
    assert 0 < readouts["fraction dropped"][UNSEEN_DICE] < 1
    assert readouts["fraction dropped"][TRAINING_DICE] == 1 - ReadoutData(6).kept.mean()


def test_the_first_probe_is_the_dice_figures_and_the_third_reuses_its_map():
    network = random_network(Condition(4).model_config, 0, "cpu")

    def features_of_readers(data: ReadoutData) -> dict[str, np.ndarray]:
        return {"untrained": activations(network, data.inputs, READOUT_POSITIONS, "cpu"), "counts only": data.counts}

    scores = belief_readouts(4, features_of_readers)["belief R²"]
    training_data = ReadoutData(4)
    unseen_data = unseen_dice_readout_data(4)
    for reader, scores_of_reader in scores.items():
        training_features = features_of_readers(training_data)[reader]
        unseen_features = features_of_readers(unseen_data)[reader]
        np.testing.assert_allclose(scores_of_reader[FIT_AND_TEST_ON_TRAINING_DICE],
                                   training_data.belief_r_squared(training_features), rtol=1e-12)
        np.testing.assert_allclose(scores_of_reader[FIT_AND_TEST_ON_UNSEEN_DICE],
                                   unseen_data.belief_r_squared(unseen_features), rtol=1e-12)
        map_of_training_dice = fitted_map(training_data, training_features)
        np.testing.assert_allclose(scores_of_reader[FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE],
                                   r_squared_on_test_sequences(map_of_training_dice, unseen_data, unseen_features),
                                   rtol=1e-12)
        # A map fitted on the unseen dice themselves can only do better on them, up to the fitting noise.
        assert scores_of_reader[FIT_ON_TRAINING_TEST_ON_UNSEEN_DICE] < scores_of_reader[FIT_AND_TEST_ON_UNSEEN_DICE]


def test_models():
    conditions = trained_conditions()
    names = [path_of_condition(condition).stem for condition in conditions]
    assert len(names) == len(set(names)) == 20 + 6
    assert "K-4-seed-0" in names and "K-500-width-512-seed-0" in names and "K-5000-steps-300000-seed-1" in names
    assert not any("continuous" in name for name in names)


def test_loss_is_the_mean_negative_log_probability_of_the_roll_that_comes_next():
    """Two sequences; a prediction that gives face 2 probability 1/2 and the other faces 1/10 each."""
    rolls = np.full((2, 64), 2)
    rolls[1, 8] = 5
    probabilities = np.full((2, 64, 6), 0.1)
    probabilities[:, :, 2] = 0.5
    losses = loss_at_readout_positions(rolls, np.log(probabilities))
    assert len(losses) == len(READOUT_POSITIONS) == 56
    np.testing.assert_allclose(losses[0], (np.log(2) + np.log(10)) / 2)
    np.testing.assert_allclose(losses[1:], np.log(2))


def test_next_roll_losses_of_the_three_predictions():
    """The infinite-dice rule's loss follows from the face counts; it is the lowest on dice that are not in the pool."""
    untrained_model = random_network(Condition(4).model_config, seed=0, device="cpu")
    saved = next_roll_losses(untrained_model, number_of_dice=4, device="cpu")
    assert saved["input positions"] == list(range(8, 64))
    losses = saved["next-roll loss"]
    assert set(losses) == {MODEL, BAYES_OVER_THE_DICE, INFINITE_DICE_RULE}

    rolls = unseen_dice_rolls()
    rolls_seen = 20
    counts_of_the_next_face = (rolls[:, :rolls_seen] == rolls[:, [rolls_seen]]).sum(axis=1)
    expected = -np.log((3 + counts_of_the_next_face) / (18 + rolls_seen)).mean()
    np.testing.assert_allclose(losses[INFINITE_DICE_RULE][rolls_seen - 8], expected)
    assert np.mean(losses[INFINITE_DICE_RULE]) < np.mean(losses[BAYES_OVER_THE_DICE])
    assert np.mean(losses[INFINITE_DICE_RULE]) < np.mean(losses[MODEL])
