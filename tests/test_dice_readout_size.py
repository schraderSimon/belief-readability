"""The dice probe fitted and scored from sums over batches (experiments/dice_readout_size.py)."""

import numpy as np

from belief_readability.probes import fit_affine_map, held_out_r_squared
from experiments import dice_readout_size
from experiments.dice import READOUT_SEQUENCES, ReadoutData
from experiments.dice_readout_size import (
    FITTING_SEQUENCES,
    HELD_OUT,
    MANY_READOUT_SEQUENCES,
    ProbeSums,
    affine_map_from_sums,
    belief_r_squared_of_readers,
    r_squared_from_sums,
    readout_rolls,
)


def sums_of(features: np.ndarray, beliefs: np.ndarray, samples_per_batch: int) -> ProbeSums:
    sums = ProbeSums.of_no_samples(features.shape[1], beliefs.shape[1])
    for start in range(0, len(features), samples_per_batch):
        batch = slice(start, start + samples_per_batch)
        sums.add(features[batch], beliefs[batch])
    return sums


def random_samples(number_of_samples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Features with a mean far from zero and beliefs that depend on them, with noise."""
    random_generator = np.random.default_rng(seed)
    features = 5 + random_generator.normal(size=(number_of_samples, 7))
    mixing = np.random.default_rng(0).normal(size=(7, 4))
    logits = 0.3 * features @ mixing + random_generator.normal(size=(number_of_samples, 4))
    beliefs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    return features, beliefs


def test_sums_of_two_samples():
    features = np.array([[1.0, 2.0], [3.0, 4.0]])
    beliefs = np.array([[0.25, 0.75], [0.5, 0.5]])
    sums = sums_of(features, beliefs, samples_per_batch=1)
    assert sums.number_of_samples == 2
    np.testing.assert_allclose(sums.sum_of_features, [4, 6])
    np.testing.assert_allclose(sums.sum_of_beliefs, [0.75, 1.25])
    np.testing.assert_allclose(sums.sum_of_squared_beliefs, 1.125)
    np.testing.assert_allclose(sums.features_times_features, [[10, 14], [14, 20]])
    np.testing.assert_allclose(sums.features_times_beliefs, [[1.75, 2.25], [2.5, 3.5]])


def test_map_of_three_samples_on_a_line():
    features = np.array([[0.0], [1.0], [2.0]])
    beliefs = np.array([[1.0], [3.0], [5.0]])
    sums = sums_of(features, beliefs, samples_per_batch=2)
    feature_mean, belief_mean, weights = affine_map_from_sums(sums)
    np.testing.assert_allclose(feature_mean, [1])
    np.testing.assert_allclose(belief_mean, [3])
    np.testing.assert_allclose(weights, [[2]], rtol=1e-6)
    np.testing.assert_allclose(r_squared_from_sums((feature_mean, belief_mean, weights), sums), 1)


def test_sums_give_the_map_and_the_r_squared_of_the_samples():
    fitting_features, fitting_beliefs = random_samples(500, seed=1)
    test_features, test_beliefs = random_samples(200, seed=2)
    fitting_sums = sums_of(fitting_features, fitting_beliefs, samples_per_batch=64)
    test_sums = sums_of(test_features, test_beliefs, samples_per_batch=64)

    map_from_sums = affine_map_from_sums(fitting_sums)
    map_from_samples = fit_affine_map(fitting_features, fitting_beliefs)
    for from_sums, from_samples in zip(map_from_sums, map_from_samples):
        np.testing.assert_allclose(from_sums, from_samples, rtol=1e-9, atol=1e-12)

    feature_mean, belief_mean, weights = map_from_samples
    for features, beliefs, sums in [(test_features, test_beliefs, test_sums),
                                    (fitting_features, fitting_beliefs, fitting_sums)]:
        predictions = belief_mean + (features - feature_mean) @ weights
        expected = held_out_r_squared(beliefs, predictions)
        assert 0.05 < expected < 0.95
        np.testing.assert_allclose(r_squared_from_sums(map_from_sums, sums), expected, rtol=1e-9)


def test_r_squared_is_undefined_for_constant_beliefs():
    features, _ = random_samples(50, seed=3)
    beliefs = np.full((50, 4), 0.25)
    sums = sums_of(features, beliefs, samples_per_batch=50)
    assert r_squared_from_sums(affine_map_from_sums(sums), sums) is None


def test_the_2000_sequences_are_those_of_the_dice_figure():
    assert np.array_equal(ReadoutData(10, readout_rolls(10, READOUT_SEQUENCES)).inputs, ReadoutData(10).inputs)
    many = readout_rolls(10, MANY_READOUT_SEQUENCES)
    assert many.shape == (MANY_READOUT_SEQUENCES, 64)
    assert not np.array_equal(many[:READOUT_SEQUENCES], readout_rolls(10, READOUT_SEQUENCES))


def test_batches_reproduce_the_readout_of_the_dice_figure(monkeypatch):
    """Counts only, K = 10: the held-out R² of ReadoutData, from sums over batches of 300 sequences."""
    monkeypatch.setattr(dice_readout_size, "SEQUENCES_PER_BATCH", 300)

    def features_of_readers(data: ReadoutData) -> dict[str, np.ndarray]:
        return {"counts only": data.counts.astype(np.float64)}

    rolls = readout_rolls(10, READOUT_SEQUENCES)
    r_squared_of_readers, fraction_dropped = belief_r_squared_of_readers(10, rolls, features_of_readers)
    whole_readout = ReadoutData(10)
    expected = whole_readout.belief_r_squared(whole_readout.counts.astype(np.float64))
    np.testing.assert_allclose(r_squared_of_readers["counts only"][HELD_OUT], expected, rtol=1e-8)
    np.testing.assert_allclose(fraction_dropped, 1 - whole_readout.kept.mean())
    assert r_squared_of_readers["counts only"][FITTING_SEQUENCES] > 0
