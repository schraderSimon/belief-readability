"""The held-out belief probes (probes.py)."""

import numpy as np

from belief_readability.probes import (
    directions_used,
    held_out_r_squared,
    least_squares_probe_r_squared,
    samples_of,
    shared_probe_r_squared,
    shared_probe_test_mask,
    split_sequences,
)


def affine_probe_r_squared(features, beliefs, fitting_sequences, test_sequences, kept=None):
    return least_squares_probe_r_squared(features, beliefs, fitting_sequences, test_sequences, False, kept)


def per_position_probe_r_squared(features, beliefs, fitting_sequences, test_sequences, kept=None):
    return least_squares_probe_r_squared(features, beliefs, fitting_sequences, test_sequences, True, kept)


def made_up_data(random_generator: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Features [sequence, position, feature] and beliefs [sequence, position, state], an affine map of them."""
    features = random_generator.normal(size=(50, 6, 8))
    weights = random_generator.normal(size=(8, 3))
    bias = random_generator.normal(size=3)
    return features, np.einsum("spf,fb->spb", features, weights) + bias


def test_split_is_disjoint_and_covers_every_sequence():
    for number_of_sequences in [7, 10, 2000]:
        fitting_sequences, test_sequences = split_sequences(number_of_sequences)
        assert sorted([*fitting_sequences, *test_sequences]) == list(range(number_of_sequences))
        assert len(test_sequences) == round(0.2 * number_of_sequences)


def test_every_probe_finds_a_known_affine_map():
    random_generator = np.random.default_rng(0)
    features, beliefs = made_up_data(random_generator)
    noisy_beliefs = beliefs + 0.01 * random_generator.normal(size=beliefs.shape)
    split = split_sequences(50)
    assert affine_probe_r_squared(features, noisy_beliefs, *split) > 0.999
    assert per_position_probe_r_squared(features, noisy_beliefs, *split) > 0.999
    scores = shared_probe_r_squared(features, {"beliefs": noisy_beliefs}, shared_probe_test_mask(50))
    assert scores["beliefs"] > 0.999


def test_one_map_per_position_reads_what_one_map_for_all_cannot():
    """The sign of the map flips from position to position: only the per-position probe can follow it."""
    features, beliefs = made_up_data(np.random.default_rng(4))
    beliefs = beliefs - beliefs.mean(axis=(0, 1))
    signs = np.array([1, -1, 1, -1, 1, -1])[None, :, None]
    split = split_sequences(50)
    assert per_position_probe_r_squared(features, signs * beliefs, *split) > 0.999
    assert affine_probe_r_squared(features, signs * beliefs, *split) < 0.2
    scores = shared_probe_r_squared(features, {"beliefs": signs * beliefs}, shared_probe_test_mask(50))
    assert scores["beliefs"] < 0.2


def test_probe_is_fitted_on_the_fitting_sequences_only():
    """The test sequences follow the opposite map: the score is negative, and it is not clipped to 0."""
    features, beliefs = made_up_data(np.random.default_rng(1))
    fitting_sequences, test_sequences = split_sequences(50)
    beliefs[test_sequences] = -beliefs[test_sequences]
    assert affine_probe_r_squared(features, beliefs, fitting_sequences, test_sequences) < 0


def test_test_sequences_do_not_leak_into_the_fit():
    """Beliefs unrelated to the features, with more features (300) than samples (50 sequences × 4 positions): a probe
    that also saw the test sequences would fit them exactly (R² = 1)."""
    random_generator = np.random.default_rng(2)
    features = random_generator.normal(size=(50, 4, 300))
    beliefs = random_generator.normal(size=(50, 4, 3))
    assert affine_probe_r_squared(features, beliefs, *split_sequences(50)) < 0.1


def test_kept_samples_only():
    """Samples that are not kept are neither fitted nor scored: spoiling them changes nothing."""
    features, beliefs = made_up_data(np.random.default_rng(5))
    kept = np.ones((50, 6), dtype=bool)
    kept[:, 2] = False
    beliefs[:, 2] = 1000.0
    split = split_sequences(50)
    assert affine_probe_r_squared(features, beliefs, *split, kept=kept) > 0.999
    assert per_position_probe_r_squared(features, beliefs, *split, kept=kept) > 0.999


def test_kept_samples_are_ordered_by_sequence_then_position():
    values = np.arange(4 * 3 * 2).reshape(4, 3, 2)
    kept = np.zeros((4, 3), dtype=bool)
    kept[0, 1] = True
    kept[1, 0] = True  # of a sequence that is not asked for
    kept[2, 0] = True
    kept[2, 2] = True
    samples = samples_of(values, np.array([0, 2]), kept)
    np.testing.assert_array_equal(samples, [values[0, 1], values[2, 0], values[2, 2]])
    every_sample = samples_of(values, np.array([0, 2]), None)
    np.testing.assert_array_equal(every_sample, np.concatenate([values[0], values[2]]))


def test_negative_and_undefined_r_squared():
    test_beliefs = np.array([[0.0, 1.0], [1.0, 0.0]])
    predictions = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert held_out_r_squared(test_beliefs, predictions) == -3.0  # residual sum of squares 4, total 1
    constant_beliefs = np.array([[0.2, 0.8], [0.2, 0.8], [0.2, 0.8]])
    assert held_out_r_squared(constant_beliefs, constant_beliefs + 0.1) is None


def test_directions_used():
    """Points on a line use one direction; a different mean at every position does not count."""
    random_generator = np.random.default_rng(3)
    line = random_generator.normal(size=(200, 5, 1)) * np.array([1.0, 2.0, 0.0, 0.0])
    position_means = 100 * random_generator.normal(size=(1, 5, 4))
    assert directions_used(line + position_means) == 1
    assert directions_used(random_generator.normal(size=(2000, 5, 4))) == 4


def test_log_belief_probe_reads_logits():
    """Features whose affine map is the log belief: the log-belief probe reads the belief exactly, the affine probe,
    which cannot take the softmax, does not."""
    random_generator = np.random.default_rng(1)
    features, logits = made_up_data(random_generator)
    beliefs = np.exp(logits) / np.exp(logits).sum(axis=-1, keepdims=True)
    split = split_sequences(50)
    for map_per_position in [False, True]:
        r_squared = least_squares_probe_r_squared(features, beliefs, *split, map_per_position,
                                                  log_beliefs=np.log(beliefs))
        assert r_squared > 1 - 1e-9
    assert affine_probe_r_squared(features, beliefs, *split) < 0.95
