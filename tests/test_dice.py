"""The dice process: exact predictions against brute force, the sampler, the fixed pool, the seeds and the schedule."""

import itertools
from collections.abc import Callable

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

from belief_readability.null_model.null_model import alternatives_by_generator, covariance_attention
from belief_readability.processes import dice
from belief_readability.processes.dice import (
    DIRICHLET_CONCENTRATION,
    FACES,
    INFINITELY_MANY,
    POOL_SEED,
    VOCABULARY_SIZE,
    counts_seen,
    dice_pool,
    exact_next_roll,
    exact_next_token_after_one_change,
    exact_next_token_of_inputs,
    log_beliefs,
    model_inputs,
    sample_rolls,
)
from belief_readability.settings import BATCH_SIZE, LEARNING_RATE
from belief_readability.training import Optimisation, learning_rate_at
from experiments.dice import (
    SEED_OF_DICE_COUNT,
    TRAINING_SEED,
    Condition,
    all_conditions,
    evaluation_rolls_of,
    infinite_dice_rule_excess_loss,
    task_of,
)

LENGTH = 4


def brute_force_next_roll(sequence_probability: Callable[[np.ndarray], float], rolls: np.ndarray) -> np.ndarray:
    """From the probability of every complete sequence of LENGTH rolls alone: P(roll p | rolls 0..p-1) by summing the
    table over the later rolls. rolls [sequence, LENGTH] -> [sequence, LENGTH, face]."""
    table = np.zeros((FACES,) * LENGTH)
    for sequence in itertools.product(range(FACES), repeat=LENGTH):
        table[sequence] = sequence_probability(np.array(sequence))
    assert abs(table.sum() - 1) < 1e-12
    result = np.zeros(rolls.shape + (FACES,))
    for position in range(LENGTH):
        later_rolls = tuple(range(position + 1, LENGTH))
        prefix_table = table.sum(axis=later_rolls)  # [face] * (position + 1)
        for sequence_index, sequence in enumerate(rolls):
            joint = prefix_table[tuple(sequence[:position])]  # [face]
            result[sequence_index, position] = joint / joint.sum()
    return result


def test_finitely_many_dice_against_brute_force():
    for number_of_dice in [2, 5]:
        dice = dice_pool()[:number_of_dice]

        def sequence_probability(sequence):
            return np.mean([np.prod(die[sequence]) for die in dice])

        rolls = sample_rolls(number_of_dice, 30, 0)[:, :LENGTH]
        np.testing.assert_allclose(exact_next_roll(rolls, number_of_dice),
                                   brute_force_next_roll(sequence_probability, rolls), atol=1e-12)


def test_infinitely_many_dice_against_brute_force():
    """The probability of a sequence under the Dirichlet mixture (Dirichlet-multinomial, one particular order)."""
    alpha = np.full(FACES, DIRICHLET_CONCENTRATION)

    def sequence_probability(sequence):
        counts = np.bincount(sequence, minlength=FACES)
        log_probability = (gammaln(alpha.sum()) - gammaln(alpha.sum() + len(sequence))
                           + (gammaln(alpha + counts) - gammaln(alpha)).sum())
        return np.exp(log_probability)

    rolls = sample_rolls(INFINITELY_MANY, 30, 0)[:, :LENGTH]
    np.testing.assert_allclose(exact_next_roll(rolls, INFINITELY_MANY),
                               brute_force_next_roll(sequence_probability, rolls), atol=1e-12)


def test_exact_prediction_does_not_depend_on_the_chunks(monkeypatch):
    rolls = sample_rolls(7, 10, 3)
    in_one_chunk = exact_next_roll(rolls, 7)
    monkeypatch.setattr(dice, "SEQUENCES_PER_CHUNK", 3)
    np.testing.assert_array_equal(exact_next_roll(rolls, 7), in_one_chunk)


@pytest.mark.parametrize("number_of_dice", [2, 7, 300])
def test_changed_rolls_match_the_full_prediction(number_of_dice):
    """The shortcut of the covariance rule against the exact prediction of every changed history, and the attention
    that comes out of both."""
    histories = model_inputs(sample_rolls(number_of_dice, 11, 42)[:, :9])
    after_change = exact_next_token_after_one_change(histories, number_of_dice)

    def forecast(inputs):
        return exact_next_token_of_inputs(inputs, number_of_dice)

    base = forecast(histories)
    for position in range(1, histories.shape[1]):
        for shift in range(1, FACES):
            changed = histories.copy()
            changed[:, position] = (changed[:, position] + shift) % FACES
            np.testing.assert_allclose(after_change(changed, position, base), forecast(changed), atol=1e-13, rtol=0)
    alternatives = alternatives_by_generator([list(range(FACES))], VOCABULARY_SIZE)
    expected = covariance_attention(histories, forecast, alternatives)
    actual = covariance_attention(histories, forecast, alternatives, after_change)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_changed_roll_example(monkeypatch):
    """The docstring's example: belief (0.75, 0.25) after face 0; had the roll been face 1, (0.375, 0.625)."""
    two_dice = np.array([[0.5, 0.1, 0.1, 0.1, 0.1, 0.1], np.full(FACES, 1 / FACES)])
    monkeypatch.setattr(dice, "dice_pool", lambda: two_dice)
    histories = np.array([[FACES, 0, 0]])
    changed = np.array([[FACES, 1, 0]])
    base = exact_next_token_of_inputs(histories, 2)
    np.testing.assert_allclose(base[0, 1, :FACES], 0.75 * two_dice[0] + 0.25 * two_dice[1], atol=1e-14)
    prediction = exact_next_token_after_one_change(histories, 2)(changed, 1, base)
    np.testing.assert_allclose(prediction[0, 1, :FACES], 0.375 * two_dice[0] + 0.625 * two_dice[1], atol=1e-14)
    np.testing.assert_array_equal(prediction[0, 0], base[0, 0])


def test_log_beliefs_are_bayes_rule():
    rolls = sample_rolls(5, 10, 3)[:, :LENGTH]
    computed = log_beliefs(counts_seen(rolls), 5)  # [sequence, position, die]
    for sequence_index, sequence in enumerate(rolls):
        for position in range(LENGTH):
            likelihoods = np.array([np.prod(die[sequence[:position]]) for die in dice_pool()[:5]])
            expected = likelihoods / likelihoods.sum()
            log_belief = computed[sequence_index, position]
            np.testing.assert_allclose(np.exp(log_belief - logsumexp(log_belief)), expected, atol=1e-12)


def test_sampler_matches_the_exact_prediction():
    """Frequency of the second roll given the first, against the exact prediction, K = 2, 200000 sequences."""
    rolls = sample_rolls(2, 200000, 1)[:, :2]
    exact = exact_next_roll(rolls, 2)
    for first_face in range(FACES):
        members = rolls[:, 0] == first_face
        frequencies = np.bincount(rolls[members, 1], minlength=FACES) / members.sum()
        np.testing.assert_allclose(frequencies, exact[members, 1][0], atol=0.015)


def test_counts_seen_example():
    counts = counts_seen(np.array([[3, 0, 3]]))
    np.testing.assert_array_equal(counts[0, 0], np.zeros(FACES))
    np.testing.assert_array_equal(counts[0, 1], [0, 0, 0, 1, 0, 0])
    np.testing.assert_array_equal(counts[0, 2], [1, 0, 0, 1, 0, 0])


def test_the_first_dice_do_not_depend_on_the_size_of_the_pool():
    """The first 1000 dice are bit for bit the pool of 1000 that the dice figure was made with."""
    for size in [50, 1000]:
        smaller_pool = np.random.default_rng(POOL_SEED).dirichlet(np.full(FACES, DIRICHLET_CONCENTRATION), size=size)
        np.testing.assert_array_equal(dice_pool()[:size], smaller_pool)
    assert len(dice_pool()) == 5000


def test_seeds_and_models():
    """The seeds are those of the saved readouts; changing one changes every sequence of that process."""
    assert len(set(SEED_OF_DICE_COUNT.values())) == len(SEED_OF_DICE_COUNT) == 17
    assert SEED_OF_DICE_COUNT[4] == 2 and SEED_OF_DICE_COUNT[INFINITELY_MANY] == 11 and SEED_OF_DICE_COUNT[1000] == 15
    assert len({condition.name for condition in all_conditions()}) == 21
    assert Condition(500, 512).model_config["d_head"] == 128
    assert Condition(500, 512).model_config["d_mlp"] == 2048


def test_schedule():
    schedule = Condition(50).schedule
    assert schedule.steps == 50000 and schedule.stop_below == 1e-4
    for step, share in [(1, 1.0), (45000, 1.0), (45001, 1.0), (47501, 0.5), (50000, 1 / 5000)]:
        assert abs(learning_rate_at(step, schedule) - LEARNING_RATE * share) < 1e-15
    assert Condition(100).schedule.steps == 100000
    assert Condition(INFINITELY_MANY).schedule.steps == 50000


def test_fixed_steps():
    """No early stop, the same cooldown share, and the default schedule as before."""
    condition = Condition(5000, fixed_steps=300_000, seed=1)
    schedule = condition.schedule
    assert condition.name == "K-5000-steps-300000" and condition.run_directory.name == "seed-1"
    assert schedule.stop_below is None and schedule.steps == 300_000 and schedule.cooldown_steps == 30_000
    assert {0, 100, 100_000, 270_000, 300_000} <= set(schedule.snapshot_steps) <= set(schedule.evaluation_steps)
    assert Condition(1000, fixed_steps=100_000).schedule.cooldown_steps == Condition(1000).schedule.cooldown_steps
    assert Condition(1000).name == "K-1000" and Condition(1000).run_directory.name == "seed-0"
    assert Condition(1000).schedule.snapshot_steps == []


def test_seed_changes_the_batches_and_the_initialisation_only():
    """Seed 0 draws batch b from [1, process, b], as before; seed 1 from [1, process, 1,000,000 + b]."""
    tasks = [task_of(Condition(100, seed=seed)) for seed in [0, 1]]
    for seed, task in enumerate(tasks):
        _, rolls = task.batch(7)
        expected = sample_rolls(100, BATCH_SIZE, [TRAINING_SEED, SEED_OF_DICE_COUNT[100], 1_000_000 * seed + 7])
        np.testing.assert_array_equal(rolls, expected)
        assert task.optimisation == Optimisation(seed=seed)
    np.testing.assert_array_equal(tasks[0].evaluation_inputs, tasks[1].evaluation_inputs)


def test_infinite_dice_rule_excess_loss():
    """Against the rule (3 + c_j) / (18 + n) and the divergence written out position by position, for K = 10."""
    rolls = evaluation_rolls_of(10)
    exact = exact_next_roll(rolls, 10)
    total = 0.0
    for position in range(rolls.shape[1]):
        counts = np.stack([(rolls[:, :position] == face).sum(axis=1) for face in range(FACES)], axis=1)
        rule = (3 + counts) / (18 + position)
        total += (exact[:, position] * np.log(exact[:, position] / rule)).sum(axis=1).mean()
    np.testing.assert_allclose(infinite_dice_rule_excess_loss(10), total / rolls.shape[1], rtol=1e-12)
