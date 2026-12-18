"""Interleaved MRRXOR: the exact beliefs and next-token distribution against brute force, the sampler against the exact
distribution, the list of models and the two training schedules."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from belief_readability import probes, training
from belief_readability.null_model.null_model import alternatives_by_generator, covariance_attention
from belief_readability.processes import interleaving as process
from belief_readability.processes.orders import all_orders
from belief_readability.third_party.belief_state import mrrxor
from belief_readability.training import GPT2_INITIALISATION, Optimisation, learning_rate_at
from experiments import interleaving
from experiments.interleaving import (
    BATCH_SEEDS_PER_SEED,
    SCHEDULES,
    Condition,
    condition_named,
    conditions_of,
    readouts_directory_of,
    run_directory_of,
    task_of,
)
from tests.test_orders import order_probabilities


def bits_probability(bits: list[int]) -> float:
    """P(b_1, ..., b_k) of one MRRXOR generator from its stationary distribution."""
    transition = process.transition_tensor().numpy()  # [bit, state, next state]
    vector = mrrxor.stationary_distribution(process.transition_tensor()).numpy()
    for bit in bits:
        vector = vector @ transition[bit]
    return float(vector.sum())


def prefix_probability(tokens: list[int], number_of_generators: int, strength: float) -> float:
    """P(the first tokens are these) by enumeration: per round, the summed probability of every order that starts with
    the generators shown in it; times each generator's probability of its bits."""
    orders = all_orders(number_of_generators)
    probability_of_order = order_probabilities(number_of_generators, strength)
    probability = 1.0
    for round_start in range(0, len(tokens), number_of_generators):
        shown = [token // 2 for token in tokens[round_start: round_start + number_of_generators]]
        consistent = (orders[:, : len(shown)] == np.array(shown)[None, :]).all(axis=1)
        probability *= probability_of_order[consistent].sum()
    for generator in range(number_of_generators):
        bits = [token % 2 for token in tokens if token // 2 == generator]
        probability *= bits_probability(bits)
    return probability


def brute_force_next_token(tokens: list[int], number_of_generators: int, strength: float) -> np.ndarray:
    """P(next token | these tokens) [2N] by enumeration."""
    joint = [prefix_probability(tokens + [token], number_of_generators, strength)
             for token in range(2 * number_of_generators)]
    return np.array(joint) / prefix_probability(tokens, number_of_generators, strength)


@pytest.mark.parametrize("number_of_generators, strength",
                         [(3, 0.1), (3, 1e-3), (3, 0.0), (6, 0.1), (6, 1e-2), (6, 0.0)])
def test_exact_next_token_against_brute_force(number_of_generators, strength):
    """Every position of the first round and a half, on sequences that left the fixed order (λ > 0)."""
    condition = Condition(number_of_generators, strength)
    tokens, strengths = process.sample_sequences(condition, 400, 7)
    chosen = [0, 1, 2]
    if strength > 0:
        left_fixed_order = (tokens[:, :number_of_generators] // 2 != np.arange(number_of_generators)).any(axis=1)
        chosen = list(np.nonzero(left_fixed_order)[0][:3]) + [0, 1]
    exact = process.exact_next_token(condition, tokens[chosen], strengths[chosen])
    checked_positions = number_of_generators + number_of_generators // 2 + 1
    for row, sequence in enumerate(tokens[chosen]):
        for position in range(checked_positions):
            expected = brute_force_next_token(list(sequence[:position]), number_of_generators, strength)
            np.testing.assert_allclose(exact[row, position, : 2 * number_of_generators], expected, atol=1e-12)
            assert exact[row, position, 2 * number_of_generators:].sum() == 0


def test_generator_beliefs_against_the_forward_recursion():
    """The belief of every generator is the normalised forward vector of its own bits, whatever the order."""
    tokens, _ = process.sample_sequences(Condition(3, 0.1), 5, 2)
    beliefs = process.generator_beliefs(tokens, 3)  # [generator, sequence, bits seen, state]
    transition = process.transition_tensor().numpy()
    for generator in range(3):
        for row, sequence in enumerate(tokens):
            vector = mrrxor.stationary_distribution(process.transition_tensor()).numpy()
            own_bits = [token % 2 for token in sequence if token // 2 == generator]
            for bits_seen, bit in enumerate(own_bits[:6]):
                np.testing.assert_allclose(beliefs[generator, row, bits_seen], vector, atol=1e-12)
                vector = vector @ transition[bit]
                vector = vector / vector.sum()


def test_interleave_inverts_and_bits_seen_example():
    bits = process.sample_bits(3, 50, 3)
    orders = np.random.default_rng(0).permuted(process.fixed_orders(3, 50).copy(), axis=2)
    np.testing.assert_array_equal(process.bits_of(process.interleave(bits, orders), 3), bits)
    assert [int(process.bits_seen(np.array(5), generator, 4)) for generator in range(4)] == [2, 1, 1, 1]


def test_announced_model_uses_each_sequences_lambda():
    condition = Condition(3, None)
    tokens, strengths = process.sample_sequences(condition, 200, 3)
    assert set(strengths) == {0.0, 0.1}
    inputs = process.model_inputs(condition, tokens, strengths)
    np.testing.assert_array_equal(inputs[:, 0], np.where(strengths == 0, 6, 7))
    np.testing.assert_array_equal(inputs[:, 1:], tokens[:, :-1])
    assert (tokens[strengths == 0] // 2 == np.arange(96) % 3).all(), "a λ = 0 sequence left the fixed order"
    exact = process.exact_next_token(condition, tokens[:6], strengths[:6])
    for row in range(6):
        for position in range(5):
            expected = brute_force_next_token(list(tokens[row, :position]), 3, float(strengths[row]))
            np.testing.assert_allclose(exact[row, position, :6], expected, atol=1e-12)


@pytest.mark.parametrize("condition", [Condition(3, 0.1), Condition(6, 0.1), Condition(3, None)])
def test_sampler_against_the_exact_distribution(condition):
    """The mean exact next-token distribution at a position equals the frequency of each token there, within 5 standard
    errors (40000 sequences, the first two rounds)."""
    number_of_sequences = 40000
    tokens, strengths = process.sample_sequences(condition, number_of_sequences, 11)
    exact = process.exact_next_token(condition, tokens, strengths)
    for position in range(2 * condition.number_of_generators):
        mean_exact = exact[:, position].mean(axis=0)  # [token]
        counts = np.bincount(tokens[:, position], minlength=condition.vocabulary_size)
        standard_errors = np.sqrt(mean_exact * (1 - mean_exact) / number_of_sequences)
        assert (np.abs(counts / number_of_sequences - mean_exact) <= 5 * standard_errors + 1e-12).all()


@pytest.mark.parametrize("number_of_generators, strength", [(3, 0.0), (3, 0.01), (6, 0.0), (6, 0.1)])
def test_can_emit_next_matches_the_order_rule(number_of_generators, strength):
    for position_class in range(number_of_generators):
        shown = np.arange(position_class)[None, :]
        probabilities = process.next_generator_probabilities(shown, position_class, np.array([strength]),
                                                             number_of_generators)[0]
        for generator in range(number_of_generators):
            assert (probabilities[generator] > 0) == process.can_emit_next(position_class, generator, strength)


@pytest.mark.parametrize("condition", [Condition(3, 0.1), Condition(6, 0.01)])
def test_exact_next_token_needs_only_the_model_inputs(condition):
    tokens, strengths = process.sample_sequences(condition, 50, 3)
    inputs = process.model_inputs(condition, tokens, strengths)
    exact = process.exact_next_token(condition, tokens, strengths)
    np.testing.assert_allclose(process.exact_next_token_of_inputs(condition, inputs), exact, atol=1e-12)


def test_the_models():
    names = [condition.name for condition in conditions_of("big-run")]
    assert len(set(names)) == 29
    assert "n6-lambda-0.001-width-128-learned" in names
    assert "n3-announced-width-128-rope" in names
    long_names = [condition.name for condition in conditions_of("big-run-long")]
    assert len(set(long_names)) == 11
    assert "n6-lambda-0.03-width-128-rope" in long_names
    assert condition_named("big-run", "n3-announced-width-128-rope").vocabulary_size == 8


def test_the_schedules():
    short = SCHEDULES["big-run"]
    assert len(short.snapshot_steps) == 31
    assert len(short.evaluation_steps) == 101
    assert learning_rate_at(90000, short) == 5e-4
    assert abs(learning_rate_at(100000, short) - 5e-8) < 1e-18
    long = SCHEDULES["big-run-long"]
    assert len(long.snapshot_steps) == 1 + 30 + 8  # step 0, log-spaced, every 25k from 100k (300k is in both)
    assert set(range(100000, 300001, 25000)) <= set(long.snapshot_steps)
    assert len(long.evaluation_steps) == 151
    assert learning_rate_at(270000, long) == 5e-4
    assert abs(learning_rate_at(285001, long) - 2.5e-4) < 1e-12
    assert abs(learning_rate_at(300000, long) - 5e-4 / 30000) < 1e-12


def test_bits_do_not_depend_on_lambda():
    fixed, _ = process.sample_sequences(Condition(3, 0.0), 20, 5)
    random, _ = process.sample_sequences(Condition(3, 0.1), 20, 5)
    np.testing.assert_array_equal(process.bits_of(fixed, 3), process.bits_of(random, 3))
    assert process.transition_tensor().dtype == torch.float64


def test_control_runs_change_only_the_named_setting():
    """Seed 0 draws batch b from seed b, as ever; other seeds draw other batches; every run has its own folders."""
    default = Condition(3, 0.1)
    tokens_of_seed_7, _ = process.sample_sequences(default, 256, 7)
    np.testing.assert_array_equal(task_of("big-run", default).batch(7)[1], tokens_of_seed_7)

    other_seed = replace(default, optimisation=Optimisation(seed=1))
    tokens_of_offset_seed, _ = process.sample_sequences(default, 256, 1_000_007)
    np.testing.assert_array_equal(task_of("big-run", other_seed).batch(7)[1], tokens_of_offset_seed)
    assert BATCH_SEEDS_PER_SEED > max(schedule.steps for schedule in SCHEDULES.values())

    large_batch = replace(default, optimisation=Optimisation(batch_size=4096))
    assert task_of("big-run", large_batch).batch(7)[1].shape == (4096, 96)

    conditions = [default, other_seed, large_batch]
    for changed in [Optimisation(weight_decay=0.0), Optimisation(initialisation=GPT2_INITIALISATION)]:
        conditions.append(replace(default, optimisation=changed))
    assert default.name == "n3-lambda-0.1-width-128-rope"
    one_layer = condition_named("big-run", "n3-lambda-0.1-width-128-rope-layers-1")
    assert one_layer.model_config == {**default.model_config, "n_layers": 1}
    assert len({run_directory_of("big-run", condition) for condition in conditions}) == 5
    assert len({readouts_directory_of("big-run", condition) for condition in conditions}) == 5


@pytest.mark.parametrize("count", [1, 3, 6])
def test_cached_sampler_preserves_draws(count):
    for seed in [7, 42, 7]:
        reference = mrrxor.sample(mrrxor.transition_tensor(process.EPSILON), count * 17, process.ROUNDS,
                                  torch.Generator().manual_seed(seed))
        np.testing.assert_array_equal(process.sample_bits(count, 17, seed), reference.reshape(count, 17, -1).numpy())


@pytest.mark.parametrize("count, strength", [(1, 0.0), (3, 0.0), (3, 0.1), (6, 0.03)])
def test_fixed_order_flips_match_full_filter(count, strength):
    condition = Condition(count, strength)
    tokens = process.fixed_order_sequences(count, 11, 42)[:, :5 * count]
    histories = process.model_inputs(condition, tokens, np.full(len(tokens), strength))
    after_flip = process.fixed_order_alternatives(condition, tokens)

    def forecast(inputs):
        return process.exact_next_token_of_inputs(condition, inputs)

    base = forecast(histories)
    for position in range(1, histories.shape[1]):
        flipped = histories.copy()
        flipped[:, position] ^= 1
        np.testing.assert_allclose(after_flip(flipped, position, base), forecast(flipped), atol=1e-14, rtol=0)
    letters = [[2 * g, 2 * g + 1] for g in range(count)]
    alternatives = alternatives_by_generator(letters, condition.vocabulary_size)
    expected = covariance_attention(histories, forecast, alternatives)
    actual = covariance_attention(histories, forecast, alternatives, after_flip)
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def test_readout_reuses_each_batch_and_matches_separate_probes(monkeypatch):
    monkeypatch.setattr(interleaving, "READOUT_SEQUENCES", 64)
    monkeypatch.setattr(probes, "FORWARD_CHUNK", 20)
    condition = Condition(3, None, width=16)
    model = training.new_model(condition.model_config, "cpu").eval()
    data = interleaving.ReadoutData(condition)
    names = [interleaving.SHARED_PROBE, interleaving.PER_POSITION_PROBE]
    with patch.object(model, "residual", wraps=model.residual) as forward:
        rows = interleaving.readout_rows(model, data, names, "cpu")
        assert forward.call_count == 4 * len(data.inputs)  # three full chunks and a partial chunk per announcement
    expected = []
    for inputs in data.inputs.values():
        features = [probes.activations(model, inputs, positions, "cpu")
                    for positions in data.positions]
        for x, beliefs in zip(features, data.beliefs):
            targets = {str(g): belief for g, belief in enumerate(beliefs)}
            expected.extend(probes.shared_probe_r_squared(x, targets, data.is_test_sequence).values())
        for x, beliefs in zip(features, data.beliefs):
            for belief in beliefs:
                expected.append(probes.least_squares_probe_r_squared(
                    x, belief, data.fitting_sequences, data.test_sequences, map_per_position=True))
    np.testing.assert_allclose([row["r_squared"] for row in rows], expected, atol=1e-8, rtol=0)
