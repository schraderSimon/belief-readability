"""The prediction error of each way of representing the belief (experiments/dice_prediction_error.py)."""

import numpy as np
import torch
from einops import rearrange

from belief_readability.probes import activations, held_out_r_squared, least_squares_predictions, split_sequences
from belief_readability.processes.dice import (
    INFINITELY_MANY,
    VOCABULARY_SIZE,
    dice_pool,
    exact_next_roll,
    model_inputs,
    sample_rolls,
)
from belief_readability.transformer import Config, Transformer
from experiments import dice_long_runs
from experiments.dice import READOUT_POSITIONS, ReadoutData
from experiments.dice_prediction_error import (
    BEST_LINEAR_BELIEF,
    CLIPPED_SHARE,
    ERROR,
    HIGH_VARIANCE_BELIEF,
    HIGH_VARIANCE_DIRECTIONS,
    HIGH_VARIANCE_PROBE_R_SQUARED,
    INFINITE_DICE_RULE,
    LINEARLY_READ_OUT_BELIEF,
    MODEL,
    PROBE_R_SQUARED,
    UNIFORM_GUESSING,
    WIDTHS_PART,
    PredictionError,
    prediction_errors,
)


def small_model(width: int) -> Transformer:
    return Transformer(Config(d_model=width, d_head=4, n_heads=2, n_layers=1, d_mlp=16, n_ctx=64,
                              d_vocab=VOCABULARY_SIZE))


def mean_kl(exact: np.ndarray, prediction: np.ndarray) -> float:
    """Both [sample, face]."""
    clipped = np.clip(prediction, 1e-12, None)
    renormalised = clipped / clipped.sum(axis=1, keepdims=True)
    return float((exact * np.log(exact / renormalised)).sum(axis=1).mean())


def test_errors_against_all_sequences_at_once(monkeypatch):
    """K = 20 in several batches. Width 8 loses something of the belief, width 24 does not."""
    monkeypatch.setattr(dice_long_runs, "SEQUENCES_PER_BATCH", 70)
    number_of_dice = 20
    dice = dice_pool()[:number_of_dice]
    rolls = sample_rolls(number_of_dice, 400, 0)
    models = {8: small_model(8), 24: small_model(24)}
    results = prediction_errors(models, rolls, number_of_dice, "cpu")

    fitting_sequences, test_sequences = split_sequences(400)
    belief = ReadoutData(number_of_dice, rolls).belief
    test_belief = rearrange(belief[test_sequences], "sequence position die -> (sequence position) die")
    exact = test_belief @ dice
    rule = exact_next_roll(rolls, INFINITELY_MANY)[test_sequences][:, READOUT_POSITIONS]
    rule = rearrange(rule, "sequence position face -> (sequence position) face")
    np.testing.assert_allclose(results[INFINITE_DICE_RULE][ERROR], mean_kl(exact, rule))
    entropy = -(exact * np.log(exact)).sum(axis=1).mean()
    np.testing.assert_allclose(results[UNIFORM_GUESSING][ERROR], np.log(6) - entropy)

    inputs = model_inputs(rolls)
    for width, model in models.items():
        errors = results[WIDTHS_PART][width]
        with torch.no_grad():
            logits = model(torch.as_tensor(inputs[test_sequences])).double()
        softmax_over_faces = torch.softmax(logits[:, READOUT_POSITIONS, :6], dim=-1).numpy()
        softmax_over_faces = rearrange(softmax_over_faces, "sequence position face -> (sequence position) face")
        np.testing.assert_allclose(errors[MODEL][ERROR], mean_kl(exact, softmax_over_faces), rtol=1e-5)

        features = activations(model, inputs, READOUT_POSITIONS, "cpu")
        _, belief_read = least_squares_predictions(features, belief, fitting_sequences, test_sequences, False)
        np.testing.assert_allclose(errors[LINEARLY_READ_OUT_BELIEF][ERROR], mean_kl(exact, belief_read @ dice),
                                   rtol=1e-5)
        np.testing.assert_allclose(errors[PROBE_R_SQUARED], held_out_r_squared(test_belief, belief_read), rtol=1e-5)

        fitting_features = features[fitting_sequences]
        deviations = fitting_features - fitting_features.mean(axis=0)  # each position's mean removed
        deviations = rearrange(deviations, "sequence position feature -> (sequence position) feature")
        _, singular_values, directions = np.linalg.svd(deviations, full_matrices=False)  # [direction, feature]
        share_of_variance = np.cumsum(singular_values**2) / (singular_values**2).sum()
        number_of_directions = int((share_of_variance < 0.95).sum()) + 1
        assert errors[HIGH_VARIANCE_DIRECTIONS] == number_of_directions < width
        coordinates = features @ directions[:number_of_directions].T
        _, belief_read = least_squares_predictions(coordinates, belief, fitting_sequences, test_sequences, False)
        np.testing.assert_allclose(errors[HIGH_VARIANCE_BELIEF][ERROR], mean_kl(exact, belief_read @ dice), rtol=1e-5)
        np.testing.assert_allclose(errors[HIGH_VARIANCE_PROBE_R_SQUARED],
                                   held_out_r_squared(test_belief, belief_read), rtol=1e-5)

    fitting_belief = rearrange(belief[fitting_sequences], "sequence position die -> (sequence position) die")
    mean = fitting_belief.mean(axis=0)
    _, _, components = np.linalg.svd(fitting_belief - mean, full_matrices=False)  # [component, die]
    projected = mean + (test_belief - mean) @ components[:8].T @ components[:8]
    np.testing.assert_allclose(results[WIDTHS_PART][8][BEST_LINEAR_BELIEF][ERROR], mean_kl(exact, projected @ dice),
                               rtol=1e-8)
    assert BEST_LINEAR_BELIEF not in results[WIDTHS_PART][24]


def test_negative_probabilities_are_clipped():
    exact = np.array([[[0.5, 0.5, 0, 0, 0, 0], [1 / 6] * 6]])
    prediction = np.array([[[1.2, -0.2, 0.1, 0.1, 0.1, 0.1], [1 / 6] * 6]])
    error = PredictionError()
    error.add(exact, prediction)
    expected = 0.5 * np.log(0.5 / (1.2 / 1.6)) + 0.5 * np.log(0.5 / (1e-12 / 1.6))
    np.testing.assert_allclose(error.summary()[ERROR], expected / 2)
    assert error.summary()[CLIPPED_SHARE] == 0.5
