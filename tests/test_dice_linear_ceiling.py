"""The ceiling of an affine probe on the dice (experiments/dice_linear_ceiling.py)."""

import numpy as np
import torch
from einops import rearrange

from belief_readability.probes import held_out_r_squared, least_squares_probe_r_squared, split_sequences
from experiments import dice_long_runs
from experiments.dice import ReadoutData
from experiments.dice_linear_ceiling import linear_ceilings
from experiments.dice_long_runs import unseen_dice_rolls


def test_ceiling_is_the_projection_onto_the_principal_components(monkeypatch):
    """K = 20 in several batches, against a singular value decomposition of all beliefs at once."""
    monkeypatch.setattr(dice_long_runs, "SEQUENCES_PER_BATCH", 70)
    rolls = unseen_dice_rolls(400)
    beliefs = ReadoutData(20, rolls).belief
    fitting_sequences, test_sequences = split_sequences(400)
    fitting_beliefs = rearrange(beliefs[fitting_sequences], "sequence position die -> (sequence position) die")
    test_beliefs = rearrange(beliefs[test_sequences], "sequence position die -> (sequence position) die")
    mean = fitting_beliefs.mean(axis=0)
    _, _, components = np.linalg.svd(fitting_beliefs - mean, full_matrices=False)  # [component, die]
    ceilings = linear_ceilings(rolls, [1, 3, 8], 20, "cpu")
    for width, ceiling in ceilings.items():
        used = components[:width]
        projected = mean + (test_beliefs - mean) @ used.T @ used
        np.testing.assert_allclose(ceiling, held_out_r_squared(test_beliefs, projected), rtol=1e-9)
    assert ceilings[1] < ceilings[3] < ceilings[8] < 1


def test_ceiling_is_one_when_the_width_holds_the_beliefs():
    """K = 5 beliefs vary in 4 dimensions."""
    ceilings = linear_ceilings(unseen_dice_rolls(200), [3, 4, 128], 5, "cpu")
    assert ceilings[3] < 1 - 1e-6
    np.testing.assert_allclose([ceilings[4], ceilings[128]], 1, atol=1e-12)


def test_no_probe_on_as_many_features_is_above_the_ceiling():
    """Features made to be as good as possible: 3 fixed combinations of the belief itself, K = 20."""
    rolls = unseen_dice_rolls(400)
    beliefs = ReadoutData(20, rolls).belief
    features = beliefs @ np.random.default_rng(0).normal(size=(20, 3))
    probe_r_squared = least_squares_probe_r_squared(features, beliefs, *split_sequences(400), map_per_position=False)
    assert probe_r_squared < linear_ceilings(rolls, [3], 20, "cpu")[3]


def test_example_of_the_docstring():
    beliefs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=torch.float64)
    centred = beliefs - beliefs.mean(dim=0)
    _, components = torch.linalg.eigh(centred.T @ centred)
    np.testing.assert_allclose(abs(components[:, 1]), np.sqrt([0.5, 0.5]))
