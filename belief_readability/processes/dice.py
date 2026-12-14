"""The dice process: at the start of a sequence one of K dice is picked uniformly and then rolled 64 times.

The K dice are the first K of a fixed pool of 5000, drawn once from a Dirichlet distribution with all six parameters 3.
The first dice do not depend on the size of the pool.
For K = ∞ every sequence gets a new die from the same distribution. The rolls are tokens 0-5; the model reads a
beginning token (6) and the first 63 rolls, so at input position p it has seen p rolls and predicts the next one.

Exact prediction after the face counts c (n rolls):
    K dice    belief over the dice b_k ∝ Π_j θ_kj^c_j, prediction Σ_k b_k θ_k   (θ_kj: probability of face j for die k)
    K = ∞     (3 + c_j) / (18 + n)
E.g. two dice, (0.5, 0.1, 0.1, 0.1, 0.1, 0.1) and a fair one: after one roll of face 0 the belief is (0.75, 0.25).
"""

from functools import cache

import numpy as np
from einops import einsum
from scipy.special import logsumexp

FACES = 6
DIRICHLET_CONCENTRATION = 3.0  # all six parameters of the Dirichlet distribution the dice are drawn from
POOL_SIZE = 5000
POOL_SEED = 0
ROLLS = 64
BEGINNING_TOKEN = FACES
VOCABULARY_SIZE = FACES + 1
INFINITELY_MANY = None  # K = ∞: a new die for every sequence


@cache
def dice_pool() -> np.ndarray:
    """The 5000 dice [die, face], each a distribution over the six faces. Drawn once and then kept, read-only, because
    every training batch needs it."""
    concentration = np.full(FACES, DIRICHLET_CONCENTRATION)
    dice = np.random.default_rng(POOL_SEED).dirichlet(concentration, size=POOL_SIZE)
    dice.flags.writeable = False
    return dice


def sample_rolls(number_of_dice: int | None, number_of_sequences: int, seed: int | list[int]) -> np.ndarray:
    """rolls[sequence, roll] in 0, ..., 5."""
    random_generator = np.random.default_rng(seed)
    if number_of_dice is INFINITELY_MANY:
        concentration = np.full(FACES, DIRICHLET_CONCENTRATION)
        face_probabilities = random_generator.dirichlet(concentration, size=number_of_sequences)
    else:
        chosen_dice = random_generator.integers(number_of_dice, size=number_of_sequences)
        face_probabilities = dice_pool()[chosen_dice]  # [sequence, face]
    cumulative = np.cumsum(face_probabilities, axis=1)  # [sequence, face]
    uniforms = random_generator.random((number_of_sequences, ROLLS))
    passes_face = uniforms[:, :, None] > cumulative[:, None, :-1]  # [sequence, roll, face 0-4]
    return passes_face.sum(axis=2).astype(np.int64)


def model_inputs(rolls: np.ndarray) -> np.ndarray:
    """The beginning token followed by every roll but the last [sequence, position]. E.g. rolls 3 0 5 -> 6 3 0."""
    beginning = np.full((len(rolls), 1), BEGINNING_TOKEN, dtype=np.int64)
    return np.concatenate([beginning, rolls[:, :-1]], axis=1)


def counts_seen(rolls: np.ndarray) -> np.ndarray:
    """How often the model has seen each face at each input position [sequence, position, face].
    E.g. rolls 3 0 3 -> position 0: nothing; position 1: face 3 once; position 2: faces 0 and 3 once each."""
    is_face = np.eye(FACES)[rolls]  # [sequence, roll, face]
    counts = np.zeros_like(is_face)
    counts[:, 1:] = np.cumsum(is_face, axis=1)[:, :-1]
    return counts


def log_beliefs(counts: np.ndarray, number_of_dice: int) -> np.ndarray:
    """The exact log belief over the dice [..., die] after the counts [..., face]. In logs, so that tiny beliefs stay
    finite."""
    log_dice = np.log(dice_pool()[:number_of_dice])
    unnormalised = einsum(counts, log_dice, "... face, die face -> ... die")
    return unnormalised - logsumexp(unnormalised, axis=-1, keepdims=True)


def exact_next_roll(rolls: np.ndarray, number_of_dice: int | None) -> np.ndarray:
    """The exact distribution of every roll given the rolls before it [sequence, position, face]."""
    counts = counts_seen(rolls)
    if number_of_dice is INFINITELY_MANY:
        rolls_so_far = counts.sum(axis=-1, keepdims=True)
        return (DIRICHLET_CONCENTRATION + counts) / (FACES * DIRICHLET_CONCENTRATION + rolls_so_far)
    beliefs = np.exp(log_beliefs(counts, number_of_dice))
    dice = dice_pool()[:number_of_dice]
    return einsum(beliefs, dice, "sequence position die, die face -> sequence position face")


def exact_next_token(rolls: np.ndarray, number_of_dice: int | None) -> np.ndarray:
    """exact_next_roll over the whole vocabulary [sequence, position, token]; the beginning token has probability 0."""
    next_roll = exact_next_roll(rolls, number_of_dice)
    beginning_token = np.zeros((*next_roll.shape[:2], 1))
    return np.concatenate([next_roll, beginning_token], axis=-1)


def exact_next_token_of_inputs(inputs: np.ndarray, number_of_dice: int | None) -> np.ndarray:
    """exact_next_token from the model inputs [sequence, position] alone."""
    unread_last_roll = np.zeros((len(inputs), 1), dtype=np.int64)  # only ever predicted, so any roll will do
    rolls = np.concatenate([inputs[:, 1:], unread_last_roll], axis=1)
    return exact_next_token(rolls, number_of_dice)
