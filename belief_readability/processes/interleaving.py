"""N interleaved MRRXOR generators (N = 1, 3 or 6): sampling, exact beliefs, exact next-token distribution.

Every generator is an independent MRRXOR process (Artemy Kolchinsky's implementation in third_party/belief_state, mixing
probability 0.05), started from its stationary distribution. Each emits one bit per round, 32 rounds. Generator g shows
its bit as token 2 g + bit, so every token names its generator (separate alphabets). The order within a round follows
processes/orders.py: the fixed order 0, 1, ..., N-1 with probability 1 - λ, otherwise one of the others.

The model reads a first token and then every token but the last, so that its output at input position p predicts token p
from tokens 0, ..., p-1. The first token is 2 N, the same in every sequence. In the announced process λ is 0 or 0.1
with probability 1/2 per sequence, and the first token says which: 2 N for λ = 0, 2 N + 1 for λ = 0.1.

Example (3 generators, λ = 0): the first round's bits 1, 0, 1 give tokens 1, 2, 5; the model reads 6, 1, 2, 5, ...

The exact next-token distribution is P(generator g emits next | the generators shown so far in this round) times the
exact distribution of g's next bit given g's bits so far.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache

import numpy as np
import torch
from einops import einsum, rearrange

from belief_readability.processes.orders import next_generator_probabilities, sample_orders
from belief_readability.third_party.belief_state import mrrxor

EPSILON = 0.05  # MRRXOR's mixing probability
ROUNDS = 32  # every generator emits once per round
ANNOUNCED_STRENGTHS = [0.0, 0.1]  # the λ values of the announced process, half of the sequences each
ORDER_SEED = 1  # the orders of batch `seed` are drawn by np.random.default_rng([seed, ORDER_SEED])
ANNOUNCEMENT_SEED = 2


@dataclass(frozen=True)
class Interleaving:
    """One version of the process. strength is λ; None for the announced one (λ drawn per sequence, named by the first
    input token)."""
    number_of_generators: int
    strength: float | None

    @property
    def announced(self) -> bool:
        return self.strength is None

    @property
    def sequence_length(self) -> int:
        """E.g. 3 generators -> 96 tokens, 6 generators -> 192."""
        return self.number_of_generators * ROUNDS

    @property
    def beginning_token(self) -> int:
        """The first input token when λ is not announced. E.g. 3 generators (tokens 0-5) -> 6."""
        return 2 * self.number_of_generators

    @property
    def vocabulary_size(self) -> int:
        """Two tokens per generator and the first input token (announced: one per announced λ)."""
        number_of_first_tokens = len(ANNOUNCED_STRENGTHS) if self.announced else 1
        return 2 * self.number_of_generators + number_of_first_tokens

    @property
    def told_strengths(self) -> list[float]:
        """The λ values that the first input token can tell: both for the announced process, else its own."""
        return ANNOUNCED_STRENGTHS if self.announced else [self.strength]


@cache
def transition_tensor() -> torch.Tensor:
    """Shared MRRXOR transition tensor [bit, state, next state]. Treat it as read-only."""
    return mrrxor.transition_tensor(EPSILON)


@cache
def next_bit_given_state() -> np.ndarray:
    """P(bit | state) [bit, state]."""
    probabilities = transition_tensor().sum(dim=2).numpy()
    probabilities.setflags(write=False)
    return probabilities


@cache
def _sampling_cdfs() -> tuple[np.ndarray, np.ndarray]:
    """The same two inverse-CDF tables as mrrxor.sample, independent of the batch seed."""
    transition = transition_tensor()
    joint = transition.permute(1, 0, 2).flatten(1)
    initial = mrrxor.stationary_distribution(transition)
    return joint.cumsum(1)[:, :-1].contiguous().numpy(), initial.cumsum(0)[:-1].numpy()


def sample_bits(number_of_generators: int, number_of_sequences: int, seed: int) -> np.ndarray:
    """bits[generator, sequence, round], every generator from its stationary distribution."""
    random_generator = torch.Generator().manual_seed(seed)
    number_of_samples = number_of_generators * number_of_sequences
    uniforms = torch.rand(number_of_samples, ROUNDS + 1, dtype=torch.float64, generator=random_generator)
    bits = mrrxor._sample(*_sampling_cdfs(), uniforms.numpy())
    return rearrange(bits, "(generator sequence) round -> generator sequence round",
                     generator=number_of_generators)


def fixed_orders(number_of_generators: int, number_of_sequences: int) -> np.ndarray:
    """orders[sequence, round, place in the round], every round (0, 1, ..., N-1)."""
    return np.broadcast_to(np.arange(number_of_generators), (number_of_sequences, ROUNDS, number_of_generators))


def interleave(bits: np.ndarray, orders: np.ndarray) -> np.ndarray:
    """tokens[sequence, position] from bits[generator, sequence, round] and orders[sequence, round, place].
    E.g. the round with bits (1, 0, 1) of generators 0, 1, 2 in the order (2, 0, 1) -> tokens 5, 1, 2."""
    bits_by_sequence = rearrange(bits, "generator sequence round -> sequence round generator")
    shown_bits = np.take_along_axis(bits_by_sequence, orders, axis=2)
    tokens = 2 * orders + shown_bits
    return rearrange(tokens, "sequence round place -> sequence (round place)").astype(np.int64)


def bits_of(tokens: np.ndarray, number_of_generators: int) -> np.ndarray:
    """The inverse of interleave: bits[generator, sequence, round], read from the tokens whatever the order.
    E.g. the round 5, 1, 2 -> bits (1, 0, 1) of generators 0, 1, 2."""
    tokens_by_round = rearrange(tokens, "sequence (round place) -> sequence round place", place=number_of_generators)
    generators, shown_bits = np.divmod(tokens_by_round, 2)
    bits = np.empty_like(tokens_by_round)
    np.put_along_axis(bits, generators, shown_bits, axis=2)
    return rearrange(bits, "sequence round generator -> generator sequence round")


def sample_sequences(process: Interleaving, number_of_sequences: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(tokens [sequence, position] without the first input token, λ [sequence]). The bits depend on the seed only, not
    on λ."""
    number_of_generators = process.number_of_generators
    bits = sample_bits(number_of_generators, number_of_sequences, seed)
    if process.announced:
        announcement_generator = np.random.default_rng([seed, ANNOUNCEMENT_SEED])
        announced = announcement_generator.integers(0, len(ANNOUNCED_STRENGTHS), size=number_of_sequences)
        strengths = np.array(ANNOUNCED_STRENGTHS)[announced]
    else:
        strengths = np.full(number_of_sequences, process.strength)
    if (strengths == 0).all():
        orders = fixed_orders(number_of_generators, number_of_sequences)
    else:
        order_generator = np.random.default_rng([seed, ORDER_SEED])
        orders = sample_orders(strengths, order_generator, number_of_generators, ROUNDS)
    return interleave(bits, orders), strengths


def fixed_order_sequences(number_of_generators: int, number_of_sequences: int, seed: int) -> np.ndarray:
    """tokens[sequence, position] with every round in the fixed order."""
    bits = sample_bits(number_of_generators, number_of_sequences, seed)
    return interleave(bits, fixed_orders(number_of_generators, number_of_sequences))


def first_input_tokens(process: Interleaving, strengths: np.ndarray) -> np.ndarray:
    """[sequence]. E.g. 3 generators: always 6; announced: 6 for λ = 0, 7 for λ = 0.1."""
    if not process.announced:
        return np.full(len(strengths), process.beginning_token)
    announced = np.array([ANNOUNCED_STRENGTHS.index(strength) for strength in strengths])
    return process.beginning_token + announced


def model_inputs(process: Interleaving, tokens: np.ndarray, strengths: np.ndarray) -> np.ndarray:
    """The first input token followed by every token but the last [sequence, position]."""
    first_tokens = first_input_tokens(process, strengths)
    return np.concatenate([first_tokens[:, None], tokens[:, :-1]], axis=1).astype(np.int64)


def generator_beliefs(tokens: np.ndarray, number_of_generators: int) -> np.ndarray:
    """Every generator's exact belief about its hidden state [generator, sequence, bits seen (0..32), state]: entry k is
    the belief after the generator's first k bits (k = 0: the stationary distribution)."""
    bits = bits_of(tokens, number_of_generators)
    beliefs = [mrrxor.beliefs(transition_tensor(), torch.from_numpy(generator_bits)).numpy() for generator_bits in bits]
    return np.stack(beliefs)


def bits_seen(position: np.ndarray, generator: int, number_of_generators: int) -> np.ndarray:
    """In a fixed-order sequence, how many of the generator's bits are among tokens 0, ..., position - 1.
    E.g. 3 generators, position 4 (generators 0, 1, 2, 0 shown) -> generator 0: 2, generators 1 and 2: 1."""
    return (position - generator + number_of_generators - 1) // number_of_generators


def exact_next_token(process: Interleaving, tokens: np.ndarray, strengths: np.ndarray) -> np.ndarray:
    """The exact distribution of token p given tokens 0, ..., p-1 and λ [sequence, position, vocabulary], float64.
    First-input tokens have probability 0."""
    number_of_generators = process.number_of_generators
    beliefs = generator_beliefs(tokens, number_of_generators)
    number_of_sequences, number_of_positions = tokens.shape
    sequence_numbers = np.arange(number_of_sequences)
    distribution = np.zeros((number_of_sequences, number_of_positions, process.vocabulary_size))
    for position in range(number_of_positions):
        round_index, number_shown = divmod(position, number_of_generators)
        shown = tokens[:, round_index * number_of_generators: position] // 2  # [sequence, place in the round]
        next_generator = next_generator_probabilities(shown, number_shown, strengths, number_of_generators)
        for generator in range(number_of_generators):
            shown_this_round = (shown == generator).any(axis=1)
            seen = round_index + shown_this_round.astype(np.int64)
            belief = beliefs[generator][sequence_numbers, seen]  # [sequence, state]
            next_bit = einsum(belief, next_bit_given_state(), "sequence state, bit state -> sequence bit")
            distribution[:, position, 2 * generator: 2 * generator + 2] = next_generator[:, [generator]] * next_bit
    return distribution


def exact_next_token_of_inputs(process: Interleaving, inputs: np.ndarray) -> np.ndarray:
    """exact_next_token from the model inputs [sequence, position] alone, for a process with a known λ."""
    number_of_generators = process.number_of_generators
    # exact_next_token wants complete rounds. The last token is only ever predicted, never read, so any token of the
    # generator missing from the last round will do.
    shown_in_last_round = inputs[:, inputs.shape[1] - number_of_generators + 1:] // 2
    missing_generator = sum(range(number_of_generators)) - shown_in_last_round.sum(axis=1)
    tokens = np.concatenate([inputs[:, 1:], 2 * missing_generator[:, None]], axis=1)
    return exact_next_token(process, tokens, np.full(len(inputs), process.strength))


def fixed_order_alternatives(process: Interleaving, tokens: np.ndarray) -> Callable[[np.ndarray, int, np.ndarray], np.ndarray]:
    """Cache the unmodified prefixes and speaker probabilities for the null model's single-bit flips.

    The histories have fixed order, but the model's next-speaker probabilities still use its training λ.
    Input position 1 is the first bit, and position 0 holds the beginning token.
    """
    count = process.number_of_generators
    order = np.arange(count)
    if process.announced or not np.all(tokens.reshape(len(tokens), -1, count) // 2 == order):
        raise ValueError("Expected fixed-order histories with a known λ")
    beliefs = generator_beliefs(tokens, count)
    transition = transition_tensor().numpy()
    speaker_probabilities = np.array([
        next_generator_probabilities(order[None, :place], place, np.array([process.strength]), count)[0]
        for place in order
    ])

    def after_flip(modified: np.ndarray, position: int, base: np.ndarray) -> np.ndarray:
        round_index, speaker = divmod(position - 1, count)
        belief = beliefs[speaker, :, round_index]
        mass = speaker_probabilities[:speaker + 1, speaker]
        predictions = base.copy()
        # This speaker cannot speak again until the next round. Replay only its own subsequent bits.
        for start in range((round_index + 1) * count, modified.shape[1], count):
            bits = modified[:, start - count + speaker + 1] % 2
            belief = np.einsum("bi,bij->bj", belief, transition[bits])
            belief /= belief.sum(axis=1, keepdims=True)
            next_bit = belief @ next_bit_given_state().T
            predictions[:, start:start + speaker + 1, 2 * speaker:2 * speaker + 2] = (
                mass[None, :, None] * next_bit[:, None, :])
        return predictions

    return after_flip


def can_emit_next(position_class: int, generator: int, strength: float) -> bool:
    """In a fixed-order round in which generators 0, ..., position_class - 1 have emitted: can the generator be next?
    λ = 0: only generator position_class. λ > 0: every generator that has not emitted yet."""
    if strength == 0:
        return generator == position_class
    return generator >= position_class
