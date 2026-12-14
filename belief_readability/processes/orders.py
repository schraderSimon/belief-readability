"""The order in which N generators emit within a round.

Per round, the fixed order 0, 1, ..., N-1 with probability 1 - λ, otherwise one of the other N! - 1 orders, each with
probability λ / (N! - 1). λ is called `strength` in the code. At λ = 0 the order is always the fixed one.
"""

import itertools
import math
from functools import cache

import numpy as np


@cache
def all_orders(number_of_generators: int) -> np.ndarray:
    """Every order of the generators [order, place in the round], the fixed order first.
    E.g. 3 generators -> (0 1 2), (0 2 1), (1 0 2), (1 2 0), (2 0 1), (2 1 0)."""
    orders = np.array(list(itertools.permutations(range(number_of_generators))), dtype=np.int64)
    orders.setflags(write=False)
    return orders


def sample_orders(strengths: np.ndarray, random_generator: np.random.Generator, number_of_generators: int,
                  rounds: int) -> np.ndarray:
    """orders[sequence, round, place in the round] = the generator that emits there; strengths[sequence] = λ.
    E.g. λ = 0: every round is (0, 1, ..., N-1)."""
    orders = all_orders(number_of_generators)
    number_of_sequences = len(strengths)
    keeps_fixed_order = random_generator.random((number_of_sequences, rounds)) >= strengths[:, None]
    other_order = random_generator.integers(1, len(orders), size=(number_of_sequences, rounds))
    order_index = np.where(keeps_fixed_order, 0, other_order)
    return orders[order_index]


def next_generator_probabilities(shown: np.ndarray, number_shown: int, strengths: np.ndarray,
                                 number_of_generators: int) -> np.ndarray:
    """P(each generator emits next) [sequence, generator], given the generators shown so far in this round
    shown[sequence, :number_shown] (in order) and strengths[sequence] = λ.

    With R = N - number_shown generators left and c = λ / (N! - 1):
        shown so far in the fixed order (0, 1, ..., k-1):
            P(k next)              = (1 - λ + ((R-1)! - 1) c) / (1 - λ + (R! - 1) c)
            P(another one left)    = (R-1)! c / (1 - λ + (R! - 1) c)
        otherwise every generator left has probability 1 / R.
    E.g. N = 3, λ = 0.1: start of a round (0.92, 0.04, 0.04); after generator 0: (0, 0.9 / 0.92, 0.02 / 0.92)."""
    number_of_sequences = len(shown)
    number_left = number_of_generators - number_shown
    number_of_other_orders = max(math.factorial(number_of_generators) - 1, 1)  # one generator has no other order
    other_order = strengths / number_of_other_orders  # [sequence]
    in_fixed_order = (shown[:, :number_shown] == np.arange(number_shown)[None, :]).all(axis=1)  # [sequence]
    mass = 1 - strengths + (math.factorial(number_left) - 1) * other_order
    fixed_next = (1 - strengths + (math.factorial(number_left - 1) - 1) * other_order) / mass
    other_next = math.factorial(number_left - 1) * other_order / mass
    already_shown = np.zeros((number_of_sequences, number_of_generators), dtype=bool)
    for place in range(number_shown):
        already_shown[np.arange(number_of_sequences), shown[:, place]] = True
    probabilities = np.where(already_shown, 0.0, 1.0 / number_left)  # out of the fixed order: uniform
    fixed_order_probabilities = np.where(already_shown, 0.0, other_next[:, None])
    fixed_order_probabilities[:, number_shown] = fixed_next
    probabilities[in_fixed_order] = fixed_order_probabilities[in_fixed_order]
    return probabilities
