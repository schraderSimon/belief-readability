"""Artemy Kolchinsky's null model: an untrained transformer with two things put in by hand. The model is his; this is our
implementation of his description (see README.md in this folder).

1. Prediction injection. At input position n let p_n be the exact next-token distribution of the process and
   q_n = log(max(p_n, 1e-6)) minus its mean over the vocabulary. Before every block but the first, U_l q_n is added to
   the residual stream. U_l is a fixed random matrix per block (standard normal entries), scaled once so that U_l q_n
   has on average the same length as a row of the embedding matrix.
2. Fixed attention. In every block, attention is replaced by weights alpha[m, n] from input position n to the positions
   m <= n that are the same for every sequence: the attention output at n is Σ_m alpha[m, n] v[m], with v[m] the random
   network's own output-projected values. The columns of alpha sum to 1; a column of zeros gives no attention output.

alpha follows the covariance rule (covariance_attention). In histories sampled from the process, hide the token at
position m and keep the rest of the history. alpha[m, n] is proportional to the covariance between the next-token
probabilities at n and their logarithms when the hidden token takes each letter of its generator with its exact posterior
probability.

Two simpler rules, also Artemy's, can be used instead: attention that decays geometrically with the distance
(geometric_attention), and no attention at all (own_position_attention). Two more options change the injection: the
probabilities themselves instead of their logs, and an injection before the first block too.

Everything else (embeddings, LayerNorms, MLPs, biases) keeps its random network initialisation.

E.g. three generators in the fixed order (λ = 0): before generator 1 only its own earlier tokens can change the
prediction, so alpha puts all its weight on them.
"""

import itertools
from collections.abc import Callable

import numpy as np
import torch
from einops import einsum
from scipy.special import logsumexp

from belief_readability.probes import FixedAttention
from belief_readability.training import new_model
from belief_readability.transformer import Transformer

PROBABILITY_FLOOR = 1e-6
# Covariances below this are floating-point rounding, not real: they are products of two changes, and rounding changes a
# log-probability by at most 1e-14.
COVARIANCE_ROUNDING_NOISE = 1e-24

HISTORIES = 500  # sampled from the process to compute alpha and the size of the injection
HISTORY_SEED = 20261210
SEEDS = [0, 1, 2, 3, 4]  # of the random network; the injection matrices use 1000 + seed
INJECTION_SEED_OFFSET = 1000

NextTokenFunction = Callable[[np.ndarray], np.ndarray]
AlternativePrediction = Callable[[np.ndarray, int, np.ndarray], np.ndarray]


def centred_log_prediction(probabilities: np.ndarray, probability_floor: float = PROBABILITY_FLOOR) -> np.ndarray:
    """q = log(max(p, probability_floor)) minus its mean over the vocabulary (the last axis).
    E.g. p = (1, 0), floor 1e-6 -> logs (0, -13.8), mean -6.9 -> q = (6.9, -6.9)."""
    logs = np.log(np.maximum(probabilities, probability_floor))
    return logs - logs.mean(axis=-1, keepdims=True)


def centred_probabilities(probabilities: np.ndarray) -> np.ndarray:
    """p minus its mean over the vocabulary (the last axis). E.g. p = (1, 0) -> (0.5, -0.5)."""
    return probabilities - probabilities.mean(axis=-1, keepdims=True)


def alternatives_by_generator(letters_of_generators: list[list[int]], vocabulary_size: int) -> np.ndarray:
    """alternatives[token, a]: the other letters of the token's generator; -1 for tokens of no generator.
    E.g. generators with letters (0, 1) and (2, 3), vocabulary 5 -> token 0: 1, token 3: 2, token 4: -1."""
    number_of_alternatives = len(letters_of_generators[0]) - 1
    alternatives = np.full((vocabulary_size, number_of_alternatives), -1, dtype=np.int64)
    for letters in letters_of_generators:
        for index, token in enumerate(letters):
            for shift in range(1, len(letters)):
                alternatives[token, shift - 1] = letters[(index + shift) % len(letters)]
    return alternatives


def normalised_columns(weights: np.ndarray) -> np.ndarray:
    """weights[m, n] with every column n divided by its sum; a column of zeros stays zero.
    E.g. columns (1, 3) and (0, 0) -> (0.25, 0.75) and (0, 0)."""
    sums = weights.sum(axis=0, keepdims=True)
    safe_sums = np.where(sums > 0, sums, 1.0)
    return weights / safe_sums


def geometric_attention(number_of_positions: int, base: float = 0.5) -> np.ndarray:
    """alpha[m, n] proportional to base^(n - m) for m <= n, every column divided by its sum. The same for every process;
    the first input token gets weight like any other.
    E.g. base 1/2, 3 positions -> the last column is (1/4, 1/2, 1) / 1.75 = (0.14, 0.29, 0.57)."""
    key_positions = np.arange(number_of_positions)[:, None]
    query_positions = np.arange(number_of_positions)[None, :]
    distances = query_positions - key_positions
    is_visible = distances >= 0
    weights = np.where(is_visible, base ** np.maximum(distances, 0), 0.0)
    return normalised_columns(weights)


def own_position_attention(number_of_positions: int) -> np.ndarray:
    """alpha[n, n] = 1 and 0 elsewhere: no position sees another one."""
    return np.eye(number_of_positions)


def log_prefix_probabilities(inputs: np.ndarray, next_token: np.ndarray) -> np.ndarray:
    """log P(the tokens at input positions 1, ..., n | the first input token) [history, n], by the chain rule.
    next_token [history, position, vocabulary]: the exact distribution of the token after each input position.
    E.g. inputs (first, 0, 1), next_token (0.5, 0.5) at the first and (0.9, 0.1) after 0 -> (0, log 0.5, log 0.05)."""
    tokens_read = inputs[:, 1:]
    token_probabilities = np.take_along_axis(next_token[:, :-1], tokens_read[:, :, None], axis=2)[:, :, 0]
    log_probabilities = np.zeros(inputs.shape)
    log_probabilities[:, 1:] = np.cumsum(np.log(token_probabilities), axis=1)
    return log_probabilities


def probability_log_probability_covariance(letter_weights: np.ndarray, letter_predictions: np.ndarray) -> np.ndarray:
    """Σ_y Cov(p(y), log p(y)) when the next-token distribution p is letter_predictions[b] with probability
    letter_weights[b], written as a sum over pairs of letters so that equal predictions give exactly 0:
        Σ_{b < b'} w_b w_b' Σ_y (p_b(y) - p_b'(y)) (log p_b(y) - log p_b'(y))
    letter_weights [letter, ...], letter_predictions [letter, ..., vocabulary] -> [...]. With two next tokens it equals
    Cov(p(1), logit p(1)). E.g. weights (0.5, 0.5), predictions (0.8, 0.2) and (0.2, 0.8) -> 0.25 × 2 × 0.6 × log 4."""
    logs = np.log(np.maximum(letter_predictions, PROBABILITY_FLOOR))
    covariance = np.zeros(letter_weights.shape[1:])
    for first, second in itertools.combinations(range(len(letter_weights)), 2):
        probability_change = letter_predictions[first] - letter_predictions[second]
        log_change = logs[first] - logs[second]
        change_product = einsum(probability_change, log_change, "... token, ... token -> ...")
        covariance += letter_weights[first] * letter_weights[second] * change_product
    return covariance


def covariance_attention(histories: np.ndarray, next_token_of: NextTokenFunction,
                         alternatives: np.ndarray, after_change: AlternativePrediction | None = None) -> np.ndarray:
    """alpha[m, n] of the covariance rule, generalised by us to more than two letters.

    histories [history, position]: model inputs; next_token_of(inputs) -> the exact next-token distribution [history,
    position, vocabulary]; alternatives [token, a] as alternatives_by_generator gives them. The first input token has
    no alternatives and gets no weight. If supplied, after_change(modified, position, base) reuses the original
    predictions to compute next_token_of(modified) after changing a single input.

    For every position m: each letter of the hidden token's generator is put in its place; the probability of the
    changed history up to n gives the letter's posterior weight, the exact next-token distribution at n its prediction.
    The unnormalised weight is the mean of probability_log_probability_covariance over the histories.

    Covariances below COVARIANCE_ROUNDING_NOISE are set to 0. Otherwise a column in which no token can change the
    prediction would hold nothing but rounding noise, and normalising it would turn that noise into full attention
    weight."""
    number_of_positions = histories.shape[1]
    base = next_token_of(histories)
    base_log_probabilities = log_prefix_probabilities(histories, base)
    covariance = np.zeros((number_of_positions, number_of_positions))
    for position in range(number_of_positions):
        token = histories[:, position]
        if (alternatives[token] < 0).any():  # the first input token
            continue
        letter_predictions = [base]
        letter_log_probabilities = [base_log_probabilities]
        for alternative in range(alternatives.shape[1]):
            modified = histories.copy()
            modified[:, position] = alternatives[token, alternative]
            predictions = next_token_of(modified) if after_change is None else after_change(modified, position, base)
            letter_predictions.append(predictions)
            letter_log_probabilities.append(log_prefix_probabilities(modified, predictions))
        stacked_log_probabilities = np.stack(letter_log_probabilities)  # [letter, history, n]
        log_probability_without_the_letter = logsumexp(stacked_log_probabilities, axis=0, keepdims=True)
        letter_weights = np.exp(stacked_log_probabilities - log_probability_without_the_letter)
        per_history = probability_log_probability_covariance(letter_weights, np.stack(letter_predictions))
        covariance[position] = per_history.mean(axis=0)
    covariance[covariance < COVARIANCE_ROUNDING_NOISE] = 0.0
    return normalised_columns(covariance)


def injection_matrices(model: Transformer, seed: int, history_predictions: np.ndarray,
                       before_first_block: bool = False) -> torch.Tensor:
    """U [layer, model width, vocabulary]: standard normal entries, every layer scaled so that the mean length of U_l q
    over history_predictions (q [history, position, vocabulary]) is the mean length of an embedding. Layer 0 is zero
    unless before_first_block: nothing is added before the first block."""
    number_of_layers = model.cfg.n_layers
    embedding_length = model.embed.W_E.detach().cpu().double().norm(dim=-1).mean()
    random_generator = torch.Generator().manual_seed(INJECTION_SEED_OFFSET + seed)
    shape = (number_of_layers, model.cfg.d_model, model.cfg.d_vocab)
    matrices = torch.randn(shape, generator=random_generator, dtype=torch.float64)
    first_injected_layer = 0 if before_first_block else 1
    matrices[:first_injected_layer] = 0.0
    predictions = torch.from_numpy(history_predictions)
    for layer in range(first_injected_layer, number_of_layers):
        injected = einsum(predictions, matrices[layer], "history position token, width token -> history position width")
        matrices[layer] *= embedding_length / injected.norm(dim=-1).mean()
    return matrices


def random_network(model_config: dict, seed: int, device: str) -> Transformer:
    """The untrained transformer with the configuration of a trained one; seed 0 is what the trained runs started
    from."""
    return new_model({**model_config, "seed": seed}, device).eval()


class NullModel:
    """The null model of one process: alpha and the size of the injection, both computed from sampled histories.

    histories, next_token_of and alternatives as covariance_attention takes them. attention [key, query]: used instead
    of the covariance rule (None: the covariance rule). probability_floor: the lowest probability in the injected
    prediction; the covariance rule always uses PROBABILITY_FLOOR. injects_probabilities: inject the probabilities instead
    of their logs (no floor needed). injects_before_first_block: see injection_matrices. E.g.
        null_model = NullModel(histories, next_token_of, alternatives)
        network = random_network(model_config, seed, device)
        fixed = null_model.fixed_attention(network, seed, null_model.predictions(inputs), device)
        activations(network, inputs, positions, device, fixed)"""

    def __init__(self, histories: np.ndarray, next_token_of: NextTokenFunction, alternatives: np.ndarray,
                 after_change: AlternativePrediction | None = None, attention: np.ndarray | None = None,
                 probability_floor: float = PROBABILITY_FLOOR, injects_probabilities: bool = False,
                 injects_before_first_block: bool = False):
        self.next_token_of = next_token_of
        self.injects_probabilities = injects_probabilities
        self.injects_before_first_block = injects_before_first_block
        self.probability_floor = probability_floor
        if attention is None:
            attention = covariance_attention(histories, next_token_of, alternatives, after_change)
        self.attention = attention  # [key, query]
        self.history_predictions = self.predictions(histories)

    def predictions(self, inputs: np.ndarray) -> np.ndarray:
        """q [sequence, position, vocabulary] of model inputs [sequence, position]."""
        probabilities = self.next_token_of(inputs)
        if self.injects_probabilities:
            return centred_probabilities(probabilities)
        return centred_log_prediction(probabilities, self.probability_floor)

    def fixed_attention(self, network: Transformer, seed: int, predictions: np.ndarray, device: str) -> FixedAttention:
        """Keep the predictions on the CPU until each batch of sequences is read."""
        weights = torch.as_tensor(self.attention.T, dtype=torch.float32, device=device)
        matrices = injection_matrices(network, seed, self.history_predictions, self.injects_before_first_block)
        injections = matrices.to(device=device, dtype=torch.float32)
        return FixedAttention(weights, (predictions, injections))
