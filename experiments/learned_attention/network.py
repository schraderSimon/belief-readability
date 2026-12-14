"""A random transformer whose attention is one fixed matrix alpha, the same for every sequence and in every layer.

Architecture: the trained models' 4 layers, width 128, MLP 512, ReLU, LayerNorm, rotary positions, but one attention
head per layer (of width 128: the same as four heads of width 32 that all use alpha). Rotary positions only enter the
attention scores, which alpha replaces, so the network knows about positions through alpha alone.

Trained: the token embedding, the output layer (unembedding and its bias) and, for the learned rule, alpha. Everything
else stays at its random initialisation.

Rules for alpha (alpha[query t, key s] is the weight position t puts on the input at s <= t):
    learned                        softmax over s of a learned table of logits, starting at 0 (= uniform)
    learned, embeddings frozen     the same, with the token embedding left at its random initialisation
    covariance rule                the null model's (null_model/null_model.py)
    uniform                        every input up to t equally, the first token and the token at t included
E.g. uniform, t = 2 -> alpha[2] = (1/3, 1/3, 1/3, 0, ...).
"""

import numpy as np
import torch
from torch import nn

from belief_readability.null_model.null_model import random_network
from belief_readability.training import transformer_config
from belief_readability.transformer import Transformer

MODEL_WIDTH = 128
LEARNED = "learned"
LEARNED_FROZEN_EMBEDDINGS = "learned, embeddings frozen"
COVARIANCE_RULE = "covariance rule"
UNIFORM = "uniform"
RULES = [LEARNED, COVARIANCE_RULE, UNIFORM, LEARNED_FROZEN_EMBEDDINGS]


def one_head_network(number_of_positions: int, vocabulary_size: int, seed: int, device: str) -> Transformer:
    config = transformer_config(MODEL_WIDTH, number_of_positions, vocabulary_size, rotary_positions=True)
    return random_network({**config, "n_heads": 1, "d_head": MODEL_WIDTH}, seed, device)


class FixedAttentionNetwork(nn.Module):
    """The random transformer with one alpha in every layer. Calling it on model inputs [sequence, position] gives the
    next-token logits [sequence, position, vocabulary]."""

    def __init__(self, rule: str, number_of_positions: int, vocabulary_size: int, seed: int, device: str,
                 covariance_rule_alpha: np.ndarray):
        """covariance_rule_alpha [key, query]: used by that rule only."""
        super().__init__()
        self.rule = rule
        self.transformer = one_head_network(number_of_positions, vocabulary_size, seed, device)
        for parameter in self.transformer.parameters():
            parameter.requires_grad_(False)
        self.transformer.unembed.W_U.requires_grad_(True)
        self.transformer.unembed.b_U.requires_grad_(True)
        if rule != LEARNED_FROZEN_EMBEDDINGS:
            self.transformer.embed.W_E.requires_grad_(True)
        later_than_query = torch.ones(number_of_positions, number_of_positions, dtype=torch.bool, device=device).triu(1)
        self.register_buffer("later_than_query", later_than_query)
        if rule in [LEARNED, LEARNED_FROZEN_EMBEDDINGS]:
            self.logits = nn.Parameter(torch.zeros(number_of_positions, number_of_positions, device=device))
        elif rule == UNIFORM:
            self.register_buffer("logits", torch.zeros(number_of_positions, number_of_positions, device=device))
        elif rule == COVARIANCE_RULE:
            by_query = torch.tensor(covariance_rule_alpha.T, dtype=torch.float32, device=device)
            self.register_buffer("fixed_alpha", by_query)
        else:
            raise ValueError(f"unknown rule {rule}")

    def alpha(self) -> torch.Tensor:
        """[query, key]."""
        if self.rule == COVARIANCE_RULE:
            return self.fixed_alpha
        allowed_logits = self.logits.masked_fill(self.later_than_query, float("-inf"))
        return torch.softmax(allowed_logits, dim=-1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.transformer(inputs, attention=self.alpha())

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]
