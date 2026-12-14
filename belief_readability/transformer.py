"""Causal pre-LayerNorm transformer for the belief experiments.

Parameter names, shapes, order of initialization and persistent buffers follow the original
TransformerLens 2.15.4 checkpoints. Inputs already include the beginning token.
"""

import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class Config:
    d_model: int
    d_head: int
    n_heads: int
    n_layers: int
    d_mlp: int
    n_ctx: int
    d_vocab: int
    seed: int = 0
    positional_embedding_type: str = "standard"
    act_fn: str = "relu"
    normalization_type: str = "LN"
    dtype: torch.dtype = torch.float32

    def __post_init__(self):
        if self.act_fn != "relu" or self.normalization_type != "LN":
            raise ValueError("The belief experiments use pre-LayerNorm and ReLU")
        if self.positional_embedding_type not in ("standard", "rotary"):
            raise ValueError("Expected standard or rotary positions")
        if self.positional_embedding_type == "rotary" and self.d_head % 2:
            raise ValueError("Rotary positions require an even head width")


class LayerNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.w = nn.Parameter(torch.ones(width))
        self.b = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return F.layer_norm(x, self.w.shape, self.w, self.b)


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        h, d, k = cfg.n_heads, cfg.d_model, cfg.d_head
        # The original checkpoints draw the output matrix before the key and value matrices.
        self.W_Q = nn.Parameter(torch.empty(h, d, k))
        self.W_O = nn.Parameter(torch.empty(h, k, d))
        self.b_Q = nn.Parameter(torch.zeros(h, k))
        self.b_O = nn.Parameter(torch.zeros(d))
        self.W_K = nn.Parameter(torch.empty(h, d, k))
        self.W_V = nn.Parameter(torch.empty(h, d, k))
        self.b_K = nn.Parameter(torch.zeros(h, k))
        self.b_V = nn.Parameter(torch.zeros(h, k))

        # Keep the original buffers for strict checkpoint loading. SDPA applies the mask internally.
        self.register_buffer("mask", torch.ones(cfg.n_ctx, cfg.n_ctx, dtype=torch.bool).tril())
        self.register_buffer("IGNORE", torch.tensor(-torch.inf))
        self.rotary = cfg.positional_embedding_type == "rotary"
        if self.rotary:
            frequencies = 10000 ** (torch.arange(k // 2, dtype=cfg.dtype) / (k // 2))
            angles = torch.arange(cfg.n_ctx, dtype=cfg.dtype)[:, None] / frequencies.repeat(2)
            self.register_buffer("rotary_sin", angles.sin())
            self.register_buffer("rotary_cos", angles.cos())

    def rotate(self, x):
        length = x.shape[2]
        first, second = x.chunk(2, dim=-1)
        return x * self.rotary_cos[:length] + torch.cat((-second, first), dim=-1) * self.rotary_sin[:length]

    def forward(self, x, attention=None):
        batch, length, _ = x.shape
        heads, _, width = self.W_Q.shape
        if attention is None:
            # One projection for all heads and all three of Q, K, V.
            weights = torch.cat((self.W_Q, self.W_K, self.W_V)).transpose(0, 1).flatten(1)
            biases = torch.cat((self.b_Q, self.b_K, self.b_V)).flatten()
            qkv = F.linear(x, weights.T, biases)
            q, k, v = qkv.view(batch, length, 3, heads, width).transpose(1, 3).unbind(2)
            if self.rotary:
                q, k = self.rotate(q), self.rotate(k)
            z = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2)
        else:
            # A common [query, key] matrix acts on all heads. Zero rows give a zero read.
            values = F.linear(x, self.W_V.transpose(0, 1).flatten(1).T, self.b_V.flatten())
            z = attention @ values
        return F.linear(z, self.W_O.flatten(0, 1).T, self.b_O)


class MLP(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.W_in = nn.Parameter(torch.empty(cfg.d_model, cfg.d_mlp))
        self.b_in = nn.Parameter(torch.zeros(cfg.d_mlp))
        self.W_out = nn.Parameter(torch.empty(cfg.d_mlp, cfg.d_model))
        self.b_out = nn.Parameter(torch.zeros(cfg.d_model))

    def forward(self, x):
        hidden = F.relu(F.linear(x, self.W_in.T, self.b_in))
        return F.linear(hidden, self.W_out.T, self.b_out)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = LayerNorm(cfg.d_model)
        self.ln2 = LayerNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.mlp = MLP(cfg)

    def forward(self, x, attention=None):
        x = x + self.attn(self.ln1(x), attention)
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.ParameterDict({"W_E": torch.empty(cfg.d_vocab, cfg.d_model)})
        self.pos_embed = None
        if cfg.positional_embedding_type == "standard":
            self.pos_embed = nn.ParameterDict({"W_pos": torch.empty(cfg.n_ctx, cfg.d_model)})
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln_final = LayerNorm(cfg.d_model)
        self.unembed = nn.ParameterDict({"W_U": torch.empty(cfg.d_model, cfg.d_vocab),
                                         "b_U": torch.zeros(cfg.d_vocab)})
        self.to(dtype=cfg.dtype)
        generator = torch.Generator().manual_seed(cfg.seed)
        for name, parameter in self.named_parameters():
            if name.split(".")[-1].startswith("W_"):
                nn.init.normal_(parameter, std=0.8 / math.sqrt(cfg.d_model), generator=generator)

    def residual(self, inputs: torch.Tensor, attention: torch.Tensor | None = None,
                 injection: tuple[torch.Tensor, torch.Tensor] | None = None) -> torch.Tensor:
        """Residual stream after the last block, before the final LayerNorm.

        Optional attention [query, key] replaces the learned attention in every head and layer.
        For the null model, injection pairs forecasts [batch, position, vocabulary] with their
        projections [layer, width, vocabulary]. The first block sees only the input embeddings.
        """
        x = F.embedding(inputs, self.embed.W_E)
        if self.pos_embed is not None:
            x = x + self.pos_embed.W_pos[:inputs.shape[1]]
        for layer, block in enumerate(self.blocks):
            if injection is not None and layer > 0:
                forecasts, matrices = injection
                x = x + F.linear(forecasts, matrices[layer])
            x = block(x, attention)
        return x

    def forward(self, inputs: torch.Tensor, attention: torch.Tensor | None = None) -> torch.Tensor:
        x = self.residual(inputs, attention)
        return F.linear(self.ln_final(x), self.unembed.W_U.T, self.unembed.b_U)
