"""The null model's attention and prediction injection agree with direct computations on small examples."""

import numpy as np
import torch

from belief_readability import probes
from belief_readability.null_model.null_model import (
    alternatives_by_generator,
    centred_log_prediction,
    centred_probabilities,
    geometric_attention,
    injection_matrices,
    own_position_attention,
    random_network,
)


def test_small_helpers():
    alternatives = alternatives_by_generator([[0, 1, 2], [3, 4, 5]], 7)
    assert alternatives[1].tolist() == [2, 0] and alternatives[6].tolist() == [-1, -1]
    np.testing.assert_allclose(centred_log_prediction(np.array([1.0, 0.0])), [6.907755, -6.907755], atol=1e-6)
    lower_floor = centred_log_prediction(np.array([1.0, 0.0]), probability_floor=1e-10)
    np.testing.assert_allclose(lower_floor, [11.512925, -11.512925], atol=1e-6)


def test_injection_options():
    np.testing.assert_allclose(centred_probabilities(np.array([1.0, 0.0])), [0.5, -0.5])
    config = {"d_model": 8, "d_head": 4, "n_heads": 2, "n_layers": 3, "d_mlp": 16, "n_ctx": 5, "d_vocab": 3}
    model = random_network(config, seed=3, device="cpu")
    predictions = centred_probabilities(np.random.default_rng(2).dirichlet(np.ones(3), size=(4, 5)))
    default = injection_matrices(model, 5, predictions)
    every_block = injection_matrices(model, 5, predictions, before_first_block=True)
    assert (default[0] == 0).all()
    assert torch.equal(default[1:], every_block[1:])
    injected_length = np.linalg.norm(predictions @ every_block[0].numpy().T, axis=-1).mean()
    embedding_length = model.embed.W_E.detach().double().norm(dim=-1).mean().item()
    np.testing.assert_allclose(injected_length, embedding_length, rtol=1e-6)


def test_fixed_attention_rules():
    alpha = geometric_attention(4, base=1 / 3)
    np.testing.assert_allclose(alpha[:, 2], np.array([1, 3, 9, 0]) / 13)
    np.testing.assert_allclose(alpha[:, 0], [1, 0, 0, 0])
    np.testing.assert_allclose(alpha.sum(axis=0), np.ones(4))
    np.testing.assert_allclose(geometric_attention(3)[:, 2], np.array([1, 2, 4]) / 7)
    assert own_position_attention(3).tolist() == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_fixed_attention_and_injection_across_batches(monkeypatch):
    config = {"d_model": 8, "d_head": 4, "n_heads": 2, "n_layers": 2, "d_mlp": 16, "act_fn": "relu",
              "normalization_type": "LN", "n_ctx": 5, "d_vocab": 3}
    model = random_network(config, seed=3, device="cpu")
    inputs = np.random.default_rng(1).integers(0, 3, size=(4, 5))
    predictions = centred_log_prediction(np.random.default_rng(2).dirichlet(np.ones(3), size=(4, 5)))
    alpha = np.triu(np.random.default_rng(3).random((5, 5)))
    alpha[:, 2] = 0.0  # a column of zeros: no attention output at query 2
    alpha = alpha / np.where(alpha.sum(axis=0) > 0, alpha.sum(axis=0), 1.0)
    injections = injection_matrices(model, 5, predictions)
    fixed = probes.FixedAttention(torch.tensor(alpha.T, dtype=torch.float32), (predictions, injections.float()))
    first, second = model.blocks
    saved = {}

    def record(name, tensor):
        saved[name] = tensor.detach().double().numpy()

    first.ln1.register_forward_hook(lambda module, args, out: record("normalized", out))
    first.attn.register_forward_hook(lambda module, args, out: record("attention", out))
    first.register_forward_hook(lambda module, args, out: record("after_first", out))
    second.register_forward_pre_hook(lambda module, args: record("before_second", args[0]))
    residual = probes.activations(model, inputs, slice(None), "cpu", fixed)
    parameters = {name: parameter.detach().double().numpy() for name, parameter in model.named_parameters()}
    expected = np.zeros((4, 5, 8)) + parameters["blocks.0.attn.b_O"]
    for head in range(2):
        values = saved["normalized"] @ parameters["blocks.0.attn.W_V"][head]
        values = values + parameters["blocks.0.attn.b_V"][head]
        expected += np.einsum("smh,mn,hd->snd", values, alpha, parameters["blocks.0.attn.W_O"][head])
    np.testing.assert_allclose(saved["attention"], expected, atol=1e-5)
    injected = np.einsum("snv,dv->snd", predictions, injections[1].numpy())
    difference = saved["before_second"] - saved["after_first"]
    np.testing.assert_allclose(difference, injected, atol=1e-5)
    embedding_length = np.linalg.norm(parameters["embed.W_E"], axis=-1).mean()
    np.testing.assert_allclose(np.linalg.norm(injected, axis=-1).mean(), embedding_length, rtol=1e-6)
    assert (injections[0] == 0).all()

    monkeypatch.setattr(probes, "FORWARD_CHUNK", 3)
    chunked = probes.activations(model, inputs, slice(None), "cpu", fixed)
    np.testing.assert_allclose(chunked, residual, atol=1e-5)
