"""The training loop: what is written, and early stopping."""

import json
from dataclasses import replace

import pytest
import torch

from belief_readability import training
from belief_readability.training import GPT2_INITIALISATION, Optimisation, Schedule
from experiments import interleaving
from experiments.interleaving import Condition, task_of

TINY_SCHEDULE = Schedule(steps=6, cooldown_steps=2, evaluation_steps=[0, 6], snapshot_steps=[0, 6])


def tiny_task(tmp_path, schedule: Schedule) -> training.TrainingTask:
    """An interleaving model of width 64, evaluated on 16 sequences."""
    task = task_of("big-run", Condition(3, 0.1, 64))
    return replace(task, run_directory=tmp_path / "run", schedule=schedule, evaluation_inputs=task.evaluation_inputs[:16],
                   evaluation_exact=task.evaluation_exact[:16])


def test_the_saved_weights_are_those_of_the_single_steps(tmp_path):
    number_of_threads = torch.get_num_threads()
    torch.set_num_threads(1)  # with several threads even two identical CPU runs differ by rounding
    task = tiny_task(tmp_path, TINY_SCHEDULE)
    training.train(task, "cpu", fast=False)
    assert training.final_step_of(task.run_directory) == 6
    assert set(training.excess_losses_of(task.run_directory)) == {0, 6}

    model = training.new_model(task.model_config, "cpu")
    optimizer = training.new_optimizer(model, fast=False)
    for step in range(1, 7):
        training.training_step(model, optimizer, task, step, "cpu")
    saved = training.load_model(task.model_config, task.run_directory / "checkpoints", 6, "cpu").state_dict()
    for name, tensor in model.state_dict().items():
        assert torch.equal(tensor, saved[name]), name
    torch.set_num_threads(number_of_threads)


def test_training_stops_at_the_first_good_enough_evaluation(tmp_path):
    schedule = replace(TINY_SCHEDULE, evaluation_steps=[2, 4], snapshot_steps=[], stop_below=100.0)
    task = tiny_task(tmp_path, schedule)
    training.train(task, "cpu", fast=False)
    finished = json.loads((task.run_directory / "FINISHED").read_text())
    assert finished["final_step"] == 2
    assert "below" in finished["reason"]
    loaded = training.load_model(task.model_config, task.run_directory / "checkpoints", 2, "cpu")
    assert loaded.cfg.d_model == 64


def test_gpt2_initialisation():
    """Standard deviation 0.02, and 0.02 / √8 for the matrices that write into the residual stream of 4 layers."""
    config = Condition(3, 0.1).model_config
    model = training.new_model(config, "cpu", Optimisation(initialisation=GPT2_INITIALISATION))
    for name, parameter in model.named_parameters():
        matrix_name = name.split(".")[-1]
        if matrix_name in ["W_O", "W_out"]:
            assert abs(parameter.std().item() - 0.02 / 8 ** 0.5) < 3e-4, name
        elif matrix_name.startswith("W_"):
            assert abs(parameter.std().item() - 0.02) < 2e-3, name
        else:
            expected = 1.0 if matrix_name == "w" else 0.0  # LayerNorm weights, biases
            assert (parameter == expected).all(), name


def test_optimisation_settings_reach_the_model_and_the_optimiser():
    config = Condition(3, 0.1).model_config
    default = training.new_model(config, "cpu")
    assert torch.equal(default.embed.W_E, training.new_model(config, "cpu", Optimisation(seed=0)).embed.W_E)
    assert not torch.equal(default.embed.W_E, training.new_model(config, "cpu", Optimisation(seed=1)).embed.W_E)
    assert training.new_optimizer(default).defaults["weight_decay"] == 0.01
    assert training.new_optimizer(default, Optimisation(weight_decay=0.0)).defaults["weight_decay"] == 0.0


@pytest.mark.parametrize("rotary", [False, True])
def test_native_attention_matches_explicit_attention_and_gradients(rotary):
    # Compare SDPA and the packed projection to separate heads and a causal softmax in double precision.
    config = training.transformer_config(32, 16, 8, rotary)
    model = training.new_model({**config, "dtype": torch.float64}, "cpu")
    tokens = torch.randint(0, 8, (5, 12), generator=torch.Generator().manual_seed(7))
    length = tokens.shape[1]
    x = model.embed.W_E[tokens]
    if not rotary:
        x = x + model.pos_embed.W_pos[:length]
    for block in model.blocks:
        a = block.attn
        normalized = block.ln1(x)
        output = a.b_O
        for head in range(config["n_heads"]):
            q = normalized @ a.W_Q[head] + a.b_Q[head]
            k = normalized @ a.W_K[head] + a.b_K[head]
            v = normalized @ a.W_V[head] + a.b_V[head]
            if rotary:
                q = rotate(q)
                k = rotate(k)
            scores = (q @ k.mT) / config["d_head"]**0.5
            weights = scores.masked_fill(~a.mask[:length, :length], -torch.inf).softmax(-1)
            output = output + weights @ v @ a.W_O[head]
        x = x + output
        x = x + block.mlp(block.ln2(x))
    reference = model.ln_final(x) @ model.unembed.W_U + model.unembed.b_U
    logits = model(tokens)
    torch.testing.assert_close(logits, reference, rtol=1e-10, atol=1e-12)

    def gradients(y):
        return torch.autograd.grad(y.square().mean(), tuple(model.parameters()))

    torch.testing.assert_close(gradients(logits), gradients(reference), rtol=1e-10, atol=1e-12)


def rotate(x):
    # Treat the two halves of each head as real and imaginary parts.
    half = x.shape[-1] // 2
    angles = torch.arange(x.shape[1])[:, None] * 10000.0 ** (-torch.arange(half, dtype=x.dtype) / half)
    rotated = torch.complex(*x.chunk(2, dim=-1)) * torch.exp(1j * angles)
    return torch.cat((rotated.real, rotated.imag), dim=-1)


@pytest.mark.parametrize("flags, fast", [([], True), (["--no-fast"], False)])
def test_interleaving_training_saves_uncompiled_weights(tmp_path, monkeypatch, flags, fast):
    # Trace the full graph without requiring a platform compiler in the test suite.
    compile_model = torch.compile
    monkeypatch.setattr(torch, "compile", lambda fn, **kw: compile_model(fn, backend="eager", **kw))
    task = tiny_task(tmp_path, Schedule(2, 1, [0, 2], [2]))
    monkeypatch.setattr(interleaving, "task_of", lambda schedule, condition: task)
    monkeypatch.setattr(interleaving, "choose_device", lambda: "cpu")
    monkeypatch.setattr("sys.argv", ["interleaving", "train", "big-run", "n3-lambda-0.1-width-64-rope", *flags])
    interleaving.main()

    config = json.loads((task.run_directory / "config.json").read_text())
    assert config["fast"] is fast
    assert config["precision"] == "torch.float32"
    assert config["torch"] == torch.__version__
    assert config["optimizer_defaults"]["fused"] is (True if fast else None)
    initial = training.load_model(task.model_config, task.run_directory / "checkpoints", 0, "cpu")
    final = training.load_model(task.model_config, task.run_directory / "checkpoints", 2, "cpu")
    snapshot = training.load_model(task.model_config, task.run_directory / "snapshots", 2, "cpu")
    assert initial.embed.W_E.dtype == final.embed.W_E.dtype == torch.float32
    assert not torch.equal(initial.embed.W_E, final.embed.W_E)
    torch.testing.assert_close(snapshot.embed.W_E, final.embed.W_E.half().float(), rtol=0, atol=0)
    measured = training.excess_loss(final, task.evaluation_inputs, task.evaluation_exact, "cpu")
    assert measured == pytest.approx(training.excess_losses_of(task.run_directory)[2])
