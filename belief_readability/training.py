"""The transformer and the training loop of every model: next-token cross entropy on every token, AdamW, constant
learning rate and then a linear cooldown. What differs between experiments (the sequences, the length, what is saved
when) comes in as a Schedule and a TrainingTask.

Written into the run's folder:
    config.json               every setting of the run
    metrics.jsonl             {"step", "loss"} (the training batch's loss) and {"step", "excess_loss"}
    snapshots/step_<step>.pt      weights in float16, at the steps the schedule names, to read the model during training
    checkpoints/step_<step>.pt    weights in float32, at step 0 and at the last step
    FINISHED                  the last step and why training ended there
"""

import argparse
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from belief_readability.settings import (
    BATCH_SIZE,
    LEARNING_RATE,
    NUMBER_OF_HEADS,
    NUMBER_OF_LAYERS,
    SEED,
    WEIGHT_DECAY,
)
from belief_readability.transformer import Config, Transformer

EVALUATION_CHUNK = 512
LOSS_INTERVAL = 100  # every how many steps the training loss is written to metrics.jsonl

DEFAULT_INITIALISATION = "default"  # TransformerLens's
GPT2_INITIALISATION = "gpt2"
GPT2_STANDARD_DEVIATION = 0.02


@dataclass(frozen=True)
class Optimisation:
    """The settings that the control runs change, one at a time. The defaults are those of every other model.
    batch_size and seed also decide which sequences a batch holds, so the experiment's `batch` function uses them."""
    weight_decay: float = WEIGHT_DECAY
    batch_size: int = BATCH_SIZE
    initialisation: str = DEFAULT_INITIALISATION
    seed: int = SEED  # of the model's initialisation and of the training batches


@dataclass(frozen=True)
class Schedule:
    """How long to train, and at which steps to measure the excess loss and to save snapshots.
    stop_below: training ends at the first evaluation whose excess loss is below this (None: never early)."""
    steps: int
    cooldown_steps: int
    evaluation_steps: list[int]
    snapshot_steps: list[int]
    stop_below: float | None = None


@dataclass(frozen=True)
class TrainingTask:
    """What to train on. batch(step) -> (model inputs, target tokens), both [sequence, position]. evaluation_exact is
    the exact next-token distribution at every position of evaluation_inputs [sequence, position, vocabulary]."""
    run_directory: Path
    model_config: dict
    schedule: Schedule
    batch: Callable[[int], tuple[np.ndarray, np.ndarray]]
    evaluation_inputs: np.ndarray
    evaluation_exact: np.ndarray
    description: dict  # further settings of the run, for config.json
    optimisation: Optimisation = Optimisation()


def log_spaced_steps(last_step: int, count: int) -> list[int]:
    """`count` steps from 100 to last_step, equally spaced in log(step). E.g. (10000, 3) -> [100, 1000, 10000]."""
    return sorted({int(step) for step in np.round(np.geomspace(100, last_step, count))})


def every(interval: int, last_step: int) -> list[int]:
    """E.g. (1000, 3000) -> [1000, 2000, 3000]."""
    return list(range(interval, last_step + 1, interval))


def learning_rate_at(step: int, schedule: Schedule) -> float:
    """Constant, then linear over the last cooldown_steps. E.g. 100000 steps with a cooldown of 10000: step 90000 ->
    5e-4, step 95001 -> 2.5e-4, step 100000 -> 5e-8."""
    cooldown_start = schedule.steps - schedule.cooldown_steps
    if step <= cooldown_start:
        return LEARNING_RATE
    steps_left_including_this_one = schedule.steps - step + 1
    return LEARNING_RATE * steps_left_including_this_one / schedule.cooldown_steps


def add_fast_option(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--fast", action=argparse.BooleanOptionalAction, default=True,
                        help="compile training and use fused AdamW (default: enabled)")


def choose_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def transformer_config(width: int, context_length: int, vocabulary_size: int, rotary_positions: bool,
                       number_of_layers: int = NUMBER_OF_LAYERS) -> dict:
    """Architecture and initialisation shared by the trained models.
    E.g. width 128 -> 4 layers, 4 heads of width 32, MLP width 512."""
    config = {
        "d_model": width,
        "d_head": width // NUMBER_OF_HEADS,
        "n_heads": NUMBER_OF_HEADS,
        "n_layers": number_of_layers,
        "d_mlp": 4 * width,
        "act_fn": "relu",
        "normalization_type": "LN",
        "n_ctx": context_length,
        "d_vocab": vocabulary_size,
        "seed": SEED,
    }
    if rotary_positions:
        config["positional_embedding_type"] = "rotary"
    return config


def initialise_like_gpt2(model: Transformer, seed: int) -> None:
    """Draw all weight matrices again, normal with standard deviation 0.02. The two matrices of a block that write into
    the residual stream (attention output W_O, MLP output W_out) get 0.02 / √(2 × number of layers), because 2 × number
    of layers such outputs add up in it. E.g. 4 layers -> 0.02 / √8 = 0.0071. Biases stay 0, LayerNorm weights 1."""
    random_generator = torch.Generator().manual_seed(seed)
    residual_stream_writers = 2 * model.cfg.n_layers
    for name, parameter in model.named_parameters():
        matrix_name = name.split(".")[-1]
        if not matrix_name.startswith("W_"):
            continue
        standard_deviation = GPT2_STANDARD_DEVIATION
        if matrix_name in ["W_O", "W_out"]:
            standard_deviation /= residual_stream_writers ** 0.5
        standard_normal = torch.randn(parameter.shape, generator=random_generator)
        parameter.data.copy_(standard_deviation * standard_normal)


def new_model(model_config: dict, device: str, optimisation: Optimisation | None = None) -> Transformer:
    """The untrained model. Its seed is the one in model_config, or the one of the optimisation settings if given."""
    if optimisation is None:
        return Transformer(Config(**model_config)).to(device)
    model = Transformer(Config(**{**model_config, "seed": optimisation.seed}))
    if optimisation.initialisation == GPT2_INITIALISATION:
        initialise_like_gpt2(model, optimisation.seed)
    return model.to(device)


def new_optimizer(model: Transformer, optimisation: Optimisation = Optimisation(), *,
                  fast: bool = True) -> torch.optim.AdamW:
    return torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=optimisation.weight_decay,
                             fused=True if fast else None)


def mean_divergence(exact: np.ndarray, log_predicted: np.ndarray) -> float:
    """Mean over sequences and positions of KL(exact ‖ predicted), in nats per token; both [sequence, position, token].
    E.g. exact (1, 0) and predicted (0.5, 0.5) everywhere -> log 2."""
    positive = exact > 0
    log_exact = np.log(np.where(positive, exact, 1.0))
    kl_terms = np.where(positive, exact * (log_exact - log_predicted), 0.0)
    return float(kl_terms.sum(axis=2).mean())


def excess_loss(model: Callable[[torch.Tensor], torch.Tensor], inputs: np.ndarray, exact: np.ndarray,
                device: str) -> float:
    """Mean over sequences and positions of KL(exact next-token distribution ‖ model), in nats per token."""
    log_model_chunks = []
    with torch.no_grad():
        for start in range(0, len(inputs), EVALUATION_CHUNK):
            logits = model(torch.tensor(inputs[start: start + EVALUATION_CHUNK], device=device))
            log_model_chunks.append(torch.log_softmax(logits.cpu().double(), dim=-1).numpy())
    return mean_divergence(exact, np.concatenate(log_model_chunks))


def update_weights(model: Callable[[torch.Tensor], torch.Tensor], optimizer: torch.optim.Optimizer,
                   learning_rate: float, batch: tuple[np.ndarray, np.ndarray], device: str) -> torch.Tensor:
    """One update on a batch (model inputs, target tokens); returns the batch's cross entropy before the update."""
    for parameter_group in optimizer.param_groups:
        parameter_group["lr"] = learning_rate
    input_tokens, target_tokens = batch
    inputs = torch.tensor(input_tokens, device=device)
    targets = torch.tensor(target_tokens, device=device)
    logits = model(inputs)
    loss = functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()


def training_step(model: Callable[[torch.Tensor], torch.Tensor], optimizer: torch.optim.Optimizer, task: TrainingTask,
                  step: int, device: str) -> torch.Tensor:
    """Step `step` of a task: its batch, at its learning rate. Returns the batch's loss."""
    return update_weights(model, optimizer, learning_rate_at(step, task.schedule), task.batch(step), device)


def save_snapshot(run_directory: Path, step: int, model: Transformer) -> None:
    half_precision = {name: tensor.detach().to(torch.float16).cpu() for name, tensor in model.state_dict().items()}
    torch.save({"step": step, "model": half_precision}, run_directory / "snapshots" / f"step_{step:06d}.pt")


def save_checkpoint(run_directory: Path, step: int, model: Transformer) -> None:
    torch.save({"step": step, "model": model.state_dict()}, run_directory / "checkpoints" / f"step_{step:06d}.pt")


def train(task: TrainingTask, device: str, *, fast: bool = True) -> None:
    """Train the task's model from scratch. Refuses to write into a run folder that already exists."""
    schedule = task.schedule
    run_directory = task.run_directory
    model = new_model(task.model_config, device, task.optimisation)
    optimizer = new_optimizer(model, task.optimisation, fast=fast)
    forward = torch.compile(model, fullgraph=True) if fast else model
    (run_directory / "snapshots").mkdir(parents=True, exist_ok=False)
    (run_directory / "checkpoints").mkdir()
    config = {**task.description, **vars(task.optimisation), "learning_rate": LEARNING_RATE, "optimizer": "AdamW",
              "optimizer_defaults": optimizer.defaults,
              "model": {**task.model_config, "seed": task.optimisation.seed}, "schedule": vars(schedule),
              "fast": fast, "torch": str(torch.__version__), "device": device, "precision": str(model.cfg.dtype)}
    (run_directory / "config.json").write_text(json.dumps(config, indent=2, default=str))
    start_time = time.perf_counter()
    reason = f"reached {schedule.steps} steps"
    with open(run_directory / "metrics.jsonl", "w") as metrics_file:
        for step in range(schedule.steps + 1):
            record = {"step": step}
            if step > 0:
                loss = training_step(forward, optimizer, task, step, device)
                if step % LOSS_INTERVAL == 0:
                    record["loss"] = float(loss)
            if step in schedule.evaluation_steps:
                record["excess_loss"] = excess_loss(model, task.evaluation_inputs, task.evaluation_exact, device)
                print(f"step {step}: excess loss {record['excess_loss']:.3e} nats per token "
                      f"({time.perf_counter() - start_time:.0f} s)", flush=True)
            if len(record) > 1:
                metrics_file.write(json.dumps(record) + "\n")
                metrics_file.flush()
            good_enough = (schedule.stop_below is not None and "excess_loss" in record
                           and record["excess_loss"] < schedule.stop_below)
            is_last_step = good_enough or step == schedule.steps
            if step in schedule.snapshot_steps:
                save_snapshot(run_directory, step, model)
            if step == 0 or is_last_step:
                save_checkpoint(run_directory, step, model)
            if good_enough:
                reason = f"excess loss {record['excess_loss']:.3e} below {schedule.stop_below:g}"
                break
    (run_directory / "FINISHED").write_text(json.dumps({"final_step": step, "reason": reason}) + "\n")


def final_step_of(run_directory: Path) -> int:
    return json.loads((run_directory / "FINISHED").read_text())["final_step"]


def excess_losses_of(run_directory: Path) -> dict[int, float]:
    """{step: excess loss} of every evaluation of a run."""
    records = [json.loads(line) for line in (run_directory / "metrics.jsonl").read_text().splitlines()]
    return {record["step"]: record["excess_loss"] for record in records if "excess_loss" in record}


def saved_step_of(path: Path) -> int:
    """E.g. step_000100.pt -> 100."""
    return int(path.stem.removeprefix("step_"))


def saved_steps(saved_models: Path) -> list[int]:
    """The steps of the models saved in a run's snapshots or checkpoints folder; [] if there is no such folder."""
    return sorted(saved_step_of(path) for path in saved_models.glob("step_*.pt"))


def load_model(model_config: dict, saved_models: Path, step: int, device: str) -> Transformer:
    """The model saved at `step` in the folder saved_models (a run's snapshots or checkpoints), in float32."""
    matching = [path for path in saved_models.glob("step_*.pt") if saved_step_of(path) == step]
    if len(matching) != 1:
        raise FileNotFoundError(f"{len(matching)} saved models of step {step} in {saved_models}")
    saved = torch.load(matching[0], map_location=device)
    model = new_model(model_config, device)
    model.load_state_dict(saved["model"])
    return model.eval()
