"""Loss and belief readability of the learned-attention networks (train.py) next to their references, and a figure of the
learned alpha.

Readouts: final-layer residual stream, two probes (probes.py): one map for all positions (dice: the affine probe,
MRRXOR: the shared probe) and one map per position. Data as in the main experiments:
    dice      2000 sequences, positions 8-63, largest belief entry at most 0.99 (experiments/dice.py)
    mrrxor    8192 sequences, positions 1-31, belief over the 5 hidden states
References: "fully trained"; "untrained", the same random one-head network untouched; "null model", that network with the
covariance rule's alpha and the injection of the exact prediction.

    uv run python -m experiments.learned_attention.report

writes results/learned_attention.json and results/figures/learned_attention_alpha.png. Needs the runs of
train.py, dice K-4 and the single MRRXOR (processes.py).
"""

import json

import matplotlib.pyplot as plt
import numpy as np

from belief_readability.probes import FixedAttention, activations, least_squares_probe_r_squared, shared_probe_r_squared
from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import choose_device, excess_losses_of, final_step_of, load_model
from experiments import dice, interleaving
from experiments.learned_attention.network import COVARIANCE_RULE, LEARNED, RULES, one_head_network
from experiments.learned_attention.processes import (
    DICE,
    DICE_CONDITION,
    MRRXOR,
    MRRXOR_CONDITION,
    PROCESSES,
    process_named,
)
from experiments.learned_attention.train import SEEDS, load_trained, path_of

PANEL_TITLES = {DICE: "dice, K = 4", MRRXOR: "MRRXOR"}
LARGEST_WEIGHT_SHOWN = {DICE: 0.1, MRRXOR: 0.5}


class ReadoutData:
    """The readout sequences of one process: model inputs, the exact belief at the read positions, the split."""

    def __init__(self, process: str):
        self.process = process
        if process == DICE:
            data = dice.ReadoutData(DICE_CONDITION.number_of_dice)
            self.inputs = data.inputs
            self.positions = dice.READOUT_POSITIONS
            self.belief = data.belief
            self.kept = data.kept
        else:
            data = interleaving.ReadoutData(MRRXOR_CONDITION)
            self.inputs = data.inputs[MRRXOR_CONDITION.strength]
            self.positions = data.positions[0]  # with one generator there is one class of positions
            self.belief = data.beliefs[0][0]
            self.kept = None
            self.is_test_sequence = data.is_test_sequence
        self.fitting_sequences = data.fitting_sequences
        self.test_sequences = data.test_sequences

    def scores(self, features: np.ndarray) -> dict[str, float | None]:
        """features [sequence, read position, feature] -> the R² of both probes."""
        def least_squares(map_per_position: bool) -> float | None:
            return least_squares_probe_r_squared(features, self.belief, self.fitting_sequences, self.test_sequences,
                                                 map_per_position, self.kept)

        if self.process == DICE:
            one_map = least_squares(map_per_position=False)
        else:
            one_map = shared_probe_r_squared(features, {"belief": self.belief}, self.is_test_sequence)["belief"]
        return {"one map": one_map, "one map per position": least_squares(map_per_position=True)}


def history_free_excess_loss(exact: np.ndarray) -> float:
    """The excess loss of the best prediction that ignores the history: at every position, the mean of the exact
    distributions [sequence, position, vocabulary]. Nats per token."""
    mean_distribution = exact.mean(axis=0, keepdims=True)
    positive = exact > 0
    log_ratio = np.log(np.where(positive, exact, 1.0)) - np.log(np.where(positive, mean_distribution, 1.0))
    return float((exact * log_ratio).sum(axis=-1).mean())


def weight_summary(alpha: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    """Where alpha [key, query] puts its weight, averaged over the queries at which the reference (the covariance rule)
    has weight: on the first token, on the token just read (key = query), on the tokens between; and "overlap" with the
    reference: the sum over keys of min(alpha, reference), the first token left out and both summing to 1.
    E.g. alpha equal to the reference -> overlap 1; on other keys altogether -> 0."""
    queries = np.flatnonzero(reference.sum(axis=0) > 0)
    overlaps = []
    for query in queries:
        on_tokens = alpha[1:, query] / alpha[1:, query].sum()
        overlaps.append(np.minimum(on_tokens, reference[1:, query]).sum())
    on_first_token = alpha[0, queries].mean()
    on_token_just_read = alpha[queries, queries].mean()
    return {"first token": float(on_first_token), "token just read": float(on_token_just_read),
            "tokens between": float(1 - on_first_token - on_token_just_read), "overlap": float(np.mean(overlaps))}


def learned_alpha(process: str, seed: int) -> np.ndarray:
    """[key, query]."""
    return load_trained(process, LEARNED, seed, "cpu").alpha().detach().double().numpy().T


def alpha_figure() -> None:
    figure, all_axes = plt.subplots(2, 2, figsize=(10, 9), layout="constrained")
    for row_axes, process in zip(all_axes, PROCESSES):
        panels = [("learned", learned_alpha(process, 0)), (COVARIANCE_RULE, process_named(process).null_model.attention)]
        for axes, (name, alpha) in zip(row_axes, panels):
            image = axes.imshow(alpha, cmap="Blues", vmin=0, vmax=LARGEST_WEIGHT_SHOWN[process], interpolation="nearest")
            axes.set_title(f"{PANEL_TITLES[process]}: {name}")
            axes.set_xlabel("from input position t")
            axes.set_ylabel("to input position s (0 = first token)")
        figure.colorbar(image, ax=row_axes, fraction=0.03, extend="max", label="attention weight (columns sum to 1)")
    path = RESULTS_DIRECTORY / "figures" / "learned_attention_alpha.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200)


def report_of(process: str, device: str) -> dict:
    task = process_named(process).task
    null_model = process_named(process).null_model
    data = ReadoutData(process)

    def features_of(model, fixed=None) -> np.ndarray:
        return activations(model, data.inputs, data.positions, device, fixed)

    final_step = final_step_of(task.run_directory)
    trained_model = load_model(task.model_config, task.run_directory / "checkpoints", final_step, device)
    losses = {"ignoring the history": history_free_excess_loss(task.evaluation_exact),
              "fully trained": excess_losses_of(task.run_directory)[final_step]}
    readouts = {"fully trained": [data.scores(features_of(trained_model))]}
    predictions = null_model.predictions(data.inputs)
    for seed in SEEDS:
        network = one_head_network(task.model_config["n_ctx"], task.model_config["d_vocab"], seed, device)
        readouts.setdefault("untrained", []).append(data.scores(features_of(network)))
        null_model_features = features_of(network, null_model.fixed_attention(network, seed, predictions, device))
        readouts.setdefault("null model", []).append(data.scores(null_model_features))
        for rule in RULES:
            fixed_attention = load_trained(process, rule, seed, device)
            features = features_of(fixed_attention.transformer, FixedAttention(fixed_attention.alpha()))
            readouts.setdefault(rule, []).append(data.scores(features))
            losses.setdefault(rule, []).append(json.loads(path_of(process, rule, seed).read_text())["excess_loss"])
    weights = {}
    for seed in SEEDS:
        weights[f"learned, seed {seed}"] = weight_summary(learned_alpha(process, seed), null_model.attention)
    weights[COVARIANCE_RULE] = weight_summary(null_model.attention, null_model.attention)
    return {"excess loss": losses, "belief R²": readouts, "where alpha puts its weight": weights}


def main() -> None:
    device = choose_device()
    results = {process: report_of(process, device) for process in PROCESSES}
    text = json.dumps(results, indent=1, ensure_ascii=False)
    RESULTS_DIRECTORY.mkdir(exist_ok=True)
    (RESULTS_DIRECTORY / "learned_attention.json").write_text(text)
    print(text)
    alpha_figure()


if __name__ == "__main__":
    main()
