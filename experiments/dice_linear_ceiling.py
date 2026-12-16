"""The best belief R² that any affine probe on a residual stream of width d could have on the dice.

An affine probe on d features can only output beliefs in a d-dimensional affine subspace of the K-dimensional space of
beliefs, whatever the features are. The subspace with the smallest squared error is the one through the mean belief
along the beliefs' top d principal components (Eckart-Young). The ceiling of width d is therefore the R² of the exact
beliefs projected onto that subspace. Beliefs sum to 1, so they vary in K - 1 dimensions and the ceiling is 1 if
K - 1 <= d.

    uv run python -m experiments.dice_linear_ceiling read             every K of the dice figure
    uv run python -m experiments.dice_linear_ceiling read 1000 5000   only these K
    uv run python -m experiments.dice_linear_ceiling table            next to the trained models' belief R²

The sequences, the input positions (8-63, all of them), the split and the R² are those of the dice figure
(experiments/dice_long_runs.py): the mean and the principal components come from the fitting sequences, the R² from the
test sequences, on dice outside the pool (the dice figure) and on the training dice. Writes
results/dice_linear_ceiling/K-<K>-64000-sequences-all-positions.json, {kind of dice: {width: R²}}, and table.md.

With thousands of dice the beliefs do not fit in memory, so the K x K sums behind the principal components are added up
over batches of sequences.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from einops import einsum, rearrange, reduce

from belief_readability.probes import split_sequences
from belief_readability.settings import RESULTS_DIRECTORY
from belief_readability.training import choose_device
from experiments.dice import WIDTHS
from experiments.dice_long_runs import (
    DICE_COUNTS,
    ReadoutSettings,
    batches_of,
    belief_r_squared_of,
    formatted,
    long_run,
    markdown_table,
    sums_device_of,
    unseen_dice_rolls,
)
from experiments.dice_readout_size import readout_rolls
from experiments.unseen_dice import (
    FIT_AND_TEST_ON_TRAINING_DICE,
    FIT_AND_TEST_ON_UNSEEN_DICE,
    TRAINED,
    TRAINING_DICE,
    UNSEEN_DICE,
)

DIRECTORY = RESULTS_DIRECTORY / "dice_linear_ceiling"


@dataclass
class PrincipalComponents:
    mean: torch.Tensor  # [die]
    components: torch.Tensor  # [die, component], orthonormal, the component with the largest variance first


def principal_components(rolls: np.ndarray, sequences: np.ndarray, number_of_dice: int,
                         device: str) -> PrincipalComponents:
    """Of the exact beliefs at all readout positions of these sequences, from Σ b and Σ b bᵀ over batches:
    Σ (b - mean)(b - mean)ᵀ = Σ b bᵀ - samples * mean meanᵀ.
    E.g. the beliefs (1, 0), (0, 1), (0.5, 0.5): mean (0.5, 0.5), first component (1, -1) / √2 up to its sign."""
    number_of_samples = 0
    sum_of_beliefs = torch.zeros(number_of_dice, dtype=torch.float64, device=device)
    products_of_beliefs = torch.zeros((number_of_dice, number_of_dice), dtype=torch.float64, device=device)
    for batch in batches_of(rolls, sequences, number_of_dice, device):
        beliefs = rearrange(batch.belief, "sequence position die -> (sequence position) die")
        number_of_samples += len(beliefs)
        sum_of_beliefs += reduce(beliefs, "sample die -> die", "sum")
        products_of_beliefs += einsum(beliefs, beliefs, "sample die, sample other -> die other")
    mean = sum_of_beliefs / number_of_samples
    product_of_means = einsum(mean, mean, "die, other -> die other")
    centred_products = products_of_beliefs - number_of_samples * product_of_means
    _, components_smallest_first = torch.linalg.eigh(centred_products)
    return PrincipalComponents(mean, torch.flip(components_smallest_first, dims=[1]))


def r_squared_of_projections(principal: PrincipalComponents, widths: list[int], rolls: np.ndarray,
                             sequences: np.ndarray, number_of_dice: int, device: str) -> dict[int, float]:
    """{width: R² of the exact beliefs projected onto the top `width` components}, over all samples and dice together,
    against the variance around the one mean belief of these sequences (probes.held_out_r_squared).

    The projection removes from a belief's squared distance to the fitting mean its squared coordinates along the
    components that are used, so one pass over the beliefs serves every width."""
    number_of_samples = 0
    sum_of_deviations = torch.zeros(number_of_dice, dtype=torch.float64, device=device)
    squared_deviations = 0.0
    squared_coordinates = torch.zeros(number_of_dice, dtype=torch.float64, device=device)  # [component]
    for batch in batches_of(rolls, sequences, number_of_dice, device):
        beliefs = rearrange(batch.belief, "sequence position die -> (sequence position) die")
        deviations = beliefs - principal.mean
        coordinates = einsum(deviations, principal.components, "sample die, die component -> sample component")
        number_of_samples += len(beliefs)
        sum_of_deviations += reduce(deviations, "sample die -> die", "sum")
        squared_deviations += float((deviations**2).sum())
        squared_coordinates += reduce(coordinates**2, "sample component -> component", "sum")
    # The fitting mean is not the mean of these sequences: move the sum of squares to their own mean.
    squared_distance_of_means = float((sum_of_deviations**2).sum()) / number_of_samples
    total_sum_of_squares = squared_deviations - squared_distance_of_means
    scores = {}
    for width in widths:
        squared_error = squared_deviations - float(squared_coordinates[:width].sum())
        scores[width] = 1 - squared_error / total_sum_of_squares
    return scores


def linear_ceilings(rolls: np.ndarray, widths: list[int], number_of_dice: int, device: str) -> dict[int, float]:
    """{width: ceiling} on these sequences: components from the fitting sequences, R² on the test sequences."""
    fitting_sequences, test_sequences = split_sequences(len(rolls))
    principal = principal_components(rolls, fitting_sequences, number_of_dice, device)
    return r_squared_of_projections(principal, widths, rolls, test_sequences, number_of_dice, device)


def path_of(number_of_dice: int) -> Path:
    return DIRECTORY / f"K-{number_of_dice}{ReadoutSettings().file_name_part}.json"


@torch.no_grad()
def read_ceilings(number_of_dice: int) -> None:
    device = sums_device_of(choose_device())
    number_of_sequences = ReadoutSettings().number_of_sequences
    rolls_of_kind = {UNSEEN_DICE: unseen_dice_rolls(number_of_sequences),
                     TRAINING_DICE: readout_rolls(number_of_dice, number_of_sequences)}
    results = {}
    for kind_of_dice, rolls in rolls_of_kind.items():
        results[kind_of_dice] = linear_ceilings(rolls, WIDTHS, number_of_dice, device)
        print(f"K = {number_of_dice}, {kind_of_dice}: {results[kind_of_dice]}", flush=True)
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    path_of(number_of_dice).write_text(json.dumps(results, indent=1, ensure_ascii=False))


def rows_of_kind(kind_of_dice: str, probe: str) -> list[list[str]]:
    """A row per width and K: the trained model's belief R², the ceiling, and the model's share of the ceiling."""
    rows = []
    for width in WIDTHS:
        width_part = "" if width == WIDTHS[0] else f"-width-{width}"
        for number_of_dice in DICE_COUNTS:
            condition = long_run(f"K-{number_of_dice}{width_part}")
            model_r_squared = belief_r_squared_of(TRAINED, condition, probe, ReadoutSettings())[0]
            ceiling = json.loads(path_of(number_of_dice).read_text())[kind_of_dice][str(width)]
            rows.append([str(width), str(number_of_dice), formatted(model_r_squared), formatted(ceiling),
                         formatted(model_r_squared / ceiling)])
    return rows


def write_table() -> None:
    columns = ["width", "K", "trained model", "ceiling", "model / ceiling"]
    lines = [
        "# The trained models' belief R² and the best that an affine probe on their width could have",
        "",
        "Ceiling of width d: the held-out R² of the exact beliefs projected onto their top d principal components. An"
        " affine probe on d features cannot output anything outside a d-dimensional affine subspace."
        f" {ReadoutSettings().number_of_sequences} sequences, input positions 8-63; models trained for 300,000 steps."
        " See experiments/dice_linear_ceiling.py.",
        "",
        *markdown_table("Unseen dice (the dice figure)", columns,
                        rows_of_kind(UNSEEN_DICE, FIT_AND_TEST_ON_UNSEEN_DICE)),
        *markdown_table("Training dice", columns, rows_of_kind(TRAINING_DICE, FIT_AND_TEST_ON_TRAINING_DICE)),
    ]
    (DIRECTORY / "table.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    read_parser = commands.add_parser("read")
    read_parser.add_argument("dice_counts", nargs="*", type=int, default=DICE_COUNTS)
    commands.add_parser("table")
    arguments = parser.parse_args()
    if arguments.command == "table":
        write_table()
    else:
        for number_of_dice in arguments.dice_counts:
            read_ceilings(number_of_dice)


if __name__ == "__main__":
    main()
