"""The belief readouts of the interleaving figure without the early input positions.

At early positions there are few distinct histories, so the same ones appear among the fitting and the test sequences
of a probe, which can inflate its held-out R² (pointed out by Artemy Kolchinsky). With 3 generators in the fixed order,
every test sequence shares its history up to input position 9 with a fitting sequence, 30% do at position 15, 19% at
position 16, 1% at position 21 and 0.1% at position 24. The figure reads from position 3 on. Here the same models
are read from position 16 on, with the same per-position probe, sequences and split.

    uv run python -m experiments.interleaving_from_position_16 read     the five trained models of the figure, λ = 0.5,
                                                                        and the null model of panel (c)
    uv run python -m experiments.interleaving_from_position_16 table    both grids of every model and their difference

Runs on the CPU. Writes results/geometric_null/per-position-from-position-16/<model>-lambda-<λ>.json, in the format of
experiments/geometric_null.py, and there also table.md, interleaving_figure_data.json (the panels of the figure) and
interleaving_figure_data_with_lambda_0.5.json (λ = 0.5 as a fifth grid in panel (b)). Either file draws the figure:
    uv run python figures/interleaving_figure.py <output.png> <that file>
A grid that exists is not computed again.
"""

import argparse
import json

import numpy as np

from belief_readability.settings import REPOSITORY
from belief_readability.training import load_model
from experiments.geometric_null import (
    COVARIANCE,
    DEVICE,
    DIRECTORY,
    PAPER_READOUT,
    STRENGTHS,
    NullVariant,
    Readout,
    mean_grid,
    read_null_variant,
    read_trained_model,
    result_path,
    save_grids,
)
from experiments.interleaving import (
    PER_POSITION_PROBE,
    SCHEDULES,
    Condition,
    ReadoutData,
    readout_grids,
    run_directory_of,
)

LATE_READOUT = Readout(PER_POSITION_PROBE, first_position=16)
TRAINED = "trained"
TRAINED_ON_BOTH = "trained-on-both"  # λ = 0 and λ = 0.1, announced by the first input token
TOLD_STRENGTH = 0.0  # what the model trained on both is told in panel (d)
NULL_MODEL_STRENGTH = 0.1
FIGURE_DATA = REPOSITORY / "figures" / "interleaving_figure_data.json"
STRENGTH_OUTSIDE_THE_FIGURE = 0.5
GENERATORS = ["X", "Y", "Z"]

# The model of every panel of the figure, in the figure's order: (name, λ).
MODELS_OF_PANELS = [(TRAINED, 0.0), (TRAINED, 0.03), (TRAINED, 0.05), (TRAINED, 0.1),
                    (COVARIANCE, NULL_MODEL_STRENGTH), (TRAINED_ON_BOTH, TOLD_STRENGTH)]
TITLE_OF_MODEL = {TRAINED: "Trained, λ = {:g}", COVARIANCE: "Null model, λ = {:g}",
                  TRAINED_ON_BOTH: "Trained on λ = 0 and λ = 0.1, told λ = {:g}"}


def read_model_trained_on_both() -> None:
    if result_path(LATE_READOUT, TRAINED_ON_BOTH, TOLD_STRENGTH).exists():
        return
    condition = Condition(number_of_generators=3, strength=None)
    schedule_name = "big-run"
    snapshots = run_directory_of(schedule_name, condition) / "snapshots"
    model = load_model(condition.model_config, snapshots, SCHEDULES[schedule_name].steps, DEVICE)
    data = ReadoutData(condition, LATE_READOUT.first_position)
    grids = readout_grids(model, data, TOLD_STRENGTH, [LATE_READOUT.probe], DEVICE)
    save_grids(LATE_READOUT, TRAINED_ON_BOTH, TOLD_STRENGTH, [grids[LATE_READOUT.probe]])


def read_models() -> None:
    for strength in STRENGTHS:
        read_trained_model(strength, LATE_READOUT)
    read_model_trained_on_both()
    read_null_variant(NullVariant(COVARIANCE), NULL_MODEL_STRENGTH, LATE_READOUT)


def table_of_model(title: str, early_grid: np.ndarray, late_grid: np.ndarray) -> list[str]:
    """One row per generator that speaks next. E.g. "| X | 1.00 | 0.35 | 0.18 | 1.00 | 0.35 | 0.17 |"."""
    largest_difference = np.abs(late_grid - early_grid).max()
    lines = [f"## {title}", "", f"Largest absolute difference: {largest_difference:.3f}", "",
             "| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |",
             "|---|---|---|---|---|---|---|"]
    for generator, early_row, late_row in zip(GENERATORS, early_grid, late_grid):
        values = [f"{value:.3f}" for value in [*early_row, *late_row]]
        lines.append(f"| {generator} | " + " | ".join(values) + " |")
    return lines + [""]


def write_table_and_figure_data() -> None:
    figure_data = json.loads(FIGURE_DATA.read_text())
    lines = ["# The interleaving figure's belief R², read from input position 3 and from position 16", "",
             "Held-out R² of the per-position probe, final layer. Rows: the process that speaks next; columns: the"
             " process whose belief is read. See experiments/interleaving_from_position_16.py.", ""]
    for panel, (model_name, strength) in zip(figure_data["panels"], MODELS_OF_PANELS):
        early_grid = np.array(panel["grid"])
        late_grid = mean_grid(LATE_READOUT, model_name, strength)
        lines += table_of_model(TITLE_OF_MODEL[model_name].format(strength), early_grid, late_grid)
        panel["grid"] = late_grid.tolist()
    title = TITLE_OF_MODEL[TRAINED].format(STRENGTH_OUTSIDE_THE_FIGURE) + " (not in the figure)"
    lines += table_of_model(title, mean_grid(PAPER_READOUT, TRAINED, STRENGTH_OUTSIDE_THE_FIGURE),
                            mean_grid(LATE_READOUT, TRAINED, STRENGTH_OUTSIDE_THE_FIGURE))
    folder = DIRECTORY / LATE_READOUT.name
    (folder / "table.md").write_text("\n".join(lines))
    (folder / "interleaving_figure_data.json").write_text(json.dumps(figure_data, indent=1, ensure_ascii=False))
    additional_panel = {"title": f"$\\lambda = {STRENGTH_OUTSIDE_THE_FIGURE:g}$",
                        "model": f"trained, λ = {STRENGTH_OUTSIDE_THE_FIGURE:g}",
                        "grid": mean_grid(LATE_READOUT, TRAINED, STRENGTH_OUTSIDE_THE_FIGURE).tolist()}
    index_of_null_model = MODELS_OF_PANELS.index((COVARIANCE, NULL_MODEL_STRENGTH))
    figure_data["panels"].insert(index_of_null_model, additional_panel)
    path_with_additional_panel = folder / f"interleaving_figure_data_with_lambda_{STRENGTH_OUTSIDE_THE_FIGURE:g}.json"
    path_with_additional_panel.write_text(json.dumps(figure_data, indent=1, ensure_ascii=False))
    print("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["read", "table"])
    if parser.parse_args().command == "read":
        read_models()
    else:
        write_table_and_figure_data()


if __name__ == "__main__":
    main()
