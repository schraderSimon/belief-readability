# Belief readability

When can the exact Bayesian beliefs about a process be read linearly from a transformer's residual stream?

We train small transformers to predict the next token of processes whose hidden states are known. Linear probes then try
to read the exact beliefs about these hidden states from the residual stream after the last block.

## Experiments

| | |
|---|---|
| `experiments/interleaving.py` | Independent MRRXOR generators take turns, in a fixed order or sometimes in another one. |
| `experiments/dice.py` | Every sequence is rolled with one of K biased dice; the belief is over the dice. Training, and the readout with 2000 sequences. |
| `experiments/dice_long_runs.py` | The readouts behind the dice figure and tables: the models trained for 300,000 steps, read with many sequences (64000 by default), also on unseen dice; the null model. |
| `experiments/unseen_dice.py` | The dice models read on sequences rolled with dice outside the pool; the target stays the belief over the K dice (2000 sequences). |
| `experiments/dice_readout_size.py` | The dice probe with 16000 readout sequences instead of 2000: with many dice the held-out R² depends on their number. |
| `experiments/dice_linear_ceiling.py` | The best belief R² any affine probe on a residual stream of a given width could have on the dice. |
| `experiments/dice_prediction_error.py` | How much worse than Bayes the next roll is predicted by the dice models, from the belief a probe reads out of them, and from the best linear belief of their width. |
| `experiments/interleaving_from_position_16.py` | The interleaving figure's readouts without the early input positions, whose few histories appear among both the fitting and the test sequences. |
| `experiments/interleaving_seeds.py` | The interleaving figure's panel (b) for six training seeds instead of one. |
| `experiments/interleaving_seeds_overnight.py` | Six training seeds for λ = 0.5 and for the model trained on both λ = 0 and λ = 0.1, and the data of the three-row interleaving figure. |
| `experiments/mess3.py` | The interleaving experiment with Mess3 processes. |
| `experiments/agents.py` | A ring of four agents that read each other's outputs. |
| `experiments/learned_attention` | Random networks in which only the attention weights are learned (exploratory). |
| `belief_readability/null_model` | Artemy Kolchinsky's null model, our implementation: an untrained transformer with the exact prediction and fixed attention weights (covariance rule) put in by hand. |

The docstring at the top of each script explains the experiment and its commands; the hyperparameters follow below it.
The processes, the training loop and the probes are in `belief_readability`.

## Set up

With [uv](https://docs.astral.sh/uv/):

    uv sync
    uv run pytest

## Run

Train a model, read it out, and read out the null model:

    uv run python -m experiments.dice train K-4
    uv run python -m experiments.dice readout K-4
    uv run python -m experiments.dice null-model

`uv run python -m experiments.dice list` prints all models; the other experiments have similar commands. Models are
written to `runs`, readouts to `results`. Trained models are not included; the long interleaving runs take hours on a GPU.

The dice figure and the dice tables come from models trained for 300,000 steps without early stopping (seed 1):
K = 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000 and K = ∞ at widths 128, 256 and 512:

    uv run python -m experiments.dice train K-100-width-512 --steps 300000 --seed 1
    uv run python -m experiments.dice_long_runs over-training --checkpoints-only K-100-width-512
    uv run python -m experiments.dice_long_runs unseen-dice K-100-width-512
    uv run python -m experiments.dice_long_runs null-model
    uv run python -m experiments.dice_long_runs exact-log-belief
    uv run python -m experiments.dice_long_runs table

The dice figure shows unseen dice only: every reader (trained and untrained models, the null model of width 128, the
six face counts, the exact log belief) is read on sequences rolled with dice outside the pool, the same sequences for
every K. Its belief R² is that of a probe fitted and tested on these sequences, its directions are counted on them; the
belief is still the one over the K dice of the pool. `unseen-dice`, `null-model` and `exact-log-belief` write these
numbers (`unseen-dice continuous` writes the directions of the K = ∞ models).

The readouts use 64000 sequences and, for every K, all input positions 8-63. Their numbers are in
`figures/readouts/dice_long_runs/table-64000-sequences-all-positions.md`. The earlier readouts left out the positions at
which one die has a belief above 0.99, which are many for small K, and used 16000 sequences
(`table-16000-sequences.md`, and the files that end with `-16000-sequences`); `--leave-out-certain-positions` before the
command brings the rule back. `comparison-of-positions.md`, written by `compare`, shows the belief R² before and after.

The width-128 runs at K = 100 to 5000 were trained with
the TransformerLens model that the native model replaced, the other 30 with the native model; the hyperparameters are
the same. Earlier dice runs (seed 0, at most 100,000 steps for K >= 100 and 50,000 otherwise, stopped early below an
excess loss of 1e-4) are no longer shown anywhere; their readouts, with 2000 sequences, are in this repository's
history up to commit 1bad560 (`figures/readouts/dice`, `figures/readouts/unseen_dice`,
`figures/readouts/dice_readout_size`).

The fully trained models use scaled dot-product attention. By default, PyTorch compiles the training forward pass
and uses fused AdamW. The first update includes compilation time. Pass `--no-fast` to run in eager mode with
standard AdamW, for example on a machine without a supported compiler.

    uv run python -m experiments.interleaving train big-run n3-lambda-0.1-width-128-rope
    BELIEF_READABILITY_RUNS=runs/reference uv run python -m experiments.interleaving train big-run n3-lambda-0.1-width-128-rope --no-fast

Both paths use the same initial parameters, seeded batches, learning-rate schedule and checkpoint format.
Training and evaluation use float32. The initial and final checkpoints store float32 weights. Intermediate
snapshots for the probes store float16 copies, which are loaded back into float32. Rounding can change the
training trajectory. Each run records the PyTorch version, device, precision and `--fast` setting in `config.json`.
The second command uses a separate directory so you can run both examples without a conflict.

Interleaving readout collects activations once per model and input set. Both probes reuse them. At each position
the least-squares fit solves for all generators together and scores each generator separately. The null model
reuses the unchanged prefixes and re-filters only the affected generator after a bit flip. On the dice it reweights
the belief of the unchanged history when a roll is replaced, so the sums over the K dice are taken once.

The figures are drawn from the saved readouts in `figures/readouts`, so they need no training:

    uv run python figures/interleaving_figure.py
    uv run python figures/interleaving_figure.py interleaving_figure_from_position_16.png figures/readouts/interleaving_from_position_16/interleaving_figure_data.json
    uv run python figures/interleaving_seeds_figure.py interleaving_panel_b_six_seeds.png mean range
    uv run python figures/interleaving_three_rows_figure.py interleaving_three_rows.png range
    uv run python figures/dice_figure.py
    uv run python figures/unseen_dice_loss_figure.py  # next-roll loss on dice outside the pool
    uv run python figures/dice_readout_size_figure.py # panel (a) of the dice figure with 64000 and with 16000 sequences
    uv run python figures/dice_linear_ceiling_figure.py # the trained models next to the best linear readout of their width
    uv run python figures/dice_prediction_error_figure.py # prediction error of the models and of linear beliefs
    uv run python figures/figure1.py                  # a schematic

## Model

The native PyTorch transformer has 4 layers, 4 heads, width d = 128 unless stated otherwise, MLP width 4d, ReLU
and pre-LayerNorm. Weight matrices start with normal entries of standard deviation 0.8 / √d and biases start
at zero. Training uses AdamW with learning rate 5e-4 and batches of 256 new sequences.

`uv.lock` pins PyTorch 2.15.0. The original models were trained on GPUs with PyTorch 2.8.0 and their saved
readouts were checked on a Mac with PyTorch 2.10.0. The native model loads the original TransformerLens 2.15.4
checkpoints and snapshots. Retraining can give different weights.

## Credits

`belief_readability/third_party/belief_state` is Artemy Kolchinsky's code, unchanged (MIT license). `NOTICE` lists
everything that comes from or follows other people's work.
