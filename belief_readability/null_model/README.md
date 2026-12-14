# Null model

**The null model is Artemy Kolchinsky's. This folder is our implementation of his description.** If the code and his
description differ anywhere, the mistake is ours.

The model is an untrained transformer with two things put in by hand: the exact next-token prediction, added to the
residual stream through random matrices, and fixed attention weights α[m, n] that are the same for every sequence. It shows
how much belief readability the process itself and the model's own predictions already give, without any learning. The
docstring of `null_model.py` defines both parts.

α follows the **covariance rule** (`covariance_attention`): the token at m is hidden, and α[m, n] is proportional to the
covariance between the next-token probabilities at n and their logarithms over the hidden token's exact posterior. All
other null-model numbers and figures use this rule.

Two simpler attention rules, also Artemy's, are options (`NullModel(..., attention=...)`): weights that halve with every
position back (`geometric_attention`) and no attention (`own_position_attention`). `experiments/geometric_null.py` compares
them with the covariance rule and the trained models.

What we added:

- *Rounding guard.* At some positions no earlier token can change the prediction. The covariances are then only
  floating-point rounding, and dividing the column by its sum would turn that rounding into full attention weight.
  Covariances below 1e-24 are set to 0, and such a column gives no attention output.
- *More than two letters.* The rule is written for two letters per generator. For the dice (six faces) we sum over the
  pairs of faces. With two letters this gives the original formula.

Run (no training needed):

    uv run python -m experiments.interleaving null-model
    uv run python -m experiments.dice null-model

Settings: 500 histories sampled from the process, random networks with seeds 0-4, the same architecture and readouts as the trained
models.
