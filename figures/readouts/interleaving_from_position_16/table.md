# The interleaving figure's belief R², read from input position 3 and from position 16

Held-out R² of the per-position probe, final layer. Rows: the process that speaks next; columns: the process whose belief is read. See experiments/interleaving_from_position_16.py.

## Trained, λ = 0

Largest absolute difference: 0.036

| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |
|---|---|---|---|---|---|---|
| X | 0.966 | 0.013 | 0.094 | 0.964 | -0.013 | 0.061 |
| Y | 0.116 | 0.960 | 0.013 | 0.081 | 0.958 | -0.003 |
| Z | 0.027 | 0.096 | 0.941 | 0.003 | 0.061 | 0.938 |

## Trained, λ = 0.03

Largest absolute difference: 0.037

| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |
|---|---|---|---|---|---|---|
| X | 0.972 | 0.647 | 0.704 | 0.969 | 0.626 | 0.687 |
| Y | 0.223 | 0.953 | 0.580 | 0.186 | 0.950 | 0.563 |
| Z | 0.138 | 0.446 | 0.928 | 0.102 | 0.432 | 0.924 |

## Trained, λ = 0.05

Largest absolute difference: 0.036

| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |
|---|---|---|---|---|---|---|
| X | 0.945 | 0.761 | 0.744 | 0.941 | 0.747 | 0.730 |
| Y | 0.340 | 0.947 | 0.735 | 0.304 | 0.945 | 0.723 |
| Z | 0.275 | 0.420 | 0.935 | 0.246 | 0.392 | 0.932 |

## Trained, λ = 0.1

Largest absolute difference: 0.028

| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |
|---|---|---|---|---|---|---|
| X | 0.854 | 0.815 | 0.771 | 0.844 | 0.804 | 0.756 |
| Y | 0.765 | 0.926 | 0.705 | 0.751 | 0.923 | 0.693 |
| Z | 0.545 | 0.510 | 0.853 | 0.518 | 0.482 | 0.846 |

## Null model, λ = 0.1

Largest absolute difference: 0.022

| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |
|---|---|---|---|---|---|---|
| X | 0.475 | 0.427 | 0.457 | 0.452 | 0.410 | 0.441 |
| Y | 0.143 | 0.466 | 0.441 | 0.124 | 0.451 | 0.427 |
| Z | 0.027 | 0.153 | 0.531 | 0.023 | 0.135 | 0.515 |

## Trained on λ = 0 and λ = 0.1, told λ = 0

Largest absolute difference: 0.041

| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |
|---|---|---|---|---|---|---|
| X | 0.740 | 0.485 | 0.968 | 0.725 | 0.455 | 0.966 |
| Y | 0.880 | 0.606 | 0.852 | 0.873 | 0.588 | 0.845 |
| Z | 0.251 | 0.846 | 0.944 | 0.210 | 0.836 | 0.942 |

## Trained, λ = 0.5 (not in the figure)

Largest absolute difference: 0.020

| next to speak | X, from 3 | Y, from 3 | Z, from 3 | X, from 16 | Y, from 16 | Z, from 16 |
|---|---|---|---|---|---|---|
| X | 0.785 | 0.784 | 0.946 | 0.772 | 0.772 | 0.942 |
| Y | 0.906 | 0.784 | 0.879 | 0.900 | 0.775 | 0.873 |
| Z | 0.641 | 0.807 | 0.905 | 0.621 | 0.794 | 0.900 |
