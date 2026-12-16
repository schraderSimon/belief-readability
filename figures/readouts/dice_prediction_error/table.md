# The prediction error of each way of representing the belief

Mean KL(exact next-roll distribution of Bayes over the K dice ‖ prediction), in nats per roll, on the test sequences of 64000 rolled with the training dice, input positions 8-63; models trained for 300,000 steps. The best linear belief is the exact belief projected onto its top principal components, as many as the width; – where K - 1 <= width, because it is then exact (error 0). Clipped: the share of predictions in which a face had less than 1e-12. See experiments/dice_prediction_error.py.

## Width 128

| K | model | linearly read-out belief | best linear belief | infinite-dice rule | uniform guessing | clipped: read-out belief | clipped: best linear belief |
|---|---|---|---|---|---|---|---|
| 2 | 1.15e-06 | 1.51e-06 | – | 4.38e-02 | 1.19e-01 | 0.00% | – |
| 5 | 6.22e-06 | 8.78e-05 | – | 3.48e-02 | 1.15e-01 | 0.00% | – |
| 10 | 1.05e-05 | 1.39e-04 | – | 2.53e-02 | 9.12e-02 | 0.00% | – |
| 20 | 1.98e-05 | 6.18e-04 | – | 1.89e-02 | 8.97e-02 | 0.00% | – |
| 50 | 3.22e-05 | 7.82e-04 | – | 1.14e-02 | 8.05e-02 | 0.00% | – |
| 100 | 4.56e-05 | 4.15e-03 | – | 6.96e-03 | 8.13e-02 | 0.37% | – |
| 200 | 6.39e-05 | 7.13e-03 | 4.66e-07 | 4.82e-03 | 8.60e-02 | 0.99% | 0.00% |
| 500 | 7.76e-05 | 6.89e-03 | 5.68e-06 | 2.61e-03 | 8.52e-02 | 0.81% | 0.00% |
| 1000 | 8.81e-05 | 5.23e-03 | 9.49e-06 | 1.42e-03 | 8.12e-02 | 0.57% | 0.00% |
| 2000 | 8.99e-05 | 3.20e-03 | 1.37e-05 | 8.50e-04 | 8.08e-02 | 0.34% | 0.00% |
| 5000 | 8.69e-05 | 1.36e-03 | 2.44e-05 | 4.00e-04 | 8.15e-02 | 0.11% | 0.00% |

## Width 256

| K | model | linearly read-out belief | best linear belief | infinite-dice rule | uniform guessing | clipped: read-out belief | clipped: best linear belief |
|---|---|---|---|---|---|---|---|
| 2 | 1.08e-06 | 7.99e-07 | – | 4.38e-02 | 1.19e-01 | 0.00% | – |
| 5 | 6.21e-06 | 3.54e-05 | – | 3.48e-02 | 1.15e-01 | 0.00% | – |
| 10 | 1.04e-05 | 8.50e-05 | – | 2.53e-02 | 9.12e-02 | 0.00% | – |
| 20 | 1.94e-05 | 2.52e-04 | – | 1.89e-02 | 8.97e-02 | 0.00% | – |
| 50 | 3.12e-05 | 4.48e-04 | – | 1.14e-02 | 8.05e-02 | 0.00% | – |
| 100 | 4.55e-05 | 6.74e-04 | – | 6.96e-03 | 8.13e-02 | 0.00% | – |
| 200 | 6.42e-05 | 1.94e-03 | – | 4.82e-03 | 8.60e-02 | 0.25% | – |
| 500 | 7.51e-05 | 2.48e-03 | 1.63e-07 | 2.61e-03 | 8.52e-02 | 0.31% | 0.00% |
| 1000 | 8.18e-05 | 1.30e-03 | 7.82e-07 | 1.42e-03 | 8.12e-02 | 0.16% | 0.00% |
| 2000 | 8.70e-05 | 9.07e-04 | 1.85e-06 | 8.50e-04 | 8.08e-02 | 0.11% | 0.00% |
| 5000 | 8.48e-05 | 3.98e-04 | 4.55e-06 | 4.00e-04 | 8.15e-02 | 0.02% | 0.00% |

## Width 512

| K | model | linearly read-out belief | best linear belief | infinite-dice rule | uniform guessing | clipped: read-out belief | clipped: best linear belief |
|---|---|---|---|---|---|---|---|
| 2 | 1.18e-06 | 9.43e-07 | – | 4.38e-02 | 1.19e-01 | 0.00% | – |
| 5 | 6.64e-06 | 2.04e-05 | – | 3.48e-02 | 1.15e-01 | 0.00% | – |
| 10 | 1.14e-05 | 4.05e-05 | – | 2.53e-02 | 9.12e-02 | 0.00% | – |
| 20 | 1.99e-05 | 1.10e-04 | – | 1.89e-02 | 8.97e-02 | 0.00% | – |
| 50 | 3.28e-05 | 2.53e-04 | – | 1.14e-02 | 8.05e-02 | 0.00% | – |
| 100 | 4.87e-05 | 3.40e-04 | – | 6.96e-03 | 8.13e-02 | 0.00% | – |
| 200 | 6.73e-05 | 4.62e-04 | – | 4.82e-03 | 8.60e-02 | 0.01% | – |
| 500 | 7.95e-05 | 4.34e-04 | – | 2.61e-03 | 8.52e-02 | 0.02% | – |
| 1000 | 9.03e-05 | 3.61e-04 | 9.20e-09 | 1.42e-03 | 8.12e-02 | 0.02% | 0.00% |
| 2000 | 9.52e-05 | 2.74e-04 | 1.14e-07 | 8.50e-04 | 8.08e-02 | 0.02% | 0.00% |
| 5000 | 9.09e-05 | 2.02e-04 | 6.91e-07 | 4.00e-04 | 8.15e-02 | 0.00% | 0.00% |
