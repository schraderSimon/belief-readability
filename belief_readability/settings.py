"""Hyperparameters that every trained model shares, and where runs and results are kept.

Runs (checkpoints) go to the folder `runs` of this repository, results to `results`. Set the environment variable
BELIEF_READABILITY_RUNS to read and write runs somewhere else.
"""

import os
from pathlib import Path

REPOSITORY = Path(__file__).parents[1]
RUNS_DIRECTORY = Path(os.environ.get("BELIEF_READABILITY_RUNS", REPOSITORY / "runs"))
RESULTS_DIRECTORY = REPOSITORY / "results"

SEED = 0  # of the model's initialisation
BATCH_SIZE = 256
LEARNING_RATE = 5e-4  # AdamW; every other optimiser setting is PyTorch's default
WEIGHT_DECAY = 0.01  # PyTorch's default for AdamW
EVALUATION_SEQUENCES = 2048  # the excess loss is measured on this many fixed sequences
EVALUATION_SEED = 12345

NUMBER_OF_LAYERS = 4
NUMBER_OF_HEADS = 4
FINAL_RESIDUAL_STREAM = f"blocks.{NUMBER_OF_LAYERS - 1}.hook_resid_post"  # after the last block, before the LayerNorm
