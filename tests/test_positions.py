"""Models with rotary positions add no positional term to the residual stream, but still depend on the token order."""

import torch

from belief_readability.training import new_model
from experiments.dice import Condition as DiceCondition
from experiments.interleaving import Condition as InterleavingCondition


def rotary_model():
    return new_model(InterleavingCondition(3, 0.1).model_config, "cpu").eval()


def test_no_positional_term_in_the_residual_stream():
    """The same token at positions 1 and 3 gives the same residual stream before the first block."""
    model = rotary_model()
    inputs = []
    model.blocks[0].register_forward_pre_hook(lambda module, args: inputs.append(args[0]))
    model(torch.tensor([[6, 0, 1, 0, 1]]))
    assert torch.equal(inputs[0][0, 1], inputs[0][0, 3])


def test_output_depends_on_token_order():
    """Swapping two different tokens changes the logits at the last position."""
    model = rotary_model()
    with torch.no_grad():
        original = model(torch.tensor([[6, 0, 1, 1, 0, 1]]))[0, -1]
        swapped = model(torch.tensor([[6, 1, 0, 1, 0, 1]]))[0, -1]
    assert (original - swapped).abs().max() > 1e-4


def test_learned_positions_are_the_default():
    learned = InterleavingCondition(3, 0.1, rotary_positions=False).model_config
    for config in [learned, DiceCondition(4).model_config]:
        assert "positional_embedding_type" not in config
    assert new_model(learned, "cpu").pos_embed.W_pos.shape == (96, 128)
