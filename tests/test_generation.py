from unittest.mock import patch

import pytest
import torch
from torch import nn

from cs336_basics.attention import softmax
from cs336_basics.generate import generate_ids, sample_token


@pytest.mark.parametrize(("fraction_of_second", "expected_tokens"), [(0, 1), (0.5, 2)])
def test_top_p_keeps_smallest_nucleus(fraction_of_second, expected_tokens):
    logits = torch.randn(150, 16, generator=torch.Generator().manual_seed(336))[0]
    probabilities = softmax(logits - logits.max(), dim=-1).sort(descending=True).values
    threshold = probabilities[0] + fraction_of_second * probabilities[1]

    with patch.object(torch, "multinomial", return_value=torch.tensor([0])) as sampler:
        sample_token(logits, temperature=1, top_p=threshold.item())
    weights = sampler.call_args.args[0]
    torch.testing.assert_close(weights[:expected_tokens], probabilities[:expected_tokens])
    assert not weights[expected_tokens:].any()


def test_generate_ids_crops_context_and_stops_at_eos():
    class ToyModel(nn.Module):
        context_length = 3

        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(()))
            self.seen = []

        def forward(self, tokens):
            self.seen.append(tokens.tolist()[0])
            logits = torch.zeros(*tokens.shape, 4, device=tokens.device)
            logits[..., len(self.seen) + 1] = 1
            return logits

    model = ToyModel()
    continuation = generate_ids(model, [0, 1, 2, 0], eos_id=3, max_new_tokens=5, temperature=0)
    assert continuation == [2, 3]
    assert model.seen == [[1, 2, 0], [2, 0, 2]]
    assert model.training
