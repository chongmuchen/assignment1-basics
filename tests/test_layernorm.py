import pytest
import torch

from cs336_basics.layernorm import LayerNorm


@pytest.mark.parametrize("shape", [(5,), (3, 5), (2, 3, 5), (2, 3, 1)])
def test_layernorm_forward_and_backward(shape):
    d_model = shape[-1]
    layer = LayerNorm(d_model, eps=1e-4, dtype=torch.float64)
    reference = torch.nn.LayerNorm(d_model, eps=1e-4, dtype=torch.float64)
    with torch.no_grad():
        reference.weight.copy_(torch.linspace(-1, 2, d_model))
        reference.bias.copy_(torch.linspace(1, 3, d_model))
    layer.load_state_dict(reference.state_dict())

    generator = torch.Generator().manual_seed(42)
    x = torch.randn(shape, generator=generator, dtype=torch.float64, requires_grad=True)
    upstream = torch.randn(shape, generator=generator, dtype=torch.float64)
    output = layer(x)
    expected = reference(x)
    torch.testing.assert_close(output, expected)

    grads = torch.autograd.grad(output, (x, layer.weight, layer.bias), upstream)
    expected_grads = torch.autograd.grad(expected, (x, reference.weight, reference.bias), upstream)
    torch.testing.assert_close(grads, expected_grads)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layernorm_constant_and_large_inputs(dtype):
    x = torch.tensor([[7, 7, 7], [-1000, 0, 1000]], dtype=dtype)
    output = LayerNorm(3)(x)
    expected = torch.nn.LayerNorm(3)(x.float()).to(dtype)
    torch.testing.assert_close(output, expected)


def test_layernorm_rejects_broadcastable_wrong_width():
    with pytest.raises(ValueError, match="last dimension"):
        LayerNorm(4)(torch.ones(2, 1))
