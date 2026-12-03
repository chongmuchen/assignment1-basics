"""SGD with inverse-square-root decay and a reproducible learning-rate experiment."""

import math
from collections.abc import Callable

import torch
from torch import Tensor


class SGD(torch.optim.Optimizer):
    """Update each parameter with the group's rate divided by sqrt(step + 1)."""

    def __init__(self, params, lr: float = 1e-3):
        if lr < 0:
            raise ValueError(f"Learning rate must be nonnegative, got {lr}")
        super().__init__(params, {"lr": lr})

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                step = state.get("step", 0) + 1
                parameter.add_(parameter.grad, alpha=-group["lr"] / math.sqrt(step))
                state["step"] = step
        return loss


def run_demo(learning_rate: float, *, steps: int = 10, seed: int = 42) -> list[float]:
    """Return the losses recorded before each update of a toy quadratic."""
    generator = torch.Generator().manual_seed(seed)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10), generator=generator))
    optimizer = SGD([weights], lr=learning_rate)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad()
        loss = weights.square().mean()
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
    return losses


if __name__ == "__main__":
    for learning_rate in (1, 10, 100, 1000):
        print(f"lr={learning_rate:4g}", ", ".join(f"{loss:.6g}" for loss in run_demo(learning_rate)))
