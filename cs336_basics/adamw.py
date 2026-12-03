"""Adam with decoupled weight decay."""

import math
from collections.abc import Callable

import torch
from torch import Tensor


class AdamW(torch.optim.Optimizer):
    """Track two moments per parameter and apply independent weight decay."""

    def __init__(
        self,
        params,
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ):
        if not (lr >= 0 and eps >= 0 and weight_decay >= 0):
            raise ValueError("Learning rate, epsilon and weight decay must be nonnegative")
        if not all(0 <= beta < 1 for beta in betas):
            raise ValueError("AdamW betas must be in [0, 1)")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})

    @torch.no_grad()
    def step(self, closure: Callable[[], Tensor] | None = None) -> Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            learning_rate = group["lr"]
            beta1, beta2 = group["betas"]
            weight_decay = group["weight_decay"]
            epsilon = group["eps"]
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is None:
                    continue
                if gradient.layout != torch.strided:
                    raise RuntimeError("AdamW requires dense gradients")
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter)
                    state["exp_avg_sq"] = torch.zeros_like(parameter)

                state["step"] += 1
                step = state["step"]
                first_moment = state["exp_avg"]
                second_moment = state["exp_avg_sq"]
                step_size = learning_rate * math.sqrt(1 - beta2**step) / (1 - beta1**step)
                if weight_decay:
                    parameter.mul_(1 - learning_rate * weight_decay)
                first_moment.mul_(beta1).add_(gradient, alpha=1 - beta1)
                second_moment.mul_(beta2).addcmul_(gradient, gradient, value=1 - beta2)
                parameter.addcdiv_(first_moment, second_moment.sqrt().add_(epsilon), value=-step_size)
        return loss
