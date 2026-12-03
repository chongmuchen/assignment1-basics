"""Learning rate schedule for Transformer training."""

import math


def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
) -> float:
    """Warm up linearly, anneal to the minimum rate, then hold it constant."""
    if not 0 <= warmup_iters <= cosine_cycle_iters or it < 0:
        raise ValueError("Expected a nonnegative iteration and 0 <= warmup <= end of annealing")
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    if it >= cosine_cycle_iters:
        return min_learning_rate

    progress = (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)
    cosine_weight = (1 + math.cos(math.pi * progress)) / 2
    return min_learning_rate + cosine_weight * (max_learning_rate - min_learning_rate)
