"""Two cosine cycles sharing the same AdamW state."""

import math

from torch.optim.lr_scheduler import LambdaLR


def schedule(optimizer, total_steps):
    """Warm up for 5% of training and restart at one tenth of peak LR halfway."""
    half = max(1, total_steps // 2)
    warmup = max(1, total_steps // 20)

    def factor(step):
        if step < warmup:
            return 0.1 + 0.9 * step / max(1, warmup - 1)
        if step < half:
            progress = (step - warmup + 1) / (half - warmup)
            return 0.01 + 0.495 * (1 + math.cos(math.pi * progress))
        progress = min(1, (step - half) / max(1, total_steps - half - 1))
        return 0.01 + 0.045 * (1 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, factor)
