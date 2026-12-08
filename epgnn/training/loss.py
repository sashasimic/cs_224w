"""The training loss of the torch models: masked L1 plus a spread term.

The target is the residual asinh(price) - asinh(base) (epgnn.data.scaling), shaped (B, Z, H) like the model
output: B delivery days, Z zones, H hour slots. Slots that do not exist or have no price are masked out.
"""
import torch


def masked_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                spread_pairs: torch.Tensor | None = None, spread_weight: float = 0.0) -> torch.Tensor:
    """L1 on valid hours, plus `spread_weight` x L1 on the difference between the two zones of each
    interconnected pair (spread_pairs: (2, P) zone indices), so the model is also judged on spreads."""
    m = mask.float()
    err = (pred - target).abs()
    loss = (err * m).sum() / m.sum().clamp(min=1)
    if spread_pairs is not None and spread_weight > 0:
        a, b = spread_pairs
        mm = m[:, a] * m[:, b]
        sp = ((pred[:, a] - pred[:, b]) - (target[:, a] - target[:, b])).abs()
        loss = loss + spread_weight * (sp * mm).sum() / mm.sum().clamp(min=1)
    return loss
