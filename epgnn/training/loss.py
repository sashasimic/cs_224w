"""The training loss of the two neural networks: L1 error plus a spread term.

The target is the change from the base price, asinh(price) - asinh(base price) (epgnn/data/scaling.py), with the
same shape as the model output: (days, zones, 25 hours). Hours that do not exist or have no price are left out
(the mask is False there).
"""
import torch


def masked_loss(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                spread_pairs: torch.Tensor | None = None, spread_weight: float = 0.0) -> torch.Tensor:
    """The L1 error over the hours where the mask is True, plus `spread_weight` times a spread term.

    The spread of two linked zones is the difference between their prices; getting it right matters for trading
    across a border. The model predicts changes from a base price, not prices, so the spread term compares the
    difference between the two zones' predicted changes with the difference between their true changes: a stand-in
    for the spread, in asinh units. The spread scores in results/ use the real prices (epgnn/evaluation/metrics.py).
    spread_pairs: (2, number of pairs) zone positions."""
    mask = mask.float()

    # L1 error, averaged over the hours that have a target
    error = (prediction - target).abs()
    loss = (error * mask).sum() / mask.sum().clamp(min=1)

    # spread term: the error of the difference between the changes of linked zones
    if spread_pairs is not None and spread_weight > 0:
        zone_a, zone_b = spread_pairs
        pair_mask = mask[:, zone_a] * mask[:, zone_b]
        predicted_spread = prediction[:, zone_a] - prediction[:, zone_b]
        true_spread = target[:, zone_a] - target[:, zone_b]
        spread_error = (predicted_spread - true_spread).abs()
        loss = loss + spread_weight * (spread_error * pair_mask).sum() / pair_mask.sum().clamp(min=1)

    return loss
