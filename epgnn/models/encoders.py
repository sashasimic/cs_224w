"""The GRU history encoder, shared by ZoneGAT (gat.py) and baseline_gru_mlp (gru_mlp.py)."""
import torch
from torch import nn


class HistoryGRU(nn.Module):
    """Sums up a zone's recent past in one vector.

    A GRU reads the zone's last 168 hours (prices, load, weather and flows, up to the cutoff) one hour at a time,
    oldest first. Its state after the last hour is the summary. In the lecture's terms this is a pre-processing
    layer: it turns the raw history into part of the node's features.

    input   (number of zones, 168 hours, history_dim)
    output  (number of zones, hidden_dim)
    """

    def __init__(self, history_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.gru = nn.GRU(history_dim, hidden_dim, batch_first=True)

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """The GRU's state after the newest hour (the cutoff)."""
        _, last_state = self.gru(history)
        return last_state[-1]
