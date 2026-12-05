"""The per-zone output head (zone_head in the gat config) does what it claims.
Run from the repository root: python -m pytest tests/test_zone_head.py

  1. the default model is unchanged: same parameter names and count as before the option existed
  2. with zone_head: linear or mlp, changing one zone's head weights moves that zone's forecast and no other
  3. the parameter counts are the shared model's plus (zones - 1) copies of the part that became per-zone
"""
import torch

from epgnn.data import features as F
from epgnn.data import samples as S
from epgnn.models.gat import ZoneGAT

COLS = F.FEATURE_SETS["own_asof+engineered+jao_lag24"]
MIX = [i for i, c in enumerate(COLS) if c in F.KNOWN_AT_CUTOFF + F.ENGINEERED_AT_CUTOFF]
Z = 45
EXTRA = {"zz": torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])}


def _model(zone_head: str, n_zones: int = Z) -> ZoneGAT:
    torch.manual_seed(0)
    return ZoneGAT(len(F.HISTORY), len(COLS), mix_cols=MIX, zone_head=zone_head, n_zones=n_zones).eval()


def _count(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_default_model_is_unchanged() -> None:
    m = _model("none")
    assert _count(m) == 121_089                                   # c3_gat_hourmix_feat_jao24, as in its results file
    assert m.zone_out is None and [n for n, _ in m.head.named_parameters()] == ["0.weight", "0.bias", "3.weight", "3.bias", "5.weight", "5.bias"]
    same = ZoneGAT(len(F.HISTORY), len(COLS), mix_cols=MIX)        # the arguments are optional
    assert _count(same) == _count(m)


def test_parameter_counts() -> None:
    shared, last = _count(_model("none")), 128 + 1                 # last layer of the shared head: 128 -> 1
    whole = (64 * 128 + 128) + (128 * 128 + 128) + last            # the whole shared head
    assert _count(_model("linear")) == shared + (Z - 1) * last
    assert _count(_model("mlp")) == shared + (Z - 1) * whole


def test_a_zones_head_moves_only_that_zone() -> None:
    B, n, H = 2, 4, S.H
    hist, xday = torch.randn(B, n, 24, len(F.HISTORY)), torch.randn(B, n, H, len(COLS))
    for kind in ("linear", "mlp"):
        m = _model(kind, n_zones=n)
        before = m(hist, xday, EXTRA)
        assert before.shape == (B, n, H)
        with torch.no_grad():
            for w in m.zone_out.w:
                w[2] += 0.5                                        # zone 2's head only
        after = m(hist, xday, EXTRA)
        moved = (after - before).abs().amax(dim=(0, 2))            # per zone
        assert moved[2] > 1e-4 and (moved[[0, 1, 3]] == 0).all(), (kind, moved)
