"""The structure variants of the gat model (post_mixer, global_node, layers, pe_signs) do what they claim and leak nothing.
Run from the repository root: python -m pytest tests/test_structure_variants.py

  1. with every option off the model is the one of before: same parameter names and count
  2. no variant lets the inputs of one day in a batch reach the forecast of another day
  3. the second cross-hour layer is refused unless every day-D column is known at the cutoff, and it does carry
     what a zone heard from a neighbour at one hour to its other hours
  4. the market-wide node reaches a zone with no links, but only within the same day and hour
  5. the Laplacian position with fixed signs is the usual one with one sign per column, and is not flipped in training
"""
import numpy as np
import pytest
import torch

from epgnn.data import features as F
from epgnn.data import graph as G
from epgnn.data import samples as S
from epgnn.data import tables
from epgnn.models.gat import ZoneGAT

COLS = F.FEATURE_SETS["own_asof+engineered+jao_lag24"]
MIX = [i for i, c in enumerate(COLS) if c in F.KNOWN_AT_CUTOFF + F.ENGINEERED_AT_CUTOFF]
NH, ND, H = len(F.HISTORY), len(COLS), S.H


def _model(**kw) -> ZoneGAT:
    torch.manual_seed(0)
    return ZoneGAT(NH, ND, mix_cols=kw.pop("mix_cols", MIX), **kw).eval()


def _inputs(B: int = 2, Z: int = 4, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, Z, 24, NH, generator=g), torch.randn(B, Z, H, ND, generator=g)


def _count(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def test_all_options_off_is_the_model_of_before() -> None:
    assert len(MIX) == ND                                          # every column of the best model is known at the cutoff
    base = _model()
    assert _count(base) == 121_089                                 # c3_gat_hourmix_feat_jao24, as in its results file
    off = _model(post_mix=False, global_node=False, pe_flip=True)
    assert list(off.state_dict()) == list(base.state_dict())


@pytest.mark.parametrize("kw", [dict(post_mix=True), dict(global_node=True), dict(layers=3),
                                dict(post_mix=True, global_node=True, layers=3)])
def test_no_variant_mixes_days(kw: dict) -> None:
    m = _model(**kw)
    hist, xday = _inputs()
    extra = {"zz": torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])}
    h2, x2 = hist.clone(), xday.clone()
    h2[1] += 3.0
    x2[1] += 3.0                                                   # day 1 changes completely
    with torch.no_grad():
        a, b = m(hist, xday, extra), m(h2, x2, extra)
    assert float((a[1] - b[1]).abs().max()) > 1e-4                # day 1 reacts
    assert float((a[0] - b[0]).abs().max()) == 0.0, kw             # day 0 does not move at all


def test_post_mixer_is_refused_unless_every_column_is_known() -> None:
    with pytest.raises(ValueError):
        _model(post_mix=True, mix_cols=MIX[:-1])                   # one day-D column the first layer may not read
    with pytest.raises(ValueError):
        ZoneGAT(NH, ND, mix_cols=MIX, post_mix=True, edge_dim=3)  # link inputs


def test_post_mixer_carries_a_neighbours_news_to_the_other_hours() -> None:
    hist, xday = _inputs(B=1, Z=2)
    extra = {"zz": torch.tensor([[0, 1], [1, 0]])}
    slot = 20

    def reach(m: ZoneGAT) -> float:
        """Largest change of zone 0 at the hours other than `slot` when zone 1's inputs change at `slot` only."""
        with torch.no_grad():                                      # silence the first cross-hour layer
            m.mix_in.weight.zero_()
            m.mix_in.bias.zero_()
            x2 = xday.clone()
            x2[:, 1, slot] += 5.0
            d = (m(hist, x2, extra) - m(hist, xday, extra)).abs()[:, 0]
        assert float(d[:, slot].max()) > 1e-4                      # zone 0 hears zone 1 at that hour through the link
        d[:, slot] = 0
        return float(d.max())

    assert reach(_model()) == 0.0                                  # without it the news stays at its hour
    assert reach(_model(post_mix=True)) > 1e-4                     # with it, it reaches zone 0's other hours


def test_global_node_reaches_an_unlinked_zone_in_the_same_hour_only() -> None:
    hist, xday = _inputs(B=2, Z=4)
    extra = {"zz": torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])}    # zone 3 has no link
    slot = 20

    def change_at_zone3(m: ZoneGAT) -> torch.Tensor:
        x2 = xday.clone()
        x2[0, 0, slot] += 5.0                                      # zone 0, day 0, one hour
        with torch.no_grad():
            return (m(hist, x2, extra) - m(hist, xday, extra)).abs()

    plain = change_at_zone3(_model(mix_cols=[]))
    assert float(plain[0, 3].max()) == 0.0                         # no link: zone 3 hears nothing
    d = change_at_zone3(_model(mix_cols=[], global_node=True))
    assert float(d[0, 3, slot]) > 1e-4                             # the market-wide node reaches it at that hour
    d[0, :, slot] = 0
    assert float(d.max()) == 0.0                                   # and nowhere else: no other hour, no other day


def test_fixed_signs_are_the_usual_position_with_one_sign_per_column() -> None:
    zones = tables.zones()
    pe, fixed = G.laplacian_pe(zones, 8), G.laplacian_pe(zones, 8, fix_signs=True)
    assert np.allclose(np.abs(pe), np.abs(fixed))
    signs = np.sign(pe[np.abs(pe).argmax(0), np.arange(8)])
    assert np.allclose(pe * signs, fixed)
    assert (fixed[np.abs(fixed).argmax(0), np.arange(8)] > 0).all()
    assert np.array_equal(fixed, G.laplacian_pe(zones, 8, fix_signs=True))      # the same every time

    hist, xday = _inputs(B=1, Z=4)
    extra = {"zz": torch.tensor([[0, 1], [1, 0]]), "zone_pe": torch.randn(4, 8)}

    def two_training_passes(pe_flip: bool) -> tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(0)
        m = ZoneGAT(NH, ND, mix_cols=MIX, n_pe=8, dropout=0.0, pe_flip=pe_flip).train()
        with torch.no_grad():
            return m(hist, xday, extra), m(hist, xday, extra)

    a, b = two_training_passes(pe_flip=False)
    assert torch.equal(a, b)                                       # fixed: no random flips in training
    torch.manual_seed(3)
    a, b = two_training_passes(pe_flip=True)
    assert not torch.equal(a, b)                                   # random: the flips change the forward pass
