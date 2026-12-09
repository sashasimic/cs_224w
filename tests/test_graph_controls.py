"""The three graph controls do what they claim. Run from the repository root: python -m pytest tests/test_graph_controls.py

  shuffled  every zone keeps its number of links, links go both ways, there are no self-links or duplicates, and
            few of the real links are left
  wrong     the same, but every link joins two zones at least 3 links apart on the real graph
  self      every zone only listens to itself: changing one zone's inputs changes no other zone's forecast, and the
            model has exactly the same weights as with the real graph
"""
import numpy as np
import torch

from epgnn.data import features, graph, samples, tables
from epgnn.models.gat import ZoneGAT


def test_shuffled_graph_keeps_every_zones_link_count() -> None:
    zones = tables.zones()
    real = graph.zone_graph(zones)

    for seed in (0, 1, 2):
        shuffled = graph.zone_graph(zones, shuffled=True, seed=seed)
        links = set(map(tuple, shuffled.T.tolist()))

        assert shuffled.shape == real.shape and len(links) == shuffled.shape[1]       # same size, no duplicates
        assert (shuffled[0] != shuffled[1]).all()                                    # no self-links
        assert all((receiver, sender) in links for sender, receiver in links)        # every link goes both ways

        # every zone has as many links as in the real graph
        links_per_zone_shuffled = np.bincount(shuffled[0], minlength=len(zones))
        links_per_zone_real = np.bincount(real[0], minlength=len(zones))
        assert np.array_equal(links_per_zone_shuffled, links_per_zone_real)

        # and most links are new
        kept = len(links & set(map(tuple, real.T.tolist()))) / real.shape[1]
        assert kept < 0.5, f"shuffle seed {seed} kept {kept:.0%} of the real links"

    # different seeds give different graphs
    assert not np.array_equal(graph.zone_graph(zones, shuffled=True, seed=0), graph.zone_graph(zones, shuffled=True, seed=1))


def test_wrong_graph_links_only_distant_zones() -> None:
    zones = tables.zones()
    real = graph.zone_graph(zones)
    wrong = graph.zone_graph(zones, wrong=True, seed=0)
    links = set(map(tuple, wrong.T.tolist()))

    assert wrong.shape == real.shape and len(links) == wrong.shape[1]                    # same size, no duplicates
    assert (wrong[0] != wrong[1]).all()                                                  # no self-links
    assert all((receiver, sender) in links for sender, receiver in links)            # every link goes both ways
    assert np.array_equal(np.bincount(wrong[0], minlength=len(zones)), np.bincount(real[0], minlength=len(zones)))

    # every link joins zones at least 3 links apart on the real graph, so none of the real links is left
    hops = graph.hop_distances(real, len(zones))
    assert hops[wrong[0], wrong[1]].min() >= 3
    assert not links & set(map(tuple, real.T.tolist()))


def test_self_loop_graph_isolates_zones() -> None:
    torch.manual_seed(0)
    columns = features.FEATURE_SETS["own"]
    known = [position for position, column in enumerate(columns) if column in features.KNOWN_AT_CUTOFF]

    # a small random batch: 2 days, 4 zones, a 24-hour history
    num_days, num_zones, num_hours = 2, 4, samples.NUM_HOURS
    history = torch.randn(num_days, num_zones, 24, len(features.HISTORY))
    day_inputs = torch.randn(num_days, num_zones, num_hours, len(columns))
    model = ZoneGAT(len(features.HISTORY), len(columns), mixer_columns=known).eval()

    # zones 0-1-2-3 in a line, or no links at all
    real_graph = {"edge_index": torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])}
    no_links = {"edge_index": torch.zeros((2, 0), dtype=torch.long)}

    def change_at_other_zones(extra: dict) -> float:
        """The largest change at any zone other than zone 1 when only zone 1's inputs change."""
        changed_history, changed_inputs = history.clone(), day_inputs.clone()
        changed_history[:, 1] += 3.0
        changed_inputs[:, 1] += 3.0
        with torch.no_grad():
            change = (model(changed_history, changed_inputs, extra) - model(history, day_inputs, extra)).abs()
        assert float(change[:, 1].max()) > 1e-4             # zone 1 itself does react
        change[:, 1] = 0
        return float(change.max())

    assert change_at_other_zones(no_links) < 1e-6           # self-loops only: zones never hear each other
    assert change_at_other_zones(real_graph) > 1e-4         # real links: they do (same model, same weights)
