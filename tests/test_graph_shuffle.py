"""Null-model graphs for the edge-shuffle test: what each shuffle keeps and what it destroys."""
import numpy as np
import pytest

from epgnn.pipeline import graphs as G


def _toy(n=30, seed=0):
    """A ring plus random chords, symmetric, as directed edges (2, E)."""
    rng = np.random.default_rng(seed)
    links = {(i, (i + 1) % n) for i in range(n)}
    while len(links) < 2 * n:
        a, b = sorted(rng.choice(n, 2, replace=False))
        links.add((int(a), int(b)))
    links = np.array(sorted((min(a, b), max(a, b)) for a, b in links))
    return G._directed(links), n


def _deg(e, n):
    return np.bincount(e[0], minlength=n)


def _check_simple_symmetric(e):
    assert (e[0] != e[1]).all()
    pairs = set(map(tuple, e.T))
    assert len(pairs) == e.shape[1]
    assert all((b, a) in pairs for a, b in pairs)


def test_rewire_keeps_degrees_and_changes_links():
    e, n = _toy()
    r = G.rewire(e, seed=1)
    _check_simple_symmetric(r)
    np.testing.assert_array_equal(_deg(r, n), _deg(e, n))
    kept = len(set(map(tuple, G._links(r))) & set(map(tuple, G._links(e)))) / len(G._links(e))
    assert kept < 0.3                                           # most links are new


def test_random_keeps_link_count_only():
    e, n = _toy()
    r = G.random_links(e, n, seed=1)
    _check_simple_symmetric(r)
    assert r.shape == e.shape
    assert not np.array_equal(_deg(r, n), _deg(e, n))


def test_shuffles_are_reproducible_and_seed_dependent():
    e, n = _toy()
    for kind in ("rewired", "random"):
        a, b, c = (G.shuffled(e, n, kind, s) for s in (3, 3, 4))
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)
    assert G.shuffled(e, n, "none", 0).shape == (2, 0)
    with pytest.raises(ValueError):
        G.shuffled(e, n, "bogus", 0)


def test_pe_from_edges_matches_pe_from_interconnects():
    pytest.importorskip("pyarrow")
    try:
        zones = G.zones()
    except Exception:
        pytest.skip("zone_edges_hourly not pulled")
    a = G.laplacian_pe(zones)
    b = G.laplacian_pe_from(G.interconnect_edges(zones), len(zones))
    np.testing.assert_allclose(np.abs(a), np.abs(b), atol=1e-5)   # eigenvector signs are arbitrary
