"""Regression tests for group_betweenness_centrality fixes."""

import importlib
import itertools
import os
import random
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
for _k in list(sys.modules):
    if _k == "networkx" or _k.startswith("networkx."):
        del sys.modules[_k]
sys.path.insert(0, _HERE)
nx = importlib.import_module("networkx")
sys.path.remove(_HERE)


def brute_gbc(G, C, normalized=True, weight=None, endpoints=False):
    """Reference implementation straight from the definition."""
    C = set(C)
    total = 0.0
    for s, t in itertools.permutations(G, 2):
        if not endpoints and (s in C or t in C):
            continue
        if not nx.has_path(G, s, t):
            continue
        paths = list(nx.all_shortest_paths(G, s, t, weight=weight))
        through = sum(1 for p in paths if C.intersection(p))
        total += through / len(paths)
    n, c = len(G), len(C)
    if normalized:
        total /= n * (n - 1) if endpoints else (n - c) * (n - c - 1)
    elif not G.is_directed():
        total /= 2
    return total


def _random_graphs(directed, count=25, seed=42):
    rng = random.Random(seed)
    for i in range(count):
        n = rng.randint(5, 10)
        p = rng.uniform(0.15, 0.6)
        G = nx.gnp_random_graph(n, p, seed=rng.randint(0, 10**6), directed=directed)
        k = rng.randint(1, n - 2)
        C = rng.sample(list(G), k)
        yield G, C


def test_smoke_path_graph():
    G = nx.path_graph(5)
    assert nx.group_betweenness_centrality(G, [1, 2]) == pytest.approx(2 / 3)


def test_existing_values():
    G = nx.path_graph(5)
    assert nx.group_betweenness_centrality(G, [1], normalized=False) == 3
    assert (
        nx.group_betweenness_centrality(G, [1], normalized=False, endpoints=True) == 7
    )
    assert nx.group_betweenness_centrality(G, [1, 3]) == pytest.approx(1.0)


def test_undirected_hand_computed():
    # 4-cycle: pair (1,3) has two shortest paths, one through 0.
    G = nx.cycle_graph(4)
    assert nx.group_betweenness_centrality(G, [0], normalized=False) == 0.5
    # star: center routes every pair of leaves
    G = nx.star_graph(4)
    assert nx.group_betweenness_centrality(G, [0], normalized=False) == 6
    assert nx.group_betweenness_centrality(G, [0]) == pytest.approx(1.0)


def test_directed_weighted_existing():
    G = nx.DiGraph()
    G.add_weighted_edges_from(
        [(1, 0, 1), (0, 2, 2), (1, 2, 3), (3, 1, 4), (2, 3, 1), (4, 3, 6), (2, 4, 7)]
    )
    b = nx.group_betweenness_centrality(G, [1, 2], weight="weight", normalized=False)
    assert b == pytest.approx(5.0)


def test_directed_not_strongly_connected_no_keyerror():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 3), (4, 1)])
    for C in ([1, 2], [2, 1], [1], [0, 3]):
        for ep in (False, True):
            b = nx.group_betweenness_centrality(G, C, normalized=False, endpoints=ep)
            assert b == pytest.approx(brute_gbc(G, C, False, endpoints=ep))
    # pairs (0,2),(0,3),(4,2),(4,3) go through 1
    assert nx.group_betweenness_centrality(G, [1], normalized=False) == 4


def test_zero_sigma_pairs_contribute_nothing():
    G = nx.Graph([(0, 1), (1, 2), (3, 4), (4, 5)])
    assert nx.group_betweenness_centrality(G, [1], normalized=False) == 1
    assert nx.group_betweenness_centrality(G, [1, 4], normalized=False) == 2
    assert nx.group_betweenness_centrality(G, [0, 3], normalized=False) == 0
    G = nx.DiGraph([(0, 1), (1, 2), (3, 4), (4, 5)])
    assert nx.group_betweenness_centrality(G, [1, 4], normalized=False) == 2


def test_disconnected_existing():
    G = nx.path_graph(5)
    G.remove_edge(0, 1)
    assert nx.group_betweenness_centrality(G, [1], normalized=False) == 0


def test_endpoints_normalization():
    G = nx.path_graph(5)
    b = nx.group_betweenness_centrality(G, [1], normalized=True, endpoints=True)
    assert b == pytest.approx(14 / 20)
    assert 0 <= b <= 1
    G = nx.complete_graph(5)
    assert nx.group_betweenness_centrality(G, [0], endpoints=True) == pytest.approx(
        8 / 20
    )


@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("endpoints", [False, True])
@pytest.mark.parametrize("normalized", [False, True])
def test_random_against_definition(directed, endpoints, normalized):
    for G, C in _random_graphs(directed):
        b = nx.group_betweenness_centrality(
            G, C, normalized=normalized, endpoints=endpoints
        )
        assert b == pytest.approx(brute_gbc(G, C, normalized, endpoints=endpoints))


@pytest.mark.parametrize("directed", [False, True])
def test_random_weighted_against_definition(directed):
    rng = random.Random(7)
    for G, C in _random_graphs(directed, seed=3):
        for u, v in G.edges:
            G[u][v]["weight"] = rng.randint(1, 3)
        for ep in (False, True):
            b = nx.group_betweenness_centrality(
                G, C, weight="weight", normalized=False, endpoints=ep
            )
            assert b == pytest.approx(brute_gbc(G, C, False, "weight", ep))


@pytest.mark.parametrize("directed", [False, True])
def test_order_independence(directed):
    rng = random.Random(1)
    for G, C in _random_graphs(directed, seed=11):
        ref = nx.group_betweenness_centrality(G, C)
        for _ in range(5):
            perm = C[:]
            rng.shuffle(perm)
            assert nx.group_betweenness_centrality(G, perm) == pytest.approx(ref)
        assert nx.group_betweenness_centrality(G, set(C)) == pytest.approx(ref)


def test_list_of_groups():
    G = nx.karate_club_graph()
    groups = [[0, 33], [33, 0], {1, 2, 3}, [32]]
    res = nx.group_betweenness_centrality(G, groups, normalized=False)
    assert isinstance(res, list) and len(res) == 4
    assert res[0] == pytest.approx(res[1])
    for r, g in zip(res, groups):
        assert r == pytest.approx(brute_gbc(G, g, False))


def test_node_not_in_graph():
    with pytest.raises(nx.NodeNotFound):
        nx.group_betweenness_centrality(nx.path_graph(5), [4, 7, 8])
