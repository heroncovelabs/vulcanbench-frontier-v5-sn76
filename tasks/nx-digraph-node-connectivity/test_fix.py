"""Regression tests for node connectivity and node cuts on directed graphs,
graphs with self-loops and graphs with parallel edges.

The task-local networkx package is loaded explicitly so that these tests
exercise the code in this directory regardless of other installations.
"""

import itertools
import os
import random
import sys

import pytest

_TASK_DIR = os.path.dirname(os.path.abspath(__file__))
if _TASK_DIR not in sys.path:
    sys.path.insert(0, _TASK_DIR)
_nx_file = getattr(sys.modules.get("networkx"), "__file__", None) or ""
if not os.path.abspath(_nx_file).startswith(_TASK_DIR + os.sep):
    for _k in list(sys.modules):
        if _k == "networkx" or _k.startswith("networkx."):
            del sys.modules[_k]

import networkx as nx  # noqa: E402
from networkx.algorithms.connectivity import (  # noqa: E402
    local_node_connectivity,
    minimum_st_node_cut,
    minimum_node_cut,
)
from networkx.algorithms.flow import (  # noqa: E402
    edmonds_karp,
    preflow_push,
    shortest_augmenting_path,
)

FLOW_FUNCS = [edmonds_karp, shortest_augmenting_path, preflow_push]


# ---------------------------------------------------------------------------
# Reference helpers (brute force, stdlib only)
# ---------------------------------------------------------------------------


def _reachable(G, source, removed):
    seen = {source}
    stack = [source]
    while stack:
        u = stack.pop()
        nbrs = G.successors(u) if G.is_directed() else G.neighbors(u)
        for v in nbrs:
            if v not in removed and v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


def _is_global_cut(G, removed):
    """True if removing `removed` disconnects G (or leaves it trivial)."""
    rest = [v for v in G if v not in removed]
    if len(rest) <= 1:
        return True
    if G.is_directed():
        return any(len(_reachable(G, v, removed)) < len(rest) for v in rest)
    return len(_reachable(G, rest[0], removed)) < len(rest)


def _brute_kappa(G):
    nodes = list(G)
    for k in range(len(nodes)):
        for S in itertools.combinations(nodes, k):
            if _is_global_cut(G, set(S)):
                return k
    return len(nodes) - 1


def _brute_st(G, s, t):
    """Minimum number of nodes (other than s, t) separating s from t, or
    None if s -> t is an arc (no node cut exists)."""
    if G.has_edge(s, t):
        return None
    others = [v for v in G if v not in (s, t)]
    for k in range(len(others) + 1):
        for S in itertools.combinations(others, k):
            if t not in _reachable(G, s, set(S)):
                return k
    raise AssertionError("unreachable")


def _assert_valid_st_cut(G, s, t, cut):
    assert s not in cut and t not in cut
    assert t not in _reachable(G, s, set(cut))


def _assert_valid_global_cut(G, cut):
    assert _is_global_cut(G, set(cut))


# ---------------------------------------------------------------------------
# Examples from the bug report
# ---------------------------------------------------------------------------


def test_directed_triangle_minimum_node_cut_is_a_real_cut():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    cut = minimum_node_cut(G)
    _assert_valid_global_cut(G, cut)
    assert len(cut) == 1


def test_directed_triangle_node_connectivity_is_one():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0)])
    assert nx.node_connectivity(G) == 1


def test_weakly_but_not_strongly_connected_digraph_has_connectivity_zero():
    G = nx.DiGraph([(0, 3), (1, 2), (2, 1), (3, 0), (3, 1), (3, 2)])
    assert nx.is_weakly_connected(G)
    assert not nx.is_strongly_connected(G)
    assert nx.node_connectivity(G) == 0


def test_weakly_but_not_strongly_connected_digraph_has_empty_minimum_cut():
    G = nx.DiGraph([(0, 3), (1, 2), (2, 1), (3, 0), (3, 1), (3, 2)])
    assert minimum_node_cut(G) == set()


def test_complete_graph_with_self_loops_has_connectivity_of_complete_graph():
    G = nx.complete_graph(5)
    G.add_edges_from((u, u) for u in G)
    assert nx.node_connectivity(G) == 4


def test_complete_graph_with_self_loops_minimum_cut_has_size_four():
    G = nx.complete_graph(5)
    G.add_edges_from((u, u) for u in G)
    cut = minimum_node_cut(G)
    assert len(cut) == 4


# ---------------------------------------------------------------------------
# Directed graphs: both orderings of a node pair must be considered
# ---------------------------------------------------------------------------


def test_directed_connectivity_uses_both_orderings_of_pair():
    # Only the ordering (w, v) of the separating pair is missed by a
    # one-directional search; node connectivity is 1 (remove node 0).
    G = nx.DiGraph(
        [(0, 1), (0, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 4), (4, 0)]
    )
    assert nx.node_connectivity(G) == _brute_kappa(G) == 1


def test_directed_minimum_node_cut_uses_both_orderings_of_pair():
    G = nx.DiGraph(
        [(0, 1), (0, 2), (1, 3), (2, 0), (2, 1), (3, 0), (3, 4), (4, 0)]
    )
    cut = minimum_node_cut(G)
    _assert_valid_global_cut(G, cut)
    assert len(cut) == 1


def test_directed_cycle_of_length_four_connectivity_one():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 0)])
    assert nx.node_connectivity(G) == 1
    assert len(minimum_node_cut(G)) == 1


def test_directed_bidirected_cycle_connectivity_two():
    G = nx.DiGraph()
    for u in range(5):
        G.add_edge(u, (u + 1) % 5)
        G.add_edge((u + 1) % 5, u)
    assert nx.node_connectivity(G) == 2
    cut = minimum_node_cut(G)
    _assert_valid_global_cut(G, cut)
    assert len(cut) == 2


def test_complete_digraph_connectivity_is_n_minus_one():
    G = nx.complete_graph(4, create_using=nx.DiGraph)
    assert nx.node_connectivity(G) == 3


def test_complete_digraph_minimum_cut_has_n_minus_one_nodes():
    G = nx.complete_graph(4, create_using=nx.DiGraph)
    assert len(minimum_node_cut(G)) == 3


def test_directed_node_connectivity_with_flow_functions():
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)])
    expected = _brute_kappa(G)
    for flow_func in FLOW_FUNCS:
        assert nx.node_connectivity(G, flow_func=flow_func) == expected


def test_directed_local_connectivity_for_non_adjacent_ordered_pair():
    # 0 -> 2 is not an arc, and the only path 0 -> 1 -> 2 passes through 1.
    G = nx.DiGraph([(0, 1), (1, 2), (2, 0), (2, 1)])
    assert nx.node_connectivity(G, 0, 2) == 1 == _brute_st(G, 0, 2)


# ---------------------------------------------------------------------------
# minimum_st_node_cut
# ---------------------------------------------------------------------------


def test_st_cut_ignores_reverse_arc_in_digraph():
    # Only t -> s is an arc: the cut separating s -> t is {u}.
    G = nx.DiGraph([("s", "u"), ("u", "t"), ("t", "s")])
    cut = minimum_st_node_cut(G, "s", "t")
    assert cut == {"u"}
    _assert_valid_st_cut(G, "s", "t", cut)


def test_st_cut_direct_arc_from_source_to_target_gives_empty_set():
    G = nx.DiGraph([("s", "t"), ("s", "u"), ("u", "t")])
    assert minimum_st_node_cut(G, "s", "t") == set()


def test_st_cut_undirected_adjacent_pair_gives_empty_set():
    G = nx.path_graph(3)
    assert minimum_st_node_cut(G, 0, 1) == set()


def test_st_cut_is_valid_and_minimum_on_digraph_with_flow_functions():
    G = nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (1, 4), (4, 3), (3, 0)])
    expected = _brute_st(G, 0, 3)
    for flow_func in FLOW_FUNCS:
        cut = minimum_st_node_cut(G, 0, 3, flow_func=flow_func)
        _assert_valid_st_cut(G, 0, 3, cut)
        assert len(cut) == expected


def test_st_cut_with_self_loop_is_valid_and_minimum():
    G = nx.Graph([(0, 1), (1, 2), (2, 3), (1, 1), (0, 2)])
    cut = minimum_st_node_cut(G, 0, 3)
    _assert_valid_st_cut(G, 0, 3, cut)
    assert len(cut) == _brute_st(G, 0, 3)


def test_st_cut_with_parallel_edges_is_valid_and_minimum():
    G = nx.MultiGraph([(0, 1), (0, 1), (1, 2), (1, 2), (2, 3), (0, 3)])
    cut = minimum_st_node_cut(G, 0, 2)
    _assert_valid_st_cut(G, 0, 2, cut)
    assert len(cut) == _brute_st(nx.Graph(G), 0, 2)


def test_st_cut_source_equals_target_raises():
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError):
        minimum_st_node_cut(G, 1, 1)


def test_st_cut_missing_node_raises_networkx_error():
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError):
        minimum_st_node_cut(G, 0, 9)
    with pytest.raises(nx.NetworkXError):
        minimum_st_node_cut(G, 9, 0)


def test_local_connectivity_source_equals_target_raises():
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError):
        local_node_connectivity(G, 1, 1)
    with pytest.raises(nx.NetworkXError):
        nx.node_connectivity(G, 1, 1)


def test_local_connectivity_missing_node_raises_networkx_error():
    G = nx.path_graph(3)
    with pytest.raises(nx.NetworkXError):
        local_node_connectivity(G, 0, 9)


# ---------------------------------------------------------------------------
# Self-loops and parallel edges never change node connectivity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "make",
    [
        lambda: nx.cycle_graph(5),
        lambda: nx.complete_graph(4),
        lambda: nx.petersen_graph(),
        lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)]),
    ],
)
def test_self_loops_do_not_change_connectivity(make):
    G = make()
    expected = nx.node_connectivity(G)
    H = G.copy()
    H.add_edges_from((u, u) for u in list(G))
    assert nx.node_connectivity(H) == expected
    if expected:
        assert len(minimum_node_cut(H)) == expected


@pytest.mark.parametrize(
    "make",
    [
        lambda: nx.cycle_graph(5),
        lambda: nx.complete_graph(4),
        lambda: nx.DiGraph([(0, 1), (1, 2), (2, 0), (0, 2)]),
    ],
)
def test_parallel_edges_do_not_change_connectivity(make):
    G = make()
    expected = nx.node_connectivity(G)
    if G.is_directed():
        H = nx.MultiDiGraph(G)
    else:
        H = nx.MultiGraph(G)
    for u, v in list(G.edges()):
        H.add_edge(u, v)
        H.add_edge(u, v)
    assert nx.node_connectivity(H) == expected
    assert len(minimum_node_cut(H)) == expected


def test_self_loop_on_minimum_degree_node_is_not_in_cut():
    G = nx.path_graph(4)
    G.add_edge(0, 0)
    cut = minimum_node_cut(G)
    assert 0 not in cut
    _assert_valid_global_cut(G, cut)
    assert len(cut) == 1


def test_single_node_with_self_loop_has_connectivity_zero():
    G = nx.Graph([(0, 0)])
    assert nx.node_connectivity(G) == 0
    assert minimum_node_cut(G) == set()


def test_single_node_digraph_with_self_loop_has_connectivity_zero():
    G = nx.DiGraph([(0, 0)])
    assert nx.node_connectivity(G) == 0
    assert minimum_node_cut(G) == set()


def test_multigraph_two_nodes_connectivity_one():
    G = nx.MultiGraph([(0, 1), (0, 1), (1, 1)])
    assert nx.node_connectivity(G) == 1


def test_directed_two_node_bidirectional_connectivity_one():
    G = nx.DiGraph([(0, 1), (1, 0), (0, 0)])
    assert nx.node_connectivity(G) == 1


def test_directed_one_way_pair_has_connectivity_zero():
    G = nx.DiGraph([(0, 1)])
    assert nx.node_connectivity(G) == 0
    assert minimum_node_cut(G) == set()


# ---------------------------------------------------------------------------
# Existing behaviour that must be preserved
# ---------------------------------------------------------------------------


def test_undirected_disconnected_minimum_node_cut_still_raises():
    G = nx.Graph([(0, 1), (2, 3)])
    with pytest.raises(nx.NetworkXError):
        minimum_node_cut(G)


def test_directed_weakly_disconnected_minimum_node_cut_still_raises():
    G = nx.DiGraph([(0, 1), (2, 3)])
    with pytest.raises(nx.NetworkXError):
        minimum_node_cut(G)


def test_undirected_disconnected_node_connectivity_is_zero():
    G = nx.Graph([(0, 1), (2, 3)])
    assert nx.node_connectivity(G) == 0


def test_global_minimum_node_cut_rejects_single_endpoint():
    G = nx.path_graph(4)
    with pytest.raises(nx.NetworkXError):
        minimum_node_cut(G, 0)


def test_undirected_path_and_cycle_connectivity():
    assert nx.node_connectivity(nx.path_graph(4)) == 1
    assert nx.node_connectivity(nx.cycle_graph(6)) == 2
    assert nx.node_connectivity(nx.complete_graph(5)) == 4


def test_undirected_global_minimum_cut_is_valid_and_minimum():
    G = nx.petersen_graph()
    cut = minimum_node_cut(G)
    _assert_valid_global_cut(G, cut)
    assert len(cut) == 3


# ---------------------------------------------------------------------------
# Randomised agreement with brute force (fixed seeds)
# ---------------------------------------------------------------------------


def _random_graph(rng, kind, n):
    cls = {
        "di": nx.DiGraph,
        "un": nx.Graph,
        "dimulti": nx.MultiDiGraph,
        "unmulti": nx.MultiGraph,
    }[kind]
    G = cls()
    G.add_nodes_from(range(n))
    p = rng.uniform(0.2, 0.7)
    for a in range(n):
        for b in range(n):
            if rng.random() < p:
                G.add_edge(a, b)
                if rng.random() < 0.15:
                    G.add_edge(a, b)
    return G


@pytest.mark.parametrize("kind", ["di", "un", "dimulti", "unmulti"])
def test_random_graphs_match_brute_force(kind):
    rng = random.Random(12345)
    for _ in range(40):
        n = rng.randint(2, 6)
        G = _random_graph(rng, kind, n)
        expected = _brute_kappa(G)
        assert nx.node_connectivity(G) == expected, list(G.edges())
        if G.is_directed():
            connected = nx.is_weakly_connected(G)
        else:
            connected = nx.is_connected(G)
        if connected:
            cut = minimum_node_cut(G)
            _assert_valid_global_cut(G, cut)
            assert len(cut) == expected, list(G.edges())


@pytest.mark.parametrize("kind", ["di", "un", "dimulti", "unmulti"])
def test_random_graphs_st_cuts_match_brute_force(kind):
    rng = random.Random(777)
    for _ in range(25):
        n = rng.randint(3, 6)
        G = _random_graph(rng, kind, n)
        for s, t in itertools.permutations(G, 2):
            expected = _brute_st(G, s, t)
            if expected is None:
                continue
            for flow_func in FLOW_FUNCS:
                cut = minimum_st_node_cut(G, s, t, flow_func=flow_func)
                _assert_valid_st_cut(G, s, t, cut)
                assert len(cut) == expected, (list(G.edges()), s, t)
