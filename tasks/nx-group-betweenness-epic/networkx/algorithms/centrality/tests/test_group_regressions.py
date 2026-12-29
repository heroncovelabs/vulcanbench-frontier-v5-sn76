"""Regression tests for group_betweenness_centrality edge cases.

The covered families are directed graphs that are not strongly connected,
undirected graphs, disconnected graphs whose zero-path pairs must contribute
nothing, ``endpoints=True`` normalization, and invariance under the order of
the group nodes.
"""

import itertools

import pytest

import networkx as nx


def _brute_force_gbc(G, group, normalized=True, endpoints=False):
    """Group betweenness straight from the shortest-path definition."""
    group = set(group)
    total = 0
    for s, t in itertools.permutations(G, 2):
        if not endpoints and (s in group or t in group):
            continue
        if not nx.has_path(G, s, t):
            continue
        paths = list(nx.all_shortest_paths(G, s, t))
        through = sum(1 for path in paths if group.intersection(path))
        total += through / len(paths)
    n, c = len(G), len(group)
    if normalized:
        pairs = n * (n - 1) if endpoints else (n - c) * (n - c - 1)
        return total / pairs
    if not G.is_directed():
        return total / 2
    return total


DIRECTED_NON_STRONG = [
    nx.DiGraph([(0, 1), (1, 2), (2, 3)]),
    nx.DiGraph([(0, 2), (1, 2), (2, 3), (2, 4)]),
    nx.DiGraph([(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (5, 4)]),
]

UNDIRECTED = [
    nx.path_graph(5),
    nx.cycle_graph(6),
    nx.grid_2d_graph(3, 3),
]


class TestDirectedNonStrong:
    def test_path_values(self):
        G = nx.DiGraph([(0, 1), (1, 2), (2, 3)])
        assert nx.group_betweenness_centrality(G, [1], normalized=False) == 2
        assert nx.group_betweenness_centrality(G, [1, 2], normalized=False) == 1
        assert nx.group_betweenness_centrality(G, [1, 2]) == pytest.approx(0.5)

    def test_hub_values(self):
        G = nx.DiGraph([(0, 2), (1, 2), (2, 3), (2, 4)])
        assert nx.group_betweenness_centrality(G, [2], normalized=False) == 4
        assert nx.group_betweenness_centrality(G, [2]) == pytest.approx(1 / 3)

    @pytest.mark.parametrize("G", DIRECTED_NON_STRONG)
    @pytest.mark.parametrize("normalized", [True, False])
    @pytest.mark.parametrize("endpoints", [True, False])
    def test_matches_definition(self, G, normalized, endpoints):
        for group in itertools.combinations(G, 2):
            result = nx.group_betweenness_centrality(
                G, group, normalized=normalized, endpoints=endpoints
            )
            expected = _brute_force_gbc(G, group, normalized, endpoints)
            assert result == pytest.approx(expected)


class TestUndirected:
    @pytest.mark.parametrize("G", UNDIRECTED)
    @pytest.mark.parametrize("normalized", [True, False])
    @pytest.mark.parametrize("endpoints", [True, False])
    def test_matches_definition(self, G, normalized, endpoints):
        for group in itertools.combinations(G, 2):
            result = nx.group_betweenness_centrality(
                G, group, normalized=normalized, endpoints=endpoints
            )
            expected = _brute_force_gbc(G, group, normalized, endpoints)
            assert result == pytest.approx(expected)


class TestDisconnected:
    def test_cross_component_pairs_contribute_zero(self):
        G = nx.union(nx.path_graph(3), nx.path_graph([3, 4, 5]))
        assert nx.group_betweenness_centrality(G, [1], normalized=False) == 1
        assert nx.group_betweenness_centrality(G, [1]) == pytest.approx(0.1)
        assert nx.group_betweenness_centrality(G, [1, 4], normalized=False) == 2
        assert nx.group_betweenness_centrality(G, [1, 4]) == pytest.approx(1 / 3)

    def test_isolated_nodes(self):
        G = nx.path_graph(3)
        G.add_nodes_from([3, 4])
        assert nx.group_betweenness_centrality(G, [1], normalized=False) == 1
        assert nx.group_betweenness_centrality(G, [3], normalized=False) == 0
        assert nx.group_betweenness_centrality(G, [3, 4]) == 0

    def test_directed_disconnected(self):
        G = nx.DiGraph([(0, 1), (1, 2), (3, 4), (4, 5)])
        assert nx.group_betweenness_centrality(G, [1, 4], normalized=False) == 2
        assert nx.group_betweenness_centrality(G, [1, 4]) == pytest.approx(1 / 6)


class TestEndpointsNormalization:
    def test_undirected_scales_by_unordered_pairs(self):
        G = nx.path_graph(5)
        raw = nx.group_betweenness_centrality(
            G, [2], normalized=False, endpoints=True
        )
        assert raw == 8
        norm = nx.group_betweenness_centrality(G, [2], endpoints=True)
        assert norm == pytest.approx(raw / (5 * 4 / 2))

    def test_directed_scales_by_ordered_pairs(self):
        G = nx.path_graph(5, create_using=nx.DiGraph)
        raw = nx.group_betweenness_centrality(
            G, [2], normalized=False, endpoints=True
        )
        assert raw == 8
        norm = nx.group_betweenness_centrality(G, [2], endpoints=True)
        assert norm == pytest.approx(raw / (5 * 4))

    def test_group_spanning_all_pairs_is_one(self):
        G = nx.star_graph(4)
        assert nx.group_betweenness_centrality(G, [0], endpoints=True) == 1


class TestOrderInvariance:
    @pytest.mark.parametrize("G", DIRECTED_NON_STRONG + UNDIRECTED)
    @pytest.mark.parametrize("endpoints", [True, False])
    def test_permutations_agree(self, G, endpoints):
        # groups may hold at most n - 2 nodes
        for group in itertools.combinations(G, min(3, len(G) - 2)):
            expected = _brute_force_gbc(G, group, endpoints=endpoints)
            for perm in itertools.permutations(group):
                result = nx.group_betweenness_centrality(
                    G, list(perm), endpoints=endpoints
                )
                assert result == pytest.approx(expected)

    def test_weighted_permutations_agree(self):
        G = nx.Graph()
        G.add_weighted_edges_from(
            [(0, 1, 1), (1, 2, 1), (0, 3, 2), (3, 2, 1), (2, 4, 3), (1, 4, 4)]
        )
        results = [
            nx.group_betweenness_centrality(G, list(perm), weight="weight")
            for perm in itertools.permutations([1, 3, 4])
        ]
        assert results == pytest.approx([results[0]] * len(results))

    def test_list_of_groups_matches_single_groups(self):
        G = nx.cycle_graph(6)
        groups = [[0, 3], [3, 0], [1, 2, 4], [4, 2, 1]]
        results = nx.group_betweenness_centrality(G, groups)
        assert results == pytest.approx(
            [nx.group_betweenness_centrality(G, g) for g in groups]
        )
        assert results[0] == pytest.approx(results[1])
        assert results[2] == pytest.approx(results[3])
