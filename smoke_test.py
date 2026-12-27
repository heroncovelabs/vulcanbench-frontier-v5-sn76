import importlib, os, sys

def _load_nx(task):
    tdir = os.path.abspath(os.path.join(os.path.dirname(__file__), "tasks", task))
    for k in list(sys.modules):
        if k == "networkx" or k.startswith("networkx."):
            del sys.modules[k]
    sys.path.insert(0, tdir)
    try:
        return importlib.import_module("networkx")
    finally:
        if tdir in sys.path:
            sys.path.remove(tdir)

def test_smoke_nx_connectivity():
    nx = _load_nx("nx-digraph-node-connectivity")
    G = nx.complete_graph(4)
    assert nx.node_connectivity(G) == 3

def test_smoke_nx_group_betweenness():
    nx = _load_nx("nx-group-betweenness-epic")
    G = nx.path_graph(5)
    val = nx.group_betweenness_centrality(G, [1, 2])
    assert abs(val - (2.0 / 3.0)) < 1e-9
