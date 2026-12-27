import os, sys

# Allow pytest on any task directory to import its task-local networkx cleanly
def pytest_configure(config):
    args = [str(a) for a in (config.args or [])]
    for task in ("nx-digraph-node-connectivity", "nx-group-betweenness-epic"):
        if any(task in a for a in args):
            tdir = os.path.abspath(os.path.join(os.path.dirname(__file__), "tasks", task))
            if tdir not in sys.path:
                sys.path.insert(0, tdir)
            break
