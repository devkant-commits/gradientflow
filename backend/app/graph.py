"""Extract a NetworkX graph from a micrograd output node."""
import networkx as nx


def operands(v):
    return getattr(v, 'operands', tuple(v._prev))


def extract(root, names):
    """Return (DiGraph with edges input -> result, Values in forward order, ids)."""
    g, seen, stack = nx.DiGraph(), {root}, [root]
    g.add_node(root)
    while stack:
        v = stack.pop()
        for c in operands(v):
            g.add_edge(c, v)
            if c not in seen:
                seen.add(c)
                stack.append(c)
    order = list(nx.topological_sort(g))
    ids = {v: f'n{i}' for i, v in enumerate(order)}
    return g, order, ids


def serialize(root, names, g, order, ids):
    label = {v: k for k, v in names.items()}
    nodes = []
    for v in order:
        kind = ('output' if v is root else 'op' if v._op
                else 'input' if v in label else 'constant')
        nodes.append({
            'id': ids[v], 'label': label.get(v, v._op or f'{v.data:g}'),
            'kind': kind, 'op': v._op, 'data': v.data, 'grad': v.grad,
            'parents': [ids[c] for c in operands(v)],
            'children': [ids[c] for c in g.successors(v)],
        })
    edges = [{'source': ids[a], 'target': ids[b]} for a, b in g.edges]
    return {'nodes': nodes, 'edges': edges}
