import math
import random
import pytest
from fastapi.testclient import TestClient
from micrograd.nn import MLP
from app import graph, trace
from app.main import app
from app.parser import build, ExpressionError


def run(expr, **values):
    root, names = build(expr, values)
    g, order, ids = graph.extract(root, names)
    steps = trace.backward(root, order, ids)
    return root, names, order, ids, steps


@pytest.mark.parametrize('expr', [
    'a+b', 'a*b', 'a-b', 'a/b', 'a**3', '-a', 'relu(a*b)', 'relu(a-b)',
    'tanh(a*b+a)', 'a*a+a', 'a+a', '(a*b)+a/b-tanh(b)**2'])
def test_gradients(expr):
    values = {'a': 0.7, 'b': -1.3}
    root, names, order, ids, steps = run(expr, **values)
    for name, v in names.items():
        h = 1e-6
        hi = build(expr, {**values, name: values[name] + h})[0].data
        lo = build(expr, {**values, name: values[name] - h})[0].data
        assert v.grad == pytest.approx((hi - lo) / (2 * h), abs=1e-5)
    for s in steps:  # displayed chain rule matches micrograd
        for u in s['updates']:
            assert u['contribution'] == pytest.approx(u['local'] * u['incoming'])
    traced = {k: v.grad for k, v in names.items()}
    fresh, fresh_names = build(expr, values)
    fresh.backward()
    assert traced == pytest.approx({k: v.grad for k, v in fresh_names.items()})


def test_graph_and_forward():
    root, names, order, ids, _ = run('a*b+c', a=2, b=3, c=4)
    g = graph.extract(root, names)[0]
    assert g.number_of_nodes() == 5 and g.number_of_edges() == 4
    assert [s['result'] for s in trace.forward(order, ids)] == [6, 10]


@pytest.mark.parametrize('expr,values', [
    ('a/b', {'a': 1, 'b': 0}), ('a**0.5', {'a': -1}), ('a**0.5', {'a': 0}),
    ('__import__("os")', {}), ('a+', {'a': 1}), ('z', {})])
def test_invalid_is_400(expr, values):
    r = TestClient(app).post('/api/graph',
                             json={'expression': expr, 'variables': values})
    assert r.status_code == 400


def test_api():
    r = TestClient(app).post('/api/graph', json={
        'expression': 'a*b+c', 'variables': {'a': 2, 'b': 3, 'c': 4}})
    assert r.status_code == 200
    grads = {n['label']: n['grad'] for n in r.json()['graph']['nodes']}
    assert (grads['a'], grads['b'], grads['c']) == (3, 2, 1)


def test_mlp_training_reduces_loss():
    random.seed(1)
    model = MLP(2, [4, 1])
    data = [([0, 0], -1), ([0, 1], 1), ([1, 0], 1), ([1, 1], 1)]
    losses = []
    for _ in range(40):
        loss = sum((model(x) - y) ** 2 for x, y in data)
        model.zero_grad()
        loss.backward()
        for p in model.parameters():
            p.data -= 0.02 * p.grad
        losses.append(loss.data)
    assert losses[-1] < losses[0] / 2
