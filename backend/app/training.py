"""Train micrograd's MLP on a 2D two-class dataset."""
import math
import random
from micrograd.nn import MLP

GRID = 20


def dataset(kind, n=60):
    rng, points = random.Random(7), []
    for i in range(n):
        label = 1 if i % 2 else -1
        a = rng.uniform(0, math.pi)
        if kind == 'circles':
            a, r = a * 2, 0.5 if label == 1 else 1.3
            x, y = r * math.cos(a), r * math.sin(a)
        elif label == 1:  # moons
            x, y = math.cos(a) - 0.5, math.sin(a) - 0.25
        else:
            x, y = 0.5 - math.cos(a), 0.25 - math.sin(a)
        points.append((x + rng.gauss(0, 0.08), y + rng.gauss(0, 0.08), label))
    return points


def score(s, x, y):
    out = s['model']([x, y, x * x, y * y][:s['nin']])
    return out if s['nout'] == 1 else out[0] - out[1]


def loss_of(s):
    """Mean max-margin (hinge) loss, as in micrograd's demo notebook."""
    terms = [(1 + -t * score(s, x, y)).relu() for x, y, t in s['points']]
    return sum(terms) * (1.0 / len(terms))


def snapshot(s):
    lo, hi = -1.8, 1.8
    at = lambda i: lo + (hi - lo) * (i + 0.5) / GRID
    points = [{'x': x, 'y': y, 'target': t, 'score': score(s, x, y).data} for x, y, t in s['points']]
    return {
        'params': [p.data for p in s['model'].parameters()], 'iteration': s['iteration'], 'loss': loss_of(s).data,
        'accuracy': sum((p['score'] > 0) == (p['target'] > 0) for p in points) / len(points),
        'points': points,
        'grid': [score(s, at(i), at(j)).data for j in range(GRID) for i in range(GRID)],
        'layers': [[{'w': [w.data for w in n.w], 'b': n.b.data,
                     'dw': [s['delta'].get(w, 0) for w in n.w], 'db': s['delta'].get(n.b, 0)}
                    for n in layer.neurons] for layer in s['model'].layers],
    }


def create(nin, hidden, nout, kind, seed=1, params=None, iteration=0):
    """Stateless: the browser sends the weights back with each request."""
    random.seed(seed)
    s = {'model': MLP(nin, [*hidden, nout]), 'nin': nin,
         'nout': nout, 'points': dataset(kind), 'iteration': iteration, 'delta': {}}
    if params is not None:
        weights = s['model'].parameters()
        if len(params) != len(weights):
            raise ValueError('Weights do not match the network. Press Reset.')
        for p, value in zip(weights, params):
            p.data = value
    return s


def train(s, steps, lr):
    for _ in range(steps):
        loss = loss_of(s)
        s['model'].zero_grad()
        loss.backward()
        for p in s['model'].parameters():
            s['delta'][p] = -lr * p.grad
            p.data += s['delta'][p]
            if not math.isfinite(p.data):
                raise ValueError('Training diverged. Lower the learning rate and reset.')
        s['iteration'] += 1
