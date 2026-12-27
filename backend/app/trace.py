"""Forward and backward steps, using micrograd's own _backward closures."""
import math
from .graph import operands


def local_derivative(out, x):
    """d(out)/d(x), for display. x may fill both operand slots (x*x)."""
    args = operands(out)
    if out._op == '+':
        return float(sum(a is x for a in args))
    if out._op == '*':
        a, b = args if len(args) == 2 else (args[0], args[0])
        return (b.data if a is x else 0) + (a.data if b is x else 0)
    if out._op.startswith('**'):
        k = float(out._op[2:])
        return k * x.data ** (k - 1)
    if out._op == 'ReLU':
        return float(out.data > 0)
    if out._op == 'tanh':
        return 1 - out.data ** 2
    raise ValueError(f'Unknown operation {out._op}')


def forward(order, ids):
    return [{'node': ids[v], 'op': v._op,
             'inputs': [{'node': ids[c], 'data': c.data} for c in operands(v)],
             'result': v.data} for v in order if v._op]


def backward(root, order, ids):
    for v in order:  # backward() does not reset intermediate grads
        v.grad = 0
    root.grad = 1
    steps = []
    for v in reversed(order):
        if not v._op:
            continue
        children = list(dict.fromkeys(operands(v)))
        before = [c.grad for c in children]
        v._backward()
        updates = []
        for c, old in zip(children, before):
            local = local_derivative(v, c)
            if not math.isfinite(c.grad):
                raise OverflowError('Gradient is not finite')
            updates.append({'node': ids[c], 'local': local,
                            'incoming': v.grad, 'contribution': c.grad - old,
                            'total': c.grad})
        steps.append({'node': ids[v], 'op': v._op, 'updates': updates})
    return steps
