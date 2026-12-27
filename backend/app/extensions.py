"""Operations GradientFlow adds; micrograd/ stays untouched."""
import math
from micrograd.engine import Value


def tanh(x):
    out = Value(math.tanh(x.data), (x,), 'tanh')

    def _backward():
        x.grad += (1 - out.data ** 2) * out.grad
    out._backward = _backward
    return out
