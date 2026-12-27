"""Turn an expression string into a micrograd graph without eval()."""
import ast
import math
from micrograd.engine import Value
from .extensions import tanh

MAX_CHARS = 200
BINARY = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
          ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
FUNCTIONS = {'relu': Value.relu, 'tanh': tanh}


class ExpressionError(ValueError):
    pass


def _check(v):
    if isinstance(v.data, complex) or not math.isfinite(v.data):
        raise ExpressionError('A value is not a finite real number')
    return v


def _literal(node):
    """Read a numeric exponent such as 2 or -0.5."""
    sign = 1
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sign, node = -1, node.operand
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return sign * float(node.value)
    raise ExpressionError('Exponent must be a number')


def build(expression, variables):
    """Return (output, {name: Value})."""
    if len(expression) > MAX_CHARS:
        raise ExpressionError('Expression is too long')
    used = {}

    def walk(n):
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return _check(Value(float(n.value)))
        if isinstance(n, ast.Name):
            if n.id not in variables:
                raise ExpressionError(f'No value given for {n.id}')
            if n.id not in used:
                used[n.id] = _check(Value(float(variables[n.id])))
            return used[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in BINARY:
            a, b = walk(n.left), walk(n.right)
            out = BINARY[type(n.op)](a, b)
            # micrograd keeps inputs in a set, so record left-to-right order
            rest = [c for c in out._prev if c is not a]
            out.operands = (a, rest[0] if rest else a)
            return _check(out)
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow):
            return _check(walk(n.left) ** _literal(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
            return _check(-walk(n.operand))
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                and n.func.id in FUNCTIONS and len(n.args) == 1
                and not n.keywords):
            return _check(FUNCTIONS[n.func.id](walk(n.args[0])))
        raise ExpressionError('Unsupported syntax')

    try:
        out = walk(ast.parse(expression, mode='eval').body)
    except SyntaxError:
        raise ExpressionError('Expression could not be read')
    except (ZeroDivisionError, OverflowError):
        raise ExpressionError('Division by zero or number too large')
    return out, used
