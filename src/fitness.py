"""Restricted, vectorized arithmetic shared by the solvers and both landscapes."""
import ast
from collections.abc import Callable
from math import isfinite

import numpy as np

FORMULAS = {
    "Sphere": "x**2 + y**2",
    "Rastrigin": "20 + x**2 - 10*cos(2*pi*x) + y**2 - 10*cos(2*pi*y)",
}
FUNCTIONS = {name: getattr(np, name) for name in ("sin", "cos", "exp", "log", "sqrt", "abs")}
BINARY = {ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply,
          ast.Div: np.divide, ast.Pow: np.power}
Objective = Callable[[np.ndarray, np.ndarray], np.ndarray]


def compile_expression(expression: str) -> Objective:
    if len(expression) > 320:
        raise ValueError("Please use at most 320 characters.")
    try:
        root = ast.parse(expression.strip(), mode="eval")
    except (SyntaxError, ValueError) as error:
        raise ValueError("Check the expression syntax. Use ** for powers.") from error
    if sum(1 for _ in ast.walk(root)) > 128:
        raise ValueError("The expression is too complex.")

    def build(node):
        if isinstance(node, ast.Name):
            if node.id == "x":
                return lambda x, y: x
            if node.id == "y":
                return lambda x, y: y
            if node.id == "pi":
                return lambda x, y: np.pi
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
            if isfinite(value):
                return lambda x, y: value
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            op, left, right = BINARY[type(node.op)], build(node.left), build(node.right)
            return lambda x, y: op(left(x, y), right(x, y))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            fn = build(node.operand)
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return lambda x, y: sign * fn(x, y)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords):
            fn, arg = FUNCTIONS[node.func.id], build(node.args[0])
            return lambda x, y: fn(arg(x, y))
        raise ValueError("Use x, y, pi, arithmetic or the listed one-argument functions.")

    evaluate = build(root.body)

    def objective(x, y):
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            try:
                values = np.broadcast_to(evaluate(x, y), x.shape)
            except FloatingPointError as error:
                raise ValueError("The expression is undefined or overflows inside these bounds.") from error
        if not np.isfinite(values).all() or np.any(np.abs(values) > 1e140):
            raise ValueError("Fitness must be finite and within ±1e140 for numerical analysis.")
        return values
    return objective


def landscape(objective: Objective, bounds: tuple, resolution: int = 101) -> tuple:
    limits = np.asarray(bounds, dtype=float)
    if (limits.shape != (2, 2) or not np.isfinite(limits).all()
            or np.max(np.abs(limits)) > 1e6 or np.any(limits[:, 0] >= limits[:, 1])):
        raise ValueError("Each minimum must be below its maximum, within ±1,000,000.")
    x, y = (np.linspace(lo, hi, resolution) for lo, hi in limits)
    xx, yy = np.meshgrid(x, y)
    return x, y, objective(xx, yy)

