"""Conservative interval checks for a syntax tree already accepted by fitness.py."""
import ast
import math


def enclosure(node, box):
    if isinstance(node, ast.Name):
        return {"x": box[0], "y": box[1], "pi": (math.pi, math.pi)}[node.id]
    if isinstance(node, ast.Constant):
        return (float(node.value),) * 2
    if isinstance(node, ast.UnaryOp):
        a, b = enclosure(node.operand, box)
        return (-b, -a) if isinstance(node.op, ast.USub) else (a, b)
    if isinstance(node, ast.Call):
        a, b = enclosure(node.args[0], box)
        name = node.func.id
        if name in ("sin", "cos"):
            # Include any turning points between the two sampled endpoints.
            fn = getattr(math, name)
            if b-a >= 2*math.pi or max(abs(a), abs(b)) > 1e12:
                return -1., 1.
            offset = math.pi/2 if name == "sin" else 0.
            first, last = math.ceil((a-offset)/math.pi), math.floor((b-offset)/math.pi)
            values = [fn(a), fn(b)] + [(-1.)**k for k in range(first, last+1)]
            return min(values), max(values)
        if name == "abs":
            return (0. if a <= 0 <= b else min(abs(a), abs(b))), max(abs(a), abs(b))
        fn = getattr(math, name)
        return fn(a), fn(b)
    a, b = enclosure(node.left, box)
    c, d = enclosure(node.right, box)
    if isinstance(node.op, ast.Add):
        return a+c, b+d
    if isinstance(node.op, ast.Sub):
        return a-d, b-c
    if isinstance(node.op, ast.Div):
        if c <= 0 <= d:
            raise ValueError("Possible division by zero")
        c, d = 1/d, 1/c
    if isinstance(node.op, ast.Pow):
        if a < 0 and (c != d or not float(c).is_integer()):
            raise ValueError("Possible non-real power")
        if a <= 0 <= b and c < 0:
            raise ValueError("Possible negative power of zero")
        values = [math.pow(base, exponent) for base in (a, b) for exponent in (c, d)]
        if a <= 0 <= b and d > 0:
            values.append(0.)
    else:
        values = [a*c, a*d, b*c, b*d]
    return min(values), max(values)


def validate_domain(expression: str, bounds: tuple) -> None:
    root = ast.parse(expression.strip(), mode="eval").body

    def check(box, depth):
        try:
            low, high = enclosure(root, box)
            if not (-1e140 <= low <= high <= 1e140):
                raise ValueError("Possible overflow")
            return
        except (ArithmeticError, ValueError):
            if depth == 12:
                raise ValueError("Cannot establish finite real fitness throughout these bounds. "
                                 "Narrow the domain or simplify the expression.") from None
        axis = depth % 2
        lo, hi = box[axis]
        mid = (lo+hi)/2
        for interval in ((lo, mid), (mid, hi)):
            child = list(box)
            child[axis] = interval
            check(child, depth+1)

    check(bounds, 0)

