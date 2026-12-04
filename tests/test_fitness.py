import numpy as np
import pytest

from src.fitness import FORMULAS, compile_expression, landscape


def test_benchmarks():
    np.testing.assert_allclose(compile_expression(FORMULAS["Sphere"])([0, 3], [0, 4]), [0, 25])
    np.testing.assert_allclose(compile_expression(FORMULAS["Rastrigin"])([0, .5], [0, 0]), [0, 20.25])


@pytest.mark.parametrize("expr, expected", [
    ("x**2 + 2*y**2", 22), ("(x-2)**2+(y+1)**2", 16), ("x**4+y**4-2*x*y", 85),
    ("sin(pi/2)+cos(0)+exp(0)+log(1)+sqrt(4)+abs(-3)", 8), ("-1", -1)])
def test_custom(expr, expected):
    assert compile_expression(expr)(2, 3) == pytest.approx(expected)


@pytest.mark.parametrize("expr", ["__import__('os')", "x.real", "x[0]", "lambda: x", "2**",
                                  "z", "sum(x)", "sin(x,y)", "[x for x in y]", "True", "x^2"])
def test_rejections(expr):
    with pytest.raises(ValueError):
        compile_expression(expr)


@pytest.mark.parametrize("expr,bounds", [("x", ((2, 1), (0, 1))), ("x", ((0, 0), (0, 1))),
                                        ("sqrt(x)", ((-1, 1), (-1, 1))),
                                        ("exp(x)", ((900, 901), (0, 1))),
                                        ("1/x", ((-1, 1), (0, 1)))])
def test_invalid_landscape(expr, bounds):
    with pytest.raises(ValueError):
        landscape(compile_expression(expr), bounds)



def test_singularity_between_grid_points():
    from src.simulation import Config, simulate
    with pytest.raises(ValueError, match="throughout"):
        simulate(Config(function="Custom", expression="1/(x-0.1234567)"))
