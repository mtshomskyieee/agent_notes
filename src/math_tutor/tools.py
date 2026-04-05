"""SymPy-backed tools exposed to the math tutor agent."""

from __future__ import annotations

from langchain_core.tools import tool
from sympy import (
    E,
    Abs,
    cos,
    diff,
    exp,
    integrate,
    log,
    pi,
    simplify,
    sin,
    sqrt,
    symbols,
    tan,
)
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application,)

_SAFE_LOCALS: dict[str, object] = {
    "pi": pi,
    "E": E,
    "sqrt": sqrt,
    "sin": sin,
    "cos": cos,
    "tan": tan,
    "log": log,
    "exp": exp,
    "Abs": Abs,
    "integrate": integrate,
    "diff": diff,
}


def _parse_math(expression: str):
    expr = expression.strip()
    if not expr:
        raise ValueError("Empty expression")
    return parse_expr(
        expr,
        local_dict=dict(_SAFE_LOCALS),
        transformations=_TRANSFORMATIONS,
        evaluate=True,
    )


def evaluate_expression_core(expression: str) -> str:
    """Shared implementation for direct fast-path and the agent tool."""
    parsed = _parse_math(expression)
    return str(simplify(parsed))


@tool
def compute_expression(expression: str) -> str:
    """Evaluate or simplify a SymPy expression (use ** for powers, e.g. x**2+3*x+1)."""
    return evaluate_expression_core(expression)


@tool
def solve_equation(equation: str, variable: str) -> str:
    """Solve an equation for one variable, e.g. equation='2*x+3 = 7', variable='x'."""
    from sympy import Eq, solve

    name = variable.strip()
    var = symbols(name)
    local = dict(_SAFE_LOCALS)
    local[name] = var
    if "=" not in equation:
        raise ValueError("Equation must contain '='")
    left, right = equation.split("=", 1)
    l = parse_expr(
        left.strip(),
        local_dict=local,
        transformations=_TRANSFORMATIONS,
        evaluate=True,
    )
    r = parse_expr(
        right.strip(),
        local_dict=local,
        transformations=_TRANSFORMATIONS,
        evaluate=True,
    )
    sols = solve(Eq(l, r), var)
    return str(sols)


MATH_TOOLS = [compute_expression, solve_equation]
