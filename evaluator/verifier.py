"""SymPy-backed verification for extracted arithmetic and algebra claims."""
import re
from typing import Iterable


_ALLOWED_SYMBOLS = {
    "x", "y", "a", "b", "c", "d", "n", "k", "m1", "m2", "x1", "x2", "y1", "y2",
    "an", "Sn", "D", "pi", "sqrt",
}
_SAFE_CHARS = re.compile(r"^[A-Za-z0-9_+*/^().,\-\s]+$")


def _parse_math(expression: str):
    import sympy as sp
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        standard_transformations,
    )

    value = expression.strip()
    if not value or len(value) > 200 or not _SAFE_CHARS.fullmatch(value):
        raise ValueError("Expression contains unsupported syntax")
    identifiers = set(re.findall(r"[A-Za-z][A-Za-z0-9_]*", value))
    if identifiers - _ALLOWED_SYMBOLS:
        raise ValueError("Expression contains unsupported symbols")
    local_dict = {name: sp.Symbol(name) for name in identifiers if name not in {"pi", "sqrt"}}
    local_dict["pi"] = sp.pi
    local_dict["sqrt"] = sp.sqrt
    transforms = standard_transformations + (implicit_multiplication_application, convert_xor)
    return parse_expr(value, local_dict=local_dict, transformations=transforms, evaluate=True)


def verify_expressions(lhs_expr: str | None, rhs_expr: str | None) -> int:
    """Return 1 if equivalent, 0 if demonstrably different, or -1 if unknown."""
    if not lhs_expr or not rhs_expr:
        return -1
    try:
        import sympy as sp

        lhs = _parse_math(lhs_expr)
        rhs = _parse_math(rhs_expr)
        difference = sp.simplify(lhs - rhs)
        if difference == 0 or difference.is_zero is True:
            return 1
        # A conditional equation f(x) = 0 with free variables is not a failed identity.
        if (lhs == 0 and rhs.free_symbols) or (rhs == 0 and lhs.free_symbols):
            return -1
        if difference.is_zero is False:
            return 0
        # Numeric probes can establish a counterexample, never prove equivalence.
        symbols = sorted(difference.free_symbols, key=str)
        for values in ((2, 3, 5), (-3, 1, 4), (5, -2, 7)):
            substitutions = {symbol: values[index % len(values)] for index, symbol in enumerate(symbols)}
            if sp.simplify(difference.subs(substitutions)) != 0:
                return 0
        return -1
    except Exception:
        return -1


def verify_step(
    prompt: str,
    concept_id: int,
    lhs_expr: str | None = None,
    rhs_expr: str | None = None,
    gold_steps: Iterable[str] | None = None,
) -> int:
    """Verify an extracted claim, optionally against a known item's gold step.

    Plain prompt text alone is not enough to mark a student's step wrong; absent
    extracted expressions therefore return -1.
    """
    del prompt, concept_id, gold_steps  # Gold matching is selected by the caller.
    return verify_expressions(lhs_expr, rhs_expr)
