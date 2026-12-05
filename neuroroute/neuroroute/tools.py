"""Safe calculator tool.

Arithmetic is parsed with `ast` and evaluated by a tiny whitelist interpreter -
there is no `eval`, no names, no attribute access, no function calls other
than sqrt(). Exponent sizes are capped so `9**9**9` cannot hang the server.
"""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass


class CalcError(ValueError):
    """Raised when an expression is unsafe, malformed or too large."""


def _safe_pow(a: float, b: float) -> float:
    if abs(b) > 1000:
        raise CalcError("exponent too large")
    if a != 0 and abs(b) * math.log10(abs(a)) > 100:
        raise CalcError("result too large")
    return a**b


_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: _safe_pow,
}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
MAX_LEN = 200


def safe_eval(expression: str) -> float:
    if len(expression) > MAX_LEN:
        raise CalcError("expression too long")
    try:
        tree = ast.parse(expression, mode="eval")
    except SyntaxError as exc:
        raise CalcError("not a valid expression") from exc

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            try:
                return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
            except ZeroDivisionError as exc:
                raise CalcError("division by zero") from exc
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "sqrt"
            and len(node.args) == 1
            and not node.keywords
        ):
            value = ev(node.args[0])
            if value < 0:
                raise CalcError("square root of a negative number")
            return math.sqrt(value)
        raise CalcError("unsupported expression")

    try:
        result = ev(tree)
    except RecursionError as exc:
        raise CalcError("expression too deeply nested") from exc
    if isinstance(result, float) and (math.isnan(result) or math.isinf(result)):
        raise CalcError("result is not finite")
    return result


def format_number(value: float) -> str:
    if abs(value - round(value)) < 1e-9:
        return f"{int(round(value)):,}"
    return f"{value:,.6f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class CalcResult:
    expression: str
    value: float
    formatted: str

    @property
    def answer(self) -> str:
        return f"{self.expression} = {self.formatted}"


_PREFIX = re.compile(
    r"^\s*(?:please\s+)?(?:what(?:'s|\s+is)|calculate|compute|evaluate|find|solve|how\s+much\s+is|work\s+out)\s*:?\s*",
    re.IGNORECASE,
)
_NUM = r"\d+(?:\.\d+)?"


def try_calculate(query: str) -> CalcResult | None:
    """Return a result only if the WHOLE query is plain arithmetic.

    Word problems ("A train travels 120 km in...") deliberately return None
    so they go to a language model instead of being half-parsed.
    """
    q = query.strip()
    if not q or len(q) > MAX_LEN:
        return None
    q = q.replace("₹", "").replace("$", "").replace("×", "*").replace("÷", "/").replace("−", "-")
    q = re.sub(r"(?<=\d),(?=\d{3}\b)", "", q)
    core = _PREFIX.sub("", q).strip().rstrip("?.= ").strip()
    if not core:
        return None

    expr: str | None = None
    display = core

    m = re.fullmatch(rf"({_NUM})\s*(?:%|percent)\s*of\s*({_NUM})", core, re.IGNORECASE)
    if m:
        expr = f"({m.group(1)}/100)*{m.group(2)}"
    if expr is None:
        m = re.fullmatch(rf"(?:the\s+)?square\s+root\s+of\s+({_NUM})", core, re.IGNORECASE)
        if m:
            expr = f"sqrt({m.group(1)})"
    if expr is None:
        candidate = re.sub(r"(?<=\d)\s*[xX]\s*(?=\d)", "*", core).replace("^", "**")
        if (
            re.fullmatch(r"[\d\s+\-*/().]+", candidate)
            and re.search(r"\d", candidate)
            and re.search(r"[+\-*/]", candidate.lstrip("+- "))
        ):
            expr = candidate
            display = core.replace("^", "^")
    if expr is None:
        return None
    try:
        value = safe_eval(expr)
    except CalcError:
        return None
    return CalcResult(display, value, format_number(value))
