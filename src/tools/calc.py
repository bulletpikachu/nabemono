"""Safe AST-based math, statistics, date/time, and unit conversion evaluator."""

from __future__ import annotations

import ast
import json
import math
import operator
import statistics
from datetime import date, datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from src.tool_registry import tool

MAX_EXPRESSION_CHARS = 500
MAX_AST_NODES = 120
MAX_POWER_EXP = 1000
MAX_POWER_BASE = 1e100
MAX_FACTORIAL = 170
DEFAULT_TZ = "America/Los_Angeles"

_UNIT_GROUPS: dict[str, dict[str, float]] = {
    "length": {
        "mm": 0.001,
        "millimeter": 0.001,
        "millimeters": 0.001,
        "cm": 0.01,
        "centimeter": 0.01,
        "centimeters": 0.01,
        "m": 1.0,
        "meter": 1.0,
        "meters": 1.0,
        "km": 1000.0,
        "kilometer": 1000.0,
        "kilometers": 1000.0,
        "in": 0.0254,
        "inch": 0.0254,
        "inches": 0.0254,
        "ft": 0.3048,
        "foot": 0.3048,
        "feet": 0.3048,
        "yd": 0.9144,
        "yard": 0.9144,
        "yards": 0.9144,
        "mi": 1609.344,
        "mile": 1609.344,
        "miles": 1609.344,
    },
    "mass": {
        "mg": 0.001,
        "milligram": 0.001,
        "milligrams": 0.001,
        "g": 1.0,
        "gram": 1.0,
        "grams": 1.0,
        "kg": 1000.0,
        "kilogram": 1000.0,
        "kilograms": 1000.0,
        "oz": 28.349523125,
        "ounce": 28.349523125,
        "ounces": 28.349523125,
        "lb": 453.59237,
        "lbs": 453.59237,
        "pound": 453.59237,
        "pounds": 453.59237,
    },
    "volume": {
        "ml": 0.001,
        "milliliter": 0.001,
        "milliliters": 0.001,
        "l": 1.0,
        "liter": 1.0,
        "liters": 1.0,
        "tsp": 0.00492892159375,
        "tbsp": 0.01478676478125,
        "fl_oz": 0.0295735295625,
        "cup": 0.2365882365,
        "cups": 0.2365882365,
        "pt": 0.473176473,
        "pint": 0.473176473,
        "pints": 0.473176473,
        "qt": 0.946352946,
        "quart": 0.946352946,
        "quarts": 0.946352946,
        "gal": 3.785411784,
        "gallon": 3.785411784,
        "gallons": 3.785411784,
    },
    "time": {
        "ms": 0.001,
        "s": 1.0,
        "sec": 1.0,
        "second": 1.0,
        "seconds": 1.0,
        "min": 60.0,
        "minute": 60.0,
        "minutes": 60.0,
        "h": 3600.0,
        "hr": 3600.0,
        "hour": 3600.0,
        "hours": 3600.0,
        "d": 86400.0,
        "day": 86400.0,
        "days": 86400.0,
        "wk": 604800.0,
        "week": 604800.0,
        "weeks": 604800.0,
    },
    "data": {
        "b": 1.0,
        "byte": 1.0,
        "bytes": 1.0,
        "kb": 1_000.0,
        "mb": 1_000_000.0,
        "gb": 1_000_000_000.0,
        "tb": 1_000_000_000_000.0,
        "kib": 1024.0,
        "mib": 1024.0 ** 2,
        "gib": 1024.0 ** 3,
        "tib": 1024.0 ** 4,
    },
    "speed": {
        "m/s": 1.0,
        "mps": 1.0,
        "km/h": 1.0 / 3.6,
        "kph": 1.0 / 3.6,
        "mph": 0.44704,
        "knot": 0.5144444444,
        "knots": 0.5144444444,
    },
    "area": {
        "sqm": 1.0,
        "m2": 1.0,
        "sqft": 0.09290304,
        "ft2": 0.09290304,
        "acre": 4046.8564224,
        "acres": 4046.8564224,
        "ha": 10000.0,
        "hectare": 10000.0,
        "hectares": 10000.0,
    },
}

_TEMP_ALIASES = {
    "c": "c",
    "celsius": "c",
    "f": "f",
    "fahrenheit": "f",
    "k": "k",
    "kelvin": "k",
}


def _zone(name: str = DEFAULT_TZ) -> ZoneInfo:
    try:
        return ZoneInfo(str(name).strip())
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"unknown timezone: {name!r}") from None


def _coerce_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            return date.fromisoformat(text)
        except ValueError:
            return datetime.fromisoformat(text.replace("Z", "+00:00")).date()
    raise ValueError(f"expected date or ISO string, got {type(value).__name__}")


def _coerce_datetime(value: Any, tz: str = DEFAULT_TZ) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=_zone(tz))
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=_zone(tz))
    if isinstance(value, str):
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=_zone(tz))
    raise ValueError(f"expected datetime or ISO string, got {type(value).__name__}")


def convert_units(value: float, from_unit: str, to_unit: str) -> float:
    num = float(value)
    src = str(from_unit).strip().lower()
    dst = str(to_unit).strip().lower()

    if src in _TEMP_ALIASES and dst in _TEMP_ALIASES:
        s = _TEMP_ALIASES[src]
        d = _TEMP_ALIASES[dst]
        if s == d:
            return num
        celsius = num if s == "c" else ((num - 32.0) * 5.0 / 9.0 if s == "f" else num - 273.15)
        if d == "c":
            return celsius
        if d == "f":
            return celsius * 9.0 / 5.0 + 32.0
        return celsius + 273.15

    for group in _UNIT_GROUPS.values():
        if src in group and dst in group:
            return num * group[src] / group[dst]

    raise ValueError(f"cannot convert from {from_unit!r} to {to_unit!r}")


def _safe_pow(base: Any, exp: Any) -> Any:
    if abs(exp) > MAX_POWER_EXP:
        raise ValueError(f"exponent too large (max {MAX_POWER_EXP})")
    if isinstance(base, (int, float)) and abs(base) > MAX_POWER_BASE:
        raise ValueError("base too large for exponentiation")
    return base ** exp


def _safe_factorial(n: int) -> int:
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise ValueError("factorial requires a non-negative integer")
    if n > MAX_FACTORIAL:
        raise ValueError(f"factorial input too large (max {MAX_FACTORIAL})")
    return math.factorial(n)


def _stats_input(args: tuple[Any, ...]) -> list[float]:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return [float(x) for x in args[0]]
    return [float(x) for x in args]


_SAFE_CONSTANTS: dict[str, Any] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
    "inf": math.inf,
    "True": True,
    "False": False,
}

_SAFE_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "len": len,
    "pow": _safe_pow,
    "sqrt": math.sqrt,
    "cbrt": getattr(math, "cbrt", lambda x: math.copysign(abs(x) ** (1 / 3), x)),
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "degrees": math.degrees,
    "radians": math.radians,
    "floor": math.floor,
    "ceil": math.ceil,
    "factorial": _safe_factorial,
    "gcd": math.gcd,
    "lcm": math.lcm,
    "comb": math.comb,
    "perm": math.perm,
    "mean": lambda *args: statistics.mean(_stats_input(args)),
    "median": lambda *args: statistics.median(_stats_input(args)),
    "stdev": lambda *args: statistics.stdev(_stats_input(args)),
    "pstdev": lambda *args: statistics.pstdev(_stats_input(args)),
    "variance": lambda *args: statistics.variance(_stats_input(args)),
    "convert": convert_units,
    "date": lambda y, m, d: date(int(y), int(m), int(d)),
    "datetime": lambda y, m, d, H=0, M=0, S=0, tz=DEFAULT_TZ: datetime(
        int(y), int(m), int(d), int(H), int(M), int(S), tzinfo=_zone(tz)
    ),
    "today": lambda tz=DEFAULT_TZ: datetime.now(_zone(tz)).date(),
    "now": lambda tz=DEFAULT_TZ: datetime.now(_zone(tz)),
    "parse_date": _coerce_date,
    "parse_datetime": _coerce_datetime,
    "days_between": lambda d1, d2: (_coerce_date(d2) - _coerce_date(d1)).days,
    "add_days": lambda d, n: _coerce_date(d) + timedelta(days=int(n)),
    "add_hours": lambda dt, n, tz=DEFAULT_TZ: _coerce_datetime(dt, tz) + timedelta(hours=float(n)),
    "convert_tz": lambda dt, to_tz, from_tz=DEFAULT_TZ: _coerce_datetime(dt, from_tz).astimezone(
        _zone(to_tz)
    ),
}

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: _safe_pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}

_CMP_OPS = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _eval_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, str, bool)):
            return node.value
        raise ValueError(f"unsupported literal type: {type(node.value).__name__}")
    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(f"unknown identifier: {node.id!r}")
    if isinstance(node, ast.List):
        return [_eval_node(elt) for elt in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_node(elt) for elt in node.elts)
    if isinstance(node, ast.UnaryOp):
        op = _UNARY_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported unary operator: {type(node.op).__name__}")
        return op(_eval_node(node.operand))
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ValueError(f"unsupported operator: {type(node.op).__name__}")
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Mult) and (
            isinstance(left, (str, list, tuple)) or isinstance(right, (str, list, tuple))
        ):
            raise ValueError("sequence repetition is not allowed")
        return op(left, right)
    if isinstance(node, ast.Compare):
        left = _eval_node(node.left)
        for op_node, comp_node in zip(node.ops, node.comparators):
            op = _CMP_OPS.get(type(op_node))
            if op is None:
                raise ValueError(f"unsupported comparison: {type(op_node).__name__}")
            right = _eval_node(comp_node)
            if not op(left, right):
                return False
            left = right
        return True
    if isinstance(node, ast.BoolOp):
        if isinstance(node.op, ast.And):
            result = True
            for value in node.values:
                result = _eval_node(value)
                if not result:
                    return result
            return result
        if isinstance(node.op, ast.Or):
            result = False
            for value in node.values:
                result = _eval_node(value)
                if result:
                    return result
            return result
    if isinstance(node, ast.IfExp):
        return _eval_node(node.body) if _eval_node(node.test) else _eval_node(node.orelse)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _SAFE_FUNCTIONS:
            name = getattr(node.func, "id", type(node.func).__name__)
            raise ValueError(f"unsupported function: {name!r}")
        func = _SAFE_FUNCTIONS[node.func.id]
        args = [_eval_node(arg) for arg in node.args]
        kwargs = {kw.arg: _eval_node(kw.value) for kw in node.keywords if kw.arg is not None}
        return func(*args, **kwargs)

    raise ValueError(f"unsupported expression syntax: {type(node).__name__}")


def evaluate_expression(expression: str) -> Any:
    """Safely evaluate a math, statistics, date/time, or unit conversion expression."""
    text = (expression or "").strip()
    if not text:
        raise ValueError("expression must not be empty")
    if len(text) > MAX_EXPRESSION_CHARS:
        raise ValueError(f"expression exceeds {MAX_EXPRESSION_CHARS} characters")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"invalid expression syntax: {error.msg}") from None

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        raise ValueError("expression is too complex")
    return _eval_node(tree)


def _serialize_result(value: Any) -> Any:
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return str(value)
        if value.is_integer() and abs(value) < 1e15:
            return int(value)
        return round(value, 12)
    if isinstance(value, tuple):
        return [_serialize_result(v) for v in value]
    if isinstance(value, list):
        return [_serialize_result(v) for v in value]
    return value


@tool(
    description=(
        "Safely evaluate exact arithmetic, math/statistics, date/timezone calculations, "
        "and unit conversions. Supports standard operators (+, -, *, /, //, %, **), "
        "math (sqrt, log, sin, cos, factorial, comb, gcd, pi, e), stats (mean, median, stdev), "
        "unit conversion convert(value, from_unit, to_unit) (length, mass, volume, temp, time, data, speed, area), "
        "and dates/timezones (today, now, date, parse_date, days_between, add_days, add_hours, convert_tz)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "Expression to evaluate, e.g. 'convert(72, \"f\", \"c\")', 'days_between(\"2026-12-05\", \"2026-12-25\")', or 'mean([88, 92, 95])'",
            }
        },
        "required": ["expression"],
    },
    autonomy_allowed=True,
)
async def calculate(original_message: Any, expression: str) -> str:
    print("[TOOL] calculate")
    value = evaluate_expression(expression)
    return json.dumps(
        {
            "expression": expression.strip(),
            "result": _serialize_result(value),
            "type": type(value).__name__,
        },
        ensure_ascii=False,
    )
