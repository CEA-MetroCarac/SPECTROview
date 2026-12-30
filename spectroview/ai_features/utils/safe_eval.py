"""spectroview/ai_features/utils/safe_eval.py

Shared, AST-validated, sandboxed pandas expression evaluator for the AI Agent
and Desktop application expression entry points.

Supports bare-column syntax compatible with ``DataFrame.query()`` /
``DataFrame.eval()`` (e.g. ``"FWHM_Si > 5"``, ``"Zone == 'center'"``) as well
as safe aggregation expressions (e.g.
``"df.groupby('Slot')['x'].mean().idxmax()"``), while enforcing strict AST
and namespace allowlists so arbitrary code execution, module traversal,
caller stack-frame leakage (``@var``), and trivial resource-exhaustion
expressions are rejected before evaluation.
"""
from __future__ import annotations

import ast
import re
from types import SimpleNamespace
from typing import Any, Optional, Tuple

import numpy as np
import pandas as pd


MAX_EXPR_LENGTH = 1024
MAX_AST_NODES = 250
MAX_POW_EXPONENT = 1000
MAX_RANGE_LEN = 100_000


def _safe_range(*args: Any) -> range:
    r = range(*args)
    if len(r) > MAX_RANGE_LEN:
        raise ValueError(
            f"range() length {len(r)} exceeds maximum allowed limit ({MAX_RANGE_LEN})."
        )
    return r


def _safe_pow(base: Any, exp: Any, mod: Any = None) -> Any:
    try:
        if isinstance(exp, (int, float)) and abs(exp) > MAX_POW_EXPONENT:
            raise ValueError(
                f"Exponent {exp!r} exceeds maximum allowed limit ({MAX_POW_EXPONENT})."
            )
    except TypeError:
        pass
    if mod is None:
        return pow(base, exp)
    return pow(base, exp, mod)


_SAFE_BUILTINS = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "pow": _safe_pow,
    "range": _safe_range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
}

_SAFE_NP_EXPORTS = (
    "abs", "all", "any", "arange", "arccos", "arcsin", "arctan", "arctan2",
    "argmax", "argmin", "argsort", "array", "asarray", "bool_", "ceil", "clip",
    "concatenate", "corrcoef", "cos", "cumsum", "diff", "dot", "e", "exp",
    "fabs", "float32", "float64", "floor", "full", "inf", "int32", "int64",
    "isfinite", "isinf", "isnan", "linspace", "log", "log10", "log2", "max",
    "mean", "median", "min", "nan", "nanmax", "nanmean", "nanmedian", "nanmin",
    "nanpercentile", "nanstd", "nansum", "nanvar", "ones", "percentile", "pi",
    "polyval", "power", "quantile", "round", "sign", "sin", "sqrt", "stack",
    "std", "sum", "tan", "trapezoid", "trapz", "unique", "var", "where", "zeros",
)
_SAFE_NP = SimpleNamespace(
    **{name: getattr(np, name) for name in _SAFE_NP_EXPORTS if hasattr(np, name)}
)
_SAFE_NP_NAMES = frozenset(vars(_SAFE_NP).keys())

_SAFE_PD_EXPORTS = (
    "DataFrame", "Series", "Index", "concat", "crosstab", "cut", "isna",
    "isnull", "merge", "notna", "notnull", "pivot_table", "qcut",
    "to_datetime", "to_numeric", "unique", "value_counts",
)
_SAFE_PD = SimpleNamespace(
    **{name: getattr(pd, name) for name in _SAFE_PD_EXPORTS if hasattr(pd, name)}
)
_SAFE_PD_NAMES = frozenset(vars(_SAFE_PD).keys())

# Explicitly allowlisted attributes/methods for pandas/numpy/builtin values.
# Private/dunder names are always blocked regardless of membership.
_ALLOWED_ATTRS = frozenset({
    # Pandas DataFrame / Series / GroupBy / indexing / stats
    "T", "abs", "agg", "aggregate", "all", "any", "argmax", "argmin", "argsort",
    "astype", "between", "clip", "columns", "copy", "corr", "count", "cov",
    "cummax", "cummin", "cumsum", "describe", "diff", "drop_duplicates",
    "dropna", "dtype", "dtypes", "empty", "eq", "fillna", "first", "flatten",
    "ge", "get", "groupby", "gt", "head", "idxmax", "idxmin", "iloc", "imag",
    "index", "isin", "isna", "isnull", "item", "items", "keys", "last", "le",
    "loc", "lt", "map", "max", "mean", "median", "min", "mode", "ndim", "ne",
    "nlargest", "notna", "notnull", "nsmallest", "nunique", "pct_change",
    "pivot", "quantile", "rank", "real", "rename", "replace", "reset_index",
    "reshape", "rolling", "round", "sem", "shape", "shift", "size",
    "sort_index", "sort_values", "squeeze", "std", "sum", "tail", "to_list",
    "to_numpy", "tolist", "transpose", "unique", "unstack", "value_counts",
    "values", "var", "where",
    # Accessors
    "str", "dt",
    # String methods (str / Series.str)
    "capitalize", "casefold", "contains", "endswith", "extract", "find",
    "fullmatch", "isalnum", "isalpha", "isdigit", "islower", "isnumeric",
    "isspace", "isupper", "join", "len", "lower", "lstrip", "match", "rfind",
    "rsplit", "rstrip", "slice", "split", "startswith", "strip", "swapcase",
    "title", "upper", "zfill",
    # Datetime accessor fields
    "year", "month", "day", "hour", "minute", "second", "dayofweek", "weekday",
    "date", "time",
})

# Attributes that are safe when used on bare functions like ``np.mean`` or
# ``pd.Series`` inside expressions, but never generic attribute traversal.
_ALLOWED_DIRECT_CALL_NAMES = frozenset(_SAFE_BUILTINS.keys())

_ALLOWED_AST_NODES = (
    ast.Expression,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.FloorDiv,
    ast.Mod,
    ast.Pow,
    ast.BitAnd,
    ast.BitOr,
    ast.BitXor,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Not,
    ast.Invert,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.In,
    ast.NotIn,
    ast.Is,
    ast.IsNot,
    ast.IfExp,
    ast.Call,
    ast.keyword,
    ast.Constant,
    ast.Name,
    ast.Load,
    ast.Attribute,
    ast.Subscript,
    ast.Slice,
    ast.Tuple,
    ast.List,
    ast.Set,
    ast.Dict,
)

# Regex matching single/double quoted string literals (with escapes) or backticks.
_TOKEN_RE = re.compile(
    r"('(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"|`[^`\r\n]*`)"
)


def _strip_literals_and_replace_backticks(expr: str) -> tuple[str, bool]:
    """Replace backtick column references with safe identifiers for AST checks.

    Returns ``(sanitized_expr, had_bare_at_symbol)``.
    """
    counter = 0
    had_at = False
    parts = []
    pos = 0
    for match in _TOKEN_RE.finditer(expr):
        raw_gap = expr[pos : match.start()]
        if "@" in raw_gap:
            had_at = True
        parts.append(raw_gap)
        tok = match.group(0)
        if tok.startswith("`"):
            parts.append(f"sv_col_{counter}")
            counter += 1
        else:
            parts.append(tok)
        pos = match.end()
    tail = expr[pos:]
    if "@" in tail:
        had_at = True
    parts.append(tail)
    return "".join(parts), had_at


def _normalize_query_keywords(expr: str) -> str:
    """Validate pandas query syntax safely without tripping over backtick names."""
    sanitized, had_at = _strip_literals_and_replace_backticks(expr)
    if had_at:
        raise ValueError("External variable references ('@name') are not allowed.")
    return sanitized


def validate_pandas_ast(
    expr: str,
    *,
    allow_backticks: bool = True,
) -> Optional[str]:
    """Validate that *expr* conforms to the safe pandas expression grammar.

    Returns ``None`` if valid, or a human-readable rejection reason if unsafe
    or malformed.
    """
    if not isinstance(expr, str) or not expr.strip():
        return "empty or non-string expression"
    if "\x00" in expr:
        return "null bytes are not allowed in expressions"
    if len(expr) > MAX_EXPR_LENGTH:
        return f"expression length ({len(expr)}) exceeds limit ({MAX_EXPR_LENGTH})"

    if allow_backticks:
        try:
            parse_target = _normalize_query_keywords(expr)
        except ValueError as exc:
            return str(exc)
    else:
        _, had_at = _strip_literals_and_replace_backticks(expr)
        if had_at:
            return "External variable references ('@name') are not allowed."
        parse_target = expr

    try:
        tree = ast.parse(parse_target, mode="eval")
    except SyntaxError as exc:
        return f"invalid expression syntax: {exc.msg}"

    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > MAX_AST_NODES:
            return f"expression complexity exceeds limit ({MAX_AST_NODES} AST nodes)"

        if not isinstance(node, _ALLOWED_AST_NODES):
            return f"disallowed syntax construct: {type(node).__name__}"

        if isinstance(node, ast.Name):
            if node.id.startswith("_"):
                return f"access to private/dunder identifier {node.id!r} is forbidden"

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("_"):
                return f"access to private/dunder attribute {node.attr!r} is forbidden"
            if isinstance(node.value, ast.Name) and node.value.id == "np":
                if node.attr not in _SAFE_NP_NAMES:
                    return f"attribute 'np.{node.attr}' is not allowed"
            elif isinstance(node.value, ast.Name) and node.value.id == "pd":
                if node.attr not in _SAFE_PD_NAMES:
                    return f"attribute 'pd.{node.attr}' is not allowed"
            elif node.attr not in _ALLOWED_ATTRS:
                return f"attribute {node.attr!r} is not allowed"

        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)):
                if abs(node.right.value) > MAX_POW_EXPONENT:
                    return f"exponent {node.right.value!r} exceeds limit ({MAX_POW_EXPONENT})"
            elif (
                isinstance(node.right, ast.UnaryOp)
                and isinstance(node.right.operand, ast.Constant)
                and isinstance(node.right.operand.value, (int, float))
                and abs(node.right.operand.value) > MAX_POW_EXPONENT
            ):
                return f"exponent exceeds limit ({MAX_POW_EXPONENT})"

        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                if fn.id not in _ALLOWED_DIRECT_CALL_NAMES:
                    return f"function call {fn.id!r} is not allowed"
            elif isinstance(fn, ast.Attribute):
                if fn.attr.startswith("_"):
                    return f"calling private/dunder method {fn.attr!r} is forbidden"
                if isinstance(fn.value, ast.Name) and fn.value.id == "np":
                    if fn.attr not in _SAFE_NP_NAMES:
                        return f"call 'np.{fn.attr}' is not allowed"
                elif isinstance(fn.value, ast.Name) and fn.value.id == "pd":
                    if fn.attr not in _SAFE_PD_NAMES:
                        return f"call 'pd.{fn.attr}' is not allowed"
                elif fn.attr not in _ALLOWED_ATTRS:
                    return f"method call {fn.attr!r} is not allowed"
            else:
                return "only named functions and allowlisted methods may be called"

    return None


def _is_security_error(reason: str) -> bool:
    """Return ``True`` for policy rejections that must never fall through."""
    prefixes = (
        "empty or non-string",
        "null bytes",
        "expression length",
        "expression complexity",
        "External variable references",
        "disallowed syntax",
        "access to private/dunder",
        "attribute ",
        "exponent ",
        "function call ",
        "calling private/dunder",
        "call ",
        "method call ",
        "only named functions",
    )
    return any(reason.startswith(p) for p in prefixes)


def safe_dataframe_query(df: pd.DataFrame, expr: str) -> pd.DataFrame:
    """Execute ``df.query(expr)`` with AST validation and empty frame dicts."""
    reason = validate_pandas_ast(expr, allow_backticks=True)
    if reason is not None:
        raise ValueError(reason)
    return df.query(expr, local_dict={}, global_dict={})


def safe_dataframe_eval(df: pd.DataFrame, expr: str) -> Any:
    """Execute ``df.eval(expr)`` with AST validation and empty frame dicts."""
    reason = validate_pandas_ast(expr, allow_backticks=True)
    if reason is not None:
        raise ValueError(reason)
    return df.eval(expr, local_dict={}, global_dict={})


def evaluate_pandas_expression(df: pd.DataFrame, expr: str) -> Tuple[Optional[Any], Optional[str]]:
    """Evaluate *expr* against *df* safely using AST validation and allowlists.

    Simple filter expressions (``"FWHM_Si > 5"``, ``"Zone == 'center'"``) are
    evaluated via :meth:`pandas.DataFrame.query` with empty ``local_dict`` and
    ``global_dict``. Expressions ``.query()`` cannot express (e.g.
    ``"df.groupby('Slot')['x'].mean().idxmax()"``) fall back to an
    AST-validated ``eval()`` with restricted ``_SAFE_NP`` / ``_SAFE_PD``
    proxies and allowlisted builtins/attributes.

    Returns
    -------
    tuple
        ``(result, None)`` on success, or ``(None, error_message)`` on
        failure. Never raises.
    """
    reason = validate_pandas_ast(expr, allow_backticks=True)
    if reason is not None:
        return None, reason

    try:
        return df.query(expr, local_dict={}, global_dict={}), None
    except Exception:
        pass  # fall back to AST-validated eval() below — .query() can't express everything

    # Re-validate without backtick tolerance before passing to Python eval().
    eval_reason = validate_pandas_ast(expr, allow_backticks=False)
    if eval_reason is not None:
        return None, eval_reason

    safe_locals = {**_SAFE_BUILTINS, "df": df, "pd": _SAFE_PD, "np": _SAFE_NP}
    reserved = {"df", "pd", "np"}
    for col in df.columns:
        col_str = str(col)
        if col_str.isidentifier() and not col_str.startswith("_") and col_str not in reserved:
            safe_locals[col_str] = df[col]

    try:
        compiled = compile(expr, "<safe_eval>", "eval")
        return eval(compiled, {"__builtins__": {}}, safe_locals), None  # noqa: S307
    except Exception as exc:
        return None, str(exc)


def format_query_result(
    result: Any,
    *,
    max_rows: int = 10,
    max_cols: int = 20,
    max_chars: int = 4000,
) -> str:
    """Render an :func:`evaluate_pandas_expression` result safely within bounds."""
    if isinstance(result, pd.DataFrame):
        n_rows = len(result)
        body = result.head(max_rows).to_string(max_rows=max_rows, max_cols=max_cols)
        text = f"Query returned a DataFrame with {n_rows} rows. First few rows:\n{body}"
    elif isinstance(result, pd.Series):
        body = result.head(max_rows).to_string(max_rows=max_rows)
        text = f"Query returned a Series. First few elements:\n{body}"
    else:
        text = f"Query result: {result}"

    if max_chars > 0 and len(text) > max_chars:
        text = text[:max_chars].rstrip() + "\n... [truncated]"
    return text
