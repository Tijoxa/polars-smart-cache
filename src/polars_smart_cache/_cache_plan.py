from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO, StringIO
from typing import Any

import polars as pl
from sqlglot import exp

from ._database import ScopedScan, _DatabaseLazyFrame
from ._partitions import Scope, ValueSet, intersect

_FILTER_ERROR = "Partitioned smart_cache only accepts row-wise filters before the cache"
_BOOLEAN_FILTERS = {
    "AllHorizontal",
    "AnyHorizontal",
    "IsBetween",
    "IsFinite",
    "IsInfinite",
    "IsNan",
    "IsNotNan",
    "IsNull",
    "IsNotNull",
    "Not",
}
_STRING_FILTERS = {"Contains", "EndsWith", "LenBytes", "LenChars", "StartsWith"}


@dataclass(frozen=True)
class CachePlan:
    source: pl.LazyFrame
    identity: list[Any]
    scopes: list[Scope]
    local_filters: list[pl.Expr]
    scoped_scan: ScopedScan | None


def _column_names(node: dict[str, Any]) -> set[str]:
    # Restrict the input to deterministic expressions evaluated one row at a time.
    kind, value = next(iter(node.items()))
    if kind == "Column":
        return {value}
    if kind == "Literal" and ("Dyn" in value or "Scalar" in value):
        return set()
    if kind == "BinaryExpr":
        children = [value["left"], value["right"]]
    elif kind == "Alias":
        children = [value[0]]
    elif kind == "Cast":
        children = [value["expr"]]
    elif kind == "Ternary":
        children = [value["predicate"], value["truthy"], value["falsy"]]
    elif kind == "Function":
        children = value["input"]
        namespace, function = (
            next(iter(value["function"].items()))
            if isinstance(value["function"], dict)
            else (None, value["function"])
        )
        name = next(iter(function)) if isinstance(function, dict) else function
        if namespace == "Boolean" and name == "IsIn":
            if "List" not in children[1].get("Literal", {}).get("Scalar", {}):
                raise ValueError(f"{_FILTER_ERROR}. is_in() requires a literal list.")
        elif not (
            (namespace == "Boolean" and name in _BOOLEAN_FILTERS)
            or (namespace == "StringExpr" and name in _STRING_FILTERS)
            or (namespace is None and name in {"Abs", "Negate"})
        ):
            raise ValueError(f"{_FILTER_ERROR}. Unsupported filter function: {name}.")
    else:
        raise ValueError(f"{_FILTER_ERROR}. Unsupported expression: {kind}.")
    return set().union(*(_column_names(child) for child in children))


def _boolean_function(node: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
    function = node.get("Function", {})
    kind = function.get("function")
    return (
        kind.get("Boolean") if isinstance(kind, dict) else None,
        function.get("input", []),
    )


def _conjuncts(node: dict[str, Any]):
    binary = node.get("BinaryExpr", {})
    if binary.get("op") in ("And", "LogicalAnd"):
        yield from _conjuncts(binary["left"])
        yield from _conjuncts(binary["right"])
        return
    function, children = _boolean_function(node)
    if function == "AllHorizontal":
        for child in children:
            yield from _conjuncts(child)
    else:
        yield node


def _expr(node: dict[str, Any]) -> pl.Expr:
    return pl.Expr.deserialize(StringIO(json.dumps(node)), format="json")


def _combine(left: list[Scope], right: list[Scope]) -> list[Scope]:
    return [
        scope for a in left for b in right if (scope := intersect(a, b)) is not None
    ]


def _partition_scopes(node: dict[str, Any]) -> list[Scope] | None:
    binary = node.get("BinaryExpr")
    if binary is not None:
        left, right, op = binary["left"], binary["right"], binary["op"]
        if op in ("And", "LogicalAnd", "Or", "LogicalOr"):
            a, b = _partition_scopes(left), _partition_scopes(right)
            if a is None or b is None:
                return None
            return _combine(a, b) if op in ("And", "LogicalAnd") else a + b
        if "Literal" in left:
            left, right = right, left
        if (
            "Column" in left
            and "Literal" in right
            and op in {"Eq", "EqValidity", "NotEq", "NotEqValidity"}
        ):
            value = pl.select(_expr(right)).item()
            if value is not None and type(value) not in (str, int):
                return None
            if value is None and op in {"Eq", "NotEq"}:
                return []
            include = op in {"Eq", "EqValidity"}
            values = {value, None} if op == "NotEq" else {value}
            return [{left["Column"]: ValueSet(include, frozenset(values))}]

    function, children = _boolean_function(node)
    if function == "AnyHorizontal":
        result = []
        for child in children:
            scopes = _partition_scopes(child)
            if scopes is None:
                return None
            result.extend(scopes)
        return result
    if function == "AllHorizontal":
        result = [{}]
        for child in children:
            scopes = _partition_scopes(child)
            if scopes is None:
                return None
            result = _combine(result, scopes)
        return result
    if not children or "Column" not in children[0]:
        return None
    name = children[0]["Column"]
    if function in ("IsNull", "IsNotNull"):
        return [{name: ValueSet(function == "IsNull", frozenset({None}))}]
    if isinstance(function, dict) and "IsIn" in function:
        values = pl.select(_expr(children[1])).to_series()[0].to_list()
        if any(value is not None and type(value) not in (str, int) for value in values):
            return None
        selected = set(values)
        if not function["IsIn"]["nulls_equal"]:
            selected.discard(None)
        return [{name: ValueSet(True, frozenset(selected))}] if selected else []
    return None


def _native_source(frame: pl.LazyFrame) -> tuple[pl.LazyFrame, str, list[pl.Expr]]:
    # Polars 2.2 has no public unoptimized plan visitor. Wrapper scans supply
    # their own metadata so this never has to serialize their connection factory.
    buffer = BytesIO()
    try:
        frame._ldf.serialize_json(buffer)
    except pl.exceptions.PolarsError as error:
        raise ValueError(
            f"{_FILTER_ERROR}. Use SnowflakeWrapper or ClickHouseWrapper for database scans."
        ) from error
    root = json.loads(buffer.getvalue())
    filters = []
    while "Filter" in root:
        filters.append(_expr(root["Filter"]["predicate"]))
        root = root["Filter"]["input"]
    if not any(scan in root for scan in ("DataFrameScan", "Scan")):
        raise ValueError(
            f"{_FILTER_ERROR}. Unsupported source or operation: {next(iter(root))}."
        )
    source = json.dumps(root, separators=(",", ":"))
    base = (
        pl.LazyFrame.deserialize(StringIO(source), format="json") if filters else frame
    )
    return base, sha256(source.encode()).hexdigest(), filters


def cache_plan(frame: pl.LazyFrame, columns: tuple[str, ...]) -> CachePlan:
    scan = None
    if isinstance(frame, _DatabaseLazyFrame):
        if frame._cache_filters is None:
            raise ValueError(f"{_FILTER_ERROR}.")
        base = frame._cache_base
        source_id = [frame._cache_table, frame._cache_context]
        filters = frame._cache_filters
        scan = frame._cache_scan
    else:
        base, fingerprint, filters = _native_source(frame)
        source_id = ["Polars", fingerprint]
    fixed = []
    local = []
    scopes: list[Scope] = [{}]
    for expr in filters:
        node = json.loads(expr.meta.serialize(format="json"))
        for term in _conjuncts(node):
            names = _column_names(term)
            if not names or not names.issubset(columns):
                fixed.append(term)
            else:
                selection = _partition_scopes(term)
                if selection is None:
                    local.append(_expr(term))
                else:
                    scopes = _combine(scopes, selection)

    fixed_filters = [_expr(term) for term in fixed]
    if fixed_filters:
        base = base.filter(*fixed_filters)
        if scan is not None:
            original_scan = scan

            def scan(where: exp.Expr, schema: pl.Schema) -> pl.LazyFrame:
                return original_scan(where, schema).filter(*fixed_filters)

    return CachePlan(base, [pl.__version__, source_id, fixed], scopes, local, scan)
