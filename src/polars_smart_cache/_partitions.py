from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TypedDict

import polars as pl
from sqlglot import exp

type Value = str | int | None


class Values(TypedDict):
    include: bool
    values: list[Value]


@dataclass(frozen=True)
class ValueSet:
    include: bool
    values: frozenset[Value]

    def intersect(self, other: ValueSet) -> ValueSet:
        if self.include and other.include:
            return ValueSet(True, self.values & other.values)
        if self.include:
            return ValueSet(True, self.values - other.values)
        if other.include:
            return ValueSet(True, other.values - self.values)
        return ValueSet(False, self.values | other.values)

    def inverted(self) -> ValueSet:
        return ValueSet(not self.include, self.values)

    def predicate(self, name: str) -> pl.Expr:
        values = sorted(self.values - {None}, key=repr)
        column = pl.col(name)
        match_null = (None in self.values) == self.include
        if not values:
            if None in self.values:
                return column.is_null() if match_null else column.is_not_null()
            return pl.lit(not self.include)
        if len(values) == 1:
            match = column.eq(values[0]) if self.include else column.ne(values[0])
        else:
            match = column.is_in(values)
            if not self.include:
                match = ~match
        return column.is_null() | match if match_null else match

    def sql(self, name: str) -> exp.Expr:
        column = exp.column(name, quoted=True)
        values = [
            exp.convert(value) for value in sorted(self.values - {None}, key=repr)
        ]
        is_null = column.is_(exp.Null())
        match_null = (None in self.values) == self.include
        if not values:
            if None in self.values:
                return is_null if match_null else is_null.not_()
            return exp.Boolean(this=not self.include)
        match = column.eq(values[0]) if len(values) == 1 else column.isin(*values)
        if not self.include:
            match = match.not_()
        return is_null.or_(match) if match_null else match


ALL_VALUES = ValueSet(False, frozenset())
type Scope = dict[str, ValueSet]
type CoverageScope = dict[str, Values]


def encode(scopes: Iterable[Scope]) -> list[CoverageScope]:
    return [
        {
            column: {
                "include": selection.include,
                "values": sorted(selection.values, key=repr),
            }
            for column, selection in sorted(scope.items())
        }
        for scope in scopes
    ]


def decode(scopes: Iterable[CoverageScope]) -> list[Scope]:
    return [
        {
            column: ValueSet(selection["include"], frozenset(selection["values"]))
            for column, selection in scope.items()
        }
        for scope in scopes
    ]


def intersect(left: Scope, right: Scope) -> Scope | None:
    result = dict(left)
    for column, values in right.items():
        selection = result.get(column, ALL_VALUES).intersect(values)
        if selection.include and not selection.values:
            return None
        result[column] = selection
    return result


def subtract(left: Scope, right: Scope) -> list[Scope]:
    """Split left into disjoint scopes that exclude right."""
    pieces = []
    shared = dict(left)
    for column, values in right.items():
        current = shared.get(column, ALL_VALUES)
        outside = current.intersect(values.inverted())
        if not outside.include or outside.values:
            pieces.append({**shared, column: outside})
        overlap = current.intersect(values)
        if overlap.include and not overlap.values:
            break
        shared[column] = overlap
    return pieces


def missing(scopes: list[Scope], covered: Iterable[Scope]) -> list[Scope]:
    for existing in covered:
        scopes = [piece for scope in scopes for piece in subtract(scope, existing)]
        if not scopes:
            break
    return scopes


def predicate(scopes: Sequence[Scope]) -> pl.Expr:
    if not scopes:
        return pl.lit(False)
    if any(not scope for scope in scopes):
        return pl.lit(True)
    return pl.any_horizontal(
        pl.all_horizontal(
            selection.predicate(name) for name, selection in scope.items()
        )
        for scope in scopes
    )


def sql_predicate(scopes: Sequence[Scope]) -> exp.Expr:
    if not scopes or any(not scope for scope in scopes):
        return exp.Boolean(this=bool(scopes))
    return exp.or_(
        *(
            exp.and_(*(selection.sql(name) for name, selection in scope.items()))
            for scope in scopes
        )
    )
