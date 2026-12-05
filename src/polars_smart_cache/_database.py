from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any, cast

import polars as pl
from dateutil.relativedelta import relativedelta
from polars.lazyframe.group_by import LazyGroupBy
from sqlglot import exp

type ScopedScan = Callable[[exp.Expr, pl.Schema], pl.LazyFrame]


class _DatabaseLazyFrame(pl.LazyFrame):
    _cache_table: str
    _cache_context: dict[str, str]
    _cache_base: pl.LazyFrame
    _cache_filters: tuple[pl.Expr, ...] | None
    _cache_scan: ScopedScan | None

    @classmethod
    def from_table(
        cls,
        frame: pl.LazyFrame,
        table: str,
        context: dict[str, str],
        scan: ScopedScan | None = None,
    ) -> _DatabaseLazyFrame:
        tagged = cast(_DatabaseLazyFrame, super()._from_pyldf(frame._ldf))
        tagged._cache_table = table
        tagged._cache_context = context
        tagged._cache_base = frame
        tagged._cache_filters = ()
        tagged._cache_scan = scan
        return tagged

    def _from_pyldf(self, ldf: Any) -> _DatabaseLazyFrame:
        tagged = cast(_DatabaseLazyFrame, super()._from_pyldf(ldf))
        tagged._cache_table = self._cache_table
        tagged._cache_context = self._cache_context
        tagged._cache_base = self._cache_base
        tagged._cache_filters = None
        tagged._cache_scan = self._cache_scan
        return tagged

    def clone(self) -> _DatabaseLazyFrame:
        tagged = cast(_DatabaseLazyFrame, super().clone())
        tagged._cache_filters = self._cache_filters
        return tagged

    def filter(self, *predicates: Any, **constraints: Any) -> _DatabaseLazyFrame:
        arguments = tuple(
            tuple(p) if isinstance(p, Iterator) else p for p in predicates
        )
        tagged = cast(_DatabaseLazyFrame, super().filter(*arguments, **constraints))
        if self._cache_filters is None or tagged is self:
            return tagged
        filters = [pl.col(name).eq(value) for name, value in constraints.items()]
        for argument in arguments:
            if isinstance(argument, pl.Expr):
                filters.append(argument)
            elif isinstance(argument, str):
                filters.append(pl.col(argument))
            elif isinstance(argument, bool):
                if not argument:
                    filters.append(pl.lit(False))
            elif isinstance(argument, (tuple, list)) and all(
                isinstance(expr, pl.Expr) for expr in argument
            ):
                filters.extend(argument)
            else:
                return tagged
        tagged._cache_filters = (*self._cache_filters, *filters)
        return tagged

    def group_by(
        self, *by: Any, maintain_order: bool = False, **named_by: Any
    ) -> LazyGroupBy:
        group = super().group_by(*by, maintain_order=maintain_order, **named_by)
        return _DatabaseGroupBy(group, self)

    def smart_cache(
        self,
        *,
        partition_by: str | Sequence[str],
        cache_key: str,
        cache_dir: str | Path = ".smart_cache",
        ttl: timedelta | relativedelta | str | None = None,
    ) -> pl.LazyFrame:
        """Cache this scan using its table and upstream filters."""
        from ._cache import smart_cache

        return smart_cache(
            self,
            partition_by=partition_by,
            cache_key=cache_key,
            cache_dir=cache_dir,
            ttl=ttl,
        )


class _DatabaseGroupBy(LazyGroupBy):
    def __init__(self, group: LazyGroupBy, source: _DatabaseLazyFrame) -> None:
        super().__init__(group.lgb)
        self._source = source

    def agg(self, *aggs: Any, **named_aggs: Any) -> _DatabaseLazyFrame:
        return self._source._from_pyldf(super().agg(*aggs, **named_aggs)._ldf)

    def map_groups(self, function: Any, schema: Any) -> _DatabaseLazyFrame:
        return self._source._from_pyldf(super().map_groups(function, schema)._ldf)
