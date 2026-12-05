from __future__ import annotations

import tomllib
from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast
from urllib.parse import quote, urlencode

import polars as pl
from dateutil.relativedelta import relativedelta
from polars.lazyframe.group_by import LazyGroupBy
from sqlglot import exp, parse_one

type ScopedScan = Callable[[exp.Expr, pl.Schema], pl.LazyFrame]
type Backend = Literal["adbc-driver-snowflake", "snowflake-connector-python"]


def _load_driver(backend: Backend) -> ModuleType | None:
    if backend == "adbc-driver-snowflake":
        name, packages = (
            "adbc_driver_snowflake",
            {
                "adbc_driver_snowflake",
                "adbc_driver_manager",
            },
        )
    else:
        name, packages = "snowflake.connector", {"snowflake", "snowflake.connector"}
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name not in packages:
            raise
        return None


def _read_profile(connection_name: str | None) -> tuple[str, dict[str, Any]]:
    home = Path.home() / ".snowflake"
    config_path = home / "config.toml"
    config = (
        tomllib.loads(config_path.read_text(encoding="utf-8-sig"))
        if config_path.is_file()
        else {}
    )
    name = connection_name or config.get("default_connection_name") or "default"
    connections_path = home / "connections.toml"
    connections = (
        tomllib.loads(connections_path.read_text(encoding="utf-8-sig"))
        if connections_path.is_file()
        else config.get("connections", {})
    )
    if name not in connections:
        raise ValueError(f"Snowflake connection {name!r} was not found in {home}")
    profile = dict(connections[name])
    if token_file := profile.get("token_file_path"):
        profile["token_file_path"] = str(home / Path(token_file).expanduser())
    return name, profile


class _SnowflakeLazyFrame(pl.LazyFrame):
    _snowflake_table: str
    _snowflake_context: dict[str, str]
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
    ) -> _SnowflakeLazyFrame:
        tagged = cast(_SnowflakeLazyFrame, super()._from_pyldf(frame._ldf))
        tagged._snowflake_table = table
        tagged._snowflake_context = context
        tagged._cache_base = frame
        tagged._cache_filters = ()
        tagged._cache_scan = scan
        return tagged

    def _from_pyldf(self, ldf: Any) -> _SnowflakeLazyFrame:
        tagged = cast(_SnowflakeLazyFrame, super()._from_pyldf(ldf))
        tagged._snowflake_table = self._snowflake_table
        tagged._snowflake_context = self._snowflake_context
        tagged._cache_base = self._cache_base
        tagged._cache_filters = None
        tagged._cache_scan = self._cache_scan
        return tagged

    def clone(self) -> _SnowflakeLazyFrame:
        tagged = cast(_SnowflakeLazyFrame, super().clone())
        tagged._cache_filters = self._cache_filters
        return tagged

    def filter(self, *predicates: Any, **constraints: Any) -> _SnowflakeLazyFrame:
        arguments = tuple(
            tuple(p) if isinstance(p, Iterator) else p for p in predicates
        )
        tagged = cast(_SnowflakeLazyFrame, super().filter(*arguments, **constraints))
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
        return _SnowflakeGroupBy(group, self)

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


class _SnowflakeGroupBy(LazyGroupBy):
    def __init__(self, group: LazyGroupBy, source: _SnowflakeLazyFrame) -> None:
        super().__init__(group.lgb)
        self._source = source

    def agg(self, *aggs: Any, **named_aggs: Any) -> _SnowflakeLazyFrame:
        return self._source._from_pyldf(super().agg(*aggs, **named_aggs)._ldf)

    def map_groups(self, function: Any, schema: Any) -> _SnowflakeLazyFrame:
        return self._source._from_pyldf(super().map_groups(function, schema)._ldf)


class SnowflakeWrapper:
    """Create Polars table scans from a local Snowflake connection profile."""

    def __init__(
        self,
        backend: Backend | None = None,
        *,
        connection_name: str | None = None,
    ) -> None:
        self.connection_name, profile = _read_profile(connection_name)
        if backend is None:
            driver = (
                _load_driver("adbc-driver-snowflake")
                if profile.get("token_file_path")
                else None
            )
            if driver is not None:
                backend = "adbc-driver-snowflake"
            else:
                backend = "snowflake-connector-python"
                driver = _load_driver(backend)
        elif backend not in ("adbc-driver-snowflake", "snowflake-connector-python"):
            raise ValueError(f"Unknown Snowflake backend: {backend!r}")
        else:
            driver = _load_driver(backend)

        if driver is None:
            if backend == "adbc-driver-snowflake":
                raise ImportError(
                    "Install polars-smart-cache[adbc] to use the Snowflake ADBC driver."
                )
            if profile.get("token_file_path"):
                raise ImportError(
                    "Install polars-smart-cache[snowflake] or polars-smart-cache[adbc]."
                )
            raise ImportError(
                "Install polars-smart-cache[snowflake] for this profile. "
                "The ADBC option requires a token_file_path."
            )

        self.backend = backend
        self._context = {
            "profile": self.connection_name,
            "backend": backend,
            **{
                key: profile[key]
                for key in (
                    "account",
                    "user",
                    "database",
                    "schema",
                    "warehouse",
                    "role",
                )
                if profile.get(key)
            },
        }
        if backend == "adbc-driver-snowflake":
            if not (token_file := profile.get("token_file_path")):
                raise ValueError(
                    "The ADBC driver requires token_file_path in the Snowflake profile."
                )
            user = quote(profile["user"], safe="")
            account = profile["account"]
            options = urlencode(
                {
                    key: profile[key]
                    for key in ("database", "schema", "warehouse", "role")
                    if profile.get(key)
                }
            )
            account_dsn = f"{account}?{options}" if options else account
            # ADBC expects a scheme-free DSN. The PAT is passed separately.
            dsn = f"{user}:unused@{account_dsn}"
            dsn += ("&" if options else "?") + "TIMEZONE=UTC"
            self.session = f"snowflake://{user}@{account_dsn}"
            token = Path(token_file).read_text(encoding="utf-8-sig").strip()
            self._scan_options = {
                "driver": "adbc",
                "connect_options": {
                    "uri": dsn,
                    "adbc.snowflake.sql.auth_type": "auth_pat",
                    "adbc.snowflake.sql.client_option.auth_token": token,
                },
            }
        else:
            profile.setdefault("enable_server_session_keep_alive_auto_detection", True)

            def connect() -> Any:
                return driver.connect(**profile)

            self.session = connect
            self._scan_options = {"dialect": "snowflake"}

    def __call__(self, table: str) -> _SnowflakeLazyFrame:
        frame = cast(Any, pl.scan_database)(
            table, self.session, source_type="table", **self._scan_options
        )

        def scan(where: exp.Expr, schema: pl.Schema) -> pl.LazyFrame:
            relation = parse_one(table, dialect="snowflake", into=exp.Table)
            sql = exp.select("*").from_(relation).where(where).sql(dialect="snowflake")
            return cast(Any, pl.scan_database)(
                sql,
                self.session,
                source_type="query",
                schema=schema,
                **self._scan_options,
            )

        return _SnowflakeLazyFrame.from_table(frame, table, self._context, scan)
