from __future__ import annotations

import json
import ntpath
import re
from collections.abc import Callable, Iterator, Sequence
from datetime import timedelta
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

import polars as pl
from dateutil.relativedelta import relativedelta
from polars.io import FileProviderArgs
from polars.io.plugins import register_io_source
from sqlglot import exp, parse_one
from sqlglot.errors import ParseError

from ._cache_plan import cache_plan
from ._hive_store import HiveStore, Manifest
from ._partitions import (
    Scope,
    decode,
    encode,
    intersect,
    missing,
    predicate,
    sql_predicate,
)
from ._snowflake import ScopedScan

_HIVE_NULL = "__HIVE_DEFAULT_PARTITION__"
_HIVE_SAFE_BYTES = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"


_DURATION_NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_TTL_PATTERN = re.compile(
    r"(?:(?P<years>[0-9]+)y)?(?:(?P<months>[0-9]+)mo)?"
    rf"(?:(?P<days>{_DURATION_NUMBER})d)?(?:(?P<hours>{_DURATION_NUMBER})h)?"
    rf"(?:(?P<minutes>{_DURATION_NUMBER})m)?(?:(?P<seconds>{_DURATION_NUMBER})s)?"
)


def _parse_ttl(ttl: timedelta | relativedelta | str) -> float | relativedelta:
    if isinstance(ttl, relativedelta):
        absolute_fields = (
            ttl.year,
            ttl.month,
            ttl.day,
            ttl.hour,
            ttl.minute,
            ttl.second,
            ttl.microsecond,
            ttl.weekday,
        )
        if any(value is not None for value in absolute_fields):
            raise ValueError("ttl must be a relative duration")
        calendar_months = ttl.years * 12 + ttl.months
        fixed = timedelta(
            days=ttl.days,
            hours=ttl.hours,
            minutes=ttl.minutes,
            seconds=ttl.seconds,
            microseconds=ttl.microseconds,
        )
        if calendar_months < 0 or fixed < timedelta(0) or ttl.leapdays < 0:
            raise ValueError("ttl must have non-negative calendar and fixed durations")
        if calendar_months or (fixed and ttl.leapdays):
            return relativedelta(months=calendar_months, leapdays=ttl.leapdays) + fixed
        ttl = fixed
    if isinstance(ttl, str):
        match = _TTL_PATTERN.fullmatch(ttl)
        if match is None:
            raise ValueError(
                f"Invalid ttl {ttl!r}; expected a duration like '2h13m' or '1y2mo'"
            )
        parts = match.groupdict(default="0")
        years = int(parts.pop("years"))
        months = int(parts.pop("months"))
        try:
            ttl = timedelta(**{name: float(value) for name, value in parts.items()})
        except OverflowError as error:
            raise ValueError("ttl is too large") from error
        if years or months:
            return relativedelta(years=years, months=months) + ttl
    if ttl <= timedelta(0):
        raise ValueError("ttl must be positive")
    return ttl.total_seconds()


def _hive_component(value: str) -> str:
    # Lowercase letters are escaped to keep case-distinct keys on Windows.
    encoded = "".join(
        chr(byte) if byte in _HIVE_SAFE_BYTES else f"%{byte:02X}"
        for byte in value.encode()
    )
    return "%5F" + encoded[1:] if encoded == _HIVE_NULL else encoded


def _hive_file_path(args: FileProviderArgs) -> Path:
    keys = args.partition_keys.cast(pl.String).row(0, named=True)
    segments = [
        f"{_hive_component(name)}={_HIVE_NULL if value is None else _hive_component(value)}"
        for name, value in keys.items()
    ]
    return Path(*segments, f"{args.index_in_partition:08}.parquet")


def _directory_name(value: str) -> str:
    name = quote(value, safe="._-")
    if name.lower() in {".", "..", ".smart_cache_state"}:
        return "%2E" + name[1:]
    if name.endswith("."):
        name = name.rstrip(".") + "%2E" * (len(name) - len(name.rstrip(".")))
    if ntpath.isreserved(name):
        return f"%{ord(name[0]):02X}" + name[1:]
    return name


def _table_name(query: str, source_type: str = "auto") -> str:
    if source_type == "table":
        return query
    try:
        plan = parse_one(query, dialect="snowflake")
    except ParseError:
        return "result"
    if isinstance(plan, exp.Column) and source_type == "auto":
        return plan.sql(dialect="snowflake")
    names = {
        ".".join(part.sql(dialect="snowflake") for part in table.parts)
        for table in plan.find_all(exp.Table)
    }
    return next(iter(names)) if len(names) == 1 else "result"


def smart_cache(
    query: str | pl.LazyFrame,
    connection: str | Callable[[], Any] | None = None,
    *,
    partition_by: str | Sequence[str],
    cache_key: str,
    cache_dir: str | Path = ".smart_cache",
    ttl: timedelta | relativedelta | str | None = None,
    **scan_options: Any,
) -> pl.LazyFrame:
    """Scan a Snowflake SELECT or LazyFrame under cache_dir/cache_key/plan_hash.

    Each partition column adds one level in the supplied order. A LazyFrame
    can have row-wise filters before the cache. Filters on partition keys
    narrow the requested data without changing the dataset's identity.
    By default, cached data does not expire. Set ttl to a positive timedelta,
    relativedelta, or duration string such as "2h13m" or "1mo" to enable expiry.
    """
    names = (partition_by,) if isinstance(partition_by, str) else tuple(partition_by)
    if (
        not cache_key
        or not names
        or any(not isinstance(name, str) or not name for name in names)
    ):
        raise ValueError("cache_key and partition_by must be nonempty")
    parsed_ttl = _parse_ttl(ttl) if ttl is not None else None
    columns = tuple(dict.fromkeys(names))

    selections: list[Scope] = [{}]
    input_frame = query if isinstance(query, pl.LazyFrame) else None
    sql = None
    local_filters: list[pl.Expr] = []
    scoped_scan: ScopedScan | None = None
    if input_frame is not None:
        if connection is not None or scan_options:
            raise TypeError("connection and database options require a SQL query")
        plan = cache_plan(input_frame, columns)
        input_frame = plan.source
        local_filters = plan.local_filters
        scoped_scan = plan.scoped_scan
        selections = plan.scopes
        identity = plan.identity
    else:
        if connection is None:
            raise TypeError(
                "A connection is required when smart_cache receives a SQL query"
            )
        sql = cast(str, query).strip().removesuffix(";").rstrip()
        source_type = scan_options.get("source_type", "auto")
        identity = ["SQL", _table_name(sql, source_type), source_type, sql]
    plan_hash = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:32]
    # Keep the existing signature for Hive datasets.
    signature = sha256(
        json.dumps([cache_key, plan_hash, columns, False]).encode()
    ).hexdigest()
    root = Path(cache_dir).resolve()
    key_path = _directory_name(cache_key)
    store = HiveStore(
        root / key_path / plan_hash,
        root / ".smart_cache_state" / key_path / plan_hash,
        signature,
        parsed_ttl,
    )

    @lru_cache(maxsize=1)
    def result_schema() -> pl.Schema:
        if store.schema_path.is_file():
            result = pl.read_parquet_schema(store.schema_path)
        elif input_frame is not None:
            result = input_frame.collect_schema()
        else:
            result = cast(Any, pl.scan_database)(
                sql, connection, **scan_options
            ).collect_schema()
        missing = [name for name in columns if name not in result]
        if missing:
            raise ValueError(f"Unknown partition columns: {missing}")
        for name in columns:
            dtype = result[name]
            if not (
                dtype == pl.String
                or dtype.is_integer()
                or (isinstance(dtype, pl.Decimal) and dtype.scale == 0)
            ):
                raise ValueError(
                    f"Partition column {name!r} has type {dtype}; expected String or an integer."
                )
        return pl.Schema(result)

    def schema() -> pl.Schema:
        # Taking the lock creates the state directory, so validate first.
        current_schema = result_schema()
        with store.locked():
            store.load()
        return current_schema

    def snapshot_source(schema: pl.Schema) -> pl.LazyFrame:
        if input_frame is not None:
            return input_frame
        return cast(Any, pl.scan_database)(
            sql, connection, **{**scan_options, "schema": schema}
        )

    def materialized_paths(manifest: Manifest, current_schema: pl.Schema) -> list[Path]:
        paths = []
        covered = []
        expired = []
        for slot, entry in manifest["coverage"].items():
            cached = store.files(manifest, slot)
            if cached is None:
                expired.append(slot)
                continue
            scopes = decode(entry["scopes"])
            covered.extend(scopes)
            if any(intersect(a, b) is not None for a in selections for b in scopes):
                paths.extend(cached)
        gaps = missing(selections, covered)
        if gaps:
            scopes = encode(gaps)
            slot = sha256(json.dumps(scopes).encode()).hexdigest()
            if scoped_scan is not None and not any(not scope for scope in gaps):
                source = scoped_scan(sql_predicate(gaps), current_schema)
            else:
                source = snapshot_source(current_schema)
            source = source.filter(predicate(gaps))
            paths.extend(
                store.publish(
                    manifest,
                    slot,
                    current_schema,
                    lambda directory: source.sink_parquet(
                        pl.PartitionBy(
                            directory,
                            key=columns,
                            include_key=True,
                            file_path_provider=_hive_file_path,
                        ),
                        mkdir=True,
                    ),
                    scopes=scopes,
                    replace=expired,
                )
            )
        return paths

    def read_batches(
        with_columns: list[str] | None,
        pushed_filter: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        current_schema = result_schema()
        with store.reader(
            lambda manifest: materialized_paths(manifest, current_schema)
        ) as paths:
            local = (
                pl.scan_parquet(paths, hive_partitioning=False)
                if paths
                else pl.LazyFrame(schema=current_schema)
            )
            local = local.filter(predicate(selections), *local_filters)
            if pushed_filter is not None:
                local = local.filter(pushed_filter)
            if n_rows is not None:
                local = local.head(n_rows)
            if with_columns:
                local = local.select(with_columns)
            yield from local.collect_batches(chunk_size=batch_size, engine="streaming")

    return register_io_source(
        read_batches,
        schema=schema,
        validate_schema=True,
        explain_name="Smart cache",
    )
