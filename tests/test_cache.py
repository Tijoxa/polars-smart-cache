import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, cast
from unittest.mock import MagicMock, patch

import polars as pl
import pytest
from dateutil.relativedelta import relativedelta

from polars_smart_cache import smart_cache
from polars_smart_cache._database import _DatabaseLazyFrame

JANUARY = date(2026, 1, 1)
FEBRUARY = date(2026, 2, 1)
MARCH = date(2026, 3, 1)


class CacheContext:
    remote: MagicMock

    def __init__(self, root: Path):
        self.root = root
        self.rows = pl.DataFrame(
            {
                "DAY": [JANUARY, date(2026, 1, 31), FEBRUARY],
                "CATEGORY": ["A", "B", "A"],
                "ID": [1, 2, 3],
            }
        )

    def scan_by(self, columns, *, cache_key="test", ttl=None):
        return smart_cache(
            "SELECT * FROM EXAMPLE",
            "snowflake://example",
            partition_by=columns,
            cache_dir=self.root,
            cache_key=cache_key,
            ttl=ttl,
        )

    def manifest(self, key="test"):
        (manifest,) = (self.root / ".smart_cache_state" / key).glob("*/manifest.json")
        return manifest

    def expire(self, manifest, slot=None):
        state = json.loads(manifest.read_text())
        if slot is None:
            (slot,) = state["coverage"]
        state["coverage"][slot]["written_at"] = 1
        manifest.write_text(json.dumps(state))

    def table(self):
        return _DatabaseLazyFrame.from_table(
            self.rows.lazy(), "EXAMPLE", {"profile": "test"}
        )


@pytest.fixture
def cache(tmp_path):
    context = CacheContext(tmp_path)
    with patch.object(
        pl, "scan_database", side_effect=lambda *args, **kwargs: context.rows.lazy()
    ) as remote:
        context.remote = remote
        yield context


def test_downstream_filter_and_limit_preserve_full_snapshot(cache):
    source = cache.scan_by("CATEGORY")
    cache.remote.assert_not_called()
    result = (
        source.filter(pl.col("CATEGORY") == "A")
        .select("CATEGORY")
        .head(1)
        .collect()
    )
    assert result["CATEGORY"].to_list() == ["A"]
    assert len(list(cache.root.glob("test/*/CATEGORY=*/*.parquet"))) == 2

    cache.remote.reset_mock()
    assert cache.scan_by("CATEGORY").select(pl.len()).collect().item() == 3
    cache.remote.assert_not_called()


def test_empty_snapshot_is_reused_and_refreshed_after_expiry(cache):
    populated = cache.rows
    cache.rows = cache.rows.clear()
    cached = cache.scan_by("CATEGORY", ttl=timedelta(hours=1))
    assert cached.collect().is_empty()
    cache.remote.reset_mock()
    assert cached.collect().is_empty()
    cache.remote.assert_not_called()

    cache.expire(cache.manifest())
    cache.rows = populated
    assert cached.collect().height == 3
    cache.remote.assert_called()


@pytest.mark.parametrize("key", ["function", "method"])
def test_reads_old_entries_without_checking_expiry_when_ttl_is_none(cache, key):
    if key == "function":
        cached = smart_cache(
            "SELECT * FROM EXAMPLE",
            "snowflake://example",
            partition_by="CATEGORY",
            cache_dir=cache.root,
            cache_key=key,
        )
    else:
        cached = cache.table().smart_cache(
            partition_by="CATEGORY", cache_dir=cache.root, cache_key=key, ttl=None
        )
    assert cached.collect().height == 3
    cache.expire(cache.manifest(key))
    with patch(
        "polars_smart_cache._hive_store.time",
        side_effect=AssertionError("cache consulted the clock"),
    ):
        assert cached.collect().height == 3


@pytest.mark.parametrize(
    ("key", "ttl", "deadline"),
    [
        ("fixed", "2h13m0.5s", datetime(2026, 1, 31, 2, 13, 0, 500000, tzinfo=UTC)),
        ("calendar", "1mo", datetime(2026, 2, 28, tzinfo=UTC)),
        (
            "relativedelta",
            relativedelta(months=1, days=-2),
            datetime(2026, 2, 26, tzinfo=UTC),
        ),
    ],
    ids=["fixed", "calendar", "relativedelta"],
)
def test_ttl_expires_at_the_fixed_or_calendar_deadline(cache, key, ttl, deadline):
    written_at = datetime(2026, 1, 31, tzinfo=UTC).timestamp()
    deadline = deadline.timestamp()
    if key == "fixed":
        cached = cache.scan_by("CATEGORY", cache_key=key, ttl=ttl)
    else:
        cached = cache.table().smart_cache(
            partition_by="CATEGORY", cache_dir=cache.root, cache_key=key, ttl=ttl
        )
    with patch("polars_smart_cache._hive_store.time", return_value=written_at):
        assert cached.collect().height == 3
    manifest = cache.manifest(key)
    snapshot = manifest.read_text()
    with patch("polars_smart_cache._hive_store.time", return_value=deadline - 1):
        assert cached.collect().height == 3
    assert manifest.read_text() == snapshot
    with patch("polars_smart_cache._hive_store.time", return_value=deadline):
        assert cached.collect().height == 3
    (coverage,) = json.loads(manifest.read_text())["coverage"].values()
    assert coverage["written_at"] == deadline


@pytest.mark.parametrize("ttl", ["", "0s", "-2h", "1.5mo", "2m1h", "1..2s"])
def test_rejects_invalid_string_ttls(cache, ttl):
    with pytest.raises(ValueError, match="ttl"):
        cache.table().smart_cache(
            partition_by="CATEGORY", cache_key="invalid", ttl=ttl
        )


def test_connection_context_has_its_own_partitions(cache):
    cache.scan_by("CATEGORY", cache_key="first-context").collect()
    cache.remote.reset_mock()
    cache.scan_by("CATEGORY", cache_key="second-context").collect()
    cache.remote.assert_called()
    assert len(list(cache.root.glob("*/*/CATEGORY=A/*.parquet"))) == 2


def test_interrupted_write_leaves_no_partition_and_can_be_retried(cache):
    sink_parquet = pl.LazyFrame.sink_parquet

    def partial_write(frame, *args, **kwargs):
        sink_parquet(frame, *args, **kwargs)
        raise OSError("interrupted write")

    with (
        patch.object(pl.LazyFrame, "sink_parquet", new=partial_write),
        pytest.raises(OSError, match="interrupted write"),
    ):
        cache.scan_by("CATEGORY").collect()

    assert list(cache.root.rglob("*.parquet")) == []
    assert cache.scan_by("CATEGORY").collect().height == 3


def test_hive_folders_follow_the_given_partition_order(cache):
    assert cache.scan_by("CATEGORY").collect().height == 3
    shallow = list(cache.root.glob("test/*/CATEGORY=A/*.parquet"))
    assert len(shallow) == 1

    assert cache.scan_by(["ID", "CATEGORY"], cache_key="nested").collect().height == 3
    assert len(list(cache.root.glob("nested/*/ID=*/CATEGORY=A/*.parquet"))) == 2
    cache.remote.reset_mock()
    result = (
        cache.scan_by(("ID", "CATEGORY"), cache_key="nested")
        .filter(pl.col("CATEGORY") == "A")
        .sort("DAY")
        .collect()
    )
    assert result["DAY"].to_list() == [JANUARY, FEBRUARY]
    cache.remote.assert_not_called()


def test_hive_preserves_special_and_case_distinct_partition_values(cache):
    values = ["A", "a", "A/B", "__HIVE_DEFAULT_PARTITION__", None]
    cache.rows = pl.DataFrame({"ID": range(len(values)), "CATEGORY": values})
    actual = cache.scan_by("CATEGORY").sort("ID").collect()
    assert actual["CATEGORY"].to_list() == values
    assert len(list(cache.root.glob("test/*/CATEGORY=*/*.parquet"))) == len(values)


def test_hive_refresh_replaces_active_snapshot_including_removed_partitions(cache):
    cached = cache.scan_by("CATEGORY", ttl=timedelta(hours=1))
    assert cached.collect().height == 3
    cache.expire(cache.manifest())
    cache.rows = cache.rows.filter(pl.col("CATEGORY") == "A")
    assert cached.collect()["CATEGORY"].to_list() == ["A", "A"]
    assert len(list(cache.root.glob("test/*/CATEGORY=*/*.parquet"))) == 1


def test_pipe_caches_the_filtered_lazyframe_and_reuses_it(cache):
    opts = {"partition_by": "CATEGORY", "cache_dir": cache.root, "cache_key": "A"}
    upstream = cache.rows.lazy().filter(pl.col("CATEGORY") == "A")
    cached = cast(Any, upstream).pipe(smart_cache, **opts)
    assert list(cache.root.iterdir()) == []
    assert cached.collect()["CATEGORY"].to_list() == ["A", "A"]

    with patch.object(
        pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
    ):
        warm = cast(Any, upstream).pipe(smart_cache, **opts)
        assert warm.filter(pl.col("DAY") == JANUARY).collect().height == 1

    upstream_b = cache.rows.lazy().filter(pl.col("CATEGORY") == "B")
    other = cast(Any, upstream_b).pipe(smart_cache, **opts)
    assert other.collect()["CATEGORY"].to_list() == ["B"]
    cache.remote.assert_not_called()


def test_partition_filters_fill_only_missing_or_expired_prefixes(cache):
    opts = {
        "partition_by": ["CATEGORY", "ID"],
        "cache_dir": cache.root,
        "cache_key": "example",
        "ttl": timedelta(hours=1),
    }

    def scan(*categories):
        return (
            cache.table()
            .filter(pl.col("CATEGORY").is_in(list(categories)))
            .smart_cache(**opts)
        )

    assert scan("A").collect().height == 2
    manifest = cache.manifest("example")
    (first_partition,) = json.loads(manifest.read_text())["coverage"]
    cache.rows = pl.DataFrame(
        {"DAY": [MARCH, JANUARY], "CATEGORY": ["A", "B"], "ID": [1, 2]}
    )
    combined = scan("A", "B").sort("DAY", "CATEGORY").collect()
    assert combined["DAY"].to_list() == [JANUARY, JANUARY, FEBRUARY]
    hive = cache.root / "example" / manifest.parent.name
    assert list(hive.glob("CATEGORY=B/ID=*/*.parquet"))
    assert pl.scan_parquet(hive).collect().height == 3

    scan("C").collect()
    with patch.object(
        pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
    ):
        assert scan("C").collect().is_empty()
        assert scan("A", "B", "A").collect().height == 3

    cache.expire(manifest, first_partition)
    assert scan("A").collect()["DAY"].to_list() == [MARCH]
    assert sorted(pl.scan_parquet(hive).collect()["DAY"].to_list()) == [JANUARY, MARCH]


@pytest.mark.parametrize("columns", ["CATEGORY", ["ID", "CATEGORY"]])
def test_same_table_has_one_hive_layout(cache, columns):
    cache.scan_by(["CATEGORY", "ID"]).collect()
    cache.remote.reset_mock()
    with pytest.raises(pl.exceptions.ComputeError, match="different cache layout"):
        cache.scan_by(columns).collect()
    cache.remote.assert_not_called()


def test_upstream_non_partition_filter_has_its_own_cache(cache):
    opts = {
        "partition_by": "CATEGORY",
        "cache_dir": cache.root,
        "cache_key": "shared",
    }
    table = cache.table()
    upstream = table.filter(ID=1).smart_cache(**opts)
    assert upstream.collect()["ID"].to_list() == [1]
    downstream = table.smart_cache(**opts)
    assert downstream.filter(pl.col("ID") == 3).collect()["ID"].to_list() == [3]

    with patch.object(
        pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
    ):
        assert downstream.sort("ID").collect()["ID"].to_list() == [1, 2, 3]
        assert upstream.collect()["ID"].to_list() == [1]
    assert len(list((cache.root / "shared").iterdir())) == 2


def test_upstream_partition_filters_fill_gaps_without_rewriting_fresh_leaves(cache):
    opts = {
        "partition_by": ["CATEGORY", "ID"],
        "cache_dir": cache.root,
        "cache_key": "shared",
    }
    cache.rows.extend(
        pl.DataFrame(
            {"DAY": [MARCH], "CATEGORY": [None], "ID": [4]}, schema=cache.rows.schema
        )
    )
    table = cache.table()
    cat = pl.col("CATEGORY")
    assert table.filter(cat == "A").smart_cache(**opts).collect().height == 2
    a_files = set(cache.root.glob("shared/*/CATEGORY=A/ID=*/*.parquet"))
    assert len(a_files) == 2

    # A filter on the second level overlaps A and also needs B.
    assert table.filter(ID=2).smart_cache(**opts).collect()["CATEGORY"].to_list() == ["B"]
    assert table.smart_cache(**opts).sort("ID").collect()["ID"].to_list() == [1, 2, 3, 4]
    assert set(cache.root.glob("shared/*/CATEGORY=A/ID=*/*.parquet")) == a_files
    with patch.object(
        pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
    ):
        result = table.filter(cat.is_in(["A", "B"])).smart_cache(**opts).collect()
        assert result.height == 3
    assert len(list((cache.root / "shared").iterdir())) == 1


def test_partitioned_lazyframe_rejects_invalid_plans_without_creating_cache_state(
    cache,
):
    table = cache.table()
    opts = {"cache_dir": cache.root, "cache_key": "shared"}
    with pytest.raises(ValueError, match="only accepts row-wise filters"):
        table.group_by("CATEGORY").agg(pl.all().first()).smart_cache(
            partition_by="CATEGORY", **opts
        )
    with pytest.raises(ValueError, match="only accepts row-wise filters"):
        smart_cache(
            cache.rows.lazy().select("CATEGORY"),
            partition_by="CATEGORY",
            cache_dir=cache.root,
            cache_key="shared",
        )
    with pytest.raises(ValueError, match="only accepts row-wise filters"):
        table.filter(pl.col("ID") > pl.col("ID").mean()).smart_cache(
            partition_by="CATEGORY", **opts
        )
    assert list(cache.root.iterdir()) == []


@pytest.mark.parametrize("column", ["CREATED_AT", "CREATED_AT_TZ"])
def test_partitioned_lazyframe_rejects_datetime_partitions(cache, column):
    cache.rows = cache.rows.with_columns(
        pl.col("DAY").alias("CREATED_AT"),
        pl.col("DAY").cast(pl.Datetime(time_zone="UTC")).alias("CREATED_AT_TZ"),
    )
    with pytest.raises(
        pl.exceptions.ComputeError, match=f"{column}.*expected String or an integer"
    ):
        cache.table().smart_cache(
            partition_by=[column], cache_dir=cache.root, cache_key="shared"
        ).collect()
    assert list(cache.root.iterdir()) == []
