import json
import unittest
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from unittest.mock import patch

import polars as pl
from dateutil.relativedelta import relativedelta

from polars_smart_cache import smart_cache
from polars_smart_cache._snowflake import _SnowflakeLazyFrame

JANUARY = date(2026, 1, 1)
FEBRUARY = date(2026, 2, 1)
MARCH = date(2026, 3, 1)


class SmartCacheTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.rows = pl.DataFrame(
            {
                "DAY": [JANUARY, date(2026, 1, 31), FEBRUARY],
                "CATEGORY": ["A", "B", "A"],
                "ID": [1, 2, 3],
            }
        )
        self.remote = self.enterContext(
            patch.object(
                pl,
                "scan_database",
                side_effect=lambda *args, **kwargs: self.rows.lazy(),
            )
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
        return _SnowflakeLazyFrame.from_table(
            self.rows.lazy(), "EXAMPLE", {"profile": "test"}
        )

    def test_downstream_filter_and_limit_preserve_full_snapshot(self):
        source = self.scan_by("CATEGORY")
        self.remote.assert_not_called()
        result = (
            source.filter(pl.col("CATEGORY") == "A")
            .select("CATEGORY")
            .head(1)
            .collect()
        )
        self.assertEqual(result["CATEGORY"].to_list(), ["A"])
        self.assertEqual(len(list(self.root.glob("test/*/CATEGORY=*/*.parquet"))), 2)

        self.remote.reset_mock()
        self.assertEqual(self.scan_by("CATEGORY").select(pl.len()).collect().item(), 3)
        self.remote.assert_not_called()

    def test_empty_snapshot_is_reused_and_refreshed_after_expiry(self):
        populated = self.rows
        self.rows = self.rows.clear()
        cached = self.scan_by("CATEGORY", ttl=timedelta(hours=1))
        self.assertTrue(cached.collect().is_empty())
        self.remote.reset_mock()
        self.assertTrue(cached.collect().is_empty())
        self.remote.assert_not_called()

        self.expire(self.manifest())
        self.rows = populated
        self.assertEqual(cached.collect().height, 3)
        self.remote.assert_called()

    def test_reads_old_entries_without_checking_expiry_when_ttl_is_none(self):
        opts = {"partition_by": "CATEGORY", "cache_dir": self.root}
        cases = (
            (
                "function",
                smart_cache(
                    "SELECT * FROM EXAMPLE",
                    "snowflake://example",
                    cache_key="function",
                    **opts,
                ),
            ),
            ("method", self.table().smart_cache(cache_key="method", ttl=None, **opts)),
        )
        for key, cached in cases:
            with self.subTest(key=key):
                self.assertEqual(cached.collect().height, 3)
                self.expire(self.manifest(key))
                with patch(
                    "polars_smart_cache._hive_store.time",
                    side_effect=AssertionError("cache consulted the clock"),
                ):
                    self.assertEqual(cached.collect().height, 3)

    def test_ttl_expires_at_the_fixed_or_calendar_deadline(self):
        written_at = datetime(2026, 1, 31, tzinfo=UTC).timestamp()
        options = {"partition_by": "CATEGORY", "cache_dir": self.root}
        cases = (
            (
                "fixed",
                smart_cache(
                    "SELECT * FROM EXAMPLE",
                    "snowflake://example",
                    cache_key="fixed",
                    ttl="2h13m0.5s",
                    **options,
                ),
                written_at
                + timedelta(hours=2, minutes=13, seconds=0.5).total_seconds(),
            ),
            (
                "calendar",
                self.table().smart_cache(cache_key="calendar", ttl="1mo", **options),
                datetime(2026, 2, 28, tzinfo=UTC).timestamp(),
            ),
            (
                "relativedelta",
                self.table().smart_cache(
                    cache_key="relativedelta",
                    ttl=relativedelta(months=1, days=2),
                    **options,
                ),
                datetime(2026, 3, 2, tzinfo=UTC).timestamp(),
            ),
        )
        for key, cached, deadline in cases:
            with self.subTest(key=key):
                with patch(
                    "polars_smart_cache._hive_store.time", return_value=written_at
                ):
                    self.assertEqual(cached.collect().height, 3)
                manifest = self.manifest(key)
                snapshot = manifest.read_text()
                with patch(
                    "polars_smart_cache._hive_store.time", return_value=deadline - 1
                ):
                    self.assertEqual(cached.collect().height, 3)
                self.assertEqual(manifest.read_text(), snapshot)
                with patch(
                    "polars_smart_cache._hive_store.time", return_value=deadline
                ):
                    self.assertEqual(cached.collect().height, 3)
                (coverage,) = json.loads(manifest.read_text())["coverage"].values()
                self.assertEqual(coverage["written_at"], deadline)

    def test_rejects_invalid_ttls(self):
        for ttl in (
            "",
            "0s",
            "-2h",
            "1.5mo",
            "2m1h",
            "1..2s",
            relativedelta(),
            relativedelta(months=-1),
            relativedelta(day=1),
        ):
            with self.subTest(ttl=ttl), self.assertRaisesRegex(ValueError, "ttl"):
                self.table().smart_cache(
                    partition_by="CATEGORY", cache_key="invalid", ttl=ttl
                )

    def test_connection_context_has_its_own_partitions(self):
        self.scan_by("CATEGORY", cache_key="first-context").collect()
        self.remote.reset_mock()
        self.scan_by("CATEGORY", cache_key="second-context").collect()
        self.remote.assert_called()
        self.assertEqual(len(list(self.root.glob("*/*/CATEGORY=A/*.parquet"))), 2)

    def test_interrupted_write_leaves_no_partition_and_can_be_retried(self):
        sink_parquet = pl.LazyFrame.sink_parquet

        def partial_write(frame, *args, **kwargs):
            sink_parquet(frame, *args, **kwargs)
            raise OSError("interrupted write")

        with (
            patch.object(pl.LazyFrame, "sink_parquet", new=partial_write),
            self.assertRaisesRegex(OSError, "interrupted write"),
        ):
            self.scan_by("CATEGORY").collect()

        self.assertEqual(list(self.root.rglob("*.parquet")), [])
        self.assertEqual(self.scan_by("CATEGORY").collect().height, 3)

    def test_hive_folders_follow_the_given_partition_order(self):
        self.assertEqual(self.scan_by("CATEGORY").collect().height, 3)
        shallow = list(self.root.glob("test/*/CATEGORY=A/*.parquet"))
        self.assertEqual(len(shallow), 1)

        self.assertEqual(
            self.scan_by(["ID", "CATEGORY"], cache_key="nested").collect().height, 3
        )
        self.assertEqual(
            len(list(self.root.glob("nested/*/ID=*/CATEGORY=A/*.parquet"))), 2
        )
        self.remote.reset_mock()
        result = (
            self.scan_by(("ID", "CATEGORY"), cache_key="nested")
            .filter(pl.col("CATEGORY") == "A")
            .sort("DAY")
            .collect()
        )
        self.assertEqual(result["DAY"].to_list(), [JANUARY, FEBRUARY])
        self.remote.assert_not_called()

    def test_hive_preserves_special_and_case_distinct_partition_values(self):
        values = ["A", "a", "A/B", "__HIVE_DEFAULT_PARTITION__", None]
        self.rows = pl.DataFrame({"ID": range(len(values)), "CATEGORY": values})
        actual = self.scan_by("CATEGORY").sort("ID").collect()
        self.assertEqual(actual["CATEGORY"].to_list(), values)
        self.assertEqual(
            len(list(self.root.glob("test/*/CATEGORY=*/*.parquet"))), len(values)
        )

    def test_hive_refresh_replaces_active_snapshot_including_removed_partitions(self):
        cached = self.scan_by("CATEGORY", ttl=timedelta(hours=1))
        self.assertEqual(cached.collect().height, 3)
        self.expire(self.manifest())
        self.rows = self.rows.filter(pl.col("CATEGORY") == "A")
        self.assertEqual(cached.collect()["CATEGORY"].to_list(), ["A", "A"])
        self.assertEqual(len(list(self.root.glob("test/*/CATEGORY=*/*.parquet"))), 1)

    def test_pipe_caches_the_filtered_lazyframe_and_reuses_it(self):
        opts = {"partition_by": "CATEGORY", "cache_dir": self.root, "cache_key": "A"}
        upstream = self.rows.lazy().filter(pl.col("CATEGORY") == "A")
        cached = cast(Any, upstream).pipe(smart_cache, **opts)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual(cached.collect()["CATEGORY"].to_list(), ["A", "A"])

        with patch.object(
            pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
        ):
            warm = cast(Any, upstream).pipe(smart_cache, **opts)
            self.assertEqual(warm.filter(pl.col("DAY") == JANUARY).collect().height, 1)

        upstream_b = self.rows.lazy().filter(pl.col("CATEGORY") == "B")
        other = cast(Any, upstream_b).pipe(smart_cache, **opts)
        self.assertEqual(other.collect()["CATEGORY"].to_list(), ["B"])
        self.remote.assert_not_called()

    def test_partition_filters_fill_only_missing_or_expired_prefixes(self):
        opts = {
            "partition_by": ["CATEGORY", "ID"],
            "cache_dir": self.root,
            "cache_key": "example",
            "ttl": timedelta(hours=1),
        }

        def scan(*categories):
            return (
                self.table()
                .filter(pl.col("CATEGORY").is_in(list(categories)))
                .smart_cache(**opts)
            )

        self.assertEqual(scan("A").collect().height, 2)
        manifest = self.manifest("example")
        (first_partition,) = json.loads(manifest.read_text())["coverage"]
        self.rows = pl.DataFrame(
            {"DAY": [MARCH, JANUARY], "CATEGORY": ["A", "B"], "ID": [1, 2]}
        )
        combined = scan("A", "B").sort("DAY", "CATEGORY").collect()
        self.assertEqual(combined["DAY"].to_list(), [JANUARY, JANUARY, FEBRUARY])
        hive = self.root / "example" / manifest.parent.name
        self.assertTrue(list(hive.glob("CATEGORY=B/ID=*/*.parquet")))
        self.assertEqual(pl.scan_parquet(hive).collect().height, 3)

        scan("C").collect()
        with patch.object(
            pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
        ):
            self.assertTrue(scan("C").collect().is_empty())
            self.assertEqual(scan("A", "B", "A").collect().height, 3)

        self.expire(manifest, first_partition)
        self.assertEqual(scan("A").collect()["DAY"].to_list(), [MARCH])
        self.assertEqual(
            sorted(pl.scan_parquet(hive).collect()["DAY"].to_list()), [JANUARY, MARCH]
        )

    def test_same_table_has_one_hive_layout(self):
        self.scan_by(["CATEGORY", "ID"]).collect()
        self.remote.reset_mock()
        for columns in ("CATEGORY", ["ID", "CATEGORY"]):
            with (
                self.subTest(columns=columns),
                self.assertRaisesRegex(
                    pl.exceptions.ComputeError, "different cache layout"
                ),
            ):
                self.scan_by(columns).collect()
        self.remote.assert_not_called()

    def test_upstream_non_partition_filter_has_its_own_cache(self):
        opts = {
            "partition_by": "CATEGORY",
            "cache_dir": self.root,
            "cache_key": "shared",
        }
        table = self.table()
        upstream = table.filter(ID=1).smart_cache(**opts)
        self.assertEqual(upstream.collect()["ID"].to_list(), [1])
        downstream = table.smart_cache(**opts)
        self.assertEqual(
            downstream.filter(pl.col("ID") == 3).collect()["ID"].to_list(), [3]
        )

        with patch.object(
            pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
        ):
            self.assertEqual(downstream.sort("ID").collect()["ID"].to_list(), [1, 2, 3])
            self.assertEqual(upstream.collect()["ID"].to_list(), [1])
        self.assertEqual(len(list((self.root / "shared").iterdir())), 2)

    def test_upstream_partition_filters_fill_gaps_without_rewriting_fresh_leaves(self):
        opts = {
            "partition_by": ["CATEGORY", "ID"],
            "cache_dir": self.root,
            "cache_key": "shared",
        }
        self.rows.extend(
            pl.DataFrame(
                {"DAY": [MARCH], "CATEGORY": [None], "ID": [4]}, schema=self.rows.schema
            )
        )
        table = self.table()
        cat = pl.col("CATEGORY")
        self.assertEqual(
            table.filter(cat == "A").smart_cache(**opts).collect().height, 2
        )
        a_files = set(self.root.glob("shared/*/CATEGORY=A/ID=*/*.parquet"))
        self.assertEqual(len(a_files), 2)

        # A filter on the second level overlaps A and also needs B.
        self.assertEqual(
            table.filter(ID=2).smart_cache(**opts).collect()["CATEGORY"].to_list(),
            ["B"],
        )
        self.assertEqual(
            table.smart_cache(**opts).sort("ID").collect()["ID"].to_list(), [1, 2, 3, 4]
        )
        self.assertEqual(
            set(self.root.glob("shared/*/CATEGORY=A/ID=*/*.parquet")), a_files
        )
        with patch.object(
            pl.LazyFrame, "sink_parquet", side_effect=AssertionError("cache miss")
        ):
            result = table.filter(cat.is_in(["A", "B"])).smart_cache(**opts).collect()
            self.assertEqual(result.height, 3)
        self.assertEqual(len(list((self.root / "shared").iterdir())), 1)

    def test_partitioned_lazyframe_rejects_invalid_plans_without_creating_cache_state(
        self,
    ):
        self.rows = self.rows.with_columns(
            pl.col("DAY").alias("CREATED_AT"),
            pl.col("DAY").cast(pl.Datetime(time_zone="UTC")).alias("CREATED_AT_TZ"),
        )
        table = self.table()
        opts = {"cache_dir": self.root, "cache_key": "shared"}
        with self.assertRaisesRegex(ValueError, "only accepts row-wise filters"):
            table.group_by("CATEGORY").agg(pl.all().first()).smart_cache(
                partition_by="CATEGORY", **opts
            )
        with self.assertRaisesRegex(ValueError, "only accepts row-wise filters"):
            smart_cache(
                self.rows.lazy().select("CATEGORY"),
                partition_by="CATEGORY",
                cache_dir=self.root,
                cache_key="shared",
            )
        with self.assertRaisesRegex(ValueError, "only accepts row-wise filters"):
            table.filter(pl.col("ID") > pl.col("ID").mean()).smart_cache(
                partition_by="CATEGORY", **opts
            )
        for column in ("CREATED_AT", "CREATED_AT_TZ"):
            with self.subTest(column=column):
                with self.assertRaisesRegex(
                    pl.exceptions.ComputeError,
                    f"{column}.*expected String or an integer",
                ):
                    table.smart_cache(partition_by=[column], **opts).collect()
                self.assertEqual(list(self.root.iterdir()), [])
