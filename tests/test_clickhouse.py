from pathlib import Path
from unittest.mock import patch

import polars as pl
import pytest

from polars_smart_cache import ClickHouseWrapper


@pytest.fixture
def clickhouse_config(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".clickhouse-client"
    home.mkdir()
    config = home / "config.xml"

    def write(database=""):
        config.write_text(
            "<config><connections_credentials><connection>"
            "<name>local</name><hostname>127.0.0.1</hostname><port>9000</port>"
            "<user>clickdb</user><password from_env='TEST_CLICKHOUSE_PASSWORD'>fallback</password>"
            f"{database}</connection></connections_credentials></config>",
            encoding="utf-8",
        )

    return write


def test_qualified_tables_select_the_database_per_call(clickhouse_config, monkeypatch):
    clickhouse_config()
    monkeypatch.setenv("TEST_CLICKHOUSE_PASSWORD", "configured")
    chw = ClickHouseWrapper(connection_name="local")
    with patch.object(pl, "scan_database", return_value=pl.LazyFrame()) as scan:
        for database, table in [("public", "EXAMPLE"), ("system", "tables")]:
            chw(f"{database}.{table}")
            assert scan.call_args.args == (
                f'"{database}"."{table}"',
                f"clickhouse://127.0.0.1:8123/{database}",
            )
            assert scan.call_args.kwargs["connect_options"] == {
                "uri": f"http://127.0.0.1:8123/?database={database}",
                "username": "clickdb",
                "password": "configured",
            }
        with pytest.raises(ValueError, match=r"Specify database\.table"):
            chw("EXAMPLE")


def test_cache_fetches_missing_partitions_in_the_selected_database(
    clickhouse_config, tmp_path, monkeypatch
):
    clickhouse_config("<database>public</database>")
    monkeypatch.delenv("TEST_CLICKHOUSE_PASSWORD", raising=False)
    chw = ClickHouseWrapper(connection_name="local")
    rows = pl.LazyFrame({"CATEGORY": ["A", "B", None], "ID": [1, 2, 3]})

    with patch.object(pl, "scan_database", return_value=rows) as scan:
        chw("EXAMPLE")
        assert scan.call_args.args[0] == '"public"."EXAMPLE"'
        table = chw("other.EXAMPLE")
        assert scan.call_args.kwargs["connect_options"]["password"] == "fallback"
        partial = table.filter(pl.col("CATEGORY") == "A").smart_cache(
            partition_by="CATEGORY", cache_key="example", cache_dir=tmp_path
        )
        assert partial.collect()["ID"].to_list() == [1]
        assert (
            'FROM "other"."EXAMPLE" WHERE "CATEGORY" = \'A\'' in scan.call_args.args[0]
        )
        assert scan.call_args.args[1] == "clickhouse://127.0.0.1:8123/other"

        full = table.smart_cache(
            partition_by="CATEGORY", cache_key="example", cache_dir=tmp_path
        )
        assert full.sort("ID").collect()["ID"].to_list() == [1, 2, 3]
        assert "NOT \"CATEGORY\" = 'A'" in scan.call_args.args[0]
        scan.reset_mock()
        assert full.collect().height == 3
        scan.assert_not_called()
