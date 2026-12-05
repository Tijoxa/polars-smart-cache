from pathlib import Path
from typing import Any, cast
from unittest.mock import Mock, patch

import polars as pl
import pytest

from polars_smart_cache import SnowflakeWrapper


@pytest.fixture
def snowflake_home(tmp_path, monkeypatch):
    home = tmp_path / ".snowflake"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("SNOWFLAKE_HOME", str(tmp_path / "unused"))
    monkeypatch.setenv("SNOWFLAKE_DEFAULT_CONNECTION_NAME", "unused")
    (home / "config.toml").write_text(
        'default_connection_name = "configured"\n', encoding="utf-8-sig"
    )
    (home / "tokens").mkdir()
    (home / "tokens" / "example.pat").write_text("test-pat\n", encoding="utf-8-sig")
    return home


def test_adbc_resolves_default_profile_and_keeps_token_out_of_uri(snowflake_home):
    (snowflake_home / "connections.toml").write_text(
        '[configured]\naccount = "test-account"\nuser = "test@example.com"\n'
        'token_file_path = "tokens/example.pat"\n',
        encoding="utf-8",
    )
    with patch("polars_smart_cache._snowflake.import_module"):
        wrapper = SnowflakeWrapper()
    with patch.object(
        pl, "scan_database", return_value=pl.LazyFrame({"ID": [1]})
    ) as scan:
        frame = wrapper("PUBLIC.PUBLIC.EXAMPLE").filter(pl.col("ID") == 1)

    assert cast(Any, frame)._cache_table == "PUBLIC.PUBLIC.EXAMPLE"
    table, uri = scan.call_args.args
    assert table == "PUBLIC.PUBLIC.EXAMPLE"
    assert uri == "snowflake://test%40example.com@test-account"
    options = scan.call_args.kwargs
    assert options["source_type"] == "table"
    assert options["driver"] == "adbc"
    assert options["connect_options"]["uri"].endswith("?TIMEZONE=UTC")
    assert (
        options["connect_options"]["adbc.snowflake.sql.client_option.auth_token"]
        == "test-pat"
    )


def test_fallback_uses_named_default_and_accepts_an_explicit_toml_profile(
    snowflake_home,
):
    (snowflake_home / "config.toml").write_text(
        '[connections.default]\naccount = "default"\ntoken_file_path = "tokens/example.pat"\n'
        '[connections.override]\naccount = "override"\ntoken_file_path = "tokens/example.pat"\n',
        encoding="utf-8",
    )
    connector = Mock()
    with patch(
        "polars_smart_cache._snowflake.import_module",
        side_effect=[
            ModuleNotFoundError(name="adbc_driver_snowflake"),
            connector,
            connector,
        ],
    ):
        fallback = SnowflakeWrapper()
        explicit = SnowflakeWrapper(
            "snowflake-connector-python", connection_name="override"
        )

    assert fallback.backend == "snowflake-connector-python"
    assert fallback.connection_name == "default"
    assert explicit.connection_name == "override"
    connector.connect.assert_not_called()
    with patch.object(
        pl, "scan_database", return_value=pl.LazyFrame({"ID": [1]})
    ) as scan:
        explicit("PUBLIC.PUBLIC.EXAMPLE")
    factory = scan.call_args.args[1]
    factory()
    connector.connect.assert_called_once_with(
        account="override",
        token_file_path=str(snowflake_home / "tokens" / "example.pat"),
        enable_server_session_keep_alive_auto_detection=True,
    )


def test_auto_uses_python_connector_for_a_profile_without_a_token_file(snowflake_home):
    (snowflake_home / "config.toml").write_text(
        '[connections.default]\naccount = "test"\n', encoding="utf-8"
    )
    with patch("polars_smart_cache._snowflake.import_module") as load:
        wrapper = SnowflakeWrapper()
    assert wrapper.backend == "snowflake-connector-python"
    load.assert_called_once_with("snowflake.connector")


def test_missing_explicit_driver_reports_the_extra(snowflake_home):
    (snowflake_home / "config.toml").write_text(
        '[connections.default]\naccount = "test"\n', encoding="utf-8"
    )
    with (
        patch(
            "polars_smart_cache._snowflake.import_module",
            side_effect=ModuleNotFoundError(name="adbc_driver_snowflake"),
        ) as load,
        pytest.raises(ImportError, match=r"polars-smart-cache\[adbc\]"),
    ):
        SnowflakeWrapper("adbc-driver-snowflake")
    load.assert_called_once_with("adbc_driver_snowflake")


def test_scoped_cache_submission_excludes_already_cached_partitions(
    snowflake_home, tmp_path
):
    (snowflake_home / "config.toml").write_text(
        '[connections.configured]\naccount = "test"\n', encoding="utf-8"
    )
    with patch("polars_smart_cache._snowflake.import_module"):
        wrapper = SnowflakeWrapper(
            "snowflake-connector-python", connection_name="configured"
        )
    rows = pl.LazyFrame({"CATEGORY": ["A", "B", None], "ID": [1, 2, 3]})
    options: dict[str, Any] = {
        "partition_by": "CATEGORY",
        "cache_key": "test",
        "cache_dir": tmp_path / "cache",
    }

    with patch.object(pl, "scan_database", return_value=rows) as scan:
        table = wrapper("PUBLIC.PUBLIC.EXAMPLE")
        partial = table.filter(pl.col("CATEGORY") == "A").smart_cache(**options)
        assert partial.collect()["ID"].to_list() == [1]
        assert "WHERE \"CATEGORY\" = 'A'" in scan.call_args.args[0]

        full = table.smart_cache(**options)
        assert full.sort("ID").collect()["ID"].to_list() == [1, 2, 3]
        submitted = scan.call_args.args[0]
        assert '"CATEGORY" IS NULL' in submitted
        assert "NOT \"CATEGORY\" = 'A'" in submitted
        assert scan.call_args.kwargs["source_type"] == "query"

        scan.reset_mock()
        assert full.collect().height == 3
        scan.assert_not_called()
