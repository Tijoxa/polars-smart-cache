import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast
from unittest.mock import Mock, patch

import polars as pl

from polars_smart_cache import SnowflakeWrapper


class SnowflakeWrapperTests(unittest.TestCase):
    def setUp(self):
        user_home = Path(self.enterContext(TemporaryDirectory()))
        self.home = user_home / ".snowflake"
        self.home.mkdir()
        self.enterContext(patch.object(Path, "home", return_value=user_home))
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "SNOWFLAKE_HOME": str(user_home / "unused"),
                    "SNOWFLAKE_DEFAULT_CONNECTION_NAME": "unused",
                },
            )
        )
        self.config = self.home / "config.toml"
        self.config.write_text(
            'default_connection_name = "configured"\n', encoding="utf-8-sig"
        )
        (self.home / "tokens").mkdir()
        self.token_file = self.home / "tokens" / "example.pat"
        self.token_file.write_text("test-pat\n", encoding="utf-8-sig")

    def test_adbc_resolves_default_profile_and_keeps_token_out_of_uri(self):
        (self.home / "connections.toml").write_text(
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
        self.assertEqual(cast(Any, frame)._snowflake_table, "PUBLIC.PUBLIC.EXAMPLE")
        table, uri = scan.call_args.args
        self.assertEqual(table, "PUBLIC.PUBLIC.EXAMPLE")
        self.assertEqual(uri, "snowflake://test%40example.com@test-account")
        options = scan.call_args.kwargs
        self.assertEqual(options["source_type"], "table")
        self.assertEqual(options["driver"], "adbc")
        self.assertTrue(options["connect_options"]["uri"].endswith("?TIMEZONE=UTC"))
        self.assertEqual(
            options["connect_options"]["adbc.snowflake.sql.client_option.auth_token"],
            "test-pat",
        )

    def test_fallback_uses_named_default_and_accepts_an_explicit_toml_profile(self):
        self.config.write_text(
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
        self.assertEqual(fallback.backend, "snowflake-connector-python")
        self.assertEqual(fallback.connection_name, "default")
        self.assertEqual(explicit.connection_name, "override")
        connector.connect.assert_not_called()
        with patch.object(
            pl, "scan_database", return_value=pl.LazyFrame({"ID": [1]})
        ) as scan:
            explicit("PUBLIC.PUBLIC.EXAMPLE")
        factory = scan.call_args.args[1]
        factory()
        connector.connect.assert_called_once_with(
            account="override",
            token_file_path=str(self.token_file),
            enable_server_session_keep_alive_auto_detection=True,
        )

    def test_auto_uses_python_connector_for_a_profile_without_a_token_file(self):
        self.config.write_text(
            '[connections.default]\naccount = "test"\n', encoding="utf-8"
        )
        with patch("polars_smart_cache._snowflake.import_module") as load:
            wrapper = SnowflakeWrapper()
        self.assertEqual(wrapper.backend, "snowflake-connector-python")
        load.assert_called_once_with("snowflake.connector")

    def test_missing_explicit_driver_reports_the_extra(self):
        self.config.write_text(
            '[connections.default]\naccount = "test"\n', encoding="utf-8"
        )
        with (
            patch(
                "polars_smart_cache._snowflake.import_module",
                side_effect=ModuleNotFoundError(name="adbc_driver_snowflake"),
            ) as load,
            self.assertRaisesRegex(ImportError, r"polars-smart-cache\[adbc\]"),
        ):
            SnowflakeWrapper("adbc-driver-snowflake")
        load.assert_called_once_with("adbc_driver_snowflake")

    def test_scoped_cache_submission_excludes_already_cached_partitions(self):
        self.config.write_text(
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
            "cache_dir": self.home / "cache",
        }
        with patch.object(pl, "scan_database", return_value=rows) as scan:
            table = wrapper("PUBLIC.PUBLIC.EXAMPLE")
            partial = table.filter(pl.col("CATEGORY") == "A").smart_cache(**options)
            self.assertEqual(partial.collect()["ID"].to_list(), [1])
            self.assertIn("WHERE \"CATEGORY\" = 'A'", scan.call_args.args[0])

            full = table.smart_cache(**options)
            self.assertEqual(full.sort("ID").collect()["ID"].to_list(), [1, 2, 3])
            submitted = scan.call_args.args[0]
            self.assertIn('"CATEGORY" IS NULL', submitted)
            self.assertIn("NOT \"CATEGORY\" = 'A'", submitted)
            self.assertEqual(scan.call_args.kwargs["source_type"], "query")

            scan.reset_mock()
            self.assertEqual(full.collect().height, 3)
            scan.assert_not_called()
