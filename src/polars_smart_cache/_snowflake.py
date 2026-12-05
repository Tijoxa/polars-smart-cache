from __future__ import annotations

import tomllib
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any, Literal, cast
from urllib.parse import quote, urlencode

import polars as pl
from sqlglot import exp, parse_one

from ._database import _DatabaseLazyFrame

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

    def __call__(self, table: str) -> _DatabaseLazyFrame:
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

        return _DatabaseLazyFrame.from_table(frame, table, self._context, scan)
