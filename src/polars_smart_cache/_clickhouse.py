from __future__ import annotations

import os
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote, urlencode
from xml.etree import ElementTree

import polars as pl
from sqlglot import exp, parse_one
from sqlglot.errors import SqlglotError

from ._database import _DatabaseLazyFrame


def _read_profile(connection_name: str) -> ElementTree.Element:
    config = Path.home() / ".clickhouse-client" / "config.xml"
    try:
        root = ElementTree.parse(config).getroot()
    except FileNotFoundError as error:
        raise ValueError(
            f"ClickHouse client config was not found at {config}"
        ) from error
    for profile in root.findall("./connections_credentials/connection"):
        if (
            profile.findtext("name") or profile.findtext("hostname")
        ) == connection_name:
            return profile
    raise ValueError(
        f"ClickHouse connection {connection_name!r} was not found in {config}"
    )


def _password(profile: ElementTree.Element) -> str:
    password = profile.find("password")
    if password is None:
        return ""
    if variable := password.get("from_env"):
        if variable in os.environ:
            return os.environ[variable]
        if password.text is None:
            raise ValueError(
                f"ClickHouse password environment variable {variable!r} is unset"
            )
    return password.text or ""


class ClickHouseWrapper:
    """Create Polars table scans from a local ClickHouse connection profile using ADBC."""

    def __init__(
        self, *, connection_name: str = "default", http_port: int | None = None
    ) -> None:
        profile = _read_profile(connection_name)
        hostname = profile.findtext("hostname") or "localhost"
        host = (
            f"[{hostname}]"
            if ":" in hostname and not hostname.startswith("[")
            else hostname
        )
        secure = profile.findtext("secure", "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        protocol = "https" if secure else "http"
        # The XML port belongs to the native client. ADBC uses HTTP(S).
        port = (8443 if secure else 8123) if http_port is None else http_port
        if not 1 <= port <= 65535:
            raise ValueError("ClickHouse HTTP port must be between 1 and 65535")
        self.connection_name = connection_name
        self._endpoint = f"{host}:{port}"
        self._url = f"{protocol}://{self._endpoint}/"
        self._database = profile.findtext("database") or None
        self._username = profile.findtext("user") or "default"
        self._password = _password(profile)
        self._context = {
            "profile": connection_name,
            "backend": "clickhouse-adbc",
            "url": self._url,
            "user": self._username,
        }

    def __call__(self, table: str) -> _DatabaseLazyFrame:
        message = "Expected a ClickHouse table name in database.table form"
        try:
            # Parsing in FROM context also handles names such as system.tables.
            statement = parse_one(f"SELECT * FROM {table}", dialect="clickhouse")
        except SqlglotError as error:
            raise ValueError(message) from error
        source = statement.args.get("from_")
        relation = source.this if isinstance(source, exp.From) else None
        if (
            not isinstance(statement, exp.Select)
            or any(
                value
                for key, value in statement.args.items()
                if key not in {"expressions", "from_"}
            )
            or not isinstance(relation, exp.Table)
            or set(relation.args) - {"this", "db", "catalog"}
            or relation.catalog
            or not all(
                isinstance(part, exp.Identifier) and part.name
                for part in relation.parts
            )
        ):
            raise ValueError(message)
        database = relation.db or self._database
        if not database:
            raise ValueError(
                "Specify database.table or set <database> in the ClickHouse profile"
            )

        relation = exp.Table(
            this=exp.to_identifier(relation.name, quoted=True),
            db=exp.to_identifier(database, quoted=True),
        )
        table_sql = relation.sql(dialect="clickhouse")
        session = f"clickhouse://{self._endpoint}/{quote(database, safe='')}"
        options = {
            "uri": f"{self._url}?{urlencode({'database': database})}",
            "username": self._username,
            "password": self._password,
        }

        frame = cast(Any, pl.scan_database)(
            table_sql,
            session,
            source_type="table",
            driver="adbc",
            connect_options=options,
        )

        def scan(where: exp.Expr, schema: pl.Schema) -> pl.LazyFrame:
            sql = exp.select("*").from_(relation).where(where).sql(dialect="clickhouse")
            return cast(Any, pl.scan_database)(
                sql,
                session,
                source_type="query",
                schema=schema,
                driver="adbc",
                connect_options=options,
            )

        return _DatabaseLazyFrame.from_table(frame, table_sql, self._context, scan)


ClickHouse = ClickHouseWrapper
