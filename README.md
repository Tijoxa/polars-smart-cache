# Polars Smart Cache

Polars Smart Cache caches Polars query results locally as Hive-partitioned Parquet.
It loads missing partitions on demand when you collect a query. It supports
compatible Polars `LazyFrame` inputs and offers optional Snowflake and ClickHouse
integrations built on `polars.scan_database`, introduced in Polars 2.2.

## Install

Choose the driver for your Snowflake profile.

```bash
uv add "polars-smart-cache[adbc]"
uv add "polars-smart-cache[snowflake]"
```

The `adbc` extra installs the Snowflake ADBC driver and supports profiles that
set `token_file_path` for a programmatic access token. The `snowflake` extra
installs the Snowflake Connector for Python with Arrow support.
`SnowflakeWrapper()` selects ADBC when the driver and a token file are
configured. Otherwise it selects the Python connector. Pass
`backend="adbc-driver-snowflake"` or `backend="snowflake-connector-python"` to
choose explicitly.

The wrapper reads `~/.snowflake/connections.toml`, or the `[connections]`
section in `~/.snowflake/config.toml` when the connections file is absent.
`connection_name=None` selects `default_connection_name` from `config.toml`
or the profile named `default`. An explicit `connection_name` selects another
TOML profile.

## Cache a Snowflake table scan

```python
import polars as pl

from polars_smart_cache import SnowflakeWrapper

sw = SnowflakeWrapper()
table = sw("PUBLIC.PUBLIC.EXAMPLE")

cached = table.filter(pl.col("CATEGORY").is_in(["A", "B"])).smart_cache(
    partition_by=["CATEGORY", "NAME"],
    cache_key="example",
    cache_dir=".smart_cache",
)

result = cached.collect()
```

If category A is already cached, collecting this query only fetches the missing
category B. Collecting without the category filter fills the rest of the same
cache. The files are stored under
`.smart_cache/example/<plan_hash>/CATEGORY=A/NAME=ALICE/`. Each amount of data
fetched together stays cached without expiry by default (`ttl=None`).
Enable expiry with a `timedelta`, a `relativedelta` such as
`relativedelta(months=1, days=2)`, or a string like `"2h13m"` or `"1y2mo"`.
String units can be combined in this order: `y`, `mo`, `d`, `h`, `m`, `s`.
Years and months must be whole numbers and follow the UTC calendar from the
time the data was written. Objects are applied as supplied to calculate the
expiry. Duration strings must represent a positive duration.

The plan hash includes the database table, connection context and upstream
filters outside the partition columns. For example, putting `ID == 1` before
`smart_cache()` creates a cache for that ID. Putting it after
`smart_cache()` filters the cached result locally.

Partition columns accept strings, integers and scale-zero decimals. Hive folders
follow the order in `partition_by`. Reusing an existing cache with different
partition columns or a different order raises a layout error.
Upstream row-wise filters are supported. Apply projections, sorts and
aggregations after the cache. Equality, membership and null tests on partition
columns drive incremental fetches.
Other supported partition filters, including range predicates, run locally on
the materialized coverage.

The standalone `smart_cache` function also accepts a supported Polars
`LazyFrame` via `.pipe(smart_cache, ...)` or a Snowflake `SELECT` with a
connection. For direct SQL calls, use `cache_key` to identify the connection
context.

## Cache a ClickHouse table scan

Install the Python ADBC driver manager and the
[ClickHouse ADBC driver](https://adbc-drivers.org/drivers/clickhouse/). In
PowerShell, run these commands from your uv project:

```powershell
uv add "polars-smart-cache[clickhouse]"
$env:ADBC_DRIVER_PATH = Join-Path $PWD '.venv/etc/adbc/drivers'
uvx dbc install clickhouse
```

Keep `ADBC_DRIVER_PATH` set in the process running Python or your notebook
kernel so ADBC can find the driver.

`ClickHouse` (also exported as `ClickHouseWrapper`) reads named profiles from
`~/.clickhouse-client/config.xml`. For example:

```xml
<config>
  <connections_credentials>
    <connection>
      <name>local</name>
      <hostname>127.0.0.1</hostname>
      <port>9000</port>
      <user>clickdb</user>
      <password from_env="CLICKHOUSE_PASSWORD" />
    </connection>
  </connections_credentials>
</config>
```

Set `CLICKHOUSE_PASSWORD` for this example. A password in the XML can also be
used directly or as a fallback when its `from_env` variable is unset.
`ClickHouse()` selects the profile named `default`. The ADBC connection uses
HTTP on port 8123, or HTTPS on 8443 when the profile sets `<secure>1</secure>`.
Use `http_port=` to override the HTTP(S) port. The XML `<port>` is for the
native client.

```python
import polars as pl

from polars_smart_cache import ClickHouse

chw = ClickHouse(connection_name="local")
table = chw("public.EXAMPLE")

result = table.filter(pl.col("CATEGORY") == "A").smart_cache(
    partition_by="CATEGORY",
    cache_key="clickhouse-example",
).collect()
```

Pass `database.table` on each call to select a database with the same profile.
The optional XML `<database>` supplies the database for unqualified table names
such as `chw("EXAMPLE")`.

## Development

```bash
uv sync
uv run --locked pytest
uv build --no-sources
```

The release workflow is run manually from `main`. It builds one
`py3-none-any` wheel and tests that wheel on Linux, Windows and macOS before
publication.
