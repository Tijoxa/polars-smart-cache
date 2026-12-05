from __future__ import annotations

import errno
import json
import os
from collections.abc import Callable, Generator, Iterable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep, time
from typing import Any, TypedDict
from uuid import uuid4

import polars as pl
from dateutil.relativedelta import relativedelta

from ._partitions import CoverageScope


class Coverage(TypedDict):
    written_at: float
    files: list[str]
    scopes: list[CoverageScope]


class Manifest(TypedDict):
    signature: str
    coverage: dict[str, Coverage]
    obsolete: list[str]


class HiveStore:
    def __init__(
        self, data: Path, state: Path, signature: str, ttl: float | relativedelta | None
    ) -> None:
        self.data = data
        self.state = state
        self.signature = signature
        self.ttl = ttl
        self.schema_path = state / "schema.parquet"
        self.manifest_path = state / "manifest.json"

    @contextmanager
    def locked(self) -> Generator[None]:
        self.state.mkdir(parents=True, exist_ok=True)
        with (self.state / "lock").open("a+b") as lock:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                while True:
                    try:
                        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError as error:
                        if error.errno != errno.EACCES:
                            raise
                        sleep(0.05)
            else:
                import fcntl as _fcntl

                fcntl: Any = _fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            yield

    def load(self) -> Manifest:
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {"signature": self.signature, "coverage": {}, "obsolete": []}
        if manifest["signature"] != self.signature:
            raise ValueError(
                f"{self.data} already contains a different cache layout or source"
            )
        return manifest

    def files(self, manifest: Manifest, slot: str) -> list[Path] | None:
        entry = manifest["coverage"].get(slot)
        if entry is None:
            return None
        if self.ttl is not None:
            written_at = entry["written_at"]
            now = time()
            if isinstance(self.ttl, relativedelta):
                written = datetime.fromtimestamp(written_at, UTC)
                try:
                    expires = written + self.ttl
                except (OverflowError, ValueError):
                    # The positive calendar TTL extends beyond datetime.max.
                    pass
                else:
                    if datetime.fromtimestamp(now, UTC) >= expires:
                        return None
            elif now - written_at >= self.ttl:
                return None
        paths = [self._path(name) for name in entry["files"]]
        return paths if all(path.is_file() for path in paths) else None

    def publish(
        self,
        manifest: Manifest,
        slot: str,
        schema: pl.Schema,
        write: Callable[[Path], None],
        *,
        scopes: list[CoverageScope],
        replace: Iterable[str] = (),
    ) -> list[Path]:
        with TemporaryDirectory(dir=self.state) as temporary:
            stage = Path(temporary)
            output = stage / "output"
            output.mkdir()
            write(output)
            tag = uuid4().hex[:16]
            paths = []
            try:
                for file in sorted(output.rglob("*.parquet")):
                    relative = file.relative_to(output).with_stem(f"{tag}-{file.stem}")
                    target = self._path(relative.as_posix())
                    target.parent.mkdir(parents=True, exist_ok=True)
                    file.replace(target)
                    paths.append(target)
                if not self.schema_path.is_file():
                    empty = stage / "schema.parquet"
                    pl.DataFrame(schema=schema).write_parquet(empty)
                    empty.replace(self.schema_path)
                for obsolete in {*replace, slot}:
                    previous = manifest["coverage"].pop(obsolete, None)
                    if previous is not None:
                        manifest["obsolete"].extend(previous["files"])
                manifest["coverage"][slot] = {
                    "written_at": time(),
                    "files": [p.relative_to(self.data).as_posix() for p in paths],
                    "scopes": scopes,
                }
                self._save(manifest, stage / "manifest.json")
            except BaseException:
                for path in paths:
                    self._remove(path)
                raise
        return paths

    @contextmanager
    def reader(
        self, prepare: Callable[[Manifest], list[Path]]
    ) -> Generator[list[Path]]:
        with self.locked():
            manifest = self.load()
            paths = prepare(manifest)
            self._prune(manifest)
            lease = self.state / f"reader-{uuid4().hex}"
            lease.touch()
        try:
            yield paths
        finally:
            with self.locked():
                lease.unlink(missing_ok=True)
                self._prune(self.load())

    def _prune(self, manifest: Manifest) -> None:
        if (
            not manifest["obsolete"]
            or next(self.state.glob("reader-*"), None) is not None
        ):
            return
        for name in manifest["obsolete"]:
            self._remove(self._path(name))
        manifest["obsolete"].clear()
        with TemporaryDirectory(dir=self.state) as temporary:
            self._save(manifest, Path(temporary) / "manifest.json")

    def _save(self, manifest: Manifest, staged: Path) -> None:
        staged.write_text(json.dumps(manifest), encoding="utf-8")
        staged.replace(self.manifest_path)

    def _path(self, relative: str) -> Path:
        path = self.data / relative
        if not path.resolve().is_relative_to(self.data.resolve()) or path == self.data:
            raise ValueError("Cache file must stay within its table directory")
        return path

    def _remove(self, path: Path) -> None:
        path.unlink(missing_ok=True)
        for parent in path.parents:
            if parent == self.data:
                break
            try:
                parent.rmdir()
            except OSError:
                break
