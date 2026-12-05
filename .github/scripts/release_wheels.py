"""Publish new Python distribution versions as GitHub Release assets."""

import json
import os
import subprocess
import sys
import tempfile
import tomllib
from email import message_from_bytes
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

PROJECT = Path("pyproject.toml")


def gh(*args: str) -> str:
    return subprocess.check_output(["gh", *args], encoding="utf-8").strip()


def releases(repository: str) -> dict:
    pages = json.loads(
        gh("api", "--paginate", "--slurp", f"repos/{repository}/releases?per_page=100")
    )
    return {release["tag_name"]: release for page in pages for release in page}


def project_metadata() -> dict:
    return tomllib.loads(PROJECT.read_text(encoding="utf-8"))["project"]


def tag_name(name: str, version: str) -> str:
    return f"{name}-v{version}"


def plan(repository: str) -> None:
    project = project_metadata()
    version = project["version"]
    release = releases(repository).get(tag_name(project["name"], version))
    if release is not None and not release["draft"]:
        version = ""
    with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as output:
        print(f"version={version}", file=output)


def wheel_asset(name: str, version: str, requires_python: str) -> Path:
    stem = f"{name.replace('-', '_')}-{version}"
    wheel = Path("dist") / f"{stem}-py3-none-any.whl"
    with ZipFile(wheel) as archive:
        metadata = message_from_bytes(archive.read(f"{stem}.dist-info/METADATA"))
        tags = message_from_bytes(archive.read(f"{stem}.dist-info/WHEEL"))
    if (
        metadata["Name"] != name
        or metadata["Version"] != version
        or metadata["Requires-Python"] != requires_python
        or tags["Root-Is-Purelib"] != "true"
        or tags.get_all("Tag") != ["py3-none-any"]
    ):
        raise ValueError(f"Unexpected distribution metadata in {wheel}")
    return wheel


def publish(repository: str, commit: str, version: str, existing_tag: str = "") -> None:
    project = project_metadata()
    if project["version"] != version:
        raise ValueError(
            f"Expected project version {project['version']}, got {version}"
        )
    name = project["name"]
    requires_python = project["requires-python"]
    tag = tag_name(name, version)
    if existing_tag:
        if existing_tag != tag:
            raise ValueError(f"Expected project tag {tag}, got {existing_tag}")
        ref = quote(f"refs/tags/{tag}", safe="")
        tag_commit = gh("api", f"repos/{repository}/commits/{ref}", "--jq", ".sha")
        if tag_commit != commit:
            raise ValueError(f"Tag {tag} points to {tag_commit}, expected {commit}")

    release = releases(repository).get(tag)
    if release is not None:
        if not release["draft"]:
            return
        if not existing_tag and release["target_commitish"] != commit:
            raise ValueError(
                f"Draft {tag} targets {release['target_commitish']}, expected {commit}"
            )

    wheel = wheel_asset(name, version, requires_python)
    with tempfile.TemporaryDirectory() as directory:
        metadata = Path(directory) / "wheel-index.json"
        metadata.write_text(
            json.dumps(
                {
                    "name": name,
                    "version": version,
                    "requires-python": requires_python,
                    "wheels": [wheel.name],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        files = [wheel, metadata]
        if release is None:
            target = ("--verify-tag",) if existing_tag else ("--target", commit)
            gh(
                "release",
                "create",
                tag,
                *(str(file) for file in files),
                "--repo",
                repository,
                "--draft",
                *target,
                "--title",
                f"{name} {version}",
                "--notes",
                "Pure Python wheel for Windows, Linux, and macOS.",
            )
        else:
            uploaded = {
                asset["name"]
                for asset in release["assets"]
                if asset["state"] == "uploaded"
            }
            missing = [str(file) for file in files if file.name not in uploaded]
            if missing:
                gh(
                    "release",
                    "upload",
                    tag,
                    *missing,
                    "--repo",
                    repository,
                    "--clobber",
                )
    backfill = ("--verify-tag", "--latest=false") if existing_tag else ()
    print(
        gh("release", "edit", tag, "--draft=false", "--repo", repository, *backfill),
        flush=True,
    )


if __name__ == "__main__":
    repository = os.environ["GITHUB_REPOSITORY"]
    match sys.argv[1:]:
        case ["plan"]:
            plan(repository)
        case ["publish"]:
            publish(
                repository,
                os.environ.get("RELEASE_COMMIT") or os.environ["GITHUB_SHA"],
                os.environ["RELEASE_VERSION"],
                os.environ.get("RELEASE_TAG", ""),
            )
        case _:
            sys.exit("Usage: release_wheels.py plan|publish")
