"""Reject ambiguous financial records before any field is selected."""
from __future__ import annotations

from contextlib import contextmanager
import csv
import fcntl
import os
import subprocess
import tempfile
from io import StringIO
import json
from pathlib import Path

# Check the written value before a float conversion could round it to a trade.
POSITION_PATTERN = r"[+-]?[01](?:\.0+)?"


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _invalid_number(_):
    raise ValueError("non-finite JSON number")


def parse_json(raw: str | bytes, *, parse_float=float):
    return json.loads(raw, object_pairs_hook=_unique, parse_constant=_invalid_number,
                      parse_float=parse_float)


def read_json(path: Path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or unsafe JSON file")
    return parse_json(path.read_bytes())


def in_directory(path: Path, directory: Path) -> bool:
    """Reserve protected names even on volumes where resolve() preserves case aliases."""
    target = Path(str(path.resolve()).casefold())
    return target.is_relative_to(str(directory.resolve()).casefold())


def private_destination(path: Path) -> bool:
    """Git ignores do not protect files that are already in the index."""
    target = path.resolve()
    for parent in target.parents:
        if (parent / ".git").exists():
            # A calling Git hook can point at another checkout or a temporary index.
            env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
            result = subprocess.run(["git", "-c", "core.excludesFile=" + os.devnull,
                                     "check-ignore", "-q", "--", "./" + str(target.relative_to(parent))],
                                    cwd=parent, env=env, stderr=subprocess.DEVNULL)
            return result.returncode == 0
    return True


def csv_source(path: Path) -> StringIO:
    """Use one byte snapshot for checking the shape and reading selected columns."""
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or unsafe CSV file")
    text = path.read_text(encoding="utf-8-sig")
    if "\x00" in text:
        raise ValueError("invalid CSV character")
    source = StringIO(text)
    rows = csv.reader(source, strict=True)
    try:
        header = next(rows, [])
        if not header or len(set(header)) != len(header) or not all(header):
            raise ValueError("missing or duplicate CSV column")
        if any(len(row) != len(header) for row in rows):
            raise ValueError("invalid CSV row width")
    except csv.Error as exc:
        raise ValueError("invalid CSV") from exc
    source.seek(0)
    return source


@contextmanager
def directory_writer(path: Path):
    """Lock the stable parent inode while its files are replaced."""
    directory = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(directory, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Paper tick already running in this directory") from exc
        yield directory
    finally:
        os.close(directory)


@contextmanager
def atomic_output(path: Path):
    """Stage beside the destination so replacement is atomic on its filesystem."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    os.close(fd)
    tmp = Path(name)
    try:
        yield tmp
        with tmp.open("rb") as file:
            os.fsync(file.fileno())
        os.replace(tmp, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        tmp.unlink(missing_ok=True)
