import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from importlib.metadata import distribution
from pathlib import Path
from typing import BinaryIO


class MiprismError(Exception):
    """An error that can be reported directly to the CLI or TUI."""


class Cancelled(MiprismError):
    """An operation was cancelled by the user."""


def atomic_write(path: Path, data: str, *, durable: bool = True) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            if durable:
                os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def json_text(value: object, *, compact: bool = False) -> str:
    if compact:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def distribution_build(binding: str, native_version: str) -> str:
    package = distribution(binding)
    native_files = sorted(
        (str(file), file.hash.mode, file.hash.value)
        for file in package.files or ()
        if file.hash and any(suffix in file.name for suffix in (".so", ".dylib", ".pyd"))
    )
    encoded = json_text([binding, package.version, native_version, native_files], compact=True)
    return "sha256:" + hashlib.sha256(encoded.encode()).hexdigest()


def directory_sync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


@contextmanager
def file_lock(path: Path, *, blocking: bool = True) -> Iterator[BinaryIO]:
    with path.open("a+b") as handle:
        operation = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
        try:
            fcntl.flock(handle.fileno(), operation)
        except BlockingIOError as exc:
            raise MiprismError(f"Already in use: {path.parent}") from exc
        # Closing the FD releases the lock once any executor that inherited it has exited.
        yield handle
