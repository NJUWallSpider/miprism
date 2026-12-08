import fcntl
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import BinaryIO


class MiprismError(Exception):
    """An error that can be reported directly to the CLI or TUI."""


class Cancelled(MiprismError):
    """An operation was cancelled by the user."""


def atomic_write(path: Path, data: str) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", prefix=f".{path.name}.", dir=path.parent, delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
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
