"""A host-side pipe sink that drains solver output even after disk or queue limits."""

import os
import queue
import select
import threading
import time
from pathlib import Path

from miprism.common import atomic_write, json_text
from miprism.protocol.observability import LOG_LIMIT
from miprism.telemetry.journal import clock_at

MAX_LINE = 8192
HEAD = LOG_LIMIT // 2
TAIL_SEGMENT = LOG_LIMIT // 4


class LogCapture:
    def __init__(self, path: Path):
        self.path = path
        self.inbox = queue.Queue(maxsize=128)
        self.dropped = 0
        self.truncated_lines = 0
        self.rotations = 0
        self.failed = False
        self.ended = threading.Event()
        self.origin, _ = clock_at(path, worker=False)
        self.read_fd, self.hold_fd = os.pipe()
        self.reader = threading.Thread(target=self.read, name="miprism-log-reader", daemon=True)
        self.writer = threading.Thread(target=self.write, name="miprism-log-writer", daemon=True)
        self.reader.start()
        self.writer.start()

    def enqueue(self, line):
        if self.failed:
            self.dropped += 1
            return
        elapsed = max(0, time.monotonic_ns() - self.origin)
        try:
            self.inbox.put_nowait(str(elapsed).encode() + b"\t" + line + b"\n")
        except queue.Full:
            self.dropped += 1

    def read(self):
        try:
            partial = bytearray()
            line_truncated = False
            with os.fdopen(self.read_fd, "rb", buffering=0) as source:
                while block := source.read(65536):
                    lines = block.split(b"\n")
                    for index, fragment in enumerate(lines):
                        if len(partial) + len(fragment) > MAX_LINE:
                            line_truncated = True
                        partial.extend(fragment[: MAX_LINE - len(partial)])
                        if index < len(lines) - 1:
                            self.enqueue(bytes(partial))
                            self.truncated_lines += line_truncated
                            partial.clear()
                            line_truncated = False
                if partial:
                    self.enqueue(bytes(partial))
                    self.truncated_lines += line_truncated
        except OSError:
            self.failed = True
        finally:
            self.ended.set()
            # EOF may arrive after the final line has already been consumed.
            # Wake the writer so an empty queue adds no tail latency to the run.
            try:
                self.inbox.put_nowait(None)
            except queue.Full:
                pass

    def write(self):
        try:
            output = (self.path / "solver.log.head").open("wb")
            tail = None
            written = 0
            last_flush = time.monotonic()
            try:
                while not self.ended.is_set() or not self.inbox.empty():
                    try:
                        line = self.inbox.get(timeout=0.1)
                    except queue.Empty:
                        line = None
                    if line and written + len(line) > (HEAD if tail is None else TAIL_SEGMENT):
                        output.close()
                        if tail is not None:
                            self.rotations += 1
                        tail = self.rotations % 2
                        output = (self.path / f"solver.log.tail{tail}").open("wb")
                        written = 0
                    if line is not None:
                        output.write(line)
                        written += len(line)
                    if time.monotonic() - last_flush >= 1:
                        output.flush()
                        last_flush = time.monotonic()
            finally:
                output.close()
        except OSError:
            self.failed = True

    def close(self):
        os.close(self.hold_fd)
        self.reader.join(timeout=1)
        self.writer.join(timeout=1)
        if self.reader.is_alive() or self.writer.is_alive():
            self.failed = True
        try:
            atomic_write(
                self.path / "solver.log.json",
                json_text(
                    {
                        "dropped": self.dropped,
                        "truncated_lines": self.truncated_lines,
                        "rotations": self.rotations,
                        "failed": self.failed,
                    },
                    compact=True,
                ),
                durable=False,
            )
        except OSError:
            self.failed = True

    def open(self):
        return os.fdopen(os.dup(self.hold_fd), "wb")


def log_segments(path: Path, rotations: int) -> list[Path]:
    files = [path / "solver.log.head"]
    first = rotations % 2
    files.extend(path / f"solver.log.tail{tail}" for tail in (1 - first, first))
    return [file for file in files if file.is_file() and not file.is_symlink()]


class StatisticsCapture:
    """Drain SCIP's native statistics outside the Worker and its Python GIL."""

    def __init__(self, path: Path):
        from miprism.protocol.observability import STATISTICS_LIMIT

        self.path = path
        self.output = path / "statistics.raw.json"
        self.fifo = path / "statistics.pipe"
        self.limit = STATISTICS_LIMIT
        self.truncated = False
        os.mkfifo(self.fifo, 0o600)
        self.read_fd = os.open(self.fifo, os.O_RDONLY | os.O_NONBLOCK)
        try:
            self.hold_fd = os.open(self.fifo, os.O_WRONLY | os.O_NONBLOCK)
        except OSError:
            os.close(self.read_fd)
            raise
        self.thread = threading.Thread(target=self.drain, name="miprism-statistics", daemon=True)
        self.thread.start()

    def drain(self):
        remaining = self.limit
        with os.fdopen(self.read_fd, "rb", buffering=0) as source:
            target = None
            try:
                while True:
                    if not select.select([source], [], [], 0.1)[0]:
                        continue
                    if (block := source.read(65536)) is None:
                        continue
                    if not block:
                        break
                    if not self.truncated:
                        try:
                            if target is None:
                                target = self.output.open("wb")
                            target.write(block[:remaining])
                            self.truncated = len(block) > remaining
                            remaining -= min(remaining, len(block))
                        except OSError:
                            self.truncated = True
            finally:
                if target is not None:
                    try:
                        target.close()
                    except OSError:
                        self.truncated = True

    def close(self):
        os.close(self.hold_fd)
        self.thread.join(timeout=1)
        if self.truncated or self.thread.is_alive():
            self.output.unlink(missing_ok=True)
        self.fifo.unlink(missing_ok=True)
