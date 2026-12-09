"""Append-only staging journals. Producers never wait for disk writes."""

import json
import os
import queue
import threading
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from miprism.common import atomic_write, json_text
from miprism.protocol.observability import EVENT_LIMITS, IMPROVEMENT_WINDOW_NS, INTERVAL_NS


def time_namespace() -> str | None:
    try:
        return os.readlink("/proc/self/ns/time")
    except OSError:
        return None


def start_clock(path: Path) -> None:
    atomic_write(
        path / "clock.json",
        json_text(
            {
                "origin_ns": time.monotonic_ns(),
                "time_namespace": time_namespace(),
            },
            compact=True,
        ),
        durable=False,
    )


def clock_at(path: Path, *, worker: bool) -> tuple[int, str]:
    try:
        origin = json.loads((path / "clock.json").read_bytes())
        namespace = time_namespace()
        if not worker or (namespace is not None and namespace == origin["time_namespace"]):
            if 0 <= origin["origin_ns"] <= time.monotonic_ns():
                return origin["origin_ns"], "executor_monotonic_ns"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return time.monotonic_ns(), "worker_monotonic_ns" if worker else "executor_monotonic_ns"


class Journal:
    """One bounded producer queue with reserved space for lifecycle events."""

    def __init__(self, path: Path, name: str, run_id: str, kinds: tuple[str, ...], *, worker: bool):
        self.path, self.name, self.run_id = path, name, run_id
        self.origin, self.clock = clock_at(path, worker=worker)
        self.inbox = queue.Queue(maxsize=1024)
        self.lock = threading.Lock()
        self.ended = threading.Event()
        self.failed = False
        self.kinds = kinds
        self.stats = {
            kind: {
                "observed_count": 0,
                "written_count": 0,
                "coalesced_count": 0,
                "dropped_count": 0,
                "skipped_count": 0,
                "last_observed_elapsed_ns": None,
                "truncated": False,
            }
            for kind in kinds
        }
        self.received = defaultdict(int)
        self.window = -1
        self.improvements = {}
        self.previous_regular = -INTERVAL_NS
        self.last_snapshot = -INTERVAL_NS
        self.thread = threading.Thread(target=self.drain, name=f"miprism-{name}", daemon=True)
        self.thread.start()

    def elapsed(self) -> int:
        return max(0, time.monotonic_ns() - self.origin)

    def wants_progress(self) -> bool:
        return not self.failed and self.elapsed() - self.previous_regular >= INTERVAL_NS

    def _enqueue(self, row, *, critical=False):
        kind = row["stream"]
        stats = self.stats[kind]
        reserved = 8 if not critical else 1
        if self.received[kind] >= EVENT_LIMITS[kind] - reserved or (
            not critical and self.inbox.qsize() >= self.inbox.maxsize - 32
        ):
            stats["dropped_count"] += 1
            stats["truncated"] = True
        else:
            try:
                self.inbox.put_nowait(row)
            except queue.Full:
                stats["dropped_count"] += 1
                stats["truncated"] = True
            else:
                self.received[kind] += 1

    def _flush_improvements(self):
        buffered = sorted(
            (row for values in self.improvements.values() for row in values if row is not None),
            key=lambda row: row["elapsed_ns"],
        )
        self.improvements.clear()
        for row in buffered:
            self._enqueue(
                row, critical=row["event"] == "incumbent" and not self.received["progress"]
            )

    def emit(
        self,
        stream,
        event,
        source,
        scope,
        *,
        metrics=None,
        phase="unknown",
        epoch=0,
        span_id=None,
        solver_elapsed_s=None,
        warning=None,
        elapsed_ns=None,
    ):
        if self.failed or self.ended.is_set():
            return
        with self.lock:
            elapsed = self.elapsed() if elapsed_ns is None else elapsed_ns
            stats = self.stats[stream]
            stats["observed_count"] += 1
            stats["last_observed_elapsed_ns"] = elapsed
            row = {
                "run_id": self.run_id,
                "stream": stream,
                "event": event,
                "elapsed_ns": elapsed,
                "solver_elapsed_s": solver_elapsed_s,
                "source": source,
                "scope": scope,
                "phase": phase,
                "epoch": epoch,
                "span_id": span_id,
                "metrics": metrics or {},
                "precision": "display_rounded"
                if source.endswith("_log") or source.endswith(".log")
                else "native",
                "warning": warning,
            }
            if stream == "progress":
                window = elapsed // IMPROVEMENT_WINDOW_NS
                if window != self.window:
                    self._flush_improvements()
                    self.window = window
                if event in {"incumbent", "dual_bound"}:
                    first, last = self.improvements.get(event, (None, None))
                    if first is None:
                        self.improvements[event] = (row, None)
                    else:
                        if last is not None:
                            stats["coalesced_count"] += 1
                        self.improvements[event] = (first, row)
                    return
                if event == "progress" and elapsed - self.previous_regular < INTERVAL_NS:
                    stats["coalesced_count"] += 1
                    return
                if event == "progress":
                    self.previous_regular = elapsed
                self._flush_improvements()
            self._enqueue(row, critical=event in {"run_end", "run_start", "observation_warning"})

    def skip(self, stream: str, count: int):
        with self.lock:
            self.stats[stream]["skipped_count"] += count

    def write_metadata(self, *, complete):
        with self.lock:
            snapshot = {kind: dict(counters) for kind, counters in self.stats.items()}
        atomic_write(
            self.path / f"{self.name}.journal.json",
            json_text(
                {
                    "clock": self.clock,
                    "streams": snapshot,
                    "complete": complete,
                    "failed": self.failed,
                },
                compact=True,
            ),
            durable=False,
        )

    def drain(self):
        try:
            with ExitStack() as stack:
                files = {
                    kind: stack.enter_context(
                        (self.path / f"{kind}.raw.jsonl").open("wb", buffering=65536)
                    )
                    for kind in self.kinds
                }
                last_flush = self.elapsed()
                while not self.ended.is_set() or not self.inbox.empty():
                    try:
                        row = self.inbox.get(timeout=0.1)
                    except queue.Empty:
                        row = None
                    if row is not None:
                        kind = row["stream"]
                        self.stats[kind]["written_count"] += 1
                        row["seq"] = self.stats[kind]["written_count"]
                        files[kind].write(
                            json.dumps(row, separators=(",", ":"), allow_nan=False).encode() + b"\n"
                        )
                    now = self.elapsed()
                    with self.lock:
                        if now // IMPROVEMENT_WINDOW_NS > self.window:
                            self._flush_improvements()
                    if now - last_flush >= INTERVAL_NS or (
                        row is not None
                        and row["event"] in {"run_start", "phase_begin", "phase_end", "run_end"}
                    ):
                        for handle in files.values():
                            handle.flush()
                        if now - self.last_snapshot >= INTERVAL_NS:
                            self.write_metadata(complete=False)
                            self.last_snapshot = now
                        last_flush = now
                for handle in files.values():
                    handle.flush()
        except (OSError, ValueError, TypeError):
            self.failed = True
        finally:
            try:
                self.write_metadata(complete=not self.failed)
            except OSError:
                self.failed = True

    def close(self, timeout=1.0):
        with self.lock:
            self._flush_improvements()
            for kind, stats in self.stats.items():
                limit = EVENT_LIMITS[kind]
                if stats["truncated"] and self.received[kind] < limit:
                    source, scope = (
                        ("cgroup_v2", "cgroup") if kind == "resources" else ("worker", "global")
                    )
                    now = self.elapsed()
                    marker = {
                        "run_id": self.run_id,
                        "stream": kind,
                        "event": "observation_warning",
                        "elapsed_ns": now,
                        "source": source,
                        "scope": scope,
                        "precision": "native",
                        "warning": "truncated",
                    }
                    stats["observed_count"] += 1
                    stats["last_observed_elapsed_ns"] = now
                    try:
                        self.inbox.put_nowait(marker)
                    except queue.Full:
                        stats["dropped_count"] += 1
            self.ended.set()
            # Wake a writer that has already consumed the last event.
            try:
                self.inbox.put_nowait(None)
            except queue.Full:
                pass
        self.thread.join(timeout=timeout)


def latest_elapsed(path: Path) -> int | None:
    values = []
    for name in ("worker", "resource"):
        try:
            with (path / f"{name}.journal.json").open("rb") as handle:
                data = json.loads(handle.read(16384))
            if data.get("clock") == "executor_monotonic_ns":
                values.extend(
                    value
                    for row in data["streams"].values()
                    if type(value := row["last_observed_elapsed_ns"]) is int
                )
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return max(values, default=None)
