"""Read the task subtree created by BenchExec 3.38 from its parent Executor."""

import threading
import time
from pathlib import Path

from miprism.hardware import CGROUP_MOUNT
from miprism.protocol.models import SAFE_INT
from miprism.protocol.observability import INTERVAL_NS
from miprism.telemetry.journal import Journal


def counters(path: Path) -> dict[str, int]:
    try:
        return {
            key: int(value)
            for key, value in (line.split() for line in path.read_text().splitlines())
            if value.isdigit()
        }
    except (OSError, ValueError):
        return {}


def number(path: Path) -> int | None:
    try:
        value = path.read_text().strip()
        return int(value) if value.isdigit() else None
    except OSError:
        return None


def io_counters(path: Path) -> dict:
    try:
        data = path.read_text()
    except OSError:
        return {}
    totals = {"rbytes": 0, "wbytes": 0}
    for line in data.splitlines():
        for col in line.split()[1:]:
            key, _, value = col.partition("=")
            if key in totals and value.isdigit():
                totals[key] += int(value)
    return {"resource.io_read_bytes": totals["rbytes"], "resource.io_write_bytes": totals["wbytes"]}


class ResourceSampler:
    def __init__(self, path: Path, run_id: str, cpu_count: int):
        self.journal = Journal(path, "resource", run_id, ("resources",), worker=False)
        self.cpu_count = cpu_count
        self.thread = None
        self.stopped = threading.Event()
        self.previous = None
        self.group = None

    def start(self, group: Path):
        group = group.resolve()
        if not group.is_relative_to(CGROUP_MOUNT) or not (
            (group / "cpu.stat").is_file() and (group / "memory.current").is_file()
        ):
            self.journal.failed = True
            return
        self.group = group
        self.thread = threading.Thread(
            target=self.sample_periodically, name="miprism-cgroup", daemon=True
        )
        self.thread.start()

    def sample(self):
        now = self.journal.elapsed()
        group = self.group
        if group is None:
            return
        stat = counters(group / "cpu.stat")
        events = counters(group / "memory.events")
        values = {
            f"resource.cpu_{key}_ns": value * 1000
            for key in ("usage", "user", "system")
            if (value := stat.get(f"{key}_usec")) is not None
        }
        values.update(
            {
                "resource.memory_current_bytes": number(group / "memory.current"),
                "resource.memory_peak_bytes": number(group / "memory.peak"),
                "resource.oom_events": events.get("oom"),
                "resource.oom_kills": events.get("oom_kill"),
            }
        )
        if values["resource.memory_current_bytes"] is None or "resource.cpu_usage_ns" not in values:
            if group.exists():
                self.journal.skip("resources", 1)
            return
        values.update(io_counters(group / "io.stat"))
        cpu = values["resource.cpu_usage_ns"]
        if self.previous is not None:
            prev_cpu, prev_elapsed = self.previous
            if now > prev_elapsed and cpu >= prev_cpu:
                ratio = (cpu - prev_cpu) / (now - prev_elapsed)
                values["resource.cpu_utilization"] = ratio
                values["resource.cpu_allocation_fraction"] = ratio / self.cpu_count
        self.previous = cpu, now
        metrics = {
            key: value
            for key, value in values.items()
            if value is not None and 0 <= value <= SAFE_INT
        }
        self.journal.emit(
            "resources", "progress", "cgroup_v2", "cgroup", metrics=metrics, elapsed_ns=now
        )

    def sample_periodically(self):
        deadline = time.monotonic_ns()
        while not self.stopped.is_set():
            self.sample()
            deadline += INTERVAL_NS
            now = time.monotonic_ns()
            if now > deadline:
                skipped = (now - deadline) // INTERVAL_NS + 1
                self.journal.skip("resources", skipped)
                deadline += skipped * INTERVAL_NS
            self.stopped.wait(max(0, (deadline - time.monotonic_ns()) / 1e9))

    def finish(self):
        if not self.stopped.is_set():
            self.stopped.set()
            if self.thread is not None:
                self.thread.join(timeout=0.25)
                if not self.thread.is_alive():
                    self.sample()

    def close(self):
        self.finish()
        self.journal.close()
