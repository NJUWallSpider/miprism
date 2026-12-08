import os
import platform
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from miprism import __version__
from miprism.common import MiprismError

CGROUP_MOUNT = Path("/sys/fs/cgroup")
CPU_SYSFS = Path("/sys/devices/system/cpu")
REQUIRED_CONTROLLERS = frozenset({"cpu", "cpuset", "memory"})


def read(path: Path, default: str = "") -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return default


def cgroup_path() -> Path:
    for line in read(Path("/proc/self/cgroup")).splitlines():
        if line.startswith("0::"):
            relative = line.removeprefix("0::").lstrip("/")
            group = CGROUP_MOUNT / relative
            if group.is_dir():
                return group
            # Some container runtimes mount the delegated namespace at the mount root.
            if (CGROUP_MOUNT / "cgroup.controllers").is_file():
                return CGROUP_MOUNT
    raise MiprismError("A mounted cgroups v2 hierarchy is required")


def platform_check() -> None:
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise MiprismError("Benchmark execution requires Linux x86_64")
    cgroup_path()


def id_set(specification: str) -> set[int]:
    result = set()
    for part in specification.split(","):
        if not part:
            continue
        lo, separator, hi = part.partition("-")
        result.update(range(int(lo), int(hi) + 1) if separator else (int(lo),))
    return result


@dataclass(frozen=True)
class Cpu:
    id: int
    package: str
    die: str
    core: str
    node: int | None


@dataclass(frozen=True)
class Hardware:
    model: str
    logical_ids: tuple[int, ...]
    physical: tuple[Cpu, ...]
    memory_bytes: int
    memory_budget: int
    memory_nodes: frozenset[int]

    def snapshot(self) -> dict:
        try:
            benchexec = version("BenchExec")
        except PackageNotFoundError:
            benchexec = None
        return {
            "os": "Linux",
            "architecture": platform.machine(),
            "kernel": platform.release(),
            "cpu_model": self.model,
            "physical_cores": len(self.physical),
            "logical_cores": len(self.logical_ids),
            "sockets": len({cpu.package for cpu in self.physical}),
            "numa_nodes": len({cpu.node for cpu in self.physical if cpu.node is not None}),
            "memory_bytes": self.memory_bytes,
            "memory_budget_bytes": self.memory_budget,
            "available_cpu_ids": self.logical_ids,
            "physical_cpu_ids": [cpu.id for cpu in self.physical],
            "miprism_version": __version__,
            "benchexec_version": benchexec,
            "python_version": platform.python_version(),
        }

    def select(self, free: set[int], threads: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
        if len(free) < threads:
            return (), ()
        by_node = defaultdict(list)
        ordered = []
        for cpu in self.physical:
            if cpu.id in free:
                by_node[cpu.node].append(cpu.id)
                ordered.append(cpu.id)
        for node, choices in by_node.items():
            if len(choices) >= threads:
                return tuple(choices[:threads]), (node,) if node in self.memory_nodes else ()
        return tuple(ordered[:threads]), ()


def get_hardware() -> Hardware:
    platform_check()
    group = cgroup_path()
    allowed = tuple(sorted(os.sched_getaffinity(0)))
    physical = {}
    for identifier in allowed:
        path = CPU_SYSFS / f"cpu{identifier}"
        topology = path / "topology"
        package = read(topology / "physical_package_id", "0")
        die = read(topology / "die_id", "0")
        core = read(topology / "core_id", str(identifier))
        node = next(
            (int(p.name[4:]) for p in path.glob("node[0-9]*") if p.name[4:].isdigit()), None
        )
        physical.setdefault((package, die, core), Cpu(identifier, package, die, core, node))
    nodes = frozenset(id_set(read(group / "cpuset.mems.effective")))
    meminfo = {
        key: int(value) * 1024
        for key, value in re.findall(r"^(\w+):\s+(\d+)\s+kB$", read(Path("/proc/meminfo")), re.M)
    }
    total = meminfo["MemTotal"]
    budget = min(total, meminfo.get("MemAvailable", total))
    for ancestor in (group, *group.parents):
        if not ancestor.is_relative_to(CGROUP_MOUNT):
            break
        maximum = read(ancestor / "memory.max")
        if maximum.isdigit():
            budget = min(budget, max(0, int(maximum) - int(read(ancestor / "memory.current", "0"))))
    cpuinfo = read(Path("/proc/cpuinfo"))
    model = re.search(r"^model name\s*:\s*(.*)$", cpuinfo, re.M)
    return Hardware(
        model[1] if model else "Unknown", allowed, tuple(physical.values()), total, budget, nodes
    )
