import os
import platform
import re
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from uuid import uuid4

from miprism import __version__
from miprism.common import MiprismError
from miprism.protocol.models import Environment, Software, timestamp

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
class Constraints:
    cpu_ids: tuple[int, ...]
    numa_ids: tuple[int, ...] | None
    memory_kind: str
    memory_limit: int | None
    cpu_quota: float | None


def ancestors(group: Path):
    return (path for path in (group, *group.parents) if path.is_relative_to(CGROUP_MOUNT))


def resource_constraints(group: Path | None = None) -> Constraints:
    group = cgroup_path() if group is None else group
    memory_limits = []
    quotas = []
    memory_observed = False
    for path in ancestors(group):
        memory = read(path / "memory.max")
        if memory.isdigit():
            memory_limits.append(int(memory))
        memory_observed |= bool(memory)
        quota = read(path / "cpu.max").split()
        if len(quota) == 2 and quota[0].isdigit() and quota[1].isdigit() and int(quota[1]):
            quotas.append(int(quota[0]) / int(quota[1]))
    nodes = read(group / "cpuset.mems.effective")
    return Constraints(
        cpu_ids=tuple(sorted(os.sched_getaffinity(0))),
        numa_ids=tuple(sorted(id_set(nodes))) if nodes else None,
        memory_kind="finite" if memory_limits else "unlimited" if memory_observed else "unknown",
        memory_limit=min(memory_limits, default=None),
        cpu_quota=min(quotas, default=None),
    )


def virtualization() -> str | None:
    try:
        detected = subprocess.run(
            ["systemd-detect-virt"], capture_output=True, text=True, timeout=2, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    result = detected.stdout.strip()
    if detected.returncode == 1 and result == "none":
        return "bare_metal"
    if detected.returncode == 0 and re.fullmatch(r"[a-z][a-z0-9-]{0,24}", result):
        return result
    return None


@dataclass(frozen=True)
class Hardware:
    model: str
    logical_ids: tuple[int, ...]
    physical: tuple[Cpu, ...]
    memory_bytes: int
    memory_budget: int
    memory_nodes: frozenset[int]
    constraints: Constraints | None = None
    host_physical_cores: int | None = None
    host_logical_cpus: int | None = None
    sockets: int | None = None
    numa_nodes: int | None = None
    available_memory: int | None = None
    virtualized_as: str | None = None

    def environment(self) -> Environment:
        constraints = self.constraints
        release = platform.release()
        kernel = re.match(r"\d+\.\d+(?:\.\d+)?", release)
        model = self.model if re.fullmatch(r"[A-Za-z0-9 ()@.+_-]{1,200}", self.model) else None
        return Environment(
            environment_id=str(uuid4()),
            captured_at=timestamp(),
            os="Linux",
            architecture=platform.machine(),
            kernel=kernel[0] if kernel else None,
            cpu_model=model,
            host_physical_cores=self.host_physical_cores,
            host_logical_cpus=self.host_logical_cpus,
            available_physical_cores=len(self.physical),
            available_cpu_ids=list(self.logical_ids),
            sockets=self.sockets,
            numa_nodes=self.numa_nodes,
            available_numa_ids=list(constraints.numa_ids)
            if constraints and constraints.numa_ids is not None
            else None,
            memory_total_bytes=self.memory_bytes,
            memory_available_bytes=self.available_memory,
            cgroup_memory_limit_bytes=constraints.memory_limit if constraints else None,
            cgroup_memory_limit_kind=constraints.memory_kind if constraints else "unknown",
            cgroup_cpu_quota_cores=constraints.cpu_quota if constraints else None,
            virtualization=self.virtualized_as,
            runner=Software(name="miprism", version=__version__),
            execution_engine=Software(name="benchexec", version=version("BenchExec")),
            python_version=platform.python_version(),
        )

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
    constraints = resource_constraints(group)
    allowed = constraints.cpu_ids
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
    nodes = frozenset(constraints.numa_ids or ())
    meminfo = {
        key: int(value) * 1024
        for key, value in re.findall(r"^(\w+):\s+(\d+)\s+kB$", read(Path("/proc/meminfo")), re.M)
    }
    total = meminfo["MemTotal"]
    budget = min(total, meminfo.get("MemAvailable", total))
    for ancestor in ancestors(group):
        maximum = read(ancestor / "memory.max")
        if maximum.isdigit():
            budget = min(budget, max(0, int(maximum) - int(read(ancestor / "memory.current", "0"))))
    cpuinfo = read(Path("/proc/cpuinfo"))
    model = re.search(r"^model name\s*:\s*(.*)$", cpuinfo, re.M)
    online = id_set(read(CPU_SYSFS / "online"))
    topology = set()
    for identifier in online:
        path = CPU_SYSFS / f"cpu{identifier}" / "topology"
        socket, core = read(path / "physical_package_id"), read(path / "core_id")
        if not socket or not core:
            topology.clear()
            break
        topology.add((socket, read(path / "die_id", "0"), core))
    virtualized_as = virtualization()
    system_nodes = id_set(read(Path("/sys/devices/system/node/online")))
    return Hardware(
        model[1] if model else "Unknown",
        allowed,
        tuple(physical.values()),
        total,
        budget,
        nodes,
        constraints=constraints,
        host_physical_cores=len(topology) if topology and virtualized_as == "bare_metal" else None,
        host_logical_cpus=len(online) or None,
        sockets=len({socket for socket, _, _ in topology}) or None,
        numa_nodes=len(system_nodes) or None,
        available_memory=meminfo.get("MemAvailable"),
        virtualized_as=virtualized_as,
    )
