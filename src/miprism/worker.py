"""Isolated native solver and resource self-test entry point."""

import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Literal

from miprism.common import atomic_write, json_text
from miprism.config import Model, SolverName, SolverValue
from miprism.hardware import cgroup_path, read
from miprism.solvers import NativeOutput, SolverInfo, SolverProbe, adapter_for, probe
from miprism.suites import Instance


class Job(Model):
    solver: SolverName
    expected_version: str
    threads: int
    parameters: dict[str, SolverValue]
    instance: Instance


class SelfTest(Model):
    probe: Literal["resources", "wall", "memory", "child"]


def stage_model(instance: Instance, workdir: Path) -> Path:
    instance.check_source()
    if instance.member is None:
        return instance.path
    filename = "instance.mps.gz" if instance.member.endswith(".gz") else "instance.mps"
    local = workdir / filename
    with zipfile.ZipFile(instance.path) as archive:
        member = archive.getinfo(instance.member)
        if member.file_size != instance.staging_bytes:
            raise ValueError(f"ZIP member changed: {instance.member}")
        with archive.open(member) as source, local.open("xb") as output:
            shutil.copyfileobj(source, output, length=1024**2)
    return local


def solve(workdir: Path) -> int:
    try:
        job = Job.model_validate_json((workdir / "job.json").read_bytes())
        model_path = stage_model(job.instance, workdir)
        adapter = adapter_for(job.solver)
        if adapter.version != job.expected_version:
            raise ValueError(f"{job.solver} version changed to {adapter.version}")
        adapter.configure(job.parameters)
        info = adapter.read(model_path)
        atomic_write(workdir / "model.json", info.model_dump_json())
        result = NativeOutput(data=adapter.solve(job.threads))
    except Exception as exc:
        result = NativeOutput(error=f"{type(exc).__name__}: {exc}"[:1600])
    atomic_write(workdir / "native.json", result.model_dump_json())
    return 1 if result.error is not None else 0


def self_test(workdir: Path) -> int:
    request = SelfTest.model_validate_json((workdir / "self-test.json").read_bytes())
    if request.probe == "wall":
        time.sleep(20)
    elif request.probe == "memory":
        allocation = bytearray(256 * 1024**2)
        allocation[::4096] = b"x" * (len(allocation) // 4096)
    elif request.probe == "child":
        child = os.fork()
        if child == 0:
            os.setsid()
            time.sleep(20)
            os._exit(0)
        atomic_write(workdir / "child.json", json_text({"pid": child}))
        time.sleep(20)
    else:
        group = cgroup_path()
        maximum = read(group / "memory.max")
        atomic_write(
            workdir / "self-test-result.json",
            json_text(
                {
                    "cpu_ids": sorted(os.sched_getaffinity(0)),
                    "memory_limit_bytes": int(maximum) if maximum.isdigit() else None,
                }
            ),
        )
    return 0


def inspect(workdir: Path) -> int:
    request = SolverProbe.model_validate_json((workdir / "probe.json").read_bytes())
    try:
        result = probe(request)
    except Exception as exc:
        result = SolverInfo(name=request.solver.name, detail=f"{type(exc).__name__}: {exc}"[:1600])
    atomic_write(workdir / "probe-result.json", result.model_dump_json())
    return 0


def main() -> int:
    operation, folder = sys.argv[1:]
    return {"solve": solve, "inspect": inspect, "self-test": self_test}[operation](Path(folder))


if __name__ == "__main__":
    raise SystemExit(main())
