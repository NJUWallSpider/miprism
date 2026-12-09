"""Isolated native solver and resource self-test entry point."""

import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Literal

from miprism.common import MiprismError, atomic_write, json_text
from miprism.config import Model, SolverName, SolverValue
from miprism.hardware import cgroup_path, read, resource_constraints
from miprism.protocol.models import Loading, ModelObservation, Phase, Remote
from miprism.solvers import (
    NativeOutput,
    NativeSolverError,
    SolverInfo,
    SolverProbe,
    adapter_for,
    normalize,
    probe,
)
from miprism.suites import Instance


class Job(Model):
    solver: SolverName
    expected_version: str
    threads: int
    parameters: dict[str, SolverValue]
    instance: Instance


class SelfTest(Model):
    probe: Literal["resources", "wall", "memory", "child"]


class Observation(Model):
    phase: Phase = "unknown"
    solver_version: str | None = None
    applied_parameters: dict[str, SolverValue] | None = None
    cpu_ids: tuple[int, ...] = ()
    numa_ids: tuple[int, ...] | None = None
    memory_limit_bytes: int | None = None
    model_loading: Loading = "unknown"
    remote_solving: Remote = "unknown"
    model: ModelObservation | None = None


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


def different_parameter(job: Job, actual: dict[str, SolverValue]) -> str | None:
    observed = {normalize(job.solver, key): value for key, value in actual.items()}
    for key, expected in job.parameters.items():
        if observed.get(normalize(job.solver, key)) != expected:
            return key
    return None


def solve(workdir: Path) -> int:
    error_code = "worker_crash"

    def observe(**updates) -> None:
        nonlocal observation
        observation = observation.model_copy(update=updates)
        atomic_write(workdir / "observation.json", observation.model_dump_json())

    def configured(phase: Phase, model: ModelObservation | None = None) -> None:
        applied = adapter.applied(job.parameters)
        mismatch = different_parameter(job, applied)
        observe(
            phase=observation.phase if mismatch else phase, applied_parameters=applied, model=model
        )
        if mismatch:
            raise MiprismError(f"{job.solver} reported a different applied value for {mismatch}")

    observation = Observation()
    try:
        try:
            resources = resource_constraints()
        except (MiprismError, OSError, ValueError):
            resources = None
        observe(
            phase="setup",
            cpu_ids=tuple(sorted(os.sched_getaffinity(0))),
            numa_ids=resources.numa_ids if resources else None,
            memory_limit_bytes=resources.memory_limit if resources else None,
        )
        job = Job.model_validate_json((workdir / "job.json").read_bytes())
        error_code = "solver_error"
        adapter = adapter_for(job.solver)
        observe(solver_version=adapter.version, remote_solving=adapter.remote_solving)
        if adapter.version != job.expected_version:
            error_code = "solver_version_mismatch"
            raise ValueError(f"{job.solver} version changed to {adapter.version}")
        error_code = "invalid_parameters"
        adapter.configure(job.parameters)
        configured("read_model")
        error_code = "invalid_model"
        model_path = stage_model(job.instance, workdir)
        loading = (
            "zip_staged"
            if job.instance.member is not None
            else "gzip"
            if model_path.suffix == ".gz"
            else "direct"
        )
        observe(model_loading=loading)
        info = adapter.read(model_path)
        error_code = "invalid_parameters"
        configured("solve", info)
        error_code = "solver_error"
        result = NativeOutput(data=adapter.solve(job.threads))
    except NativeSolverError as exc:
        result = NativeOutput(data=exc.result, error_code="solver_error", error=str(exc))
    except Exception as exc:
        if getattr(exc, "errno", None) == 10009:
            result = NativeOutput(
                error_code="license_error", error="Gurobi license could not be activated"
            )
        else:
            result = NativeOutput(
                error_code=error_code, error=f"{type(exc).__name__}: {exc}"[:1600]
            )
    else:
        observe(phase="finalize")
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
