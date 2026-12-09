"""Run one BenchExec invocation in a process separate from the controller."""

import logging
import os
import select
import sys
import threading
from pathlib import Path
from typing import Literal

from miprism.common import atomic_write
from miprism.config import Model
from miprism.protocol.models import timestamp
from miprism.solvers import finite


class RunSpec(Model):
    cpus: tuple[int, ...]
    numa: tuple[int, ...] = ()
    memory: int
    wall_limit: int
    container: bool
    active_jobs_at_start: int | None = None
    operation: Literal["solve", "self-test"] = "solve"


class Measurement(Model):
    wall_time_s: float | None = None
    cpu_time_s: float | None = None
    peak_memory_bytes: int | None = None
    exit_code: int | None = None
    exit_signal: int | None = None
    termination_reason: str | None = None
    error: str | None = None
    finished_at: str | None = None


def stop_on_input(executor, finished: threading.Event) -> None:
    while not finished.is_set():
        if select.select([0], [], [], 0.1)[0]:
            os.read(0, 4096)
            # If stopped during startup, keep applying the stop until BenchExec
            # has registered its subprocess and finished reaping it.
            while not finished.is_set():
                executor.stop()
                finished.wait(0.1)
            return


def execute(workdir: Path, spec: RunSpec) -> Measurement:
    from benchexec.containerexecutor import DIR_OVERLAY, DIR_READ_ONLY
    from benchexec.runexecutor import RunExecutor

    if select.select([0], [], [], 0)[0]:
        return Measurement(termination_reason="killed")
    container = {}
    if spec.container:
        container = {
            "dir_modes": {"/": DIR_READ_ONLY, str(workdir): DIR_OVERLAY},
            "network_access": False,
        }
    executor = RunExecutor(use_namespaces=spec.container, **container)
    required = ("cpu", "cpuset", "memory")
    missing = [resource for resource in required if resource not in executor.cgroups]
    if missing:
        return Measurement(error="Missing cgroups v2 delegation for " + ", ".join(missing))
    options = {}
    if spec.container:
        options = {
            "output_dir": str(workdir / "output"),
            "result_files_patterns": [
                "observation.json",
                "native.json",
                "self-test-result.json",
                "child.json",
            ],
        }
    finished = threading.Event()
    watcher = threading.Thread(target=stop_on_input, args=(executor, finished), daemon=True)
    watcher.start()
    try:
        measured = executor.execute_run(
            [sys.executable, "-m", "miprism.worker", spec.operation, str(workdir)],
            output_filename=str(workdir / "worker.log"),
            workingDir=str(workdir),
            cores=list(spec.cpus),
            memlimit=spec.memory,
            walltimelimit=spec.wall_limit,
            memory_nodes=list(spec.numa) if spec.numa else None,
            write_header=False,
            maxLogfileSize=12000,
            **options,
        )
        finished_at = timestamp()
    finally:
        finished.set()
        watcher.join()
    code = measured.get("exitcode")
    return Measurement(
        wall_time_s=finite(measured.get("walltime")),
        cpu_time_s=finite(measured.get("cputime")),
        peak_memory_bytes=measured.get("memory"),
        exit_code=code.value if code is not None else None,
        exit_signal=code.signal if code is not None else None,
        termination_reason=measured.get("terminationreason"),
        finished_at=finished_at,
    )


def main() -> int:
    folder, cgroup, lock_fd = sys.argv[1:]
    if lock_fd != "-":
        try:
            os.set_inheritable(int(lock_fd), False)
        except OSError:
            pass
    workdir = Path(folder)
    logging.basicConfig(level=logging.WARNING)
    try:
        if cgroup != "-":
            (Path(cgroup) / "cgroup.procs").write_text(str(os.getpid()))
        spec = RunSpec.model_validate_json((workdir / "spec.json").read_bytes())
        result = execute(workdir, spec)
    except (Exception, SystemExit) as exc:
        result = Measurement(error=f"BenchExec: {exc}"[:1600])
    atomic_write(workdir / "measurements.json", result.model_dump_json())
    return 1 if result.error else 0


if __name__ == "__main__":
    raise SystemExit(main())
