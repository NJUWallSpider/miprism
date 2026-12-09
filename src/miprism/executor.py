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
    operation: Literal["solve", "self-test", "features"] = "solve"
    run_id: str | None = None
    observe: bool = False
    native_statistics: bool = False


class Measurement(Model):
    wall_time_s: float | None = None
    cpu_time_s: float | None = None
    peak_memory_bytes: int | None = None
    exit_code: int | None = None
    exit_signal: int | None = None
    termination_reason: str | None = None
    error: str | None = None
    finished_at: str | None = None


def stop_on_input(executor, finished: threading.Event, completion_fd: int) -> None:
    ready, _, _ = select.select([0, completion_fd], [], [])
    if completion_fd in ready:
        return
    os.read(0, 4096)
    # Stop requests received during startup must be applied again after
    # BenchExec has registered the subprocess.
    while not finished.is_set():
        executor.stop()
        finished.wait(0.1)


def execute(workdir: Path, spec: RunSpec) -> Measurement:
    from importlib.metadata import version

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
    if spec.observe and (spec.container or not spec.run_id or version("benchexec") != "3.38"):
        return Measurement(error="standard-v1 requires BenchExec 3.38 and recoverable non-container output")
    sampler = logs = statistics = None

    class ObservedRunExecutor(RunExecutor):
        def _setup_cgroups(self, *args, **kwargs):
            group = super()._setup_cgroups(*args, **kwargs)
            sampler.start(group.path)
            return group

        def _get_cgroup_measurements(self, *args, **kwargs):
            sampler.finish()
            return super()._get_cgroup_measurements(*args, **kwargs)

        def _setup_output_file(self, *args, **kwargs):
            return logs.open()

    runner_type = ObservedRunExecutor if spec.observe else RunExecutor
    executor = runner_type(use_namespaces=spec.container, **container)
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
                "feature-result.json",
            ],
        }
    finished = threading.Event()
    completion_fd, notify_fd = os.pipe()
    watcher = threading.Thread(
        target=stop_on_input, args=(executor, finished, completion_fd), daemon=True
    )
    watcher.start()
    try:
        if spec.observe:
            from miprism.telemetry.journal import start_clock
            from miprism.telemetry.log_capture import LogCapture, StatisticsCapture
            from miprism.telemetry.resource import ResourceSampler

            start_clock(workdir)
            sampler = ResourceSampler(workdir, spec.run_id, len(spec.cpus))
            logs = LogCapture(workdir)
            if spec.native_statistics:
                statistics = StatisticsCapture(workdir)
            # BenchExec may inspect this name after a crash. The real data uses
            # a pipe, so its crash handler must see a regular file here.
            (workdir / "worker.log").touch()
        measured = executor.execute_run(
            [sys.executable, "-m", "miprism.worker", spec.operation, str(workdir)],
            output_filename=str(workdir / "worker.log"),
            workingDir=str(workdir),
            cores=list(spec.cpus),
            memlimit=spec.memory,
            walltimelimit=spec.wall_limit,
            memory_nodes=list(spec.numa) if spec.numa else None,
            write_header=False,
            maxLogfileSize=None if spec.observe else 12000,
            **options,
        )
        finished_at = timestamp()
    finally:
        finished.set()
        os.close(notify_fd)
        watcher.join()
        os.close(completion_fd)
        if sampler is not None:
            sampler.close()
        if logs is not None:
            logs.close()
        if statistics is not None:
            statistics.close()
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
