import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from miprism.common import MiprismError, atomic_write, json_text
from miprism.executor import Measurement, RunSpec
from miprism.features.reader import FeatureJob
from miprism.hardware import CGROUP_MOUNT, REQUIRED_CONTROLLERS, Hardware, cgroup_path, read
from miprism.worker import Job, SelfTest

SELF_TEST_MEMORY = 64 * 1024**2
DELEGATION_HELP = (
    "BenchExec needs delegated cpu, cpuset and memory controllers. "
    "Run miprism from a delegated cgroups v2 scope, or have your administrator "
    "enable cpuset delegation for the systemd user manager."
)


@dataclass
class Running:
    process: subprocess.Popen
    folder: tempfile.TemporaryDirectory
    group: Path | None
    unit: str | None
    stop_requested: bool = False
    exit_fd: int | None = None

    @property
    def path(self) -> Path:
        return Path(self.folder.name)

    def result_file(self, name: str) -> Path:
        return worker_artifact(self.path, name)

    def stop(self) -> None:
        if self.stop_requested:
            return
        self.stop_requested = True
        if self.process.stdin is not None:
            self.process.stdin.close()

    def result(self) -> Measurement:
        self.process.wait()
        result_path = self.path / "measurements.json"
        if result_path.is_file():
            result = Measurement.model_validate_json(result_path.read_bytes())
            if result.termination_reason == "failed" and not result.error:
                result = result.model_copy(update={"error": self.diagnostic_log() or None})
            return result
        return Measurement(
            error=self.diagnostic_log() or f"Executor exited with status {self.process.returncode}"
        )

    def diagnostic_log(self) -> str:
        with (self.path / "executor.log").open("rb") as log:
            return log.read(1600).decode(errors="replace").strip()

    def close(self, *, preserve: bool = False) -> None:
        if self.process.poll() is None:
            self.stop()
            self.process.wait()
        if self.process.stdin is not None:
            self.process.stdin.close()
        if self.exit_fd is not None:
            os.close(self.exit_fd)
            self.exit_fd = None
        if self.group is not None:
            clean_cgroup(self.group)
        elif self.unit is not None and not (self.path / "measurements.json").is_file():
            stop_scope(self.unit)
        if not preserve:
            self.folder.cleanup()


def clean_cgroup(group: Path) -> None:
    if not group.exists():
        return
    if read(group / "cgroup.events").startswith("populated 1"):
        (group / "cgroup.kill").write_text("1")
    for attempt in range(50):
        try:
            for directory, _, _ in os.walk(group, topdown=False):
                Path(directory).rmdir()
            return
        except OSError:
            if attempt == 49:
                raise
            time.sleep(0.02)


def worker_artifact(folder: Path, name: str) -> Path:
    output = folder / "output" / name
    return output if output.is_file() else folder / name


def stop_scope(unit: str) -> None:
    stopped = subprocess.run(
        ["systemctl", "--user", "stop", unit], capture_output=True, timeout=10, check=False
    )
    if stopped.returncode:
        status = subprocess.run(
            ["systemctl", "--user", "show", "-p", "LoadState", "--value", unit],
            capture_output=True,
            timeout=10,
            check=False,
        )
        if status.stdout.strip() != b"not-found":
            raise MiprismError(f"Could not confirm cleanup of scope {unit}")


def clean_abandoned(folder: Path, run_id: str) -> None:
    marker = folder / "lease.json"
    if not marker.is_file():
        # The launch can only occur after writing this marker.
        return
    data = json.loads(marker.read_bytes())
    name = f"miprism-{uuid.UUID(run_id).hex}"
    if data["group"] is not None:
        group = Path(data["group"]).resolve()
        if group.name != name or not group.is_relative_to(CGROUP_MOUNT):
            raise MiprismError("Invalid cgroup in abandoned worker metadata")
        clean_cgroup(group)
    elif data["unit"] == f"{name}.scope":
        stop_scope(data["unit"])
    else:
        raise MiprismError("Invalid scope in abandoned worker metadata")


class Engine:
    def __init__(self) -> None:
        self.root = self.private_root()

    @staticmethod
    def private_root() -> Path | None:
        # RunExecutor can use a dedicated already-delegated scope as-is. Keep
        # each child executor in a sibling cgroup so their initialization cannot race.
        group = cgroup_path()
        controllers = set(read(group / "cgroup.controllers").split())
        if not REQUIRED_CONTROLLERS <= controllers:
            return None
        if not os.access(group / "cgroup.subtree_control", os.W_OK):
            return None
        if read(group / "cgroup.procs").split() != [str(os.getpid())]:
            return None
        from benchexec.cgroups import Cgroups

        cgroups = Cgroups.initialize(allowed_versions=[2])
        return (
            cgroups.path
            if all(controller in cgroups for controller in REQUIRED_CONTROLLERS)
            else None
        )

    def launch(
        self,
        root: Path,
        spec: RunSpec,
        request: Job | SelfTest | FeatureJob,
        lock_fd: int | None = None,
        *,
        run_id: str | None = None,
    ) -> Running:
        folder = tempfile.TemporaryDirectory(
            prefix=f"task-{run_id}-" if run_id else "task-",
            dir=root,
            delete=run_id is None,
        )
        directory = Path(folder.name).resolve()
        identifier = uuid.UUID(run_id).hex if run_id else uuid.uuid4().hex
        group = self.root / f"miprism-{identifier}" if self.root is not None else None
        unit = None if group is not None else f"miprism-{identifier}.scope"
        try:
            if run_id is not None:
                atomic_write(
                    directory / "lease.json",
                    json_text({"group": str(group) if group else None, "unit": unit}),
                )
            atomic_write(directory / "spec.json", spec.model_dump_json())
            request_name = {"solve": "job.json", "self-test": "self-test.json", "features": "feature-job.json"}[spec.operation]
            atomic_write(directory / request_name, request.model_dump_json())
            command = [
                sys.executable,
                "-m",
                "miprism.executor",
                str(directory),
                str(group) if group is not None else "-",
                str(lock_fd) if lock_fd is not None else "-",
            ]
            if group is not None:
                group.mkdir()
            else:
                if shutil.which("systemd-run") is None:
                    raise MiprismError(DELEGATION_HELP)
                command = [
                    "systemd-run",
                    "--user",
                    "--scope",
                    "--quiet",
                    f"--unit={unit}",
                    "-p",
                    "Delegate=yes",
                    *command,
                ]
            with (directory / "executor.log").open("xb") as log:
                feature_env = None
                if spec.operation == "features":
                    feature_env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.PIPE,
                    stdout=log,
                    stderr=log,
                    start_new_session=True,
                    pass_fds=(lock_fd,) if lock_fd is not None else (),
                    env=feature_env,
                )
        except BaseException:
            if group is not None:
                clean_cgroup(group)
            folder.cleanup()
            raise
        exit_fd = None
        if run_id is not None and hasattr(os, "pidfd_open"):
            try:
                exit_fd = os.pidfd_open(process.pid)
            except OSError:
                pass  # Older kernels or restricted process scopes can still be polled.
        return Running(process, folder, group, unit, exit_fd=exit_fd)

    def verify(
        self, hardware: Hardware, *, container: bool = False, check_wall: bool = False,
        observe: bool = False,
    ) -> dict:
        if not hardware.physical or hardware.memory_budget < SELF_TEST_MEMORY:
            raise MiprismError(
                "The BenchExec self-test requires a CPU and 64 MiB of available memory"
            )
        cpus, nodes = hardware.select({cpu.id for cpu in hardware.physical}, 1)
        with tempfile.TemporaryDirectory(prefix="miprism-doctor-") as directory:
            root = Path(directory)
            spec = RunSpec(
                cpus=cpus,
                numa=nodes,
                memory=SELF_TEST_MEMORY,
                wall_limit=10,
                container=container,
                operation="self-test",
                observe=observe,
                run_id=str(uuid.uuid4()) if observe else None,
            )
            runner = self.launch(root, spec, SelfTest(probe="resources"))
            try:
                result = runner.result()
                if result.error or result.exit_code != 0 or result.termination_reason:
                    extra = result.error or result.termination_reason or result.exit_code
                    guidance = f"\n{DELEGATION_HELP}" if self.root is None else ""
                    raise MiprismError(f"BenchExec self-test failed: {extra}{guidance}")
                values = json.loads(runner.result_file("self-test-result.json").read_bytes())
                if (
                    values["cpu_ids"] != list(cpus)
                    or values["memory_limit_bytes"] != SELF_TEST_MEMORY
                ):
                    raise MiprismError("BenchExec affinity or the memory limit was not applied")
                if (
                    result.wall_time_s is None
                    or result.cpu_time_s is None
                    or result.peak_memory_bytes is None
                ):
                    raise MiprismError(
                        "BenchExec did not report wall time, CPU time and peak memory"
                    )
                if observe:
                    probe = json.loads((runner.path / "resource.journal.json").read_bytes())
                    if probe["failed"] or not probe["streams"]["resources"]["written_count"]:
                        raise MiprismError("BenchExec cgroup resource observation probe failed")
            except OSError as exc:
                raise MiprismError(f"Cannot read BenchExec self-test output: {exc}") from exc
            finally:
                runner.close()
            if check_wall:
                wall = self.diagnostic(root, spec, "wall")
                if wall.termination_reason != "walltime":
                    raise MiprismError(f"BenchExec did not enforce the wall clock limit: {wall}")
        return result.model_dump(mode="json")

    def diagnostic(
        self, root: Path, spec: RunSpec, kind: Literal["wall", "memory", "child"]
    ) -> Measurement:
        limit = 10 if kind == "memory" else 1
        runner = self.launch(
            root, spec.model_copy(update={"wall_limit": limit}), SelfTest(probe=kind)
        )
        try:
            return runner.result()
        finally:
            runner.close()
