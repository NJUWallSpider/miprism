import hashlib
import shutil
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from miprism.common import Cancelled, MiprismError, file_lock, json_text
from miprism.engine import Engine, Running
from miprism.executor import Measurement, RunSpec
from miprism.hardware import Hardware
from miprism.planner import Plan, Task, check_budget, validate_solvers
from miprism.solvers import ModelInfo, NativeOutput
from miprism.storage import (
    State,
    create_experiment,
    open_state,
    read_plan,
    solver_counts,
)
from miprism.suites import reverify

UNKNOWN_MODEL = dict.fromkeys(ModelInfo.model_fields)
UNKNOWN_NATIVE = dict.fromkeys(
    (
        "native_status",
        "solver_runtime_s",
        "has_solution",
        "primal_bound",
        "dual_bound",
        "relative_gap",
    )
)


@dataclass(frozen=True)
class Active:
    task: Task
    attempt: int
    record: dict
    runner: Running
    started: float


@dataclass(frozen=True)
class Progress:
    path: Path
    counts: dict[str, int]
    solver_counts: Counter
    active: tuple[dict, ...]
    recent: tuple[dict, ...]
    stopping: bool

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def done(self) -> int:
        return self.counts["completed"] + self.counts["failed"]


@dataclass(frozen=True)
class RunOutcome:
    path: Path
    counts: dict[str, int]
    stopped: bool

    @property
    def code(self) -> int:
        return 130 if self.stopped else 1 if self.counts["failed"] else 0


def environment_for(hardware: Hardware) -> dict:
    environment = hardware.snapshot()
    identity = hashlib.sha256(json_text(environment, compact=True).encode()).hexdigest()
    return {"environment_id": identity, **environment}


def record_for(
    path: Path, plan: Plan, task: Task, environment_id: str, spec: RunSpec, parallel: int
) -> dict:
    instance = plan.instances[task.instance_index]
    return {
        "schema_version": 1,
        "experiment_id": path.name,
        "task_id": task.id,
        "environment_id": environment_id,
        "instance": {
            "name": instance.name,
            "sha256": instance.sha256,
            "suite": plan.suite,
            "suite_version": plan.suite_version,
            "bytes": instance.bytes,
            **UNKNOWN_MODEL,
        },
        "solver": {
            "name": task.solver,
            "version": plan.solvers[task.solver].version,
            "parameters": task.parameters,
            "threads": task.threads,
            "seed": task.seed,
        },
        "execution": {
            "engine": "benchexec",
            "container": spec.container,
            "cpu_ids": spec.cpus,
            "numa_nodes": spec.numa,
            "parallel_jobs": parallel,
            "memory_limit_bytes": spec.memory,
            "wall_limit_s": spec.wall_limit,
            "solver_time_limit_s": plan.config.benchmark.time_limit,
            **Measurement().model_dump(mode="json", exclude={"error"}),
        },
        "result": {
            "execution_status": "running",
            "solver_status": "unknown",
            **UNKNOWN_NATIVE,
            "error": None,
        },
    }


def finish_record(
    record: dict,
    measurement: Measurement,
    native: NativeOutput | None,
    model: ModelInfo | None,
    stopped: bool,
) -> None:
    record["execution"].update(measurement.model_dump(mode="json", exclude={"error"}))
    if model is not None:
        record["instance"].update(model.model_dump(mode="json"))
        record["instance"]["statistics_source"] = record["solver"]["name"]
    payload = native.data if native else None
    if payload is not None:
        record["result"].update(payload.model_dump(mode="json"))
    if (
        measurement.exit_code == 0
        and not measurement.termination_reason
        and not measurement.error
        and payload is not None
    ):
        status = "completed"
        error = None
    elif stopped and measurement.termination_reason in {None, "killed"}:
        status = "interrupted"
        error = None
        record["execution"]["termination_reason"] = "user_interrupt"
    else:
        status = "failed"
        error = (
            measurement.error
            or (native.error if native else None)
            or measurement.termination_reason
            or f"Worker returned no result (exit={measurement.exit_code}, signal={measurement.exit_signal})"
        )
    record["result"].update(execution_status=status, error=error)


def finish_active(state: State, active: Active) -> None:
    runner = active.runner
    model_path = runner.result_file("model.json")
    native_path = runner.result_file("native.json")
    model = None
    native = None
    try:
        measurement = runner.result()
    except (OSError, ValueError) as exc:
        measurement = Measurement(error=f"Invalid Executor result: {exc}")
    try:
        if model_path.is_file():
            model = ModelInfo.model_validate_json(model_path.read_bytes())
        if native_path.is_file():
            native = NativeOutput.model_validate_json(native_path.read_bytes())
    except (OSError, ValueError) as exc:
        measurement = measurement.model_copy(update={"error": f"Invalid Worker result: {exc}"})
    finish_record(active.record, measurement, native, model, runner.stop_requested)
    state.finish(active.task.id, active.attempt, active.record)


def make_progress(
    path: Path,
    state: State,
    active: dict[int, Active],
    outcomes: Counter,
    recent: deque,
    stop: threading.Event,
) -> Progress:
    return Progress(
        path,
        state.counts(),
        outcomes.copy(),
        tuple(
            {
                "instance": run.record["instance"]["name"],
                "solver": run.task.solver,
                "cpu_ids": run.record["execution"]["cpu_ids"],
                "elapsed": time.monotonic() - run.started,
            }
            for run in active.values()
        ),
        tuple(recent),
        stop.is_set(),
    )


def schedule(
    path: Path,
    plan: Plan,
    hardware: Hardware,
    engine: Engine,
    environment: dict,
    stop: threading.Event,
    update: Callable[[Progress], None] = lambda _: None,
    *,
    retry_failed: bool = False,
    lease: BinaryIO | None = None,
) -> RunOutcome:
    lock_context = (
        file_lock(path / ".run.lock", blocking=False) if lease is None else nullcontext(lease)
    )
    with lock_context as lock, open_state(path) as state:
        # Any executor that inherited the previous controller's lease has exited.
        state.recover()
        with state.connection:
            state.add_environment(environment)
        previous = state.records()
        latest = {record["task_id"]: record for record in previous}
        outcomes = solver_counts(previous)
        recent = deque(sorted(previous, key=lambda item: item["finished_at"])[-10:], maxlen=10)
        ids = state.pending(retry_failed)
        pending = deque(task for task in plan.tasks if task.id in ids)
        active: dict[int, Active] = {}
        benchmark = plan.config.benchmark
        memory_slots = hardware.memory_budget // benchmark.memory_bytes
        slots = min(plan.config.execution.jobs, memory_slots)
        cpu_ids = {cpu.id for cpu in hardware.physical}
        workdir = path / ".workers"
        for residue in workdir.glob("task-*"):
            if residue.is_dir() and not residue.is_symlink():
                shutil.rmtree(residue)

        def committed(record: dict) -> None:
            old = latest.get(record["task_id"])
            if old and old["result"]["execution_status"] == "completed":
                outcomes[old["result"]["solver_status"]] -= 1
            if record["result"]["execution_status"] == "completed":
                outcomes[record["result"]["solver_status"]] += 1
            latest[record["task_id"]] = record
            recent.append(record)

        last_update = 0.0
        try:
            while pending or active:
                if stop.is_set():
                    for item in active.values():
                        if item.runner.process.poll() is None:
                            item.runner.stop()
                for task_id, item in tuple(active.items()):
                    if item.runner.process.poll() is not None:
                        try:
                            finish_active(state, item)
                            committed(item.record)
                        finally:
                            item.runner.close()
                            del active[task_id]
                if stop.is_set() and not active:
                    break
                free = cpu_ids.difference(
                    cpu for item in active.values() for cpu in item.record["execution"]["cpu_ids"]
                )
                while pending and len(active) < slots and not stop.is_set():
                    task = pending[0]
                    cpus, nodes = hardware.select(free, task.threads)
                    if not cpus:
                        break
                    pending.popleft()
                    spec = RunSpec(
                        cpus=cpus,
                        numa=nodes,
                        memory=benchmark.memory_bytes,
                        wall_limit=benchmark.wall_seconds,
                        container=plan.config.execution.container,
                    )
                    record = record_for(
                        path, plan, task, environment["environment_id"], spec, len(active) + 1
                    )
                    attempt = state.claim(task.id, record)
                    try:
                        runner = engine.launch(workdir, spec, plan.job(task), lock.fileno())
                    except (OSError, MiprismError) as exc:
                        finish_record(record, Measurement(error=str(exc)), None, None, False)
                        state.finish(task.id, attempt, record)
                        committed(record)
                    else:
                        active[task.id] = Active(task, attempt, record, runner, time.monotonic())
                        free.difference_update(cpus)
                now = time.monotonic()
                if now - last_update >= 0.25:
                    update(make_progress(path, state, active, outcomes, recent, stop))
                    last_update = now
                if active:
                    time.sleep(0.05)
                elif pending and not stop.is_set():
                    raise MiprismError(
                        "No pending task can be allocated within the current resources"
                    )
        finally:
            for item in active.values():
                item.runner.stop()
            for item in active.values():
                item.runner.close()
        progress = make_progress(path, state, active, outcomes, recent, stop)
        update(progress)
        return RunOutcome(path, progress.counts, progress.stopping)


def run_new(
    plan: Plan,
    hardware: Hardware,
    root: Path,
    stop: threading.Event,
    update: Callable[[Progress], None] = lambda _: None,
) -> RunOutcome:
    plan.check_workspace(root.expanduser().resolve(), hardware)
    engine = Engine()
    engine.verify(hardware, container=plan.config.execution.container)
    if stop.is_set():
        raise Cancelled("Run cancelled before starting")
    environment = environment_for(hardware)
    path = create_experiment(root, plan, environment)
    return schedule(path, plan, hardware, engine, environment, stop, update)


def resume(
    path: Path,
    hardware: Hardware,
    stop: threading.Event,
    update: Callable[[Progress], None] = lambda _: None,
    *,
    retry_failed: bool = False,
) -> RunOutcome:
    path = path.expanduser().resolve()
    plan = read_plan(path)
    with file_lock(path / ".run.lock", blocking=False) as lease:
        with open_state(path) as state:
            state.recover()
            if not state.pending(retry_failed):
                counts = state.counts()
                update(
                    Progress(path, counts, solver_counts(state.records()), (), (), stop.is_set())
                )
                return RunOutcome(path, counts, stop.is_set())
        check_budget(plan.config, hardware)
        verified = reverify(plan.instances, suite=plan.suite, cancelled=stop.is_set)
        plan = plan.model_copy(update={"instances": verified})
        plan.check_workspace(path, hardware)
        solvers, _ = validate_solvers(plan.config, stop.is_set)
        for name, solver in solvers.items():
            expected = plan.solvers[name].version
            if solver.version != expected:
                raise MiprismError(f"Resume requires {name} {expected}; found {solver.version}")
        engine = Engine()
        engine.verify(hardware, container=plan.config.execution.container)
        return schedule(
            path,
            plan,
            hardware,
            engine,
            environment_for(hardware),
            stop,
            update,
            retry_failed=retry_failed,
            lease=lease,
        )
