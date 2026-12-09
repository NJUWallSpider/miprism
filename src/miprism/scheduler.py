import re
import select
import shutil
import tempfile
import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from miprism.common import Cancelled, MiprismError, directory_sync, file_lock
from miprism.engine import Engine, Running, clean_abandoned, worker_artifact
from miprism.executor import Measurement, RunSpec
from miprism.features.cache import prepare_features
from miprism.hardware import Hardware, get_hardware, resource_constraints
from miprism.planner import Plan, Task, check_budget, observation_plan, validate_solvers
from miprism.protocol.models import (
    ENGINE_REASONS,
    EXTERNAL_OUTCOMES,
    Actual,
    Environment,
    Execution,
    Outcome,
    Run,
    timestamp,
)
from miprism.protocol.models import Measurement as ResourceMeasurement
from miprism.solvers import ADAPTER_VERSION, NativeOutput
from miprism.storage import Claim, State, new_experiment, open_state, read_plan, solver_counts
from miprism.suites import reverify
from miprism.telemetry.finalize import commit_artifact, recover_artifact
from miprism.telemetry.journal import latest_elapsed
from miprism.worker import Observation

WORKER_FOLDER = re.compile(r"task-([0-9a-f-]{36})-[a-z0-9_]+")


@dataclass(frozen=True)
class Active:
    task: Task
    claim: Claim
    runner: Running
    spec: RunSpec
    started: float


@dataclass(frozen=True)
class Recent:
    instance: str
    solver: str
    run: Run


@dataclass(frozen=True)
class Progress:
    path: Path
    counts: dict[str, int]
    solver_counts: Counter
    active: tuple[dict, ...]
    recent: tuple[Recent, ...]
    stopping: bool
    features: dict[str, int] | None = None
    coverage: dict[str, int] | None = None
    estimated_telemetry_bytes: int = 0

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
    resource_changed: bool = False

    @property
    def code(self) -> int:
        return 130 if self.stopped else 1 if self.counts["failed"] else 0


def read_worker(folder: Path) -> tuple[Observation, NativeOutput | None, str | None]:
    problems = []
    values = []
    for file, model, default in (
        ("observation.json", Observation, Observation()),
        ("native.json", NativeOutput, None),
    ):
        path = worker_artifact(folder, file)
        try:
            values.append(
                model.model_validate_json(path.read_bytes()) if path.is_file() else default
            )
        except (OSError, ValueError):
            problems.append(f"Invalid Worker {file}")
            values.append(default)
    return values[0], values[1], "; ".join(problems) or None


def final_record(
    claim: Claim,
    spec: RunSpec | None,
    measurement: Measurement,
    observation: Observation,
    native: NativeOutput | None,
    *,
    interruption: str | None = None,
    corrupt: str | None = None,
) -> tuple[Run, str | None]:
    reason = measurement.termination_reason
    observed = observation.phase != "unknown"
    applied = spec if observed or measurement.finished_at is not None else None
    active_jobs = spec.active_jobs_at_start if spec and observed else None
    numa_ids = None
    if observed and spec:
        numa_ids = (
            []
            if not spec.numa
            else (list(observation.numa_ids) if observation.numa_ids is not None else None)
        )
    resource_mismatch = (
        spec
        and observed
        and (
            tuple(sorted(spec.cpus)) != observation.cpu_ids
            or observation.memory_limit_bytes not in (None, spec.memory)
            or bool(spec.numa)
            and numa_ids is not None
            and tuple(sorted(spec.numa)) != tuple(numa_ids)
        )
    )
    result = native.data if native else None
    outcome: Outcome = "error"
    error = error_code = None
    if interruption == "controller_exit":
        outcome, error_code = "interrupted", interruption
    elif reason in EXTERNAL_OUTCOMES:
        outcome = EXTERNAL_OUTCOMES[reason]
    elif (
        measurement.exit_code == 0
        and not (reason or measurement.error or corrupt)
        and result is not None
    ):
        if resource_mismatch or interruption == "resource_changed":
            error_code = "resource_changed"
            error = "Observed resource constraints changed during this execution."
        else:
            outcome = "returned"
    elif interruption and reason in (None, "killed"):
        outcome, error_code = "interrupted", interruption
    elif corrupt:
        error_code, error = "worker_output_invalid", corrupt
    elif native and native.error_code:
        error_code, error = native.error_code, native.error
    elif measurement.error:
        error_code, error = "executor_error", measurement.error
    else:
        error_code, error = "worker_crash", "Worker exited without a complete result."
    known_reason = reason if reason in ENGINE_REASONS else None
    run = Run(
        run_id=claim.run_id,
        task_id=claim.task_id,
        attempt_no=claim.attempt_no,
        environment_id=claim.environment_id,
        started_at=claim.started_at,
        finished_at=measurement.finished_at,
        finalized_at=timestamp(),
        actual=Actual(
            solver_version=observation.solver_version,
            adapter_version=ADAPTER_VERSION,
            applied_parameters=observation.applied_parameters,
            cpu_ids=list(observation.cpu_ids),
            numa_ids=numa_ids,
            active_jobs_at_start=active_jobs,
            container=applied.container if applied else None,
            memory_limit_bytes=observation.memory_limit_bytes or None,
            wall_limit_s=applied.wall_limit if applied else None,
            cpu_time_limit_s=None,
            model_loading=observation.model_loading,
            remote_solving=observation.remote_solving,
        ),
        execution=Execution(
            outcome=outcome,
            termination_reason=known_reason,
            exit_code=measurement.exit_code,
            exit_signal=measurement.exit_signal,
            phase=observation.phase,
            error_code=error_code,
        ),
        measurement=ResourceMeasurement(
            wall_time_s=measurement.wall_time_s,
            cpu_time_s=measurement.cpu_time_s,
            peak_memory_bytes=measurement.peak_memory_bytes,
        ),
        model_observation=observation.model,
        result=result,
    )
    return run, error


def finish_active(state: State, active: Active, resource_changed: bool, profile: str) -> Run:
    runner = active.runner
    try:
        measurement = runner.result()
    except (OSError, ValueError) as exc:
        measurement = Measurement(error=f"Invalid Executor result: {exc}")
    observation, native, corrupt = read_worker(runner.path)
    interruption = (
        "resource_changed"
        if resource_changed
        else "user_interrupt"
        if runner.stop_requested
        else None
    )
    run, diagnostic = final_record(
        active.claim,
        active.spec,
        measurement,
        observation,
        native,
        interruption=interruption,
        corrupt=corrupt,
    )
    committed = commit_artifact(
        state.path, runner.path, run, diagnostic, active.task.solver, active.task.threads, profile,
    )
    state.finish(*committed, work=native.work if native else None)
    return committed[0]


def recover_existing(path: Path, state: State, plan: Plan) -> None:
    root = path / ".workers"
    claims = {claim.run_id: claim for claim in state.unfinalized()}
    residue = {}
    for folder in root.iterdir():
        match = WORKER_FOLDER.fullmatch(folder.name)
        if not match or not folder.is_dir() or folder.is_symlink():
            continue
        identity = match[1]
        clean_abandoned(folder, identity)
        if identity in residue:
            raise MiprismError(f"Multiple work directories for attempt {identity}")
        residue[identity] = folder
    for identity, claim in claims.items():
        folder = residue.get(identity)
        destination = path / "observations" / identity
        if destination.exists() or destination.is_symlink():
            try:
                recovered = recover_artifact(destination)
            except MiprismError:
                quarantine = Path(tempfile.mkdtemp(prefix=".quarantine-", dir=destination.parent))
                destination.rename(quarantine / identity)
                directory_sync(quarantine)
                directory_sync(destination.parent)
            else:
                _, native, _ = read_worker(folder) if folder is not None else (None, None, None)
                state.finish(*recovered, work=native.work if native else None)
                continue
        observation, native, corrupt = Observation(), None, None
        spec, measurement = None, Measurement()
        if folder is not None:
            observation, native, corrupt = read_worker(folder)
            try:
                spec = RunSpec.model_validate_json((folder / "spec.json").read_bytes())
            except (OSError, ValueError):
                pass
            try:
                measurement = Measurement.model_validate_json((folder / "measurements.json").read_bytes())
            except (OSError, ValueError):
                pass
        run, diagnostic = final_record(
            claim, spec, measurement, observation, native, interruption="controller_exit", corrupt=corrupt,
        )
        task = plan.tasks[claim.task_id - 1]
        state.finish(*commit_artifact(
            path, folder or root, run, diagnostic, task.solver, task.threads, plan.observation.profile,
        ), work=native.work if native else None)
    for folder in residue.values():
        shutil.rmtree(folder)


def make_progress(path, plan, state, active, outcomes, recent, stop, features=None) -> Progress:
    return Progress(
        path,
        state.counts(),
        outcomes.copy(),
        tuple(
            {
                "instance": plan.instances[item.task.instance_index].name,
                "solver": item.task.solver,
                "cpu_ids": item.spec.cpus,
                "elapsed": time.monotonic() - item.started,
                "last_observed_ns": latest_elapsed(item.runner.path) if item.spec.observe else None,
            }
            for item in active.values()
        ),
        tuple(recent),
        stop.is_set(),
        features,
        state.observation_counts(),
        plan.estimated_telemetry_bytes,
    )


def schedule(
    path: Path,
    plan: Plan,
    hardware: Hardware,
    engine: Engine,
    environment: Environment,
    stop: threading.Event,
    update: Callable[[Progress], None] = lambda _: None,
    *,
    retry_failed: bool = False,
    lease: BinaryIO | None = None,
    feature_counts: dict[str, int] | None = None,
) -> RunOutcome:
    lock_context = (
        file_lock(path / ".run.lock", blocking=False) if lease is None else nullcontext(lease)
    )
    with lock_context as lock, open_state(path) as state:
        ids = state.pending(retry_failed)
        pending = deque(task for task in plan.tasks if task.id in ids)
        if pending and not stop.is_set():
            state.add_environment(environment)
        previous = state.records()
        latest = {record.task_id: record for record in previous}
        outcomes = solver_counts(previous)

        def recent_row(run: Run) -> Recent:
            task = plan.tasks[run.task_id - 1]
            return Recent(plan.instances[task.instance_index].name, task.solver, run)

        recent = deque(
            map(recent_row, sorted(previous, key=lambda item: item.finalized_at)[-10:]), maxlen=10
        )
        active: dict[int, Active] = {}
        benchmark = plan.config.benchmark
        slots = min(plan.config.execution.jobs, hardware.memory_budget // benchmark.memory_bytes)
        cpu_ids = {cpu.id for cpu in hardware.physical}
        workdir = path / ".workers"

        def committed(run: Run) -> None:
            old = latest.get(run.task_id)
            if old and old.execution.outcome == "returned" and old.result:
                outcomes[old.result.status] -= 1
            if run.execution.outcome == "returned" and run.result:
                outcomes[run.result.status] += 1
            latest[run.task_id] = run
            recent.append(recent_row(run))

        last_update = 0.0
        resource_changed = False
        try:
            while pending or active:
                if not stop.is_set() and hardware.constraints is not None:
                    try:
                        resource_changed = resource_constraints() != hardware.constraints
                    except (OSError, MiprismError):
                        resource_changed = True
                    if resource_changed:
                        stop.set()
                if stop.is_set():
                    for item in active.values():
                        if item.runner.process.poll() is None:
                            item.runner.stop()
                for task_id, item in tuple(active.items()):
                    if item.runner.process.poll() is not None:
                        persisted = False
                        try:
                            run = finish_active(state, item, resource_changed, plan.observation.profile)
                            persisted = True
                            committed(run)
                        finally:
                            del active[task_id]
                            item.runner.close(preserve=not persisted)
                if stop.is_set() and not active:
                    break
                free = cpu_ids.difference(cpu for item in active.values() for cpu in item.spec.cpus)
                while pending and len(active) < slots and not stop.is_set():
                    task = pending[0]
                    cpus, nodes = hardware.select(free, task.threads)
                    if not cpus:
                        break
                    pending.popleft()
                    claim = state.claim(task.id, environment.environment_id)
                    spec = RunSpec(
                        cpus=cpus,
                        numa=nodes,
                        memory=benchmark.memory_bytes,
                        wall_limit=benchmark.wall_seconds,
                        container=plan.config.execution.container,
                        observe=plan.config.observability.enabled, run_id=claim.run_id,
                        native_statistics=task.solver == "scip",
                        active_jobs_at_start=1
                        + sum(item.runner.process.poll() is None for item in active.values()),
                    )
                    try:
                        runner = engine.launch(
                            workdir, spec, plan.job(task, claim.run_id), lock.fileno(), run_id=claim.run_id
                        )
                    except (OSError, MiprismError) as exc:
                        run, diagnostic = final_record(
                            claim, spec, Measurement(error=str(exc)), Observation(), None
                        )
                        state.finish(run, diagnostic)
                        committed(run)
                    else:
                        active[task.id] = Active(task, claim, runner, spec, time.monotonic())
                        free.difference_update(cpus)
                now = time.monotonic()
                if now - last_update >= 0.25:
                    update(make_progress(path, plan, state, active, outcomes, recent, stop, feature_counts))
                    last_update = now
                if active:
                    exits = select.poll()
                    descriptors = [item.runner.exit_fd for item in active.values() if item.runner.exit_fd is not None]
                    if descriptors:
                        for descriptor in descriptors:
                            exits.register(descriptor, select.POLLIN)
                        exits.poll(50)
                    else:
                        time.sleep(0.05)
                elif pending and not stop.is_set():
                    raise MiprismError(
                        "No pending task can be allocated within the current resources"
                    )
        finally:
            for item in active.values():
                item.runner.stop()
            for item in active.values():
                item.runner.close(preserve=True)
        progress = make_progress(path, plan, state, active, outcomes, recent, stop, feature_counts)
        update(progress)
        return RunOutcome(path, progress.counts, progress.stopping, resource_changed)


def prepare_experiment_features(path, plan, hardware, engine, stop, update):
    if not plan.config.observability.enabled:
        return None
    with open_state(path) as state:
        existing = {artifact.instance_id for artifact in state.feature_profiles()}
        counts = Counter()

        def record(artifact, hit, progress):
            nonlocal counts
            state.bind_feature(artifact)
            counts = progress
            update(Progress(path, state.counts(), Counter(), (), (), stop.is_set(),
                            features=progress, coverage=state.observation_counts(),
                            estimated_telemetry_bytes=plan.estimated_telemetry_bytes))

        try:
            return prepare_features(plan.instances, plan.observation.reader,
                                    plan.config.observability.feature_budget, hardware, engine, stop,
                                    existing=existing, record=record)
        except Cancelled:
            stop.set()
            return counts


def run_new(
    plan: Plan,
    hardware: Hardware,
    root: Path,
    stop: threading.Event,
    update: Callable[[Progress], None] = lambda _: None,
) -> RunOutcome:
    plan.check_workspace(root.expanduser().resolve(), hardware)
    engine = Engine()
    engine.verify(hardware, container=plan.config.execution.container, observe=plan.config.observability.enabled)
    if stop.is_set():
        raise Cancelled("Run cancelled before starting")
    hardware = get_hardware()
    check_budget(plan.config, hardware)
    environment = hardware.environment()
    with new_experiment(root, plan) as (path, lease):
        features = prepare_experiment_features(path, plan, hardware, engine, stop, update)
        return schedule(path, plan, hardware, engine, environment, stop, update, lease=lease, feature_counts=features)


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
            recover_existing(path, state, plan)
            if not state.pending(retry_failed):
                counts = state.counts()
                update(
                    Progress(path, counts, solver_counts(state.records()), (), (), stop.is_set(), coverage=state.observation_counts())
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
        if observation_plan(plan.config, solvers) != plan.observation:
            raise MiprismError("Resume requires the frozen reader, solver builds and observation capabilities")
        engine = Engine()
        engine.verify(hardware, container=plan.config.execution.container, observe=plan.config.observability.enabled)
        hardware = get_hardware()
        check_budget(plan.config, hardware)
        features = prepare_experiment_features(path, plan, hardware, engine, stop, update)
        return schedule(
            path,
            plan,
            hardware,
            engine,
            hardware.environment(),
            stop,
            update,
            retry_failed=retry_failed,
            lease=lease,
            feature_counts=features,
        )
