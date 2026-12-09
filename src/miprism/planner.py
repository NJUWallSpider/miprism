import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable
from itertools import product
from pathlib import Path

from miprism.common import Cancelled, MiprismError, atomic_write
from miprism.config import ExperimentConfig, Model, SolverConfig, SolverName, SolverValue, SuiteName
from miprism.features.cache import inspect_reader
from miprism.hardware import Hardware
from miprism.protocol.models import MAX_TASKS
from miprism.protocol.observability import ObservationPlan, feature_config_digest
from miprism.solvers import NAMES, SolverInfo, SolverProbe, effective_options
from miprism.suites import Instance, ResolvedSuite, resolve
from miprism.worker import Job


class Task(Model):
    id: int
    instance_index: int
    solver: SolverName
    threads: int
    seed: int
    parameters: dict[str, SolverValue]


class Plan(Model):
    config: ExperimentConfig
    suite: SuiteName | None
    suite_version: int | None
    suite_manifest_sha256: str | None
    instances: tuple[Instance, ...]
    solvers: dict[SolverName, SolverInfo]
    tasks: tuple[Task, ...]
    observation: ObservationPlan

    def job(self, task: Task, run_id: str | None = None) -> Job:
        version = self.solvers[task.solver].version
        if version is None:
            raise MiprismError(f"No validated solver version for {task.solver}")
        mode = next((row for row in self.observation.capabilities
                     if row.solver == task.solver and row.threads == task.threads), None)
        return Job(
            solver=task.solver,
            expected_version=version,
            threads=task.threads,
            parameters=task.parameters,
            instance=self.instances[task.instance_index],
            run_id=run_id, observe=self.config.observability.enabled,
            expected_build=mode.build_id if mode else None,
        )

    @property
    def estimated_telemetry_bytes(self) -> int:
        if not self.config.observability.enabled:
            return 0
        return len(self.tasks) * (min(self.config.benchmark.wall_seconds, 20_000) * 2 * 180 + 4096)

    def concurrency(self, hardware: Hardware) -> int:
        benchmark = self.config.benchmark
        return min(
            self.config.execution.jobs,
            len(self.tasks),
            len(hardware.physical) // max(benchmark.threads),
            hardware.memory_budget // benchmark.memory_bytes,
        )

    def check_workspace(self, root: Path, hardware: Hardware) -> None:
        staging = max(instance.staging_bytes for instance in self.instances)
        active = min(
            self.config.execution.jobs,
            len(self.tasks),
            hardware.memory_budget // self.config.benchmark.memory_bytes,
        )
        directory = next((p for p in (root, *root.parents) if p.is_dir()), root)
        if staging * active > shutil.disk_usage(directory).free:
            raise MiprismError(
                f"Insufficient temporary space for the active ZIP models in {directory}"
            )


def inspect_solver(request: SolverProbe) -> SolverInfo:
    with tempfile.TemporaryDirectory(prefix="miprism-probe-") as path:
        directory = Path(path)
        atomic_write(directory / "probe.json", request.model_dump_json())
        try:
            result = subprocess.run(
                [sys.executable, "-m", "miprism.worker", "inspect", path],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
                check=False,
            )
            answer = directory / "probe-result.json"
            if result.returncode == 0 and answer.is_file():
                return SolverInfo.model_validate_json(answer.read_bytes())
            detail = result.stderr.strip().splitlines()
            return SolverInfo(
                name=request.solver.name,
                detail=(
                    detail[-1][:800]
                    if detail
                    else f"Solver probe exited with status {result.returncode}"
                ),
            )
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            return SolverInfo(name=request.solver.name, detail=str(exc)[:800])


def available_solvers(threads=(1,)) -> tuple[SolverInfo, ...]:
    return tuple(inspect_solver(SolverProbe(
        solver=SolverConfig(name=name), observation_threads=threads, observe=True,
    )) for name in NAMES)


def check_budget(config: ExperimentConfig, hardware: Hardware) -> None:
    if config.execution.container and config.observability.enabled:
        raise MiprismError(
            "standard-v1 requires recoverable worker journals outside container overlays. "
            "Choose the default non-container mode or explicitly use --observe off."
        )
    if max(config.benchmark.threads) > len(hardware.physical):
        raise MiprismError(f"A task exceeds the {len(hardware.physical)} available physical cores")
    if config.benchmark.memory_bytes > hardware.memory_budget:
        raise MiprismError("A task exceeds the available cgroup memory budget")


def validate_solvers(
    config: ExperimentConfig, cancelled: Callable[[], bool] = lambda: False
) -> tuple[dict[SolverName, SolverInfo], dict[tuple, dict[str, SolverValue]]]:
    benchmark = config.benchmark
    solvers = {}
    combinations = {}
    for solver in config.solvers:
        if cancelled():
            raise Cancelled("配置核验已取消")
        for threads, seed in product(benchmark.threads, benchmark.seeds):
            combinations[(solver.name, threads, seed)] = effective_options(
                solver, benchmark, threads, seed, observe=config.observability.enabled,
            )
        options = tuple(
            combinations[(solver.name, threads, seed)]
            for threads, seed in product(benchmark.threads, benchmark.seeds)
        )
        info = inspect_solver(
            SolverProbe(
                solver=solver,
                parameter_sets=options,
                require_concurrent=solver.name == "scip" and max(benchmark.threads) > 1,
                observation_threads=benchmark.threads,
                observe=config.observability.enabled,
            )
        )
        if not info.available or info.version is None:
            raise MiprismError(f"{solver.name}: {info.detail or 'Solver unavailable'}")
        solvers[solver.name] = info
    return solvers, combinations


def observation_plan(config: ExperimentConfig, solvers: dict[SolverName, SolverInfo]) -> ObservationPlan:
    observation = config.observability
    budget = observation.feature_budget
    return ObservationPlan(
        profile=observation.profile, feature_policy="extract" if observation.enabled else "off",
        reader=inspect_reader() if observation.enabled else None,
        feature_config_digest=feature_config_digest(budget.time_limit_s, budget.memory_bytes) if observation.enabled else None,
        feature_time_limit_s=budget.time_limit_s, feature_memory_limit_bytes=budget.memory_bytes,
        capabilities=sorted(
            [capability for solver in solvers.values() for capability in solver.capabilities],
            key=lambda row: (row.solver, row.threads),
        ),
    )


def create_plan(
    config: ExperimentConfig,
    hardware: Hardware,
    resolved: ResolvedSuite | None = None,
    *,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[Plan, ResolvedSuite]:
    if config.instances.suite is None and config.instances.suite_name is None:
        raise MiprismError("Custom instances require a suite name. Use --suite-name or instances.suite_name in TOML.")
    check_budget(config, hardware)
    if resolved is None:
        resolved = resolve(config.instances, cancelled=cancelled)
    benchmark = config.benchmark
    count = (
        len(resolved.instances)
        * len(config.solvers)
        * len(benchmark.threads)
        * len(benchmark.seeds)
        * benchmark.repetitions
    )
    if count > MAX_TASKS:
        raise MiprismError(
            f"Experiment has {count:,} tasks; MBP supports at most {MAX_TASKS:,}."
        )
    solvers, combinations = validate_solvers(config, cancelled)
    if config.instances.suite != "smoke":
        config = config.model_copy(
            update={"instances": config.instances.model_copy(update={"path": str(resolved.source)})}
        )
    tasks = tuple(
        Task(
            id=identifier,
            instance_index=index,
            solver=solver,
            threads=threads,
            seed=seed,
            parameters=combinations[(solver, threads, seed)],
        )
        for identifier, (index, solver, threads, seed, _) in enumerate(
            product(
                range(len(resolved.instances)),
                solvers,
                benchmark.threads,
                benchmark.seeds,
                range(benchmark.repetitions),
            ),
            start=1,
        )
    )
    manifest = resolved.manifest
    return Plan(
        config=config,
        suite=manifest.id if manifest else None,
        suite_version=manifest.version if manifest else None,
        suite_manifest_sha256=manifest.digest if manifest else None,
        instances=resolved.instances,
        tasks=tasks,
        solvers=solvers,
        observation=observation_plan(config, solvers),
    ), resolved
