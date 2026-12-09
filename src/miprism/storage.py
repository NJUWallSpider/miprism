import csv
import io
import os
import sqlite3
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from miprism import __version__
from miprism.common import MiprismError, atomic_write, file_lock, json_text
from miprism.planner import Plan
from miprism.protocol.bundle import Snapshot
from miprism.protocol.canonical import canonical, configure, wire_data
from miprism.protocol.models import (
    CatalogRef,
    Configuration,
    ConfigurationBody,
    CustomSuite,
    CustomSuiteExperiment,
    Environment,
    Experiment,
    Instance,
    Request,
    Run,
    Software,
    Solver,
    Task,
    stored_experiment,
    timestamp,
)
from miprism.protocol.policy import custom_suite_digest
from miprism.protocol.publish import Consent, Receipt

STORE_VERSION = 1
View = Literal["latest", "primary", "all"]
SCHEMA = """
CREATE TABLE experiment (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    name TEXT NOT NULL,
    payload BLOB NOT NULL,
    local_plan TEXT NOT NULL
);
CREATE TABLE instances (id TEXT PRIMARY KEY, payload BLOB NOT NULL);
CREATE TABLE configurations (id TEXT PRIMARY KEY, payload BLOB NOT NULL);
CREATE TABLE tasks (
    id INTEGER PRIMARY KEY,
    instance_id TEXT NOT NULL REFERENCES instances(id),
    config_id TEXT NOT NULL REFERENCES configurations(id),
    repetition INTEGER NOT NULL CHECK(repetition > 0),
    UNIQUE(instance_id, config_id, repetition)
);
CREATE TABLE environments (id TEXT PRIMARY KEY, payload BLOB NOT NULL);
CREATE TABLE attempts (
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    number INTEGER NOT NULL CHECK(number > 0),
    run_id TEXT NOT NULL UNIQUE,
    environment_id TEXT NOT NULL REFERENCES environments(id),
    started_at TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN (
        'running', 'returned', 'error', 'wall_timeout', 'cpu_timeout', 'memory_limit', 'interrupted'
    )),
    payload BLOB,
    diagnostic TEXT,
    CHECK((payload IS NULL) = (state = 'running')),
    PRIMARY KEY(task_id, number)
);
CREATE TRIGGER attempts_terminal BEFORE UPDATE ON attempts WHEN OLD.state != 'running'
BEGIN SELECT RAISE(ABORT, 'attempt is already finalized'); END;
CREATE TRIGGER attempts_identity BEFORE UPDATE ON attempts WHEN
    NEW.task_id != OLD.task_id OR NEW.number != OLD.number OR NEW.run_id != OLD.run_id
    OR NEW.environment_id != OLD.environment_id OR NEW.started_at != OLD.started_at
BEGIN SELECT RAISE(ABORT, 'attempt identity is frozen'); END;
CREATE TRIGGER attempts_no_delete BEFORE DELETE ON attempts
BEGIN SELECT RAISE(ABORT, 'attempt history is append-only'); END;
CREATE TABLE public_projection (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1),
    policy_version INTEGER NOT NULL,
    label TEXT,
    plan_digest TEXT NOT NULL
);
CREATE TABLE publication_receipts (
    server_origin TEXT NOT NULL,
    bundle_id TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('pending','accepted')),
    consent_version TEXT NOT NULL,
    consent_at TEXT NOT NULL,
    checked_at TEXT NOT NULL,
    receipt BLOB,
    CHECK((receipt IS NULL) = (state = 'pending')),
    PRIMARY KEY(server_origin, bundle_id)
);
"""
for table in (
    "experiment",
    "instances",
    "configurations",
    "tasks",
    "environments",
    "public_projection",
):
    for event in ("UPDATE", "DELETE"):
        SCHEMA += f"""
CREATE TRIGGER {table}_no_{event.lower()} BEFORE {event} ON {table}
BEGIN SELECT RAISE(ABORT, 'record is immutable'); END;
"""

LATEST = """
    SELECT task.id, attempt.state FROM tasks AS task LEFT JOIN attempts AS attempt
      ON attempt.task_id=task.id AND attempt.number=(
        SELECT max(previous.number) FROM attempts AS previous WHERE previous.task_id=task.id
      )
"""
UNSUCCESSFUL = {"error", "wall_timeout", "cpu_timeout", "memory_limit"}
CSV_FIELDS = (
    "schema_version",
    "experiment_id",
    "run_id",
    "task_id",
    "attempt",
    "instance",
    "sha256",
    "instance_bytes",
    "suite",
    "rows",
    "columns",
    "nonzeros",
    "solver",
    "solver_version",
    "threads",
    "seed",
    "environment_id",
    "cpu_ids",
    "container",
    "parallel_jobs",
    "memory_limit_bytes",
    "solver_time_limit_s",
    "wall_limit_s",
    "wall_time_s",
    "cpu_time_s",
    "peak_memory_bytes",
    "exit_code",
    "exit_signal",
    "termination_reason",
    "execution_status",
    "solver_status",
    "native_status",
    "solver_runtime_s",
    "has_solution",
    "primal_bound",
    "dual_bound",
    "relative_gap",
    "error",
    "outcome",
    "phase",
    "error_code",
    "started_at",
    "finished_at",
    "finalized_at",
    "primal_bound_kind",
    "dual_bound_kind",
    "relative_gap_kind",
)


def directory_sync(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def freeze(plan: Plan, experiment_id: str) -> tuple:
    experiment = Experiment(
        experiment_id=experiment_id,
        created_at=timestamp(),
        label=None,
        producer=Software(name="miprism", version=__version__),
        protocol_ref=None,
        task_count=len(plan.tasks),
    )
    instances: dict[str, Instance] = {}
    input_ids = []
    for source in plan.instances:
        identity = f"sha256:{source.sha256}"
        input_ids.append(identity)
        existing = instances.get(identity)
        refs = list(existing.catalog_refs) if existing else []
        if plan.suite:
            reference = CatalogRef(
                suite_id=plan.suite,
                suite_version=plan.suite_version,
                manifest_digest=f"sha256:{plan.suite_manifest_sha256}",
                entry_name=source.name,
            )
            if reference not in refs:
                refs.append(reference)
        refs.sort(key=lambda ref: (ref.suite_id, ref.suite_version, ref.entry_name))
        instances[identity] = Instance(
            instance_id=identity,
            name=refs[0].entry_name if refs else f"custom-{source.sha256[:12]}",
            input_format="mps",
            uncompressed_bytes=source.bytes,
            catalog_refs=refs,
        )
    if group_name := plan.config.instances.suite_name:
        experiment = CustomSuiteExperiment(
            **wire_data(experiment),
            custom_suite=CustomSuite(
                name=group_name, manifest_digest=custom_suite_digest(group_name, instances.values())
            ),
        )
    configurations = {}
    requests = {}
    tasks = []
    repetitions: Counter = Counter()
    benchmark, execution = plan.config.benchmark, plan.config.execution
    overrides = {solver.name: solver.parameters for solver in plan.config.solvers}
    for task in plan.tasks:
        key = (task.solver, task.threads, task.seed)
        if key not in requests:
            configuration = configure(
                ConfigurationBody(
                    solver=Solver(
                        name=task.solver, version=plan.solvers[task.solver].version, build_id=None
                    ),
                    request=Request(
                        threads=task.threads,
                        seed=task.seed,
                        solver_time_limit_s=benchmark.time_limit,
                        wall_limit_s=benchmark.wall_seconds,
                        cpu_time_limit_s=None,
                        memory_limit_bytes=benchmark.memory_bytes,
                        relative_gap=benchmark.relative_gap,
                        absolute_gap=None,
                        cpu_policy=execution.cpu_policy,
                        numa_policy=execution.numa_policy.replace("-", "_"),
                        container=execution.container,
                        max_parallel_jobs=execution.jobs,
                    ),
                    native_overrides=overrides[task.solver],
                )
            )
            requests[key] = configuration.config_id
            configurations[configuration.config_id] = configuration
        pair = (input_ids[task.instance_index], requests[key])
        repetitions[pair] += 1
        tasks.append(
            Task(
                task_id=task.id,
                instance_id=pair[0],
                config_id=pair[1],
                repetition=repetitions[pair],
            )
        )
    return experiment, instances, configurations, tasks


@contextmanager
def new_experiment(base: Path, plan: Plan):
    experiment, instances, configs, tasks = freeze(plan, str(uuid4()))
    base = base.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True, mode=0o700)
    destination = base / experiment.experiment_id
    with tempfile.TemporaryDirectory(prefix=".miprism-run-", dir=base) as scratch:
        path = Path(scratch)
        (path / ".workers").mkdir(mode=0o700)
        with open_state(path, create=True) as state:
            connection = state.connection
            connection.executescript(SCHEMA)
            with connection:
                connection.execute(f"PRAGMA user_version={STORE_VERSION}")
                connection.execute(
                    "INSERT INTO experiment VALUES (1, ?, ?, ?)",
                    (
                        plan.config.name,
                        canonical(experiment),
                        plan.model_dump_json(),
                    ),
                )
                connection.executemany(
                    "INSERT INTO instances VALUES (?, ?)",
                    ((key, canonical(value)) for key, value in instances.items()),
                )
                connection.executemany(
                    "INSERT INTO configurations VALUES (?, ?)",
                    ((key, canonical(value)) for key, value in configs.items()),
                )
                connection.executemany(
                    "INSERT INTO tasks VALUES (?, ?, ?, ?)",
                    (
                        (task.task_id, task.instance_id, task.config_id, task.repetition)
                        for task in tasks
                    ),
                )
        with file_lock(path / ".run.lock", blocking=False) as lease:
            directory_sync(path)
            path.rename(destination)
            directory_sync(base)
            yield destination, lease


def create_experiment(base: Path, plan: Plan) -> Path:
    with new_experiment(base, plan) as (path, _):
        return path


@contextmanager
def open_state(path: Path, *, writable: bool = True, create: bool = False):
    path = path.expanduser().resolve()
    database = path / "state.sqlite"
    mode = "rwc" if create else "rw" if writable else "ro"
    if not create and (path / "plan.json").is_file():
        raise MiprismError(
            f"Legacy v0.1 experiment archived at {path}. Use its original exports or CLI version."
        )
    try:
        connection = sqlite3.connect(f"{database.as_uri()}?mode={mode}", uri=True, timeout=10)
    except sqlite3.Error as exc:
        raise MiprismError(f"Cannot open the experiment at {path}: {exc}") from exc
    try:
        if not create:
            (version,) = connection.execute("PRAGMA user_version").fetchone()
            if (
                version == 0
                and connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='attempts'"
                ).fetchone()
            ):
                raise MiprismError(
                    f"Legacy v0.1 experiment archived at {path}. Use its original exports or CLI version."
                )
            if version != STORE_VERSION:
                raise MiprismError(f"Unrecognized miprism run store version at {path}")
        if writable:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
        yield State(connection)
    finally:
        connection.close()


def read_plan(path: Path) -> Plan:
    with open_state(path, writable=False) as state:
        return state.plan()


@dataclass(frozen=True)
class Claim:
    task_id: int
    attempt_no: int
    run_id: str
    environment_id: str
    started_at: str


class State:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def experiment(self) -> tuple[str, Experiment]:
        name, payload = self.connection.execute("SELECT name, payload FROM experiment").fetchone()
        return name, stored_experiment.validate_json(payload)

    def plan(self) -> Plan:
        (payload,) = self.connection.execute("SELECT local_plan FROM experiment").fetchone()
        return Plan.model_validate_json(payload)

    def add_environment(self, environment: Environment) -> None:
        with self.connection:
            self.connection.execute(
                "INSERT INTO environments VALUES (?, ?)",
                (environment.environment_id, canonical(environment)),
            )

    def counts(self) -> dict[str, int]:
        rows = self.connection.execute(f"SELECT state, count(*) FROM ({LATEST}) GROUP BY state")
        counts = dict.fromkeys(("pending", "running", "completed", "failed", "interrupted"), 0)
        for state, count in rows:
            counts[local_status(state)] += count
        return counts

    def pending(self, retry_failed: bool) -> set[int]:
        allowed = {None, "interrupted"}
        if retry_failed:
            allowed.update(UNSUCCESSFUL)
        return {task for task, state in self.connection.execute(LATEST) if state in allowed}

    def claim(self, task_id: int, environment_id: str) -> Claim:
        with self.connection:
            self.connection.execute("BEGIN IMMEDIATE")
            last = self.connection.execute(
                "SELECT number, state FROM attempts WHERE task_id=? ORDER BY number DESC LIMIT 1",
                (task_id,),
            ).fetchone()
            if last is not None and last[1] in {"running", "returned"}:
                raise MiprismError(f"Task {task_id} already has a running or returned attempt")
            claim = Claim(
                task_id, last[0] + 1 if last else 1, str(uuid4()), environment_id, timestamp()
            )
            self.connection.execute(
                "INSERT INTO attempts VALUES (?, ?, ?, ?, ?, 'running', NULL, NULL)",
                (task_id, claim.attempt_no, claim.run_id, environment_id, claim.started_at),
            )
        return claim

    def unfinalized(self) -> tuple[Claim, ...]:
        rows = self.connection.execute(
            "SELECT task_id, number, run_id, environment_id, started_at FROM attempts WHERE state='running'"
        )
        return tuple(Claim(*row) for row in rows)

    def finish(self, run: Run, diagnostic: str | None = None) -> None:
        with self.connection:
            self._finish(run, diagnostic)

    def _finish(self, run: Run, diagnostic: str | None) -> None:
        cursor = self.connection.execute(
            """
            UPDATE attempts SET state=?, payload=?, diagnostic=?
            WHERE task_id=? AND number=? AND run_id=? AND environment_id=? AND started_at=? AND state='running'
        """,
            (
                run.execution.outcome,
                canonical(run),
                diagnostic,
                run.task_id,
                run.attempt_no,
                run.run_id,
                run.environment_id,
                run.started_at,
            ),
        )
        if cursor.rowcount != 1:
            raise MiprismError("Attempt is already finalized or its identity changed")

    def recover(self, recovered: list[Run]) -> None:
        with self.connection:
            for run in recovered:
                self._finish(run, None)

    def records(self, *, view: View = "latest", all_attempts: bool = False) -> list[Run]:
        return [
            Run.model_validate_json(payload)
            for payload, _ in self.record_rows("all" if all_attempts else view)
        ]

    def record_rows(self, view: View):
        selector = {
            "all": "",
            "primary": "AND attempt.number=1",
            "latest": """AND attempt.number=(SELECT max(previous.number) FROM attempts AS previous
                WHERE previous.task_id=attempt.task_id AND previous.payload IS NOT NULL)""",
        }[view]
        return self.connection.execute(f"""
            SELECT attempt.payload, attempt.diagnostic FROM attempts AS attempt
            WHERE attempt.payload IS NOT NULL {selector} ORDER BY attempt.task_id, attempt.number
        """)

    def snapshot(self, *, label: str | None = None) -> Snapshot:
        _, experiment = self.experiment()
        experiment = type(experiment).model_validate(wire_data(experiment) | {"label": label})
        return Snapshot(
            experiment,
            tuple(
                Instance.model_validate_json(payload)
                for (payload,) in self.connection.execute(
                    "SELECT payload FROM instances ORDER BY id"
                )
            ),
            tuple(
                Configuration.model_validate_json(payload)
                for (payload,) in self.connection.execute(
                    "SELECT payload FROM configurations ORDER BY id"
                )
            ),
            tuple(
                Task(task_id=id_, instance_id=instance, config_id=config, repetition=repeat)
                for id_, instance, config, repeat in self.connection.execute(
                    "SELECT * FROM tasks ORDER BY id"
                )
            ),
            tuple(
                Environment.model_validate_json(payload)
                for (payload,) in self.connection.execute("""
                SELECT payload FROM environments WHERE id IN (SELECT environment_id FROM attempts
                    WHERE state != 'running') ORDER BY id
            """)
            ),
            tuple(self.records(view="all")),
        )

    def receipt_status(self) -> str:
        states = {
            value for (value,) in self.connection.execute("SELECT state FROM publication_receipts")
        }
        return "accepted" if "accepted" in states else "pending" if states else "local"

    def save_publication(
        self, origin: str, bundle_id: str, consent: Consent, receipt: Receipt | None
    ) -> None:
        with self.connection:
            self.connection.execute(
                """
                INSERT INTO publication_receipts VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(server_origin, bundle_id) DO UPDATE SET state=excluded.state,
                    checked_at=excluded.checked_at, receipt=excluded.receipt
                WHERE publication_receipts.state='pending' OR excluded.state='accepted'
            """,
                (
                    origin,
                    bundle_id,
                    "accepted" if receipt else "pending",
                    consent.version,
                    consent.confirmed_at,
                    timestamp(),
                    canonical(receipt) if receipt else None,
                ),
            )


def local_status(outcome: str | None) -> str:
    if outcome in UNSUCCESSFUL:
        return "failed"
    return {None: "pending", "returned": "completed"}.get(outcome, outcome)


def solver_counts(records: list[Run]) -> Counter:
    return Counter(
        run.result.status for run in records if run.execution.outcome == "returned" and run.result
    )


def flattened(record: dict) -> dict:
    instance, configuration, model = (
        record["instance"],
        record["configuration"],
        record["model_observation"],
    )
    actual, execution, result = record["actual"], record["execution"], record["result"] or {}
    primal, dual, gap = (
        result.get(key, {}) for key in ("primal_bound", "dual_bound", "native_relative_gap")
    )
    row = {
        **record,
        **execution,
        **record["measurement"],
        **(model or {}),
        **result,
        "schema_version": "1.0",
        "attempt": record["attempt_no"],
        "instance": instance["name"],
        "sha256": instance["instance_id"].removeprefix("sha256:"),
        "instance_bytes": instance["uncompressed_bytes"],
        "suite": record["suite"],
        "solver": configuration["solver"]["name"],
        "solver_version": actual["solver_version"],
        "threads": configuration["request"]["threads"],
        "seed": configuration["request"]["seed"],
        "solver_time_limit_s": configuration["request"]["solver_time_limit_s"],
        "cpu_ids": ",".join(map(str, actual["cpu_ids"])),
        "container": actual["container"],
        "parallel_jobs": actual["active_jobs_at_start"],
        "memory_limit_bytes": actual["memory_limit_bytes"],
        "wall_limit_s": actual["wall_limit_s"],
        "execution_status": local_status(execution["outcome"]),
        "solver_status": result.get("status"),
        "has_solution": result.get("has_incumbent"),
        "primal_bound": primal.get("value"),
        "primal_bound_kind": primal.get("kind"),
        "dual_bound": dual.get("value"),
        "dual_bound_kind": dual.get("kind"),
        "relative_gap": gap.get("value"),
        "relative_gap_kind": gap.get("kind"),
    }
    return {field: row.get(field) for field in CSV_FIELDS}


def export_results(
    path: Path, format: str, *, view: View = "latest", all_attempts: bool = False
) -> tuple[Path, int]:
    view = "all" if all_attempts else view
    with open_state(path, writable=False) as state:
        state.connection.execute("BEGIN")
        _, experiment = state.experiment()
        plan = state.plan()
        tasks = dict(state.connection.execute("SELECT id, config_id FROM tasks"))
        configs = {
            key: Configuration.model_validate_json(payload)
            for key, payload in state.connection.execute("SELECT id, payload FROM configurations")
        }
        records = []
        for payload, error in state.record_rows(view):
            run = Run.model_validate_json(payload)
            source = plan.instances[plan.tasks[run.task_id - 1].instance_index]
            records.append(
                {
                    **wire_data(run),
                    "experiment_id": experiment.experiment_id,
                    "suite": plan.suite,
                    "instance": {
                        "name": source.name,
                        "instance_id": f"sha256:{source.sha256}",
                        "uncompressed_bytes": source.bytes,
                    },
                    "configuration": wire_data(configs[tasks[run.task_id]]),
                    "error": error,
                }
            )
    directory = path / "exports"
    directory.mkdir(mode=0o700, exist_ok=True)
    suffix = "" if view == "latest" else f"-{view}"
    target = directory / f"results{suffix}.{format}"
    if format == "jsonl":
        atomic_write(target, "".join(json_text(record, compact=True) + "\n" for record in records))
    else:
        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(map(flattened, records))
        atomic_write(target, buffer.getvalue())
    return target, len(records)


def experiment_id(value: str) -> bool:
    try:
        identity = UUID(value)
    except ValueError:
        return False
    return identity.version == 4 and str(identity) == value
