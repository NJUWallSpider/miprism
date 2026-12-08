import csv
import json
import re
import sqlite3
import tempfile
import uuid
from collections import Counter
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from miprism.common import MiprismError, atomic_write, json_text
from miprism.planner import Plan

SCHEMA = """
CREATE TABLE tasks (
    id INTEGER PRIMARY KEY,
    state TEXT NOT NULL CHECK(state IN ('pending','running','completed','failed','interrupted'))
);
CREATE TABLE attempts (
    task_id INTEGER NOT NULL REFERENCES tasks(id),
    number INTEGER NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('running','completed','failed','interrupted')),
    record TEXT NOT NULL,
    PRIMARY KEY(task_id, number)
);
CREATE TABLE environments (
    id TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
"""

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
)


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def create_experiment(base: Path, plan: Plan, environment: dict) -> Path:
    base = base.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    slug = re.sub("[^a-zA-Z0-9_-]+", "-", plan.config.name).strip("-")[:48] or "benchmark"
    destination = base / f"{datetime.now():%Y%m%d-%H%M%S}-{slug}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory(prefix=".miprism-run-", dir=base) as scratch:
        path = Path(scratch)
        atomic_write(path / "experiment.toml", plan.config.toml())
        atomic_write(path / "plan.json", plan.model_dump_json(indent=2) + "\n")
        atomic_write(path / "environment.json", json_text(environment))
        (path / ".workers").mkdir()
        with open_state(path, create=True) as state, state.connection:
            state.connection.executescript(SCHEMA)
            state.connection.executemany(
                "INSERT INTO tasks VALUES (?, 'pending')", [(task.id,) for task in plan.tasks]
            )
            state.add_environment(environment)
        path.rename(destination)
    return destination


def read_plan(path: Path) -> Plan:
    try:
        return Plan.model_validate_json((path / "plan.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise MiprismError(f"Cannot load experiment at {path}: {exc}") from exc


@contextmanager
def open_state(path: Path, *, writable: bool = True, create: bool = False):
    uri = (path.resolve() / "state.sqlite").as_uri()
    mode = "rwc" if create else "rw" if writable else "ro"
    try:
        connection = sqlite3.connect(f"{uri}?mode={mode}", uri=True, timeout=10)
    except sqlite3.Error as exc:
        raise MiprismError(f"Cannot open experiment state at {path}: {exc}") from exc
    try:
        if writable:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
        yield State(connection)
    finally:
        connection.close()


class State:
    def __init__(self, connection: sqlite3.Connection) -> None:
        self.connection = connection

    def add_environment(self, environment: dict) -> None:
        self.connection.execute(
            "INSERT OR IGNORE INTO environments VALUES (?, ?)",
            (environment["environment_id"], json_text(environment, compact=True)),
        )

    def counts(self) -> dict[str, int]:
        rows = self.connection.execute("SELECT state, count(*) FROM tasks GROUP BY state")
        counts = dict.fromkeys(("pending", "running", "completed", "failed", "interrupted"), 0)
        counts.update(dict(rows))
        return counts

    def pending(self, retry_failed: bool) -> set[int]:
        allowed = {"pending", "interrupted"}
        if retry_failed:
            allowed.add("failed")
        return {
            task
            for task, state in self.connection.execute("SELECT id, state FROM tasks")
            if state in allowed
        }

    def claim(self, task_id: int, record: dict) -> int:
        with self.connection:
            (latest,) = self.connection.execute(
                "SELECT max(number) FROM attempts WHERE task_id=?", (task_id,)
            ).fetchone()
            attempt = (latest or 0) + 1
            record["attempt"] = attempt
            record["run_id"] = f"{record['experiment_id']}-{task_id}-{attempt}"
            record["started_at"] = timestamp()
            self.connection.execute("UPDATE tasks SET state='running' WHERE id=?", (task_id,))
            self.connection.execute(
                "INSERT INTO attempts VALUES (?, ?, 'running', ?)",
                (task_id, attempt, json_text(record, compact=True)),
            )
        return attempt

    def finish(self, task_id: int, number: int, record: dict) -> None:
        with self.connection:
            self.update_attempt(task_id, number, record)

    def update_attempt(self, task_id: int, number: int, record: dict) -> None:
        state = record["result"]["execution_status"]
        record["finished_at"] = timestamp()
        self.connection.execute(
            "UPDATE attempts SET state=?, record=? WHERE task_id=? AND number=?",
            (state, json_text(record, compact=True), task_id, number),
        )
        self.connection.execute("UPDATE tasks SET state=? WHERE id=?", (state, task_id))

    def recover(self) -> None:
        with self.connection:
            rows = self.connection.execute(
                "SELECT task_id, number, record FROM attempts WHERE state='running'"
            ).fetchall()
            for task_id, number, raw_record in rows:
                record = json.loads(raw_record)
                record["result"]["execution_status"] = "interrupted"
                record["execution"]["termination_reason"] = "controller_exit"
                self.update_attempt(task_id, number, record)

    def records(self, *, all_attempts: bool = False) -> list[dict]:
        if all_attempts:
            rows = self.connection.execute(
                "SELECT record FROM attempts WHERE state != 'running' ORDER BY task_id, number"
            )
        else:
            rows = self.connection.execute("""
                SELECT attempt.record FROM attempts AS attempt
                JOIN (SELECT task_id, max(number) AS number FROM attempts
                      WHERE state != 'running' GROUP BY task_id) AS latest
                ON latest.task_id = attempt.task_id AND latest.number = attempt.number
                ORDER BY attempt.task_id
                """)
        return [json.loads(value) for (value,) in rows]


def flattened(record: dict) -> dict:
    instance = record["instance"]
    solver = record["solver"]
    result = {
        **record,
        **instance,
        **record["execution"],
        **record["result"],
        "instance": instance["name"],
        "instance_bytes": instance["bytes"],
        "solver": solver["name"],
        "solver_version": solver["version"],
        "threads": solver["threads"],
        "seed": solver["seed"],
    }
    result["cpu_ids"] = ",".join(map(str, result["cpu_ids"]))
    return {field: result.get(field) for field in CSV_FIELDS}


def export_results(path: Path, format: str, *, all_attempts: bool = False) -> tuple[Path, int]:
    with open_state(path, writable=False) as state:
        records = state.records(all_attempts=all_attempts)
    target = path / f"results.{format}"
    if format == "jsonl":
        atomic_write(target, "".join(json_text(record, compact=True) + "\n" for record in records))
    else:
        import io

        buffer = io.StringIO(newline="")
        writer = csv.DictWriter(buffer, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(map(flattened, records))
        atomic_write(target, buffer.getvalue())
    return target, len(records)


def solver_counts(records: list[dict]) -> Counter:
    return Counter(
        record["result"]["solver_status"]
        for record in records
        if record["result"]["execution_status"] == "completed"
    )
