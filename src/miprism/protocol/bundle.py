import hashlib
import io
import re
import stat
import zipfile
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterator
from copy import copy
from dataclasses import dataclass
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from miprism.protocol import policy
from miprism.protocol.canonical import canonical, digest, read_canonical, wire_data
from miprism.protocol.models import (
    CUSTOM_SUITE_VERSION,
    ENGINE_REASONS,
    ERROR_CODES,
    EXTERNAL_OUTCOMES,
    FORMAT,
    LIMIT_OUTCOMES,
    MAX_RUNS,
    MAX_TASKS,
    PAYLOADS,
    VERSION,
    Configuration,
    CustomSuiteExperiment,
    CustomSuiteManifest,
    Environment,
    Experiment,
    FileInfo,
    Instance,
    Manifest,
    Number,
    Profile,
    Run,
    Task,
    WireModel,
)

MIB = 1024**2
MAX_ZIP_BYTES = 64 * MIB
MAX_UNZIPPED_BYTES = 256 * MIB
MAX_LINE_BYTES = 256 * 1024
ROWS = {
    "experiment.json": (Experiment, 1),
    "instances.jsonl": (Instance, MAX_TASKS),
    "configurations.jsonl": (Configuration, MAX_TASKS),
    "tasks.jsonl": (Task, MAX_TASKS),
    "environments.jsonl": (Environment, MAX_RUNS),
    "runs.jsonl": (Run, MAX_RUNS),
}


@dataclass(frozen=True)
class BundleLimits:
    compressed_bytes: int = MAX_ZIP_BYTES
    expanded_bytes: int = MAX_UNZIPPED_BYTES
    tasks: int = MAX_TASKS
    runs: int = MAX_RUNS


class BundleError(ValueError):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        file: str | None = None,
        line: int | None = None,
        pointer: str | None = None,
    ) -> None:
        self.detail = {
            "code": code,
            "message": message,
            "file": file,
            "line": line,
            "pointer": pointer,
        }
        location = f"{file}:{line}" if line is not None else file
        super().__init__(f"{location} {pointer or ''} {message}".strip() if location else message)


def failure(file: str, line: int, pointer: str, message: str) -> BundleError:
    return BundleError("semantic", message, file=file, line=line, pointer=pointer)


def pointer_for(parts) -> str:
    return "".join("/" + str(part).replace("~", "~0").replace("/", "~1") for part in parts)


@dataclass(frozen=True)
class Snapshot:
    experiment: Experiment
    instances: tuple[Instance, ...]
    configurations: tuple[Configuration, ...]
    tasks: tuple[Task, ...]
    environments: tuple[Environment, ...]
    runs: tuple[Run, ...]

    def payloads(self) -> tuple[tuple, ...]:
        return (
            (self.experiment,),
            tuple(sorted(self.instances, key=lambda row: row.instance_id)),
            tuple(sorted(self.configurations, key=lambda row: row.config_id)),
            tuple(sorted(self.tasks, key=lambda row: row.task_id)),
            tuple(sorted(self.environments, key=lambda row: row.environment_id)),
            tuple(sorted(self.runs, key=lambda row: (row.task_id, row.attempt_no))),
        )


@dataclass(frozen=True)
class Bundle:
    bundle_id: str
    manifest: Manifest
    snapshot: Snapshot

    def summary(self) -> dict:
        runs = self.snapshot.runs
        latest = {run.task_id: run for run in runs}

        def outcomes(rows) -> dict:
            return dict(Counter(run.execution.outcome for run in rows))

        return {
            "bundle_id": self.bundle_id,
            "protocol_version": self.manifest.protocol_version,
            "profile": self.manifest.profile,
            "experiment": wire_data(self.snapshot.experiment),
            "planned_tasks": len(self.snapshot.tasks),
            "attempted_tasks": len(latest),
            "unattempted_tasks": len(self.snapshot.tasks) - len(latest),
            "attempts": len(runs),
            "environments": len(self.snapshot.environments),
            "environment_records": [wire_data(row) for row in self.snapshot.environments],
            "outcomes": outcomes(runs),
            "primary_outcomes": outcomes(run for run in runs if run.attempt_no == 1),
            "latest_outcomes": outcomes(latest.values()),
            "instances": [wire_data(row) for row in self.snapshot.instances],
            "configurations": [wire_data(row) for row in self.snapshot.configurations],
            "files": wire_data(self.manifest)["files"],
        }


def check_policy(file: str, line: int, function, *args, **kwargs) -> None:
    try:
        function(*args, **kwargs)
    except ValueError as exc:
        raise BundleError("policy", str(exc), file=file, line=line) from None


def index_sorted(rows, key, filename: str):
    result = {}
    previous = None
    for line, row in enumerate(rows, 1):
        identity = key(row)
        if previous is not None and identity <= previous:
            raise failure(filename, line, "", "objects must be unique and sorted")
        result[identity] = row
        previous = identity
    return result


def missing_value(document: dict, pointer: str) -> bool:
    if not pointer.startswith("/") or re.search(r"~(?![01])", pointer):
        return False
    value = document
    for part in pointer[1:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif (
            isinstance(value, list)
            and re.fullmatch(r"0|[1-9][0-9]{0,8}", key)
            and int(key) < len(value)
        ):
            value = value[int(key)]
        else:
            return False
    return value is None or value == "unknown" or value == {"kind": "unknown"}


def validate_run(run: Run, config: Configuration, environment: Environment, line: int) -> None:
    def problem(pointer: str, message: str) -> BundleError:
        return failure("runs.jsonl", line, pointer, message)

    execution, actual, result = run.execution, run.actual, run.result
    if execution.exit_code is not None and execution.exit_signal is not None:
        raise problem("/execution", "exit code and signal are mutually exclusive")
    if (
        execution.termination_reason is not None
        and execution.termination_reason not in ENGINE_REASONS
    ):
        raise problem("/execution/termination_reason", "unregistered termination reason")
    if execution.error_code is not None and execution.error_code not in ERROR_CODES:
        raise problem("/execution/error_code", "unregistered error code")
    if run.model_observation and run.model_observation.source != f"solver_api:{config.solver.name}":
        raise problem(
            "/model_observation/source", "model source differs from the configured solver"
        )
    reason = execution.termination_reason
    if reason is not None:
        expected = EXTERNAL_OUTCOMES.get(reason)
        recovered = execution.outcome == "interrupted" and execution.error_code == "controller_exit"
        if (
            not recovered
            and (expected or execution.outcome in LIMIT_OUTCOMES)
            and expected != execution.outcome
        ):
            raise problem("/execution/outcome", "termination reason disagrees with the outcome")
    if execution.outcome == "returned":
        if (
            result is None
            or execution.exit_code not in (0, None)
            or execution.exit_signal is not None
        ):
            raise problem(
                "/execution/outcome", "returned requires a solver result and a normal exit"
            )
        if execution.termination_reason or execution.error_code:
            raise problem("/execution", "returned cannot also report an external failure")
        if actual.solver_version is not None and actual.solver_version != config.solver.version:
            raise problem("/actual/solver_version", "returned solver version differs from the plan")
        if not set(actual.cpu_ids).issubset(environment.available_cpu_ids):
            raise problem("/actual/cpu_ids", "CPU assignment falls outside the session environment")
    if result is not None:
        if result.has_incumbent is not True and isinstance(result.primal_bound, Number):
            raise problem("/result/primal_bound", "finite primal bound requires an incumbent")
        gap = result.native_relative_gap
        if gap.kind == "neg_inf" or isinstance(gap, Number) and gap.value < 0:
            raise problem(
                "/result/native_relative_gap", "relative gap must be nonnegative or unknown"
            )
    if run.missing_reasons:
        document = wire_data(run)
        for pointer in run.missing_reasons:
            if not missing_value(document, pointer):
                raise problem(
                    "/missing_reasons", "missing reason must point to a null or unknown value"
                )
    if model := run.model_observation:
        counts = (model.binary_variables, model.integer_variables, model.continuous_variables)
        if model.columns is not None:
            known = sum(count for count in counts if count is not None)
            if known > model.columns or None not in counts and known != model.columns:
                raise problem(
                    "/model_observation", "variable type counts disagree with column count"
                )


def _validate_snapshot(snapshot: Snapshot, profile: Profile | None) -> None:
    public = profile == "public"
    custom = isinstance(snapshot.experiment, CustomSuiteExperiment)
    if profile is not None:
        check_policy("experiment.json", 1, policy.check_experiment, snapshot.experiment)
    if len(snapshot.tasks) != snapshot.experiment.task_count:
        raise failure(
            "experiment.json", 1, "/task_count", "the declared plan count differs from tasks.jsonl"
        )
    instances = index_sorted(snapshot.instances, lambda row: row.instance_id, "instances.jsonl")
    if custom:
        suite = snapshot.experiment.custom_suite
        if suite.manifest_digest != policy.custom_suite_digest(suite.name, snapshot.instances):
            raise failure("experiment.json", 1, "/custom_suite/manifest_digest", "suite manifest digest differs")
    configurations = index_sorted(
        snapshot.configurations, lambda row: row.config_id, "configurations.jsonl"
    )
    environments = index_sorted(
        snapshot.environments, lambda row: row.environment_id, "environments.jsonl"
    )
    for line, row in enumerate(snapshot.instances, 1):
        if len({canonical(ref) for ref in row.catalog_refs}) != len(row.catalog_refs):
            raise failure("instances.jsonl", line, "/catalog_refs", "repeated catalog reference")
        if custom and (row.catalog_refs or row.name != f"custom-{row.instance_id[7:19]}"):
            raise failure("instances.jsonl", line, "", "custom instances must use their content IDs")
        if profile is not None:
            check_policy("instances.jsonl", line, policy.check_instance, row, public=public and not custom)
    for line, row in enumerate(snapshot.configurations, 1):
        if digest(canonical(row.model_dump(mode="json", exclude={"config_id"}))) != row.config_id:
            raise failure(
                "configurations.jsonl", line, "/config_id", "configuration digest differs"
            )
        if profile is not None:
            check_policy("configurations.jsonl", line, policy.check_configuration, row, public=public)
    for line, row in enumerate(snapshot.environments, 1):
        if row.available_physical_cores > len(row.available_cpu_ids):
            raise failure(
                "environments.jsonl",
                line,
                "/available_physical_cores",
                "more cores than available CPU IDs",
            )
        if (row.cgroup_memory_limit_kind == "finite") != (
            row.cgroup_memory_limit_bytes is not None
        ):
            raise failure(
                "environments.jsonl",
                line,
                "/cgroup_memory_limit_bytes",
                "limit value and kind disagree",
            )
        if profile is not None:
            check_policy("environments.jsonl", line, policy.check_environment, row)
    repetitions = defaultdict(set)
    if custom and set(instances) != {task.instance_id for task in snapshot.tasks}:
        raise failure("instances.jsonl", 1, "", "custom suite membership must match the task plan")
    for line, task in enumerate(snapshot.tasks, 1):
        if task.task_id != line:
            raise failure("tasks.jsonl", line, "/task_id", "task IDs must be consecutive from 1")
        if task.instance_id not in instances or task.config_id not in configurations:
            raise failure(
                "tasks.jsonl", line, "", "task references an absent instance or configuration"
            )
        group = repetitions[task.instance_id, task.config_id]
        if task.repetition in group:
            raise failure(
                "tasks.jsonl", line, "/repetition", "repeated instance/configuration/repetition key"
            )
        group.add(task.repetition)
    if any(max(group) != len(group) for group in repetitions.values()):
        raise BundleError("semantic", "repetitions must be consecutive from 1", file="tasks.jsonl")
    run_ids = set()
    used_environments = set()
    previous_task, previous_attempt = 0, 0
    for line, run in enumerate(snapshot.runs, 1):
        if not 1 <= run.task_id <= len(snapshot.tasks) or run.environment_id not in environments:
            raise failure("runs.jsonl", line, "", "run references an absent task or environment")
        if run.run_id in run_ids:
            raise failure("runs.jsonl", line, "/run_id", "repeated run ID")
        expected = previous_attempt + 1 if run.task_id == previous_task else 1
        if run.task_id < previous_task or run.attempt_no != expected:
            raise failure(
                "runs.jsonl", line, "/attempt_no", "attempts must be sorted and consecutive from 1"
            )
        previous_task, previous_attempt = run.task_id, run.attempt_no
        run_ids.add(run.run_id)
        used_environments.add(run.environment_id)
        config = configurations[snapshot.tasks[run.task_id - 1].config_id]
        validate_run(run, config, environments[run.environment_id], line)
        if profile is not None:
            check_policy("runs.jsonl", line, policy.check_run, run, config, public=public)
    if used_environments != set(environments):
        raise BundleError(
            "semantic", "snapshot contains an unused environment", file="environments.jsonl"
        )


def evaluate_policy(snapshot: Snapshot, profile: Profile, *, version: int = policy.POLICY_VERSION) -> None:
    if version != policy.POLICY_VERSION:
        raise BundleError("policy", "unsupported exchange policy version")
    public = profile == "public"
    registered = public and not isinstance(snapshot.experiment, CustomSuiteExperiment)
    check_policy("experiment.json", 1, policy.check_experiment, snapshot.experiment)
    for line, row in enumerate(snapshot.instances, 1):
        check_policy("instances.jsonl", line, policy.check_instance, row, public=registered)
    for line, row in enumerate(snapshot.configurations, 1):
        check_policy("configurations.jsonl", line, policy.check_configuration, row, public=public)
    for line, row in enumerate(snapshot.environments, 1):
        check_policy("environments.jsonl", line, policy.check_environment, row)
    configurations = {row.config_id: row for row in snapshot.configurations}
    for line, row in enumerate(snapshot.runs, 1):
        config = configurations[snapshot.tasks[row.task_id - 1].config_id]
        check_policy("runs.jsonl", line, policy.check_run, row, config, public=public)


def validate_snapshot(snapshot: Snapshot, profile: Profile) -> None:
    _validate_snapshot(snapshot, profile)


def parse_object(data: bytes, cls: type[WireModel], filename: str, line: int) -> WireModel:
    try:
        parsed = read_canonical(data)
    except (ValueError, RecursionError, UnicodeError) as exc:
        message = str(exc) if type(exc) is ValueError else "invalid or out-of-range canonical JSON"
        raise BundleError("encoding", message, file=filename, line=line) from None
    if cls is Manifest:
        if parsed.get("protocol_version") == CUSTOM_SUITE_VERSION:
            cls = CustomSuiteManifest
        elif parsed.get("protocol_version") != VERSION:
            raise BundleError(
                "version",
                "unsupported MBP protocol version",
                file=filename,
                pointer="/protocol_version",
            )
    try:
        return cls.validate_python(parsed) if isinstance(cls, TypeAdapter) else cls.model_validate(parsed)
    except ValidationError as exc:
        error = exc.errors(include_input=False, include_context=False, include_url=False)[0]
        location = error["loc"][:-1] if error["type"] == "extra_forbidden" else error["loc"]
        raise BundleError(
            "schema", error["msg"], file=filename, line=line, pointer=pointer_for(location)
        ) from None


def entries(archive: zipfile.ZipFile, expanded_bytes: int = MAX_UNZIPPED_BYTES) -> None:
    members = archive.infolist()
    if len(members) != 7 or {part.filename for part in members} != {"manifest.json", *PAYLOADS}:
        raise BundleError("zip_entries", "expected seven unique MBP members at the ZIP root")
    for part in members:
        mode = stat.S_IFMT(part.external_attr >> 16)
        if (
            part.orig_filename != part.filename
            or part.flag_bits & 1
            or mode not in (0, stat.S_IFREG)
        ):
            raise BundleError(
                "zip_entries", "invalid ZIP entry type or encryption", file=part.filename
            )
    if sum(part.file_size for part in members) > expanded_bytes:
        raise BundleError("limit", "ZIP expanded-size limit exceeded")


def read_rows(archive, name, model, limit, remaining, expected=None) -> tuple[tuple, int, str]:
    rows = []
    size = 0
    sha = hashlib.sha256()
    declared = archive.getinfo(name)
    entry = copy(declared)
    # ZipExtFile normally truncates decompressed output to the central-directory size.
    # Read through EOF with the actual budget instead, then compare the real size.
    entry.file_size = remaining + 1
    with archive.open(entry) as member:
        while raw := member.readline(MAX_LINE_BYTES + 1):
            line = len(rows) + 1
            size += len(raw)
            if size > remaining or len(raw) > MAX_LINE_BYTES or line > limit:
                raise BundleError(
                    "limit", "ZIP payload or record limit exceeded", file=name, line=line
                )
            if expected and (size > expected.bytes or line > expected.records):
                raise BundleError(
                    "checksum", "payload size or count differs from manifest", file=name
                )
            sha.update(raw)
            if name.endswith(".jsonl"):
                if not raw.endswith(b"\n"):
                    raise BundleError(
                        "encoding", "JSONL record must end with LF", file=name, line=line
                    )
                raw = raw[:-1]
            rows.append(parse_object(raw, model, name, line))
    checksum = sha.hexdigest()
    if size != declared.file_size:
        raise BundleError("checksum", "expanded size differs from the ZIP directory", file=name)
    if expected is not None and (size, len(rows), checksum) != (
        expected.bytes,
        expected.records,
        expected.sha256,
    ):
        raise BundleError(
            "checksum", "payload size, count or SHA-256 differs from manifest", file=name
        )
    if not name.endswith(".jsonl") and not rows:
        raise BundleError("schema", "expected one JSON object", file=name)
    return tuple(rows), size, checksum


def _read_bundle(path: Path | bytes, *, limits: BundleLimits, legacy_policy: bool) -> Bundle:
    expanded_bytes = min(limits.expanded_bytes, MAX_UNZIPPED_BYTES)
    try:
        if isinstance(path, bytes):
            size = len(path)
        else:
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise BundleError("zip", "expected a regular ZIP file")
            size = info.st_size
        if size > min(limits.compressed_bytes, MAX_ZIP_BYTES):
            raise BundleError("limit", "ZIP file exceeds the compressed size limit")
        with zipfile.ZipFile(io.BytesIO(path) if isinstance(path, bytes) else path) as archive:
            entries(archive, expanded_bytes)
            (manifest,), size, checksum = read_rows(
                archive, "manifest.json", Manifest, 1, expanded_bytes
            )
            payloads = []
            for name, (model, limit) in ROWS.items():
                if model is Experiment and isinstance(manifest, CustomSuiteManifest):
                    model = CustomSuiteExperiment
                if name in {"environments.jsonl", "runs.jsonl"}:
                    limit = min(limit, limits.runs)
                elif name != "experiment.json":
                    limit = min(limit, limits.tasks)
                rows, actual_size, _ = read_rows(
                    archive, name, model, limit, expanded_bytes - size, manifest.files[name]
                )
                size += actual_size
                payloads.append(rows[0] if name == "experiment.json" else rows)
    except (
        OSError,
        zipfile.BadZipFile,
        NotImplementedError,
        EOFError,
        RuntimeError,
        ValueError,
        zlib.error,
    ) as exc:
        if isinstance(exc, BundleError):
            raise
        raise BundleError("zip", "ZIP could not be opened or failed integrity checks") from None
    snapshot = Snapshot(*payloads)
    if snapshot.experiment.experiment_id != manifest.experiment_id:
        raise BundleError(
            "semantic",
            "experiment ID differs from the manifest",
            file="experiment.json",
            pointer="/experiment_id",
        )
    _validate_snapshot(snapshot, manifest.profile if legacy_policy else None)
    return Bundle(f"sha256:{checksum}", manifest, snapshot)


def read_bundle(path: Path | bytes, *, limits: BundleLimits = BundleLimits()) -> Bundle:
    """Validate MBP encoding, identity and references independently of publication policy."""
    return _read_bundle(path, limits=limits, legacy_policy=False)


def validate_bundle(path: Path | bytes) -> Bundle:
    return _read_bundle(path, limits=BundleLimits(), legacy_policy=True)


def records(rows: tuple, jsonl: bool) -> Iterator[bytes]:
    for row in rows:
        yield canonical(row) + (b"\n" if jsonl else b"")


def write_bundle(path: Path, snapshot: Snapshot, profile: Profile) -> str:
    payloads = snapshot.payloads()
    sorted_snapshot = Snapshot(payloads[0][0], *payloads[1:])
    validate_snapshot(sorted_snapshot, profile)
    infos = {}
    total = 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, rows in zip(PAYLOADS, payloads, strict=True):
            if len(rows) > ROWS[name][1]:
                raise BundleError("limit", "record count exceeds the MBP 1.0 limit", file=name)
            checksum, size = hashlib.sha256(), 0
            with archive.open(name, "w") as entry:
                for data in records(rows, name.endswith(".jsonl")):
                    total += len(data)
                    if len(data) > MAX_LINE_BYTES or total > MAX_UNZIPPED_BYTES:
                        raise BundleError(
                            "limit", "expanded MBP payload exceeds its limit", file=name
                        )
                    entry.write(data)
                    checksum.update(data)
                    size += len(data)
            infos[name] = FileInfo(sha256=checksum.hexdigest(), bytes=size, records=len(rows))
        manifest_type = CustomSuiteManifest if isinstance(snapshot.experiment, CustomSuiteExperiment) else Manifest
        manifest = manifest_type(
            format=FORMAT,
            protocol_version=CUSTOM_SUITE_VERSION if manifest_type is CustomSuiteManifest else VERSION,
            profile=profile,
            experiment_id=snapshot.experiment.experiment_id,
            files=infos,
        )
        data = canonical(manifest)
        if total + len(data) > MAX_UNZIPPED_BYTES:
            raise BundleError("limit", "expanded MBP payload exceeds its limit")
        archive.writestr("manifest.json", data)
    return digest(data)
