from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
)

VERSION = "1.0"
CUSTOM_SUITE_VERSION = "1.1"
FORMAT = "miprism.bundle"
SAFE_INT = 2**53 - 1
MAX_TASKS = 100_000
MAX_RUNS = 200_000
MAX_PARAMETERS = 512
PAYLOADS = (
    "experiment.json",
    "instances.jsonl",
    "configurations.jsonl",
    "tasks.jsonl",
    "environments.jsonl",
    "runs.jsonl",
)

UInt = Annotated[int, Field(ge=0, le=SAFE_INT)]
Positive = Annotated[int, Field(gt=0, le=SAFE_INT)]
Finite = Annotated[float, Field(allow_inf_nan=False)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
PositiveSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]
Hex = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Digest = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]
UUID = Annotated[
    str,
    StringConstraints(
        pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
    ),
]
Text = Annotated[
    str, StringConstraints(min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")
]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_-]{0,79}$")]
ParameterName = Annotated[str, StringConstraints(min_length=1, max_length=200)]
Scalar = (
    bool
    | Annotated[int, Field(ge=-SAFE_INT, le=SAFE_INT)]
    | Finite
    | Annotated[str, Field(max_length=512)]
)
Parameters = Annotated[dict[ParameterName, Scalar], Field(max_length=MAX_PARAMETERS)]
Profile = Literal["public", "private"]
Outcome = Literal["returned", "wall_timeout", "cpu_timeout", "memory_limit", "error", "interrupted"]
EXTERNAL_OUTCOMES: dict[str, Outcome] = {
    "walltime": "wall_timeout",
    "cputime": "cpu_timeout",
    "cputime-soft": "cpu_timeout",
    "memory": "memory_limit",
}
ENGINE_REASONS = {*EXTERNAL_OUTCOMES, "killed", "failed", "files-count", "files-size"}
LIMIT_OUTCOMES = frozenset(EXTERNAL_OUTCOMES.values())
Phase = Literal["setup", "read_model", "solve", "finalize", "unknown"]
Remote = Literal["local", "remote", "unknown"]
Loading = Literal["direct", "gzip", "zip_staged", "unknown"]
Status = Literal[
    "optimal",
    "gap_limit",
    "infeasible",
    "unbounded",
    "infeasible_or_unbounded",
    "time_limit",
    "node_limit",
    "iteration_limit",
    "solution_limit",
    "objective_limit",
    "memory_limit",
    "interrupted",
    "numerical_error",
    "other_limit",
    "unknown",
]
ERROR_CODES = frozenset(
    {
        "license_error",
        "invalid_model",
        "invalid_parameters",
        "solver_version_mismatch",
        "worker_crash",
        "executor_error",
        "worker_output_invalid",
        "solver_error",
        "controller_exit",
        "user_interrupt",
        "resource_changed",
    }
)


def check_timestamp(value: str) -> str:
    datetime.fromisoformat(value)
    return value


Timestamp = Annotated[
    str,
    StringConstraints(
        pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{3}Z$"
    ),
    AfterValidator(check_timestamp),
]


def timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ascending(ids: list[int]) -> list[int]:
    if any(left >= right for left, right in zip(ids, ids[1:])):
        raise ValueError("identifiers must be ascending and unique")
    return ids


IDs = Annotated[list[UInt], AfterValidator(ascending)]


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Software(WireModel):
    name: Text
    version: Text


class BenchmarkProtocol(WireModel):
    id: Slug
    version: Text
    digest: Digest


class Experiment(WireModel):
    experiment_id: UUID
    created_at: Timestamp
    label: Text | None
    producer: Software
    protocol_ref: BenchmarkProtocol | None
    task_count: Annotated[int, Field(gt=0, le=MAX_TASKS)]


class CustomSuite(WireModel):
    name: Annotated[Text, Field(max_length=80)]
    manifest_digest: Digest


class CustomSuiteExperiment(Experiment):
    custom_suite: CustomSuite


stored_experiment = TypeAdapter(Experiment | CustomSuiteExperiment)


class CatalogRef(WireModel):
    suite_id: Slug
    suite_version: Positive
    manifest_digest: Digest
    entry_name: Text


class Instance(WireModel):
    instance_id: Digest
    name: Text
    input_format: Literal["mps"]
    uncompressed_bytes: Positive
    catalog_refs: Annotated[list[CatalogRef], Field(max_length=512)]


class Solver(WireModel):
    name: Slug
    version: Text
    build_id: Text | None


class Request(WireModel):
    threads: Positive
    seed: UInt | None
    solver_time_limit_s: Seconds | None
    wall_limit_s: PositiveSeconds
    cpu_time_limit_s: PositiveSeconds | None
    memory_limit_bytes: Positive
    relative_gap: Seconds | None
    absolute_gap: Seconds | None
    cpu_policy: Literal["physical"]
    numa_policy: Literal["local_preferred", "unbound"]
    container: bool
    max_parallel_jobs: Positive


class ConfigurationBody(WireModel):
    solver: Solver
    request: Request
    native_overrides: Parameters


class Configuration(ConfigurationBody):
    config_id: Digest


class Task(WireModel):
    task_id: Positive
    instance_id: Digest
    config_id: Digest
    repetition: Positive


class Environment(WireModel):
    environment_id: UUID
    captured_at: Timestamp
    os: Text
    architecture: Text
    kernel: Text | None
    cpu_model: Text | None
    host_physical_cores: Positive | None
    host_logical_cpus: Positive | None
    available_physical_cores: Positive
    available_cpu_ids: Annotated[IDs, Field(min_length=1)]
    sockets: Positive | None
    numa_nodes: Positive | None
    available_numa_ids: IDs | None
    memory_total_bytes: Positive | None
    memory_available_bytes: UInt | None
    cgroup_memory_limit_bytes: UInt | None
    cgroup_memory_limit_kind: Literal["finite", "unlimited", "unknown"]
    cgroup_cpu_quota_cores: PositiveSeconds | None
    virtualization: Text | None
    runner: Software
    execution_engine: Software
    python_version: Text | None


class Actual(WireModel):
    solver_version: Text | None
    adapter_version: Text
    applied_parameters: Parameters | None
    cpu_ids: IDs
    numa_ids: IDs | None
    active_jobs_at_start: Positive | None
    container: bool | None
    memory_limit_bytes: Positive | None
    wall_limit_s: PositiveSeconds | None
    cpu_time_limit_s: PositiveSeconds | None
    model_loading: Loading
    remote_solving: Remote


class Execution(WireModel):
    outcome: Outcome
    termination_reason: Slug | None
    exit_code: UInt | None
    exit_signal: Positive | None
    phase: Phase
    error_code: Slug | None


class Measurement(WireModel):
    wall_time_s: Seconds | None
    cpu_time_s: Seconds | None
    peak_memory_bytes: UInt | None


class ModelObservation(WireModel):
    source: Annotated[str, StringConstraints(pattern=r"^solver_api:[a-z][a-z0-9_-]{0,79}$")]
    stage: Literal["loaded_pre_optimize"]
    rows: UInt | None
    columns: UInt | None
    nonzeros: UInt | None
    binary_variables: UInt | None
    integer_variables: UInt | None
    continuous_variables: UInt | None
    objective_sense: Literal["minimize", "maximize", "unknown"]


class Number(WireModel):
    kind: Literal["finite"]
    value: Finite


class SpecialNumber(WireModel):
    kind: Literal["pos_inf", "neg_inf", "unknown"]


ExtendedNumber = Annotated[Number | SpecialNumber, Field(discriminator="kind")]
MissingReason = Literal[
    "not_collected", "not_supported", "not_applicable", "execution_aborted", "unknown"
]


class SolverResult(WireModel):
    status: Status
    native_status: Text
    solver_runtime_s: Seconds | None
    has_incumbent: bool | None
    primal_bound: ExtendedNumber
    dual_bound: ExtendedNumber
    native_relative_gap: ExtendedNumber
    evidence: Literal["solver_reported"]


class Run(WireModel):
    run_id: UUID
    task_id: Positive
    attempt_no: Positive
    environment_id: UUID
    started_at: Timestamp
    finished_at: Timestamp | None
    finalized_at: Timestamp
    actual: Actual
    execution: Execution
    measurement: Measurement
    model_observation: ModelObservation | None
    result: SolverResult | None
    missing_reasons: Annotated[dict[str, MissingReason], Field(max_length=512)] = Field(
        default_factory=dict
    )


class FileInfo(WireModel):
    sha256: Hex
    bytes: UInt
    records: UInt


class Manifest(WireModel):
    format: Literal["miprism.bundle"]
    protocol_version: Literal["1.0"]
    profile: Profile
    experiment_id: UUID
    files: Annotated[dict[str, FileInfo], Field(min_length=6, max_length=6)]

    @field_validator("files")
    @classmethod
    def check_members(cls, value: dict[str, FileInfo]) -> dict[str, FileInfo]:
        if set(value) != set(PAYLOADS):
            raise ValueError("manifest must describe the six payload files")
        return value


class CustomSuiteManifest(Manifest):
    protocol_version: Literal["1.1"]
