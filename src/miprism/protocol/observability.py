"""MBP 1.2 observation, feature and event models. No native dependencies."""

from typing import Annotated, Literal

from pydantic import Field, model_validator

from miprism.protocol.canonical import canonical, digest
from miprism.protocol.models import (
    UUID,
    Digest,
    ExtendedNumber,
    Finite,
    Hex,
    Number,
    Positive,
    Seconds,
    SpecialNumber,
    Text,
    Timestamp,
    UInt,
    WireModel,
)
from miprism.protocol.policy import safe_text
from miprism.protocol.registries import (
    DISTRIBUTIONS,
    FEATURE_FIELDS,
    FEATURE_REGISTRY_DIGEST,
    HISTOGRAMS,
    METRIC_FIELDS,
    METRIC_REGISTRY_DIGEST,
    SAMPLE_LIMIT,
)

VERSION = "1.2"
INTERVAL_NS = 1_000_000_000
IMPROVEMENT_WINDOW_NS = 100_000_000
EVENT_LIMITS = {"phases": 4096, "progress": 20_000, "resources": 20_000}
LOG_LIMIT = 64 * 1024**2
STATISTICS_LIMIT = 8 * 1024**2
CHUNK_BYTES = 4 * 1024**2
CHUNK_RECORDS = 32_768
EVENT_BYTES = 64 * 1024
CHUNK_COMPRESSED_BYTES = 5 * 1024**2
MetricMissing = Literal[
    "not_collected",
    "not_supported",
    "not_applicable",
    "execution_aborted",
    "parse_failed",
    "resource_limit",
    "invalid_value",
    "unknown",
    "withheld",
]
FeatureMissing = Literal[
    "empty_population",
    "overflow",
    "unsupported_model",
    "reader_warning",
    "invalid_value",
    "resource_limit",
    "execution_aborted",
    "input_changed",
    "unknown",
]
ProfileId = Literal["standard-v1", "off"]
EventKind = Literal[
    "run_start",
    "phase_begin",
    "phase_end",
    "incumbent",
    "dual_bound",
    "progress",
    "restart",
    "run_end",
    "observation_warning",
]
Phase = Literal["setup", "read_model", "presolve", "root", "search", "finalize", "unknown"]
Source = Literal[
    "worker",
    "executor",
    "highs.mip_callback",
    "highs.log",
    "highs.final",
    "scip.event",
    "scip.log",
    "scip.concurrent_log",
    "scip.final",
    "cgroup_v2",
]
Scope = Literal["global", "solver_local", "worker_local", "cgroup", "unknown"]
Precision = Literal["native", "display_rounded", "unknown"]
Clock = Literal["executor_monotonic_ns", "worker_monotonic_ns"]
Boundary = Literal["observed_event", "native_summary", "log_parsed", "inferred", "unknown"]
StreamKind = Literal["phases", "progress", "resources"]
WarningCode = Literal[
    "callback_failed",
    "truncated",
    "writer_failed",
    "clock_mismatch",
    "sample_skipped",
    "log_unrecognized",
    "invalid_value",
]
PresolveStatus = Literal[
    "reduced",
    "unchanged",
    "solved",
    "infeasible",
    "unbounded",
    "infeasible_or_unbounded",
    "unknown",
]
MetricValue = ExtendedNumber | UInt | Finite | PresolveStatus
MetricMap = Annotated[dict[str, MetricValue], Field(max_length=len(METRIC_FIELDS))]


class Reader(WireModel):
    name: Literal["highspy"] = "highspy"
    version: Text
    build_id: Digest
    binding_version: Text

    @model_validator(mode="after")
    def valid_versions(self):
        safe_text(self.version, self.binding_version)
        return self


class Capability(WireModel):
    solver: Literal["highs", "scip"]
    solver_version: Text
    binding: Literal["highspy", "pyscipopt"]
    binding_version: Text
    build_id: Digest
    threads: Positive
    mode: Literal["serial", "parallel", "concurrent"]
    adapter: Literal["highs-observe-v1", "scip-observe-v1"]
    progress_global_bounds: Literal["native_event", "native_log", "not_supported"]
    nodes_processed: Literal["native_api", "native_log", "not_supported"]
    lp_iterations: Literal["native_api", "native_log", "not_supported"]
    nodes_open: Literal["native_api", "native_log", "not_supported"]
    presolve_summary: Literal["native_log", "native_api_and_log", "not_supported"]
    root_summary: Literal["native_event_and_log", "native_log", "not_supported"]
    resource_trace: Literal["cgroup_v2"] = "cgroup_v2"
    probe_status: Literal["passed", "failed", "not_collected"]

    @model_validator(mode="after")
    def mode_matches(self):
        safe_text(self.solver_version, self.binding_version)
        mode = (
            "serial"
            if self.threads == 1
            else ("parallel" if self.solver == "highs" else "concurrent")
        )
        if self.mode != mode or self.adapter != f"{self.solver}-observe-v1":
            raise ValueError("adapter and mode must correspond to the solver and threads")
        if self.binding != ("highspy" if self.solver == "highs" else "pyscipopt"):
            raise ValueError("binding differs from the declared solver")
        if self.probe_status == "passed" and self.progress_global_bounds == "not_supported":
            raise ValueError("a passed observation probe requires global bounds")
        return self


class ObservationPlan(WireModel):
    schema_version: Literal[1] = 1
    profile: ProfileId
    feature_spec: Literal["model-features-v1"] = "model-features-v1"
    feature_registry_digest: Digest = FEATURE_REGISTRY_DIGEST
    metric_registry_digest: Digest = METRIC_REGISTRY_DIGEST
    feature_policy: Literal["extract", "off"]
    reader: Reader | None
    feature_config_digest: Digest | None
    feature_time_limit_s: Positive
    feature_memory_limit_bytes: Positive
    feature_cores: Literal[1] = 1
    clock: Literal["executor_monotonic_ns"] = "executor_monotonic_ns"
    progress_min_interval_ms: Literal[1000] = 1000
    resource_interval_ms: Literal[1000] = 1000
    improvement_window_ms: Literal[100] = 100
    lifecycle_limit: Literal[4096] = 4096
    progress_limit: Literal[20000] = 20_000
    resource_limit: Literal[20000] = 20_000
    raw_log_limit_bytes: Literal[67108864] = LOG_LIMIT
    statistics_limit_bytes: Literal[8388608] = STATISTICS_LIMIT
    capabilities: Annotated[list[Capability], Field(max_length=2048)]

    @model_validator(mode="after")
    def profiles_match(self):
        enabled = self.profile == "standard-v1"
        if (self.feature_policy == "extract") != enabled or (self.reader is not None) != enabled:
            raise ValueError("feature policy and reader must agree with the observation profile")
        if enabled:
            expected = feature_config_digest(
                self.feature_time_limit_s, self.feature_memory_limit_bytes
            )
            if self.feature_config_digest != expected:
                raise ValueError("feature config digest differs from the frozen policy")
            if not self.capabilities or any(
                row.probe_status != "passed" for row in self.capabilities
            ):
                raise ValueError("standard-v1 requires passed build and mode probes")
        elif self.feature_config_digest is not None or any(
            row.probe_status != "not_collected" for row in self.capabilities
        ):
            raise ValueError("off requires an inactive observation policy")
        if (self.feature_registry_digest, self.metric_registry_digest) != (
            FEATURE_REGISTRY_DIGEST,
            METRIC_REGISTRY_DIGEST,
        ):
            raise ValueError("unsupported feature or metric registry digest")
        keys = [(row.solver, row.threads) for row in self.capabilities]
        if keys != sorted(set(keys)):
            raise ValueError("capabilities must be unique and ordered by solver and threads")
        return self


def feature_config_digest(seconds: int, memory: int) -> str:
    return digest(
        canonical(
            {
                "profile": "model-features-v1",
                "time_limit_s": seconds,
                "memory_limit_bytes": memory,
                "cores": 1,
            }
        )
    )


class FeatureMeasurement(WireModel):
    wall_time_s: Seconds | None
    cpu_time_s: Seconds | None
    peak_memory_bytes: UInt | None


class Histogram(WireModel):
    edges: Annotated[list[int], Field(max_length=64)]
    counts: Annotated[list[UInt], Field(max_length=64)]
    overflow: UInt = 0


class Approximation(WireModel):
    method: Literal["exact_histogram", "exact", "systematic_canonical"]
    sample_count: UInt
    total_count: UInt
    approximate: bool

    @model_validator(mode="after")
    def sample_size(self):
        if self.sample_count > self.total_count or self.approximate != (
            self.sample_count < self.total_count
        ):
            raise ValueError("invalid sample counts")
        if self.approximate != (self.method == "systematic_canonical"):
            raise ValueError("approximation flag differs from the algorithm")
        if self.method == "systematic_canonical" and self.sample_count != SAMPLE_LIMIT:
            raise ValueError("invalid systematic sample size")
        return self


FeatureValue = UInt | Finite | Literal["minimize", "maximize"] | None


class FeaturePayload(WireModel):
    instance_id: Digest
    spec: Literal["model-features-v1"] = "model-features-v1"
    registry_digest: Digest = FEATURE_REGISTRY_DIGEST
    reader: Reader
    config_id: Digest
    extracted_at: Timestamp
    status: Literal["complete", "partial", "failed", "unsupported"]
    reason: FeatureMissing | None = None
    measurement: FeatureMeasurement
    features: Annotated[dict[str, FeatureValue], Field(max_length=len(FEATURE_FIELDS))]
    distributions: Annotated[dict[str, Histogram], Field(max_length=len(HISTOGRAMS))]
    missing_reasons: Annotated[dict[str, FeatureMissing], Field(max_length=len(FEATURE_FIELDS))]
    approximation: Annotated[dict[str, Approximation], Field(max_length=len(DISTRIBUTIONS))]

    @model_validator(mode="after")
    def validate_registry(self):
        if self.registry_digest != FEATURE_REGISTRY_DIGEST:
            raise ValueError("unknown feature registry digest")
        if (self.status == "complete") != (self.reason is None):
            raise ValueError("feature status and reason differ")
        if self.status in {"failed", "unsupported"} and (
            self.features or self.distributions or self.approximation or self.missing_reasons
        ):
            raise ValueError(
                "unavailable feature profiles cannot contain measurements of the model"
            )
        if self.status == "complete" and (
            self.features.keys() != FEATURE_FIELDS.keys()
            or self.distributions.keys() != HISTOGRAMS.keys()
            or self.approximation.keys() != DISTRIBUTIONS.keys()
        ):
            raise ValueError("complete profile must cover the feature registry")
        if self.missing_reasons.keys() != {
            key for key, value in self.features.items() if value is None
        }:
            raise ValueError("feature nulls require corresponding missing reasons")
        for key, value in self.features.items():
            if key not in FEATURE_FIELDS:
                raise ValueError(f"unknown feature ID {key!r}")
            kind = FEATURE_FIELDS[key]["type"]
            if value is None:
                continue
            if kind == "uint" and (type(value) is not int or value < 0):
                raise ValueError(f"expected an unsigned count for {key}")
            if kind in ("number", "fraction") and type(value) not in (int, float):
                raise ValueError(f"expected a numeric feature for {key}")
            if kind == "fraction" and not 0 <= value <= 1:
                raise ValueError(f"fraction out of range for {key}")
            if kind == "sense" and value not in {"minimize", "maximize"}:
                raise ValueError(f"invalid objective sense for {key}")
        for key, histogram in self.distributions.items():
            if (
                key not in HISTOGRAMS
                or histogram.edges != list(HISTOGRAMS[key])
                or len(histogram.counts) != len(histogram.edges)
            ):
                raise ValueError(f"invalid histogram buckets for {key!r}")
        for key, method in self.approximation.items():
            if key not in DISTRIBUTIONS or method.total_count < (
                self.features.get(f"{key}.count") or 0
            ):
                raise ValueError(f"inconsistent distribution population for {key!r}")
        for key in (
            "degree.row_nnz",
            "degree.col_nnz",
            "scale.log10_abs_coef",
            "graph.component_size",
        ):
            if key in self.distributions:
                histogram = self.distributions[key]
                if sum(histogram.counts) + histogram.overflow != self.features.get(f"{key}.count"):
                    raise ValueError(f"inconsistent histogram population for {key}")
        return self


class FeatureArtifact(FeaturePayload):
    feature_id: Digest

    @model_validator(mode="after")
    def payload_hash(self):
        if self.feature_id != digest(
            canonical(self.model_dump(mode="json", exclude={"feature_id"}))
        ):
            raise ValueError("feature payload digest differs from feature_id")
        return self


def feature_artifact(payload: FeaturePayload) -> FeatureArtifact:
    return FeatureArtifact(**payload.model_dump(), feature_id=digest(canonical(payload)))


class WithheldFeature(WireModel):
    instance_id: Digest
    status: Literal["withheld"] = "withheld"


FeatureProfile = FeatureArtifact | WithheldFeature


def check_metrics(metrics: MetricMap, source: Source, scope: Scope, phase: Phase) -> None:
    for key, value in metrics.items():
        if key not in METRIC_FIELDS:
            raise ValueError(f"unknown metric ID {key!r}")
        spec = METRIC_FIELDS[key]
        if (
            source not in spec["sources"]
            or phase not in spec["stages"]
            or spec["scope"] not in {"source", scope}
        ):
            raise ValueError(f"metric {key} is invalid for this source, scope or stage")
        kind = spec["type"]
        if kind == "extended":
            if not isinstance(value, (Number, SpecialNumber)):
                raise ValueError(f"expected ExtendedNumber for {key}")
            if key == "gap.native" and (
                value.kind == "neg_inf" or isinstance(value, Number) and value.value < 0
            ):
                raise ValueError("negative relative gap")
        elif kind == "uint" and (type(value) is not int or value < 0):
            raise ValueError(f"expected an unsigned count for {key}")
        elif kind in {"number", "nonnegative"} and (
            type(value) not in {int, float} or kind == "nonnegative" and value < 0
        ):
            raise ValueError(f"expected a numeric metric for {key}")
        elif kind == "presolve_status" and type(value) is not str:
            raise ValueError("presolve status must be a registered value")


class Event(WireModel):
    run_id: UUID
    stream: StreamKind
    seq: Positive
    elapsed_ns: UInt
    solver_elapsed_s: Seconds | None = None
    event: EventKind
    phase: Phase = "unknown"
    epoch: UInt = 0
    span_id: Positive | None = None
    source: Source
    scope: Scope
    precision: Precision
    metrics: MetricMap = Field(default_factory=dict)
    warning: WarningCode | None = None

    @model_validator(mode="after")
    def validate_event(self):
        check_metrics(self.metrics, self.source, self.scope, self.phase)
        if (self.warning is not None) != (self.event == "observation_warning"):
            raise ValueError("warning codes belong only to observation_warning events")
        if self.stream == "resources":
            if (
                self.source != "cgroup_v2"
                or self.scope != "cgroup"
                or self.event not in {"progress", "observation_warning"}
            ):
                raise ValueError("invalid resource event")
        elif self.source == "cgroup_v2":
            raise ValueError("cgroup samples belong to the resource stream")
        if (
            self.event in {"run_start", "run_end", "phase_begin", "phase_end", "restart"}
            and self.stream != "phases"
        ):
            raise ValueError("lifecycle events belong to the phases stream")
        if self.source.endswith(".log") or self.source == "scip.concurrent_log":
            if self.precision != "display_rounded":
                raise ValueError("native display values must be labelled display_rounded")
        return self


class PhaseSummary(WireModel):
    phase: Phase
    epoch: UInt = 0
    span_id: Positive | None = None
    scope: Scope
    start_elapsed_ns: UInt | None = None
    end_elapsed_ns: UInt | None = None
    duration_s: Seconds | None = None
    source: Source
    boundary_quality: Boundary
    metrics: MetricMap = Field(default_factory=dict)
    missing_reasons: dict[str, MetricMissing] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_phase(self):
        check_metrics(self.metrics, self.source, self.scope, self.phase)
        if (
            self.start_elapsed_ns is not None
            and self.end_elapsed_ns is not None
            and self.end_elapsed_ns < self.start_elapsed_ns
        ):
            raise ValueError("reversed phase boundaries")
        if self.boundary_quality == "unknown" and (
            self.start_elapsed_ns is not None or self.end_elapsed_ns is not None
        ):
            raise ValueError("unknown phase cannot claim timed boundaries")
        if any(key not in METRIC_FIELDS or key in self.metrics for key in self.missing_reasons):
            raise ValueError("invalid phase missing reason")
        return self


class Statistics(WireModel):
    source: Literal["highs.final", "scip.final", "highs.log"]
    scope: Scope
    metrics: MetricMap

    @model_validator(mode="after")
    def validate_stats(self):
        check_metrics(self.metrics, self.source, self.scope, "finalize")
        return self


class ChunkRef(WireModel):
    sha256: Hex
    uncompressed_bytes: Annotated[int, Field(gt=0, le=CHUNK_BYTES)]
    records: Annotated[int, Field(gt=0, le=CHUNK_RECORDS)]
    first_seq: Positive
    last_seq: Positive
    first_elapsed_ns: UInt
    last_elapsed_ns: UInt

    @model_validator(mode="after")
    def sequence(self):
        if (
            self.last_seq - self.first_seq + 1 != self.records
            or self.last_elapsed_ns < self.first_elapsed_ns
        ):
            raise ValueError("invalid chunk boundaries")
        return self


class Stream(WireModel):
    kind: StreamKind
    event_schema: Literal["events-v1"] = Field(default="events-v1", alias="schema")
    clock: Clock = "executor_monotonic_ns"
    records: UInt
    observed_count: UInt
    coalesced_count: UInt
    dropped_count: UInt
    skipped_count: UInt
    last_observed_elapsed_ns: UInt | None
    coverage_end_elapsed_ns: UInt | None
    truncated: bool
    sources: list[Source]
    chunks: Annotated[list[ChunkRef], Field(max_length=512)]

    @model_validator(mode="after")
    def boundaries(self):
        previous_seq = 0
        previous_time = 0
        for chunk in self.chunks:
            if chunk.first_seq != previous_seq + 1 or chunk.first_elapsed_ns < previous_time:
                raise ValueError("chunks must cover consecutive records in time order")
            previous_seq, previous_time = chunk.last_seq, chunk.last_elapsed_ns
        if not self.records <= EVENT_LIMITS[self.kind] or self.records != previous_seq:
            raise ValueError("record count differs from stream bounds")
        if (self.records > 0) != (self.coverage_end_elapsed_ns is not None):
            raise ValueError("coverage end must be present for nonempty streams")
        if self.records and (
            self.coverage_end_elapsed_ns != previous_time
            or self.last_observed_elapsed_ns is None
            or self.last_observed_elapsed_ns < previous_time
        ):
            raise ValueError("timestamps differ from stream bounds")
        if self.observed_count < self.records + self.coalesced_count + self.dropped_count:
            raise ValueError("inconsistent stream counters")
        if self.sources != sorted(set(self.sources)) or bool(self.sources) != bool(self.records):
            raise ValueError("stream sources must be sorted and accurately describe coverage")
        return self


class Observation(WireModel):
    run_id: UUID
    profile: ProfileId
    registry_digest: Digest = METRIC_REGISTRY_DIGEST
    coverage: Literal["complete", "partial", "unavailable", "not_collected", "withheld"]
    coverage_reason: MetricMissing | None = None
    clock: Clock = "executor_monotonic_ns"
    solve_start_elapsed_ns: UInt | None = None
    phase_summaries: Annotated[list[PhaseSummary], Field(max_length=EVENT_LIMITS["phases"])] = (
        Field(default_factory=list)
    )
    final_statistics: Annotated[list[Statistics], Field(max_length=8)] = Field(default_factory=list)
    streams: Annotated[list[Stream], Field(max_length=3)] = Field(default_factory=list)
    missing_reasons: Annotated[dict[str, MetricMissing], Field(max_length=len(METRIC_FIELDS))] = (
        Field(default_factory=dict)
    )

    @model_validator(mode="after")
    def validate_coverage(self):
        if self.registry_digest != METRIC_REGISTRY_DIGEST:
            raise ValueError("unknown metric registry digest")
        if (self.coverage == "complete") != (self.coverage_reason is None):
            raise ValueError("coverage and missing reason differ")
        if self.coverage in {"not_collected", "withheld", "unavailable"} and (
            self.streams
            or self.phase_summaries
            or self.final_statistics
            or self.solve_start_elapsed_ns is not None
            or self.missing_reasons
        ):
            raise ValueError(
                "unavailable observations cannot contain observations or stream references"
            )
        if self.coverage in {"not_collected", "withheld"} and self.coverage_reason != self.coverage:
            raise ValueError("coverage reason must agree with disclosure status")
        if (self.profile == "off") != (self.coverage == "not_collected"):
            raise ValueError("off must be recorded as not_collected")
        kinds = [stream.kind for stream in self.streams]
        if kinds != sorted(set(kinds)) or any(
            key not in METRIC_FIELDS for key in self.missing_reasons
        ):
            raise ValueError("invalid stream order, duplicate stream, or unknown missing metric")
        if self.coverage == "complete" and (
            "phases" not in kinds
            or "resources" not in kinds
            or any(stream.truncated or stream.dropped_count for stream in self.streams)
        ):
            raise ValueError(
                "complete observations require lifecycle and resources without data loss"
            )
        return self


class Artifact(WireModel):
    """An immutable local file reference. Local paths never enter MBP."""

    name: Text
    sha256: Digest
    bytes: UInt
    kind: Literal["index", "chunk", "raw_log", "raw_statistics", "diagnostic"]
