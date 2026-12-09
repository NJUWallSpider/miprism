"""MBP 1.2 index and addressed event blobs, independent of the runner."""

import hashlib
import io
import os
import re
import stat
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, TypeAdapter

from miprism.protocol.bundle import (
    Bundle,
    BundleError,
    Snapshot,
    failure,
    index_sorted,
    read_rows,
    records,
    validate_bundle,
    validate_snapshot,
)
from miprism.protocol.canonical import canonical, digest, wire_data
from miprism.protocol.chunks import chunk_name, read_chunk, regular_file
from miprism.protocol.models import (
    PAYLOADS,
    UUID,
    Configuration,
    Digest,
    Environment,
    FileInfo,
    Instance,
    Profile,
    Run,
    Task,
    WireModel,
    stored_experiment,
)
from miprism.protocol.observability import (
    CHUNK_COMPRESSED_BYTES,
    VERSION,
    FeatureArtifact,
    FeatureProfile,
    Observation,
    ObservationPlan,
)

INDEX = "index.miprism.zip"
EXTRA = ("observation_plan.json", "feature_profiles.jsonl", "observations.jsonl")
MEMBERS = PAYLOADS + EXTRA
BLOB_NAME = re.compile(r"[0-9a-f]{64}\.jsonl\.zst")
INDEX_BYTES = 16 * 1024**2
INDEX_EXPANDED = 64 * 1024**2
MAX_TASKS = 10_000
MAX_ATTEMPTS = 20_000
PACKAGE_BYTES = 4 * 1024**3
EXPANDED_BLOBS = 16 * 1024**3
MAX_BLOBS = 200_000
ROWS = {
    "experiment.json": (stored_experiment, 1),
    "instances.jsonl": (Instance, MAX_TASKS),
    "configurations.jsonl": (Configuration, MAX_TASKS),
    "tasks.jsonl": (Task, MAX_TASKS),
    "environments.jsonl": (Environment, MAX_ATTEMPTS),
    "runs.jsonl": (Run, MAX_ATTEMPTS),
    "observation_plan.json": (ObservationPlan, 1),
    "feature_profiles.jsonl": (TypeAdapter(FeatureProfile), MAX_TASKS),
    "observations.jsonl": (Observation, MAX_ATTEMPTS),
}


class Disclosure(WireModel):
    features: bool
    telemetry: bool


class PackageManifest(WireModel):
    format: Literal["miprism.bundle"] = "miprism.bundle"
    protocol_version: Literal["1.2"] = VERSION
    profile: Profile
    experiment_id: UUID
    plan_digest: Digest
    disclosure: Disclosure
    files: Annotated[dict[str, FileInfo], Field(min_length=9, max_length=9)]


def plan_digest(members: dict[str, FileInfo]) -> str:
    return digest(canonical({key: members[key].sha256 for key in (*PAYLOADS[:4], EXTRA[0])}))


@dataclass(frozen=True)
class Package(Bundle):
    manifest: PackageManifest
    observation_plan: ObservationPlan
    features: tuple[FeatureProfile, ...]
    observations: tuple[Observation, ...]
    index_bytes: int
    blob_bytes: int = 0
    raw_blob_bytes: int = 0
    blobs: int = 0

    def summary(self) -> dict:
        from collections import Counter

        return super().summary() | {
            "plan_digest": self.manifest.plan_digest,
            "observation_plan": wire_data(self.observation_plan),
            "feature_coverage": dict(Counter(row.status for row in self.features)),
            "observation_coverage": dict(Counter(row.coverage for row in self.observations)),
            "observation_reasons": dict(
                Counter(row.coverage_reason for row in self.observations if row.coverage_reason)
            ),
            "disclosure": wire_data(self.manifest.disclosure),
            "index_bytes": self.index_bytes,
            "blob_bytes": self.blob_bytes,
            "uncompressed_blob_bytes": self.raw_blob_bytes,
            "blobs": self.blobs,
        }


def regular_zip_member(info: zipfile.ZipInfo, methods: set[int]):
    return (
        info.orig_filename == info.filename
        and not info.flag_bits & 1
        and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG)
        and info.compress_type in methods
    )


def validate_index(package: Package) -> None:
    snap, plan = package.snapshot, package.observation_plan
    validate_snapshot(snap, package.manifest.profile)
    if snap.experiment.experiment_id != package.manifest.experiment_id:
        raise failure("manifest.json", 1, "/experiment_id", "experiment ID differs")
    if plan_digest(package.manifest.files) != package.manifest.plan_digest:
        raise failure("manifest.json", 1, "/plan_digest", "immutable plan digest differs")
    disclosure = package.manifest.disclosure
    if package.manifest.profile == "private" and not (disclosure.features and disclosure.telemetry):
        raise failure(
            "manifest.json",
            1,
            "/disclosure",
            "private profile includes all exchangeable observations",
        )
    instances = {row.instance_id for row in snap.instances}
    configs = {row.config_id: row for row in snap.configurations}
    modes = {(row.solver, row.threads): row for row in plan.capabilities}
    for line, row in enumerate(snap.configurations, 1):
        if row.solver.name not in {"highs", "scip"}:
            raise failure(
                "configurations.jsonl", line, "/solver/name", "unsupported MBP 1.2 solver"
            )
        cap = modes.get((row.solver.name, row.request.threads))
        if (
            cap is None
            or cap.solver_version != row.solver.version
            or cap.build_id != row.solver.build_id
        ):
            raise failure(
                "configurations.jsonl",
                line,
                "/solver",
                "configuration differs from its frozen capability",
            )
        if plan.profile == "standard-v1" and row.request.container:
            raise failure(
                "configurations.jsonl",
                line,
                "/request/container",
                "standard-v1 requires recoverable worker output",
            )
    if set(modes) != {(row.solver.name, row.request.threads) for row in snap.configurations}:
        raise failure(
            "observation_plan.json", 1, "/capabilities", "plan contains an unused capability"
        )

    features_by_id = index_sorted(package.features, lambda row: row.instance_id, EXTRA[1])
    run_lookup = {run.run_id: run for run in snap.runs}
    observations = index_sorted(package.observations, lambda row: row.run_id, EXTRA[2])
    if set(observations) != set(run_lookup):
        raise BundleError(
            "reference", "each terminal attempt requires exactly one observation", file=EXTRA[2]
        )
    if plan.feature_policy == "off" and package.features:
        raise BundleError("reference", "off cannot contain feature bindings", file=EXTRA[1])
    if plan.feature_policy == "extract":
        required = {snap.tasks[run.task_id - 1].instance_id for run in snap.runs}
        if not required <= set(features_by_id):
            raise BundleError(
                "reference",
                "attempted instances require frozen features or a withholding marker",
                file=EXTRA[1],
            )
    for line, row in enumerate(package.features, 1):
        if row.instance_id not in instances:
            raise failure(EXTRA[1], line, "/instance_id", "feature references an absent instance")
        if isinstance(row, FeatureArtifact) != disclosure.features:
            raise failure(EXTRA[1], line, "/status", "feature disclosure differs from the manifest")
        if isinstance(row, FeatureArtifact) and (
            row.reader != plan.reader
            or row.registry_digest != plan.feature_registry_digest
            or row.config_id != plan.feature_config_digest
        ):
            raise failure(
                EXTRA[1], line, "/config_id", "feature policy differs from the immutable plan"
            )
    for line, row in enumerate(package.observations, 1):
        run = run_lookup[row.run_id]
        config = configs[snap.tasks[run.task_id - 1].config_id]
        if row.profile != plan.profile or row.registry_digest != plan.metric_registry_digest:
            raise failure(EXTRA[2], line, "/profile", "observation differs from the immutable plan")
        if row.profile == "standard-v1" and (row.coverage != "withheld") != disclosure.telemetry:
            raise failure(EXTRA[2], line, "/coverage", "telemetry disclosure differs from manifest")
        if row.coverage == "complete" and run.execution.outcome != "returned":
            raise failure(
                EXTRA[2],
                line,
                "/coverage",
                "externally terminated attempt cannot have complete observation coverage",
            )
        for entry in (*row.phase_summaries, *row.final_statistics):
            check_source(entry.source, config, row.run_id)
            if (
                entry.source == "scip.final"
                and config.request.threads > 1
                and entry.scope != "solver_local"
            ):
                raise failure(
                    EXTRA[2],
                    line,
                    "/final_statistics",
                    "concurrent solver counters are worker-local",
                )


def check_source(source, config, run_id):
    if "." in source and source.split(".", 1)[0] != config.solver.name:
        raise BundleError(
            "semantic", f"attempt {run_id} references a different native solver", file=EXTRA[2]
        )
    if (
        source == "scip.concurrent_log"
        and config.request.threads == 1
        or source == "scip.event"
        and config.request.threads > 1
    ):
        raise BundleError(
            "semantic", "observation source differs from SCIP execution mode", file=EXTRA[2]
        )


def read_index(data: bytes) -> Package:
    if len(data) > INDEX_BYTES:
        raise BundleError("limit", "MBP 1.2 index exceeds its 16 MiB compressed limit", file=INDEX)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            infos = archive.infolist()
            names = set(MEMBERS) | {"manifest.json"}
            if len(infos) != len(names) or {info.filename for info in infos} != names:
                raise BundleError(
                    "zip_entries", "MBP 1.2 index requires ten unique root entries", file=INDEX
                )
            if any(
                not regular_zip_member(info, {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED})
                for info in infos
            ):
                raise BundleError(
                    "zip_entries", "invalid index member type or compression", file=INDEX
                )
            if sum(info.file_size for info in infos) > INDEX_EXPANDED:
                raise BundleError(
                    "limit", "MBP 1.2 index exceeds its 64 MiB expanded limit", file=INDEX
                )
            (manifest,), size, sha = read_rows(
                archive, "manifest.json", PackageManifest, 1, INDEX_EXPANDED
            )
            if set(manifest.files) != set(MEMBERS):
                raise failure(
                    "manifest.json", 1, "/files", "index member list differs from manifest"
                )
            payloads = []
            for name, (model, limit) in ROWS.items():
                rows, length, _ = read_rows(
                    archive, name, model, limit, INDEX_EXPANDED - size, manifest.files[name]
                )
                size += length
                payloads.append(rows if name.endswith(".jsonl") else rows[0])
    except (
        OSError,
        EOFError,
        ValueError,
        zipfile.BadZipFile,
        zlib.error,
        RuntimeError,
        NotImplementedError,
    ) as exc:
        if isinstance(exc, BundleError):
            raise
        raise BundleError("zip", "MBP 1.2 index failed ZIP integrity checks", file=INDEX) from None
    result = Package(f"sha256:{sha}", manifest, Snapshot(*payloads[:6]), *payloads[6:], len(data))
    validate_index(result)
    return result


def referenced(package: Package):
    for obs in package.observations:
        for stream in obs.streams:
            for ref in stream.chunks:
                yield obs, stream, ref


def validate_blobs(index: Package, available: set[str], read_blob) -> Package:
    from dataclasses import replace

    links = list(referenced(index))
    expected = {chunk_name(ref.sha256) for _, _, ref in links}
    if (
        len(links) > MAX_BLOBS
        or sum(ref.uncompressed_bytes for _, _, ref in links) > EXPANDED_BLOBS
    ):
        raise BundleError("limit", "total expanded observation budget exceeded")
    if available != expected:
        raise BundleError("reference", "package has missing or unreferenced blobs")
    configs = {row.config_id: row for row in index.snapshot.configurations}
    runs = {run.run_id: run for run in index.snapshot.runs}
    compressed, expanded, verified = 0, 0, set()
    for observation in index.observations:
        run = runs[observation.run_id]
        config = configs[index.snapshot.tasks[run.task_id - 1].config_id]
        core = set()
        for stream in observation.streams:
            sources = set()
            for ref in stream.chunks:
                name = chunk_name(ref.sha256)
                content = read_blob(name, CHUNK_COMPRESSED_BYTES + 1)
                if name not in verified:
                    verified.add(name)
                    compressed += len(content)
                    expanded += ref.uncompressed_bytes
                    if compressed + index.index_bytes > PACKAGE_BYTES:
                        raise BundleError("limit", "total compressed package budget exceeded")
                for row in read_chunk(content, ref, observation.run_id, stream.kind):
                    sources.add(row.source)
                    core.update(row.metrics)
                    check_source(row.source, config, observation.run_id)
            if sources != set(stream.sources):
                raise failure(
                    EXTRA[2], 1, "/streams/sources", "stream source list differs from actual events"
                )
        if observation.coverage == "complete":
            presolved = any(
                row.metrics.get("presolve.status")
                in {"solved", "infeasible", "unbounded", "infeasible_or_unbounded"}
                for row in observation.phase_summaries
            )
            info = run.model_observation
            lp = bool(info and info.integer_variables == 0 and info.binary_variables == 0)
            if not {"resource.cpu_usage_ns", "resource.memory_current_bytes"} <= core or (
                not (presolved or lp) and not {"bound.primal", "bound.dual"} <= core
            ):
                raise BundleError(
                    "semantic",
                    "complete observation is missing its core measured metrics",
                    file=EXTRA[2],
                )
    return replace(index, blobs=len(expected), blob_bytes=compressed, raw_blob_bytes=expanded)


@contextmanager
def directory(path, *, parent=None):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent)
    try:
        yield fd
    finally:
        os.close(fd)


def member_names(fd: int, limit: int) -> set[str]:
    names = set()
    with os.scandir(fd) as entries:
        for entry in entries:
            if len(names) >= limit:
                raise BundleError("limit", "package directory contains too many members")
            names.add(entry.name)
    return names


def read_directory(path: Path) -> Package:
    with directory(path) as root:
        if member_names(root, 2) != {INDEX, "blobs"}:
            raise BundleError(
                "package_entries", "expected index.miprism.zip and blobs/ at package root"
            )
        with regular_file(INDEX, directory=root) as handle:
            index = read_index(handle.read(INDEX_BYTES + 1))
        with directory("blobs", parent=root) as contents:
            names = member_names(contents, MAX_BLOBS)
            if len(names) > MAX_BLOBS or any(not BLOB_NAME.fullmatch(name) for name in names):
                raise BundleError("package_entries", "invalid or excessive blob filenames")

            def read(name, limit):
                with regular_file(name, directory=contents) as handle:
                    return handle.read(limit)

            return validate_blobs(index, names, read)


def bounded_zip(handle: io.BufferedIOBase) -> zipfile.ZipFile:
    # zipfile loads the central directory before exposing any ZipInfo. Bound
    # that read separately from both the index and blob payloads.
    eocd = zipfile._EndRecData(handle)
    if (
        eocd is None
        or eocd[zipfile._ECD_SIZE] > 32 * 1024**2
        or eocd[zipfile._ECD_ENTRIES_TOTAL] > MAX_BLOBS + 1
    ):
        raise BundleError("limit", "portable archive directory exceeds its budget or is invalid")
    handle.seek(0)
    return zipfile.ZipFile(handle)


def read_wrapper(path: Path) -> Package:
    with regular_file(path) as handle:
        if os.fstat(handle.fileno()).st_size > PACKAGE_BYTES + 64 * 1024**2:
            raise BundleError("limit", "portable archive exceeds its size budget")
        with bounded_zip(handle) as archive:
            members = archive.infolist()
            paths = {info.filename for info in members}
            if len(paths) != len(members) or INDEX not in paths:
                raise BundleError(
                    "package_entries", "portable archive has missing or duplicate members"
                )
            for info in members:
                if not regular_zip_member(info, {zipfile.ZIP_STORED}):
                    raise BundleError(
                        "package_entries", "portable archive permits regular stored members only"
                    )
                if info.filename == INDEX:
                    limit = INDEX_BYTES
                elif info.filename.startswith("blobs/") and BLOB_NAME.fullmatch(info.filename[6:]):
                    limit = CHUNK_COMPRESSED_BYTES
                else:
                    raise BundleError(
                        "package_entries", "portable archive contains an unexpected member"
                    )
                if info.file_size > limit or info.file_size != info.compress_size:
                    raise BundleError(
                        "limit", "portable archive member exceeds its transport budget"
                    )

            def read_member(name, length):
                with archive.open(name) as member:
                    return member.read(length)

            index = read_index(read_member(INDEX, INDEX_BYTES + 1))
            return validate_blobs(
                index,
                {name[6:] for name in paths if name != INDEX},
                lambda name, limit: read_member(f"blobs/{name}", limit),
            )


def validate_exchange(path: Path) -> Bundle | Package:
    try:
        if path.is_symlink():
            raise BundleError("package_entries", "exchange input must not be a symlink")
        if path.is_dir():
            return read_directory(path)
        with regular_file(path) as handle:
            with bounded_zip(handle) as archive:
                members = archive.namelist()
                portable = INDEX in members
                if not portable and "observation_plan.json" in members:
                    raise BundleError(
                        "version",
                        "Open the MBP 1.2 package directory or portable archive containing the index.",
                        file=INDEX,
                    )
        return read_wrapper(path) if portable else validate_bundle(path)
    except (OSError, EOFError, zipfile.BadZipFile, zlib.error, RuntimeError, ValueError) as exc:
        if isinstance(exc, BundleError):
            raise
        raise BundleError(
            "package", "cannot read the package or its files failed integrity checks"
        ) from None


def write_index(path, snapshot, profile, plan, features, observations, disclosure) -> str:
    entries = (
        *snapshot.payloads(),
        (plan,),
        tuple(sorted(features, key=lambda row: row.instance_id)),
        tuple(sorted(observations, key=lambda row: row.run_id)),
    )
    files, total = {}, 0
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zip_out:
        for name, rows in zip(MEMBERS, entries, strict=True):
            if len(rows) > ROWS[name][1]:
                raise BundleError("limit", "MBP 1.2 index record limit exceeded", file=name)
            sha, size = hashlib.sha256(), 0
            with zip_out.open(name, "w") as sink:
                for data in records(rows, name.endswith(".jsonl")):
                    size += len(data)
                    total += len(data)
                    if total > INDEX_EXPANDED or len(data) > 256 * 1024:
                        raise BundleError(
                            "limit", "MBP 1.2 index expanded or line limit exceeded", file=name
                        )
                    sha.update(data)
                    sink.write(data)
            files[name] = FileInfo(sha256=sha.hexdigest(), bytes=size, records=len(rows))
        manifest = PackageManifest(
            profile=profile,
            experiment_id=snapshot.experiment.experiment_id,
            files=files,
            plan_digest=plan_digest(files),
            disclosure=disclosure,
        )
        encoded = canonical(manifest)
        if total + len(encoded) > INDEX_EXPANDED:
            raise BundleError("limit", "MBP 1.2 index expanded limit exceeded")
        zip_out.writestr("manifest.json", encoded)
    if path.stat().st_size > INDEX_BYTES:
        raise BundleError("limit", "MBP 1.2 compressed index limit exceeded", file=INDEX)
    return digest(encoded)


def write_wrapper(folder: Path, destination: Path):
    with zipfile.ZipFile(destination, "w", zipfile.ZIP_STORED) as archive:
        archive.write(folder / INDEX, INDEX)
        for blob in sorted((folder / "blobs").iterdir()):
            archive.write(blob, f"blobs/{blob.name}")
