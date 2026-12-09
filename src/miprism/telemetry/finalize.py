"""Turn bounded staging journals into immutable per-attempt artifacts."""

import hashlib
import json
import math
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

from miprism.common import MiprismError, atomic_write, directory_sync
from miprism.protocol.bundle import BundleError
from miprism.protocol.canonical import canonical, read_canonical, wire_data
from miprism.protocol.chunks import chunk_name, read_chunk, regular_file, write_chunks
from miprism.protocol.models import SAFE_INT, Run, timestamp
from miprism.protocol.observability import (
    CHUNK_COMPRESSED_BYTES,
    EVENT_BYTES,
    EVENT_LIMITS,
    IMPROVEMENT_WINDOW_NS,
    INTERVAL_NS,
    LOG_LIMIT,
    STATISTICS_LIMIT,
    Artifact,
    Event,
    Observation,
    PhaseSummary,
    Statistics,
    Stream,
)
from miprism.protocol.registries import METRIC_FIELDS
from miprism.telemetry.log_capture import log_segments
from miprism.telemetry.parsers import Display


def small_json(path: Path, *, limit=2 * 1024**2):
    with regular_file(path) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise ValueError("observation metadata exceeds its bound")
    return json.loads(data)


def raw_events(path, kind, run_id):
    events, damaged = [], False
    source = path / f"{kind}.raw.jsonl"
    if not source.exists():
        return events, False
    previous = 0
    try:
        with regular_file(source) as stream:
            while line := stream.readline(EVENT_BYTES + 1):
                if len(line) <= EVENT_BYTES and not line.endswith(b"\n"):
                    damaged = True
                    break
                if len(line) > EVENT_BYTES or len(events) >= EVENT_LIMITS[kind]:
                    raise ValueError("staging journal exceeds its record budget")
                event = Event.model_validate_json(line)
                if (
                    event.run_id != run_id
                    or event.stream != kind
                    or event.seq != len(events) + 1
                    or event.elapsed_ns < previous
                ):
                    raise ValueError("staging sequence, run ID, or stream mismatch")
                previous = event.elapsed_ns
                events.append(event)
    except (ValueError, OSError):
        return [], True
    return events, damaged


def finish_events(native, display, stream, run_id):
    if stream == "progress":
        native_bounds = {
            key
            for event in native
            for key in event.metrics
            if key.startswith("bound.") or key == "gap.native"
        }
        display = [
            event.model_copy(
                update={
                    "metrics": {
                        key: value
                        for key, value in event.metrics.items()
                        if key not in native_bounds
                    }
                }
            )
            if event.source == "highs.log"
            else event
            for event in display
        ]

    ordered = sorted([*native, *display], key=lambda event: event.elapsed_ns)
    if stream != "progress":
        return [
            event.model_copy(update={"seq": i})
            for i, event in enumerate(ordered[: EVENT_LIMITS[stream]], 1)
        ], 0
    # Preserve native improvements independently of periodic sampling. Keep one
    # regular point per second, preferring displayed work counters for HiGHS.
    result, changes = [], {}
    periodic = None
    for event in ordered:
        if event.event in {"incumbent", "dual_bound"}:
            key = (event.event, event.elapsed_ns // IMPROVEMENT_WINDOW_NS)
            if key in changes:
                changes[key][1] = event
            else:
                changes[key] = [event, None]
        elif event.event == "progress":
            if periodic is None:
                periodic = event
            elif event.elapsed_ns - periodic.elapsed_ns >= INTERVAL_NS:
                result.append(periodic)
                periodic = event
            elif (
                "work.lp_iterations" in event.metrics
                and "work.lp_iterations" not in periodic.metrics
            ):
                periodic = event
        else:
            result.append(event)
    if periodic is not None:
        result.append(periodic)
    result.extend(event for pair in changes.values() for event in pair if event is not None)
    result.sort(key=lambda event: event.elapsed_ns)
    excess = max(0, len(result) - (EVENT_LIMITS[stream] - 1))
    coalesced = len(ordered) - len(result)
    if excess:
        terminal = result[-1]
        result = result[: EVENT_LIMITS[stream] - 2] + [terminal]
        result.append(
            Event(
                run_id=run_id,
                stream=stream,
                seq=1,
                elapsed_ns=terminal.elapsed_ns,
                event="observation_warning",
                source="worker",
                scope="global",
                precision="native",
                warning="truncated",
            )
        )
    return [event.model_copy(update={"seq": i}) for i, event in enumerate(result, 1)], (
        coalesced,
        excess,
    )


def log_observations(source, target, run_id, solver, threads, model):
    try:
        info = small_json(source / "solver.log.json")
        rotated = max(0, int(info.get("rotations", 0)))
        damaged = bool(
            info.get("dropped") or info.get("truncated_lines") or rotated > 1 or info.get("failed")
        )
    except (OSError, ValueError, TypeError):
        rotated, damaged = 0, True
    parsed = Display(solver, concurrent=solver == "scip" and threads > 1)
    if model:
        parsed.read_before = (model.rows, model.columns, model.nonzeros)
    paths = log_segments(source, rotated)
    phases, progress, previous_elapsed = [], [], -1
    prior = {}
    last_regular_bucket = -1
    seen, coalesced, dropped = 0, 0, 0
    with ExitStack() as stack:
        raw = stack.enter_context((target / "solver.raw.log").open("xb")) if paths else None
        for segment in paths:
            with regular_file(segment) as handle:
                while line := handle.readline(16384):
                    if raw.tell() + len(line) > LOG_LIMIT:
                        damaged = True
                        break
                    raw.write(line)
                    stamp, separator, text = line.rstrip(b"\n").partition(b"\t")
                    if (
                        not separator
                        or not stamp.isdigit()
                        or len(stamp) > 16
                        or not previous_elapsed <= int(stamp) <= SAFE_INT
                    ):
                        damaged = True
                        continue
                    elapsed = int(stamp)
                    previous_elapsed = elapsed
                    try:
                        sample = parsed.feed(text.decode(errors="replace"), elapsed)
                    except (ValueError, OverflowError):
                        damaged = True
                        continue
                    if sample is None:
                        continue
                    event, seconds, metrics = sample
                    if event == "restart":
                        if len(phases) < EVENT_LIMITS["phases"] // 2:
                            phases.append(
                                Event(
                                    run_id=run_id,
                                    stream="phases",
                                    seq=1,
                                    elapsed_ns=elapsed,
                                    event="restart",
                                    epoch=parsed.epoch,
                                    source=parsed.source,
                                    scope="global",
                                    precision="display_rounded",
                                )
                            )
                        else:
                            damaged = True
                        continue
                    if parsed.concurrent and event == "progress" and "bound.dual" in metrics:
                        current = metrics["bound.dual"]
                        if prior.get("bound.dual") is not None and current != prior["bound.dual"]:
                            event = "dual_bound"
                        prior["bound.dual"] = current
                    # Serial SCIP getters take precedence for native bound and work metrics.
                    if solver == "scip" and not parsed.concurrent:
                        continue
                    seen += 1
                    bucket = elapsed // INTERVAL_NS
                    if event == "progress" and bucket == last_regular_bucket:
                        coalesced += 1
                        if progress and progress[-1].event == "progress":
                            progress.pop()
                        else:
                            continue
                    if event == "progress":
                        last_regular_bucket = bucket
                    if len(progress) >= EVENT_LIMITS["progress"]:
                        dropped += 1
                        continue
                    progress.append(
                        Event(
                            run_id=run_id,
                            stream="progress",
                            seq=1,
                            elapsed_ns=elapsed,
                            phase="unknown",
                            solver_elapsed_s=seconds,
                            event=event,
                            epoch=parsed.epoch,
                            source=parsed.source,
                            scope="global",
                            precision="display_rounded",
                            metrics=metrics,
                        )
                    )
        if raw is not None:
            raw.flush()
            os.fsync(raw.fileno())
    summaries, statistics = parsed.finish()
    return parsed, phases, progress, summaries, statistics, damaged, (seen, coalesced, dropped)


def synced_copy(source, target, limit):
    if not source.is_file() or source.is_symlink() or source.stat().st_size > limit:
        return
    with regular_file(source) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        return
    with target.open("xb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def artifact_ref(root, file, kind):
    with regular_file(file) as handle:
        size = os.fstat(handle.fileno()).st_size
        sha = hashlib.file_digest(handle, "sha256").hexdigest()
    return Artifact(
        name=file.relative_to(root).as_posix(), sha256="sha256:" + sha, bytes=size, kind=kind
    )


def supplement_scip_statistics(path, phases, statistics, threads):
    """Extract only safe summaries from the versioned native JSON statistics."""
    file = path / "statistics.raw.json"
    if not file.is_file():
        return False
    try:
        report = small_json(file, limit=STATISTICS_LIMIT)
        found = report["solution"]
        names = {
            "work.solutions_found": found.get("solutions_found"),
            "scip.work.best_solutions_found": found.get("improvements"),
        }
        represented = {key for row in statistics for key in row.metrics}
        additional = {
            key: count
            for key, count in names.items()
            if key not in represented and type(count) is int and 0 <= count <= SAFE_INT
        }
        if additional:
            statistics.append(
                Statistics(
                    source="scip.final",
                    scope="global" if threads == 1 else "solver_local",
                    metrics=additional,
                )
            )
        duration = report["timing"].get("presolving_time")
        if (
            type(duration) in {int, float}
            and math.isfinite(duration)
            and duration >= 0
            and not any(
                row.phase == "presolve"
                and row.source == "scip.event"
                and row.duration_s is not None
                for row in phases
            )
        ):
            phases.append(
                PhaseSummary(
                    phase="presolve",
                    scope="global" if threads == 1 else "solver_local",
                    source="scip.final",
                    boundary_quality="native_summary",
                    duration_s=float(duration),
                )
            )
    except (TypeError, KeyError, OSError, ValueError, AttributeError, OverflowError):
        return True
    return False


def build_observation(source: Path, target: Path, run: Run, solver: str, threads: int):
    files = target / "blobs"
    files.mkdir(mode=0o700)
    parsed, log_phases, log_progress, summaries, statistics, bad_log, log_counts = log_observations(
        source,
        target,
        run.run_id,
        solver,
        threads,
        run.model_observation,
    )
    artifacts = []
    if (target / "solver.raw.log").is_file():
        artifacts.append(artifact_ref(target, target / "solver.raw.log", "raw_log"))
    for name, kind, limit in (
        ("statistics.raw.json", "raw_statistics", STATISTICS_LIMIT),
        ("executor.log", "diagnostic", 1024**2),
    ):
        synced_copy(source / name, target / name, limit)
        if (target / name).exists():
            artifacts.append(artifact_ref(target, target / name, kind))

    native_failed = False
    try:
        native = small_json(source / "native-statistics.json")
        native_phases = [PhaseSummary.model_validate(row) for row in native["phases"]]
        native_stats = [Statistics.model_validate(row) for row in native["statistics"]]
        summaries.extend(native_phases)
        statistics.extend(native_stats)
        native_failed = bool(native["observer_failed"])
    except (OSError, KeyError, ValueError, TypeError):
        native_failed = run.execution.outcome == "returned"
    if solver == "scip":
        native_failed |= supplement_scip_statistics(target, summaries, statistics, threads)
    streams = []
    bad_journal, clock_mismatch = False, False
    metrics_seen = set()
    solve_start = None
    maximum_frame = {}
    for stream_kind in EVENT_LIMITS:
        series, corrupt = raw_events(source, stream_kind, run.run_id)
        auxiliary = (
            log_phases
            if stream_kind == "phases"
            else log_progress
            if stream_kind == "progress"
            else []
        )
        label = "resource" if stream_kind == "resources" else "worker"
        try:
            meta = small_json(source / f"{label}.journal.json")
            counters = meta["streams"][stream_kind]
            clock = meta["clock"]
            if clock not in {"executor_monotonic_ns", "worker_monotonic_ns"}:
                raise ValueError("unknown clock")
            corrupt |= bool(meta["failed"])
            if not meta["complete"] and run.execution.outcome == "returned":
                corrupt = True
        except (OSError, ValueError, KeyError, TypeError):
            counters, clock = {}, "executor_monotonic_ns"
        if clock != "executor_monotonic_ns":
            clock_mismatch = True
            auxiliary = []
        events, discarded = finish_events(series, auxiliary, stream_kind, run.run_id)
        if not events and not counters:
            bad_journal |= corrupt
            continue
        coalesced, dropped = (
            discarded
            if isinstance(discarded, tuple)
            else (0, max(0, len(series) + len(auxiliary) - len(events)))
        )
        coalesced += counters.get("coalesced_count", 0)
        dropped += counters.get("dropped_count", 0)
        if stream_kind == "progress" and clock == "executor_monotonic_ns":
            coalesced += log_counts[1]
            dropped += log_counts[2]
        skipped = counters.get("skipped_count", 0)
        bad_journal |= corrupt or bool(dropped or skipped)
        if stream_kind == "phases":
            solve_start = next(
                (
                    event.elapsed_ns
                    for event in events
                    if event.source == "worker"
                    and event.event == "phase_begin"
                    and event.phase == "unknown"
                ),
                None,
            )
        for event in events:
            metrics_seen.update(event.metrics)
        refs = write_chunks(files, events)
        for ref in refs:
            artifacts.append(artifact_ref(target, files / chunk_name(ref.sha256), "chunk"))
        end = events[-1].elapsed_ns if events else None
        observed = max(
            counters.get("observed_count", 0) + len(auxiliary), len(events) + coalesced + dropped
        )
        last = counters.get("last_observed_elapsed_ns")
        last = max((value for value in (last, end) if value is not None), default=None)
        truncated = bool(counters.get("truncated") or dropped or corrupt)
        streams.append(
            Stream(
                kind=stream_kind,
                clock=clock,
                records=len(events),
                observed_count=observed,
                coalesced_count=coalesced,
                dropped_count=dropped,
                skipped_count=skipped,
                last_observed_elapsed_ns=last,
                coverage_end_elapsed_ns=end,
                truncated=truncated,
                sources=sorted({event.source for event in events}),
                chunks=list(refs),
            )
        )
        if end is not None:
            maximum_frame[stream_kind] = end
    directory_sync(files)
    if clock_mismatch:
        summaries = [
            row.model_copy(update={"start_elapsed_ns": None, "end_elapsed_ns": None})
            if row.source.endswith(".log")
            else row
            for row in summaries
        ]
    if run.result is not None and run.model_observation is not None:
        model = run.model_observation
        presolve_only = any(
            phase.metrics.get("presolve.status")
            in {"solved", "infeasible", "unbounded", "infeasible_or_unbounded"}
            for phase in summaries
        )
        no_tree = presolve_only or model.integer_variables == 0 and model.binary_variables == 0
    else:
        no_tree = False
    source_reasons = {
        key: "not_applicable" if no_tree and not key.startswith("resource.") else "not_supported"
        for key in METRIC_FIELDS
    }
    for row in (*summaries, *statistics):
        metrics_seen.update(row.metrics)
    outcome = run.execution.outcome
    if outcome != "returned":
        reason = "execution_aborted"
    elif native_failed or bad_journal or bad_log or parsed.unrecognized_rows:
        reason = (
            "parse_failed" if not any(stream.truncated for stream in streams) else "resource_limit"
        )
    elif clock_mismatch:
        reason = "unknown"
    elif "resources" not in maximum_frame or (
        not no_tree and not {"bound.primal", "bound.dual"} <= metrics_seen
    ):
        reason = "not_supported"
    else:
        reason = None
    streams.sort(key=lambda stream: stream.kind)
    if not maximum_frame:
        obs = Observation(
            run_id=run.run_id,
            profile="standard-v1",
            coverage="unavailable",
            coverage_reason=reason or "unknown",
        )
    else:
        obs = Observation(
            run_id=run.run_id,
            profile="standard-v1",
            coverage="complete" if reason is None else "partial",
            coverage_reason=reason,
            clock=next(
                (row.clock for row in streams if row.kind == "phases"), "executor_monotonic_ns"
            ),
            solve_start_elapsed_ns=solve_start,
            phase_summaries=summaries[:2048],
            final_statistics=statistics[:8],
            streams=streams,
            missing_reasons={
                key: why for key, why in source_reasons.items() if key not in metrics_seen
            },
        )
    return obs, artifacts


def commit_artifact(path, source, run, diagnostic, solver, threads, profile):
    if profile == "off":
        return (
            run,
            diagnostic,
            Observation(
                run_id=run.run_id,
                profile=profile,
                coverage="not_collected",
                coverage_reason="not_collected",
            ),
            [],
        )
    destination = path / "observations" / run.run_id
    if destination.exists() or destination.is_symlink():
        return recover_artifact(destination)
    try:
        destination.parent.mkdir(mode=0o700, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix=f".{run.run_id}-", dir=destination.parent
        ) as temporary:
            stage = Path(temporary)
            obs, artifacts = build_observation(source, stage, run, solver, threads)
            atomic_write(stage / "observation.json", canonical(obs).decode())
            artifacts.append(artifact_ref(stage, stage / "observation.json", "index"))
            run = run.model_copy(update={"finalized_at": timestamp()})
            atomic_write(
                stage / "commit.json",
                canonical(
                    {
                        "run": wire_data(run),
                        "diagnostic": diagnostic,
                        "observation": wire_data(obs),
                        "artifacts": [wire_data(row) for row in artifacts],
                    }
                ).decode(),
            )
            artifacts.append(artifact_ref(stage, stage / "commit.json", "index"))
            directory_sync(stage)
            stage.rename(destination)
            directory_sync(destination.parent)
            return run, diagnostic, obs, artifacts
    except (ValueError, OSError, BundleError) as exc:
        if destination.exists():
            raise
        reason = "resource_limit" if isinstance(exc, OSError) else "parse_failed"
        return (
            run,
            diagnostic,
            Observation(
                run_id=run.run_id, profile=profile, coverage="unavailable", coverage_reason=reason
            ),
            [],
        )


def check_artifacts(folder, artifacts):
    if not artifacts:
        return
    try:
        if folder.is_symlink() or folder.parent.is_symlink() or not folder.is_dir():
            raise ValueError("invalid observation directory")
        for artifact in artifacts:
            path = folder / artifact.name
            if not (
                path.parent == folder
                or path.parent == folder / "blobs"
                and not path.parent.is_symlink()
            ):
                raise ValueError("artifact path escapes its observation")
            if (
                path.lstat().st_size != artifact.bytes
                or artifact_ref(folder, path, artifact.kind) != artifact
            ):
                raise ValueError(f"artifact differs from its committed digest: {artifact.name}")
    except (OSError, ValueError) as exc:
        raise MiprismError(f"Observation integrity error at {folder}: {exc}") from exc


def recover_artifact(destination: Path):
    try:
        if destination.is_symlink():
            raise ValueError("invalid observation directory")
        with regular_file(destination / "commit.json") as handle:
            payload = read_canonical(handle.read(2 * 1024**2 + 1))
        run = Run.model_validate(payload["run"])
        obs = Observation.model_validate(payload["observation"])
        if obs.run_id != run.run_id or run.run_id != destination.name:
            raise ValueError("run ID differs from the finalized observation")
        artifacts = [Artifact.model_validate(value) for value in payload["artifacts"]]
        check_artifacts(destination, artifacts)
        artifacts.append(artifact_ref(destination, destination / "commit.json", "index"))
        return run, payload["diagnostic"], obs, artifacts
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise MiprismError(f"Cannot recover finalized observation at {destination}: {exc}") from exc


def events_for(folder, observation, selected=None):
    for stream in observation.streams:
        if selected is not None and selected != stream.kind:
            continue
        for ref in stream.chunks:
            with regular_file(folder / "blobs" / chunk_name(ref.sha256)) as handle:
                data = handle.read(CHUNK_COMPRESSED_BYTES + 1)
            yield from read_chunk(data, ref, observation.run_id, stream.kind)
