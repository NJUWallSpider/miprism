import asyncio
import gzip
import json
import threading
import zipfile
from collections import Counter
from importlib.resources import files
from pathlib import Path

import pytest
from typer.testing import CliRunner

from miprism import cli
from miprism.common import MiprismError, file_lock
from miprism.config import ExperimentConfig, InstanceConfig, ObservabilityConfig, SolverConfig
from miprism.executor import Measurement
from miprism.experiments import pack_experiment
from miprism.features.cache import FeatureCache
from miprism.planner import create_plan
from miprism.protocol.bundle import BundleError
from miprism.protocol.canonical import canonical
from miprism.protocol.chunks import chunk_name, read_chunk, write_chunks
from miprism.protocol.models import Number, timestamp
from miprism.protocol.observability import (
    Event,
    FeatureMeasurement,
    FeaturePayload,
    feature_artifact,
)
from miprism.protocol.package import referenced, validate_exchange
from miprism.protocol.registries import FEATURE_FIELDS, FEATURE_REGISTRY, METRIC_REGISTRY
from miprism.protocol.schema import schema
from miprism.scheduler import final_record, recover_existing
from miprism.storage import create_experiment, open_state
from miprism.suites import resolve
from miprism.telemetry.finalize import commit_artifact, raw_events
from miprism.worker import Observation as WorkerObservation

GOLDEN = Path(
    str(
        files("miprism.protocol").joinpath(
            "conformance/synthetic-observability.miprism-package.zip"
        )
    )
)
GOLDEN_ID = "sha256:4ab8ad1422c82246edc2f6d1e17b3487c4f5055b79b62491b2672a661ff8a83c"


def event(run_id, kind, seq, elapsed, metrics=None):
    resource = kind == "resources"
    return Event(
        run_id=run_id,
        stream=kind,
        seq=seq,
        elapsed_ns=elapsed,
        event="progress",
        source="cgroup_v2" if resource else "highs.mip_callback",
        scope="cgroup" if resource else "global",
        precision="native",
        metrics=metrics or {},
    )


def fixture_feature(instance_id, plan, **changes):
    payload = FeaturePayload.model_validate(
        {
            "instance_id": instance_id,
            "reader": plan.reader,
            "config_id": plan.feature_config_digest,
            "extracted_at": timestamp(),
            "status": "failed",
            "reason": "resource_limit",
            "measurement": FeatureMeasurement(
                wall_time_s=None, cpu_time_s=None, peak_memory_bytes=None
            ),
            "features": {},
            "distributions": {},
            "approximation": {},
            "missing_reasons": {},
        }
        | changes
    )
    return feature_artifact(payload)


def test_packaged_schema_and_golden_trace_are_stable():
    base = files("miprism.protocol").joinpath("schemas/1.2")
    assert json.loads(base.joinpath("mbp.schema.json").read_bytes()) == schema()
    assert json.loads(base.joinpath("feature_registry.json").read_bytes()) == FEATURE_REGISTRY
    assert json.loads(base.joinpath("metric_registry.json").read_bytes()) == METRIC_REGISTRY
    package = validate_exchange(GOLDEN)
    assert package.bundle_id == GOLDEN_ID
    assert package.summary()["feature_coverage"] == {"complete": 1}
    assert package.summary()["observation_coverage"] == {"unavailable": 2, "complete": 1}
    assert package.blobs == 3
    again = CliRunner().invoke(cli.app, ["inspect", str(GOLDEN), "--json"])
    assert again.exit_code == 0, again.output
    assert json.loads(again.stdout)["bundle_id"] == GOLDEN_ID


def test_synthetic_feature_strata_and_sparse_graph():
    np = pytest.importorskip("numpy")
    sparse = pytest.importorskip("scipy.sparse")
    from miprism.features.aggregate import analyze

    matrix = sparse.csr_matrix(
        (
            [1.0, 1.0, 1.0, 1.0, 2.0, -3.0, -1.0, -1.0],
            ([0, 0, 1, 1, 2, 2, 4, 4], [0, 1, 0, 1, 2, 3, 0, 1]),
        ),
        shape=(5, 5),
    )
    result = analyze(
        matrix,
        np.array([0.0, 0.0, 0.0, -np.inf, 0.0]),
        np.array([1.0, 1.0, 10.0, np.inf, 8.0]),
        np.array([-np.inf, 1.0, -1.0, 2.0, -1.0]),
        np.array([1.0, 1.0, 3.0, np.inf, np.inf]),
        np.array([0.0, -2.0, 0.0, 0.0, 1.0]),
        np.array([1, 1, 1, 0, 2], dtype=np.uint8),
        "maximize",
        -7.0,
    )
    f = result.features
    assert f.keys() == FEATURE_FIELDS.keys()
    assert f["size.density"] == 8 / 25
    assert (f["vars.binary.count"], f["vars.semi_continuous.count"]) == (2, 1)
    assert (f["class.packing.count"], f["class.partitioning.count"]) == (2, 1)
    assert f["rows.contradictory_empty_candidate.count"] == 1
    assert (f["graph.components"], f["graph.isolated_cols"], f["graph.isolated_rows"]) == (4, 1, 1)
    assert f["repeat.col.structural.groups"] == 2
    assert f["repeat.col.type_aware.groups"] == 1
    assert f["repeat.col.exact.groups"] == 0
    assert f["objective.sense"] == "maximize" and f["objective.offset"] == -7


def test_feature_cache_matches_different_gzip_headers(tmp_path, hardware, fake_solver, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "fingerprints"))
    monkeypatch.setenv("MIPRISM_HOME", str(tmp_path / "state"))
    plan, smoke = create_plan(
        ExperimentConfig(
            instances=InstanceConfig(suite="smoke"),
            solvers=(SolverConfig(name="highs"),),
        ),
        hardware,
    )
    data = smoke.instances[0].path.read_bytes()
    sources = []
    for index in (11, 22):
        path = tmp_path / f"{index}.mps.gz"
        path.write_bytes(gzip.compress(data, mtime=index))
        sources.append(resolve(InstanceConfig(path=str(path))).instances[0])
    template = validate_exchange(GOLDEN).features[0]
    expected = fixture_feature(
        f"sha256:{sources[0].sha256}",
        plan.observation,
        status="complete",
        reason=None,
        features=template.features,
        distributions=template.distributions,
        approximation=template.approximation,
        missing_reasons=template.missing_reasons,
    )
    count = Counter()

    def extract(*args):
        count["extracted"] += 1
        return expected

    monkeypatch.setattr(FeatureCache, "extract", extract)
    cache = FeatureCache(plan.observation.reader, plan.config.observability.feature_budget)
    assert cache.resolve(sources[0], hardware, None, threading.Event()) == (expected, False)
    assert cache.resolve(sources[1], hardware, None, threading.Event()) == (expected, True)
    assert count["extracted"] == 1


def test_chunk_rejects_mixed_owners_oversize_and_trailing_data(tmp_path):
    run_id = "a95f5221-1ea0-4e23-a004-c0a712681e01"
    events = [event(run_id, "progress", 1, 0)]
    (ref,) = write_chunks(tmp_path, events)
    data = (tmp_path / chunk_name(ref.sha256)).read_bytes()
    assert list(read_chunk(data, ref, run_id, "progress")) == events
    for owner, blob, pattern in (
        (run_id.replace("e01", "e02"), data, "mixes run IDs"),
        (run_id, data + b"extra", "Zstandard"),
        (run_id, data[:12], "Zstandard|window"),
    ):
        with pytest.raises(BundleError, match=pattern):
            list(read_chunk(blob, ref, owner, "progress"))


def test_tampered_blob_and_symlink_members_are_rejected(tmp_path):
    package_path = tmp_path / "observability"
    package_path.mkdir()
    with zipfile.ZipFile(GOLDEN) as archive:
        archive.extractall(package_path)
    package = validate_exchange(package_path)
    _, _, ref = next(referenced(package))
    blob = package_path / "blobs" / chunk_name(ref.sha256)
    data = blob.read_bytes()
    blob.write_bytes(data + b"\0")
    with pytest.raises(BundleError, match="Zstandard"):
        validate_exchange(package_path)
    blob.unlink()
    source = tmp_path / "elsewhere"
    source.write_bytes(data)
    blob.symlink_to(source)
    with pytest.raises(BundleError):
        validate_exchange(package_path)


def test_file_publication_recovers_a_finalized_attempt_before_sql_commit(
    tmp_path,
    hardware,
    fake_solver,
    environment,
    monkeypatch,
):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "fingerprints"))
    custom = tmp_path / "secret-input.mps"
    custom.write_bytes(b"NAME DEMO\nROWS\n N OBJ\nENDATA\n")
    config = ExperimentConfig(
        instances=InstanceConfig(path=str(custom), suite_name="Lab models"),
        solvers=(SolverConfig(name="highs"),),
        observability=ObservabilityConfig(profile="standard-v1"),
    )
    plan, _ = create_plan(config, hardware)
    path = create_experiment(tmp_path / "runs", plan)
    with open_state(path) as state:
        state.add_environment(environment)
        instance = state.snapshot().instances[0]
        state.bind_feature(fixture_feature(instance.instance_id, plan.observation))
        claim = state.claim(1, environment.environment_id)
        folder = path / ".workers" / f"task-{claim.run_id}-dead"
        folder.mkdir()
        run, diagnostic = final_record(
            claim,
            None,
            Measurement(exit_signal=9, termination_reason="memory"),
            WorkerObservation(),
            None,
        )
        metrics = {"resource.cpu_usage_ns": 30, "resource.memory_current_bytes": 80}
        raw = folder / "resources.raw.jsonl"
        raw.write_bytes(
            canonical(event(claim.run_id, "resources", 1, 5, metrics)) + b"\n" + b'{"torn":'
        )
        entries, damaged = raw_events(folder, "resources", claim.run_id)
        assert damaged and len(entries) == 1
        finalized, _, staged, _ = commit_artifact(
            path, folder, run, diagnostic, "highs", 1, plan.observation.profile
        )
        assert staged.coverage == "partial"
        assert state.unfinalized() == (claim,)
        with file_lock(path / ".run.lock"):
            recover_existing(path, state, plan)
        assert state.records(view="all") == [finalized]
        assert state.observation(claim.run_id) == staged
    public, identity = pack_experiment(path)
    bundle = validate_exchange(public)
    assert bundle.bundle_id == identity and not bundle.blobs
    assert bundle.features[0].status == "withheld"
    assert bundle.observations[0].coverage == "withheld"
    with pytest.raises(MiprismError, match="frozen public disclosure"):
        pack_experiment(path, public_telemetry=True)
    private, part = pack_experiment(path, profile="private", archive=True)
    assert validate_exchange(private).bundle_id == part
    raw_blob = next((path / "observations" / claim.run_id / "blobs").iterdir())
    raw_blob.unlink()
    with pytest.raises(MiprismError, match="integrity"):
        pack_experiment(path, profile="private")


def test_textual_replay_at_cursor_never_uses_future_bounds(tmp_path):
    from miprism.profile_ui import ProfileApp

    run_id = "a95f5221-1ea0-4e23-a004-c0a712681e01"
    summary = {"instances": []}

    async def replay():
        app = ProfileApp(tmp_path, summary)
        async with app.run_test(size=(90, 32)) as pilot:
            app.active_run = run_id
            sample = event(
                run_id,
                "progress",
                1,
                1_000_000_000,
                {"bound.primal": Number(kind="finite", value=42.0)},
            )
            app.loaded(run_id, [sample], [], None, "complete")
            assert "42" in str(app.query_one("#values").render())
            await pilot.press("home")
            assert app.cursor == 0
            assert "42" not in str(app.query_one("#values").render())
            await pilot.press("right")
            assert app.cursor == 1

    asyncio.run(replay())


@pytest.mark.parametrize(
    ("filename", "solver", "concurrent", "required"),
    [
        ("highs-1.16.1-mip.log", "highs", False, "work.lp_iterations"),
        ("scip-10.0.2-serial.log", "scip", False, "work.nodes_open"),
        ("scip-10.0.2-concurrent.log", "scip", True, "bound.primal"),
    ],
)
def test_native_release_log_fixtures(filename, solver, concurrent, required):
    from miprism.telemetry.parsers import Display

    parser = Display(solver, concurrent=concurrent)
    file = Path(__file__).parent / "fixtures" / filename
    metrics = []
    for index, text in enumerate(file.read_text().splitlines()):
        if row := parser.feed(text, index):
            metrics.append(row[2])
    phases, statistics = parser.finish()
    assert any(required in row for row in metrics)
    assert any(phase.phase == "presolve" for phase in phases)
    if concurrent:
        assert all("work.nodes_processed" not in row for row in metrics)
    if solver == "highs":
        assert statistics[0].metrics["work.lp_iterations"] > 0
        assert any("bound.primal" in row and "bound.dual" in row for row in metrics)
        assert any(
            phase.phase == "root" and phase.boundary_quality == "inferred" for phase in phases
        )


def test_scip_presolve_only_observation_has_no_tree_claim():
    from miprism.telemetry.parsers import Display

    parser = Display("scip")
    for i, line in enumerate(
        (
            "presolving:",
            "presolving detected infeasibility",
            "Presolving Time: 0.01",
            "SCIP Status        : problem is solved [infeasible]",
        )
    ):
        parser.feed(line, i)
    phases, _ = parser.finish()
    assert len(phases) == 1
    assert phases[0].phase == "presolve"
    assert phases[0].metrics["presolve.status"] == "infeasible"


def test_enospc_in_observation_storage_does_not_discard_l0(
    tmp_path,
    hardware,
    fake_solver,
    environment,
    monkeypatch,
):
    import errno

    from miprism.telemetry import finalize

    plan, _ = create_plan(
        ExperimentConfig(
            instances=InstanceConfig(suite="smoke"),
            solvers=(SolverConfig(name="highs"),),
        ),
        hardware,
    )
    path = create_experiment(tmp_path, plan)

    def disk_full(*args, **kwargs):
        raise OSError(errno.ENOSPC, "Disk full during telemetry staging")

    with open_state(path) as state:
        state.add_environment(environment)
        claim = state.claim(1, environment.environment_id)
        native, note = final_record(
            claim,
            None,
            Measurement(exit_signal=9, termination_reason="memory"),
            WorkerObservation(),
            None,
        )
        with monkeypatch.context() as patch:
            patch.setattr(finalize.tempfile, "TemporaryDirectory", disk_full)
            state.finish(
                *commit_artifact(path, path / ".workers", native, note, "highs", 1, "standard-v1")
            )
        assert state.records()[0].execution.outcome == "memory_limit"
        result = state.observation(claim.run_id)
        assert result.coverage == "unavailable" and result.coverage_reason == "resource_limit"


def test_raw_log_cap_preserves_head_and_tail(tmp_path, monkeypatch):
    from miprism.telemetry import log_capture
    from miprism.telemetry.journal import start_clock

    monkeypatch.setattr(log_capture, "HEAD", 70)
    monkeypatch.setattr(log_capture, "TAIL_SEGMENT", 44)
    start_clock(tmp_path)
    capture = log_capture.LogCapture(tmp_path)
    with capture.open() as pipe:
        for i in range(12):
            pipe.write(f"released display line {i}\n".encode())
    capture.close()
    assert not capture.failed
    assert capture.rotations > 1
    retained = b"".join(
        path.read_bytes() for path in log_capture.log_segments(tmp_path, capture.rotations)
    )
    assert b"released display line 0\n" in retained
    assert b"released display line 11\n" in retained
    assert b"released display line 4\n" not in retained


def test_reader_applies_native_mps_ranges_sense_offset_and_domains(tmp_path, monkeypatch):
    pytest.importorskip("highspy")
    pytest.importorskip("scipy")
    from miprism.features.reader import FeatureJob, FeatureReadError, extract, identify

    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "fingerprints"))
    model = """NAME          TEST
OBJSENSE
 MAX
ROWS
 N OBJ
 L R1
 G R2
 E EMPTY
COLUMNS
    MARK0     'MARKER'                 'INTORG'
    X         OBJ       2              R1       1
    MARK1     'MARKER'                 'INTEND'
    Y         OBJ      -1              R1       2
    Y         R2        3
    Z         R2        0
RHS
    RHS1      OBJ       7               R1       4
    RHS1      R2       -3
RANGES
    RANGE     R1        1
BOUNDS
 BV BOUND     X
 SC BOUND     Y         8
 FR BOUND     Z
ENDATA
"""
    reader = identify()

    def read(text, name):
        file = tmp_path / f"{name}.mps"
        file.write_text(text)
        instance = resolve(InstanceConfig(path=str(file))).instances[0]
        return extract(instance.path, FeatureJob(instance=instance, reader=reader)).features

    f = read(model, "ranged")
    assert (f["size.rows"], f["size.cols"], f["size.nnz"]) == (3, 3, 3)
    assert f["objective.sense"] == "maximize" and f["objective.offset"] == -7
    assert f["vars.binary.count"] == f["vars.semi_continuous.count"] == f["vars.free.count"] == 1
    assert f["rows.ranged.count"] == 1 and f["rhs.finite_width.max"] == 1
    with pytest.raises(FeatureReadError, match="unsupported_model"):
        read(model.replace("ENDATA", "SOS\nENDATA"), "unsupported")
    duplicate = model.replace(
        "    Y         R2        3\n", "    Y         R2        3\n    Y         R2        4\n"
    )
    with pytest.raises(FeatureReadError, match="reader_warning"):
        read(duplicate, "duplicate")
