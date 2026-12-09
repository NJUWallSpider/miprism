import gzip
import io
import json
import shutil
import subprocess
import uuid
import zipfile
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import pytest
from pydantic.json_schema import models_json_schema
from typer.testing import CliRunner

from miprism import cli
from miprism.common import MiprismError, file_lock
from miprism.config import ExperimentConfig, InstanceConfig, SolverConfig
from miprism.experiments import pack_experiment
from miprism.planner import create_plan
from miprism.protocol import bundle as protocol
from miprism.protocol.canonical import canonical, configure
from miprism.protocol.models import (
    ConfigurationBody,
    CustomSuiteExperiment,
    CustomSuiteManifest,
    Experiment,
    Manifest,
)
from miprism.solvers import SolverInfo
from miprism.storage import create_experiment, open_state

SAMPLE_ID = "sha256:8a7868bec17a18fe1b3c94efbe09911186795ff022168450188d7d14c9fe69a1"
PACKAGE = files("miprism.protocol")
GOLDEN = PACKAGE.joinpath("conformance/synthetic-private.miprism.zip")


def fixture_members() -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(GOLDEN.read_bytes())) as archive:
        return {key: archive.read(key) for key in archive.namelist()}


def archive(rows: dict[str, bytes]) -> bytes:
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w", zipfile.ZIP_DEFLATED) as output:
        for key, value in rows.items():
            output.writestr(key, value)
    return data.getvalue()


def test_design_fixture_and_schema_ship_unchanged(tmp_path):
    fixture = GOLDEN.read_bytes()
    validated = protocol.validate_bundle(fixture)
    assert validated.bundle_id == SAMPLE_ID
    assert validated.summary()["primary_outcomes"] == {"interrupted": 1, "memory_limit": 1}
    assert validated.summary()["latest_outcomes"] == {"returned": 1, "memory_limit": 1}
    copy = tmp_path / "copy.miprism.zip"
    assert protocol.write_bundle(copy, validated.snapshot, "private") == SAMPLE_ID
    assert protocol.validate_bundle(copy).bundle_id == SAMPLE_ID
    models = [
        (Manifest, "validation"),
        *((model, "validation") for model, _ in protocol.ROWS.values()),
    ]
    _, generated = models_json_schema(models, title="Benchmark Bundle Protocol 1.0")
    saved = json.loads(PACKAGE.joinpath("schemas/1.0/mbp.schema.json").read_bytes())
    assert saved["$defs"] == generated["$defs"]


def test_custom_suite_schema_matches_models():
    models = [
        (CustomSuiteManifest, "validation"),
        *((CustomSuiteExperiment if model is Experiment else model, "validation")
          for model, _ in protocol.ROWS.values()),
    ]
    _, generated = models_json_schema(models, title="Benchmark Bundle Protocol 1.1")
    saved = json.loads(PACKAGE.joinpath("schemas/1.1/mbp.schema.json").read_bytes())
    assert saved["$defs"] == generated["$defs"]


def test_jcs_matches_ecmascript_for_unicode_floats_and_negative_zero():
    if not shutil.which("node"):
        pytest.skip("cross-language vector requires Node.js")
    vector = {
        "€": 1e20,
        "\U0001f600": -0.0,
        "\uffff": [1e-7, 3.333333333333333e8, "中\n"],
        "a": -1.234,
    }
    script = """
        const fs = require('node:fs');
        function canonical(x) {
            if (Array.isArray(x)) return '[' + x.map(canonical).join(',') + ']';
            if (x !== null && typeof x === 'object') {
                return '{' + Object.keys(x).sort().map(k => JSON.stringify(k) + ':' + canonical(x[k])).join(',') + '}';
            }
            return JSON.stringify(x);
        }
        process.stdout.write(canonical(JSON.parse(fs.readFileSync(0, 'utf8'))));
    """
    result = subprocess.run(
        ["node", "-e", script], input=json.dumps(vector).encode(), capture_output=True, check=True
    )
    assert result.stdout == canonical(vector)


@pytest.mark.parametrize(
    "which,code",
    [
        ("traversal", "zip_entries"),
        ("duplicate_key", "encoding"),
        ("changed_payload", "checksum"),
        ("unsupported_version", "version"),
        ("bom", "encoding"),
    ],
)
def test_strict_invalid_bundles(which, code):
    members = fixture_members()
    if which == "traversal":
        members["../runs.jsonl"] = members.pop("runs.jsonl")
    elif which == "duplicate_key":
        content = members["experiment.json"]
        # Keep the byte count unchanged, so the parser reaches the duplicate-key check.
        members["experiment.json"] = content.replace(b'"created_at"', b'"task_count"')
    elif which == "changed_payload":
        members["experiment.json"] = members["experiment.json"].replace(b"Synthetic", b"Different")
    elif which == "unsupported_version":
        content = json.loads(members["manifest.json"])
        content["protocol_version"] = "5.0"
        members["manifest.json"] = canonical(content)
    else:
        members["manifest.json"] = b"\xef\xbb\xbf" + members["manifest.json"]
    with pytest.raises(protocol.BundleError) as failure:
        protocol.validate_bundle(archive(members))
    assert failure.value.detail["code"] == code


def test_zip_limits_apply_to_expanded_content(monkeypatch):
    fixture = GOLDEN.read_bytes()
    monkeypatch.setattr(protocol, "MAX_UNZIPPED_BYTES", 4000)
    with pytest.raises(protocol.BundleError, match="limit"):
        protocol.validate_bundle(fixture)


def test_profiles_reject_sensitive_fields_before_creating_a_zip(tmp_path):
    snapshot = protocol.validate_bundle(GOLDEN.read_bytes()).snapshot
    configuration = snapshot.configurations[0]
    override = configure(
        ConfigurationBody(
            solver=configuration.solver,
            request=configuration.request,
            native_overrides={"presolve": "/home/researcher/private-config"},
        )
    )
    sensitive = replace(snapshot, configurations=(override,))
    with pytest.raises(protocol.BundleError, match="allowlist"):
        protocol.write_bundle(tmp_path / "bad.zip", sensitive, "private")
    assert not (tmp_path / "bad.zip").exists()
    secret_label = snapshot.experiment.model_copy(update={"label": "token=sample-secret"})
    with pytest.raises(protocol.BundleError, match="credential"):
        protocol.write_bundle(
            tmp_path / "bad.zip", replace(snapshot, experiment=secret_label), "private"
        )


def test_cumulative_profile_freezes_label_and_preserves_every_attempt(
    smoke_store, environment, commit_run, tmp_path
):
    plan_only, empty_id = pack_experiment(smoke_store)
    initial = protocol.validate_bundle(plan_only)
    assert len(initial.snapshot.tasks) == 10
    assert [task.repetition for task in initial.snapshot.tasks[:2]] == [1, 2]
    assert initial.snapshot.experiment.label is None
    assert not initial.snapshot.runs and not initial.snapshot.environments
    assert pack_experiment(smoke_store) == (plan_only, empty_id)
    with pytest.raises(MiprismError, match="frozen public label"):
        pack_experiment(smoke_store, public_label="too late")
    oom = commit_run(smoke_store, environment, returned=False)
    new_environment = environment.model_copy(update={"environment_id": str(uuid.uuid4())})
    returned = commit_run(smoke_store, new_environment)
    archive_path, identity = pack_experiment(smoke_store)
    snapshot = protocol.validate_bundle(archive_path).snapshot
    assert identity != empty_id
    assert snapshot.experiment == initial.snapshot.experiment
    assert snapshot.runs == (oom, returned)
    assert len(snapshot.environments) == 2
    assert returned.result.native_relative_gap.kind == "pos_inf"
    assert returned.result.primal_bound.value == 0
    assert all(row.solver.name == "highs" for row in snapshot.configurations)
    output = tmp_path / "other.miprism.zip"
    assert pack_experiment(smoke_store, output=output) == (output, identity)
    output.write_bytes(b"original output")
    with pytest.raises(MiprismError, match="already exists"):
        pack_experiment(smoke_store, output=output)
    assert output.read_bytes() == b"original output"
    assert protocol.validate_bundle(plan_only).bundle_id == empty_id


def test_private_custom_package_preserves_mps_identity_across_gzip(tmp_path, hardware, monkeypatch):
    monkeypatch.setattr(
        "miprism.planner.inspect_solver",
        lambda request: SolverInfo(
            name=request.solver.name,
            version="13.0.0",
            available=True,
        ),
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "dev-state"))
    data = b"NAME SAMPLE\nROWS\n N OBJ\nENDATA\n"
    paths = [tmp_path / "secret-file-name.mps.gz", tmp_path / "same-model.mps.gz"]
    identities = []
    for index, path in enumerate(paths):
        path.write_bytes(gzip.compress(data, mtime=index))
        plan, _ = create_plan(
            ExperimentConfig(
                instances=InstanceConfig(path=str(path), suite_name="Local model group"),
                solvers=(SolverConfig(name="gurobi"),),
            ),
            hardware,
        )
        folder = create_experiment(tmp_path / "results", plan)
        with pytest.raises(protocol.BundleError):
            pack_experiment(folder)
        target, _ = pack_experiment(folder, profile="private")
        bundle = protocol.validate_bundle(target)
        assert bundle.manifest.profile == "private"
        row = bundle.snapshot.instances[0]
        identities.append(row.instance_id)
        assert row.name.startswith("custom-") and not row.catalog_refs
        assert row.uncompressed_bytes == len(data)
        with zipfile.ZipFile(target) as package:
            assert all(
                str(path).encode() not in package.read(filename) for filename in package.namelist()
            )
    assert identities[0] == identities[1]


def test_named_custom_suite_packs_for_publication(tmp_path, hardware, monkeypatch):
    monkeypatch.setattr(
        "miprism.planner.inspect_solver",
        lambda request: SolverInfo(name=request.solver.name, version="1.16.1", available=True),
    )
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "dev-state"))
    model = tmp_path / "private-filename.mps"
    model.write_bytes(b"NAME SAMPLE\nROWS\n N OBJ\nENDATA\n")
    solvers = (SolverConfig(name="highs"),)
    unnamed = ExperimentConfig(instances=InstanceConfig(path=str(model)), solvers=solvers)
    with pytest.raises(MiprismError, match="require a suite name"):
        create_plan(unnamed, hardware)
    named = ExperimentConfig(
        instances=InstanceConfig(path=str(model), suite_name="  实验一组  "), solvers=solvers,
    )
    plan, _ = create_plan(named, hardware)
    folder = create_experiment(tmp_path / "results", plan)
    target, identity = pack_experiment(folder)
    bundle = protocol.validate_bundle(target)
    assert bundle.bundle_id == identity
    assert bundle.manifest.protocol_version == "1.1"
    assert bundle.manifest.profile == "public"
    snapshot = bundle.snapshot
    assert snapshot.experiment.custom_suite.name == "实验一组"
    assert not snapshot.instances[0].catalog_refs
    with zipfile.ZipFile(target) as package:
        assert all(model.name.encode() not in package.read(name) for name in package.namelist())
    frozen = snapshot.experiment
    modified = frozen.model_copy(update={
        "custom_suite": frozen.custom_suite.model_copy(update={"name": "Another group"}),
    })
    with pytest.raises(protocol.BundleError, match="suite manifest digest differs"):
        protocol.write_bundle(tmp_path / "bad.zip", replace(snapshot, experiment=modified), "public")


def test_pack_uses_controller_lock_and_rejects_unfinalized_attempt(smoke_store, environment):
    with file_lock(smoke_store / ".run.lock"):
        with pytest.raises(MiprismError, match="Already in use"):
            pack_experiment(smoke_store)
    with open_state(smoke_store) as state:
        state.add_environment(environment)
        state.claim(1, environment.environment_id)
    with pytest.raises(MiprismError, match="unfinished attempts"):
        pack_experiment(smoke_store)
    assert not (smoke_store / "bundles").exists()


def test_offline_cli_selects_prefix_and_reports_legacy_archive(smoke_store, tmp_path, monkeypatch):
    runner = CliRunner()
    prefix = smoke_store.name[:8]
    flags = ["--runs-dir", str(smoke_store.parent)]
    assert runner.invoke(cli.app, ["pack", *flags, "--no-tui"]).exit_code == 2
    details = runner.invoke(cli.app, ["runs", *flags, "--json"])
    assert json.loads(details.output)[0]["experiment_id"] == smoke_store.name
    result = runner.invoke(cli.app, ["status", prefix, *flags])
    assert json.loads(result.output)["tasks"]["pending"] == 10
    packed = runner.invoke(cli.app, ["pack", "--latest", *flags, "--public-label", "Bench sample"])
    assert packed.exit_code == 0, packed.output
    target = packed.output.splitlines()[0]
    inspected = runner.invoke(cli.app, ["inspect", target, "--json"])
    assert json.loads(inspected.output)["experiment"]["label"] == "Bench sample"
    validated = runner.invoke(cli.app, ["validate", target, "--json"])
    assert json.loads(validated.output)["valid"] is True
    invalid = runner.invoke(cli.app, ["validate", str(tmp_path / "absent"), "--json"])
    assert invalid.exit_code == 1
    assert set(json.loads(invalid.output)["errors"][0]) == {
        "code",
        "file",
        "line",
        "message",
        "pointer",
    }
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "plan.json").write_text("{}")
    for command in ("pack", "status", "resume", "export"):
        result = runner.invoke(cli.app, [command, str(legacy)])
        assert result.exit_code == 2 and "archived" in result.output, result.output
    assert list(legacy.iterdir()) == [Path(legacy / "plan.json")]
