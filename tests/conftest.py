import gzip
import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest

from miprism.hardware import Cpu, Hardware
from miprism.protocol.models import Environment, Software, timestamp
from miprism.suites import Case, Manifest, Payload


@dataclass(frozen=True)
class FixtureSuite:
    manifest: Manifest
    directory: Path
    model: bytes
    bundle: bytes


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    model = b"NAME TINY\nROWS\n N OBJ\nENDATA\n"
    compressed = gzip.compress(model, mtime=55)
    path = tmp_path / "source"
    path.mkdir()
    (path / "tiny.mps.gz").write_bytes(compressed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("benchmark/tiny.mps.gz", compressed)
    bundle = buffer.getvalue()
    return FixtureSuite(
        Manifest(
            id="miplib2017-v2",
            version=1,
            name="Tiny fixture",
            source="https://example.test",
            downloads=(
                Payload(
                    filename="benchmark.zip",
                    url="https://example.test/benchmark.zip",
                    bytes=len(bundle),
                    sha256=hashlib.sha256(bundle).hexdigest(),
                ),
            ),
            instances=(
                Case(name="tiny", bytes=len(model), sha256=hashlib.sha256(model).hexdigest()),
            ),
        ),
        path,
        model,
        bundle,
    )


@pytest.fixture
def hardware():
    cpus = (
        Cpu(0, "0", "0", "0", 0),
        Cpu(1, "0", "0", "1", 0),
        Cpu(2, "0", "0", "2", 1),
        Cpu(3, "0", "0", "3", 1),
    )
    return Hardware("test CPU", (0, 1, 2, 3), cpus, 16 * 1024**3, 16 * 1024**3, frozenset({0, 1}))


@pytest.fixture
def environment():
    return Environment(
        environment_id="165c4127-88a9-4bd8-a627-106fd0cb4d11", captured_at=timestamp(), os="Linux",
        architecture="x86_64", kernel=None, cpu_model="test CPU", host_physical_cores=None,
        host_logical_cpus=None, available_physical_cores=4, available_cpu_ids=[0, 1, 2, 3],
        sockets=None, numa_nodes=None, available_numa_ids=[0, 1], memory_total_bytes=16 * 1024**3,
        memory_available_bytes=None, cgroup_memory_limit_bytes=None, cgroup_memory_limit_kind="unknown",
        cgroup_cpu_quota_cores=None, virtualization=None, runner=Software(name="miprism", version="test"),
        execution_engine=Software(name="benchexec", version="3.38"), python_version="3.12.0",
    )


@pytest.fixture
def smoke_store(tmp_path, hardware, monkeypatch):
    from miprism.config import BenchmarkConfig, ExperimentConfig, InstanceConfig, SolverConfig
    from miprism.planner import create_plan
    from miprism.solvers import SolverInfo
    from miprism.storage import create_experiment

    monkeypatch.setattr(
        "miprism.planner.inspect_solver",
        lambda request: SolverInfo(name=request.solver.name, version="1.16.1", available=True),
    )
    config = ExperimentConfig(
        instances=InstanceConfig(suite="smoke"), name="private local experiment label",
        benchmark=BenchmarkConfig(repetitions=2), solvers=(SolverConfig(name="highs"),),
    )
    return create_experiment(tmp_path / "runs", create_plan(config, hardware)[0])


@pytest.fixture
def commit_run():
    from miprism.executor import Measurement, RunSpec
    from miprism.protocol.models import SolverResult
    from miprism.scheduler import final_record
    from miprism.solvers import NativeOutput, extended
    from miprism.storage import open_state
    from miprism.worker import Observation

    def commit(path, environment, task=1, *, returned=True):
        spec = RunSpec(cpus=(0,), memory=2**32, wall_limit=90, container=False, active_jobs_at_start=1)
        observation = Observation(
            phase="finalize" if returned else "solve", solver_version="1.16.1", cpu_ids=(0,),
            model_loading="direct", remote_solving="local", memory_limit_bytes=2**32,
            applied_parameters={"threads": 1, "parallel": "off", "time_limit": 60, "output_flag": False},
        )
        if returned:
            native = NativeOutput(data=SolverResult(
                status="time_limit", native_status="kTimeLimit", solver_runtime_s=0.0, has_incumbent=True,
                primal_bound=extended(0), dual_bound=extended(-2), native_relative_gap=extended(float("inf")),
                evidence="solver_reported",
            ))
            measurement = Measurement(exit_code=0, wall_time_s=0.4, cpu_time_s=0.3, finished_at=timestamp())
        else:
            native = None
            measurement = Measurement(exit_signal=9, termination_reason="memory", finished_at=timestamp())
        with open_state(path) as state:
            if not state.connection.execute("SELECT 1 FROM environments WHERE id=?", (environment.environment_id,)).fetchone():
                state.add_environment(environment)
            claim = state.claim(task, environment.environment_id)
            run, diagnostic = final_record(claim, spec, measurement, observation, native)
            state.finish(run, diagnostic)
        return run

    return commit
