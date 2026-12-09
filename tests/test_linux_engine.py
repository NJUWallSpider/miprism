import importlib.util
import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest

from miprism.engine import SELF_TEST_MEMORY, Engine, clean_cgroup
from miprism.executor import RunSpec
from miprism.experiments import folders, pack_experiment
from miprism.hardware import get_hardware, read
from miprism.protocol.package import validate_exchange
from miprism.storage import open_state
from miprism.worker import SelfTest

pytestmark = [
    pytest.mark.linux_engine,
    pytest.mark.skipif(
        os.environ.get("MIPRISM_TEST_LINUX") != "1",
        reason="run inside a dedicated, delegated cgroups v2 scope",
    ),
]


@pytest.fixture(scope="module")
def engine():
    return Engine()


@pytest.mark.parametrize("observe", [False, True])
def test_real_limits_and_child_cleanup(engine, tmp_path, observe):
    hardware = get_hardware()
    measured = engine.verify(hardware, check_wall=True)
    assert measured["peak_memory_bytes"] > 0
    cpus, nodes = hardware.select({cpu.id for cpu in hardware.physical}, 1)
    spec = RunSpec(
        cpus=cpus,
        numa=nodes,
        memory=SELF_TEST_MEMORY,
        wall_limit=3,
        container=False,
        operation="self-test",
        observe=observe,
        run_id=str(uuid.uuid4()) if observe else None,
    )
    oom = engine.launch(
        tmp_path, spec.model_copy(update={"wall_limit": 10}), SelfTest(probe="memory")
    )
    try:
        assert oom.result().termination_reason == "memory"
        if observe:
            resources = json.loads((oom.path / "resource.journal.json").read_bytes())
            assert not resources["failed"]
            assert resources["streams"]["resources"]["written_count"] > 0
    finally:
        oom.close()
    runner = engine.launch(tmp_path, spec, SelfTest(probe="child"))
    try:
        result = runner.result()
        assert result.termination_reason == "walltime"
        pid = json.loads(runner.result_file("child.json").read_bytes())["pid"]
        for _ in range(50):
            if not os.path.exists(f"/proc/{pid}"):
                break
            with open(f"/proc/{pid}/status") as status:
                if any(line.startswith("State:\tZ") for line in status):
                    break
            time.sleep(0.02)
        else:
            pytest.fail(f"child process {pid} survived its BenchExec wall limit")
    finally:
        runner.close()


@contextmanager
def controller(engine, *args):
    scope = engine.root / f"miprism-test-{uuid.uuid4().hex}"
    scope.mkdir()
    setup = (
        "import os, sys; from pathlib import Path; "
        "(Path(sys.argv[1]) / 'cgroup.procs').write_text(str(os.getpid())); "
        "os.execv(sys.executable, [sys.executable, '-m', 'miprism', *sys.argv[2:]])"
    )
    process = subprocess.Popen(
        [sys.executable, "-c", setup, str(scope), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        yield process, scope
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=10)
        clean_cgroup(scope)


@pytest.mark.parametrize("profile", ["off", "standard"])
def test_sigkill_keeps_committed_results_and_can_resume(engine, tmp_path, monkeypatch, profile):
    monkeypatch.setenv("MIPRISM_HOME", str(tmp_path / "isolated-state"))
    if engine.root is None or importlib.util.find_spec("highspy") is None:
        pytest.skip("requires a delegated scope and HiGHS")
    count = 25
    with controller(
        engine,
        "run",
        "--suite",
        "smoke",
        "--solver",
        "highs",
        "--jobs",
        "2",
        "--observe",
        profile,
        "--seed",
        "0,1,2,3,4",
        "--runs-dir",
        str(tmp_path),
        "--no-tui",
    ) as (process, scope):
        for _ in range(600):
            directories = folders(Path(tmp_path))
            if directories:
                path = directories[0]
                with open_state(path, writable=False) as state:
                    counts = state.counts()
                    if counts["completed"] and counts["running"]:
                        committed = {row.run_id for row in state.records()}
                        break
            if process.poll() is not None:
                pytest.fail(process.communicate()[0])
            time.sleep(0.05)
        else:
            pytest.fail("did not observe committed and running tasks together")
        process.kill()
        process.wait(timeout=5)
        for _ in range(200):
            if read(scope / "cgroup.events").startswith("populated 0"):
                break
            time.sleep(0.05)
        else:
            pytest.fail("the executor did not clean up on loss of the controller")

    with controller(engine, "resume", str(path), "--no-tui") as (process, _):
        output, _ = process.communicate(timeout=40)
        assert process.returncode == 0, output
    with open_state(path, writable=False) as state:
        assert state.counts()["completed"] == count
        assert len(state.records()) == count
        attempts = state.records(all_attempts=True)
        assert committed <= {row.run_id for row in attempts}
        assert any(row.execution.error_code == "controller_exit" for row in attempts)
    archive, identity = pack_experiment(path)
    bundle = validate_exchange(archive)
    assert bundle.bundle_id == identity
    assert len(bundle.snapshot.environments) == 2
    assert len(bundle.snapshot.runs) > count
    assert len(bundle.observations) == len(bundle.snapshot.runs)
    if profile == "standard":
        assert len(bundle.features) == 5
        assert bundle.blobs
        assert any(row.coverage_reason == "execution_aborted" for row in bundle.observations)
