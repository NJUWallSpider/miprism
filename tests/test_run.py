import csv
import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from miprism import cli
from miprism.common import MiprismError
from miprism.config import (
    BenchmarkConfig,
    ExperimentConfig,
    InstanceConfig,
    SolverConfig,
    read_config,
)
from miprism.executor import Measurement, RunSpec
from miprism.planner import create_plan, validate_solvers
from miprism.scheduler import final_record
from miprism.solvers import NativeOutput, SolverInfo, SolverResult, extended
from miprism.storage import create_experiment, export_results, open_state, read_plan
from miprism.worker import Observation


@pytest.fixture
def plan(hardware, monkeypatch):
    monkeypatch.setattr(
        "miprism.planner.inspect_solver",
        lambda request: SolverInfo(name=request.solver.name, version="test", available=True),
    )
    config = ExperimentConfig(
        instances=InstanceConfig(suite="smoke"),
        benchmark=BenchmarkConfig(threads=(1, 2), seeds=(0, 1, 2)),
        solvers=tuple(SolverConfig(name=solver) for solver in ("highs", "gurobi", "scip")),
    )
    return create_plan(config, hardware)[0]


def test_task_expansion_and_frozen_plan(plan, tmp_path):
    assert len(plan.tasks) == 5 * 3 * 2 * 3
    assert len(
        {(task.instance_index, task.solver, task.threads, task.seed) for task in plan.tasks}
    ) == len(plan.tasks)
    directory = create_experiment(tmp_path, plan)
    assert {path.name for path in directory.iterdir()} == {"state.sqlite", ".workers", ".run.lock"}
    assert read_plan(directory) == plan


def test_run_uses_home_or_saved_default_and_allows_one_off_override(
    plan, hardware, tmp_path, monkeypatch
):
    home = tmp_path / "home"
    first_cwd = tmp_path / "first"
    second_cwd = tmp_path / "second"
    first_cwd.mkdir()
    second_cwd.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("MIPRISM_HOME", raising=False)
    monkeypatch.setattr(cli, "get_hardware", lambda: hardware)
    monkeypatch.setattr(cli, "create_plan", lambda *args, **kwargs: (plan, None))
    monkeypatch.setattr(cli, "register", lambda _: None)
    selected = []
    monkeypatch.setattr(cli, "start_runtime", lambda *args: selected.append(args[-1]))
    runner = CliRunner()
    smoke = ["run", "--suite", "smoke", "--no-tui"]

    monkeypatch.chdir(first_cwd)
    result = runner.invoke(cli.app, smoke)
    assert result.exit_code == 0, result.output
    assert selected == [home / ".miprism" / "runs"]

    monkeypatch.setenv("MIPRISM_HOME", str(home / "mbp"))
    result = runner.invoke(cli.app, smoke)
    assert result.exit_code == 0, result.output
    assert selected[-1] == home / "mbp" / "runs"

    result = runner.invoke(cli.app, ["run", "--set-default-runs-dir", "my results"])
    assert result.exit_code == 0, result.output
    saved = first_cwd / "my results"
    assert str(saved) in result.output
    assert not saved.exists()
    assert len(selected) == 2

    monkeypatch.chdir(second_cwd)
    experiment = second_cwd / "experiment.toml"
    experiment.write_text(plan.config.toml())
    result = runner.invoke(cli.app, ["run", str(experiment), "--no-tui"])
    assert result.exit_code == 0, result.output
    assert selected[-1] == saved

    result = runner.invoke(cli.app, [*smoke, "--runs-dir", "one-off"])
    assert result.exit_code == 0, result.output
    assert selected[-1] == second_cwd / "one-off"
    result = runner.invoke(cli.app, smoke)
    assert result.exit_code == 0, result.output
    assert selected[-1] == saved
    assert not (first_cwd / "runs").exists()
    assert not (second_cwd / "runs").exists()


def test_invalid_native_override_fails_before_probe(plan, monkeypatch):
    monkeypatch.setattr(
        "miprism.planner.inspect_solver", lambda _: pytest.fail("unexpected solver probe")
    )
    config = plan.config.model_copy(
        update={"solvers": (SolverConfig(name="gurobi", parameters={"THREAD_S": 16}),)}
    )
    with pytest.raises(MiprismError, match="conflicts with the benchmark"):
        validate_solvers(config)


def test_resume_preserves_history_and_both_exports_agree(plan, tmp_path, environment):
    path = create_experiment(tmp_path, plan)
    spec = RunSpec(cpus=(0,), memory=2**30, wall_limit=90, container=False)
    observation = Observation(phase="solve", cpu_ids=(0,), solver_version="test")
    with open_state(path) as state:
        state.add_environment(environment)
        first, second, third = plan.tasks[:3]
        attempt = state.claim(first.id, environment.environment_id)
        result = NativeOutput(data=SolverResult(
            status="time_limit",
            native_status="kTimeLimit",
            solver_runtime_s=60,
            has_incumbent=False,
            primal_bound=extended(None),
            dual_bound=extended(123),
            native_relative_gap=extended(None), evidence="solver_reported",
        ))
        state.finish(*final_record(
            attempt, spec, Measurement(exit_code=0, wall_time_s=64), observation, result,
        ))
        attempt = state.claim(second.id, environment.environment_id)
        state.finish(*final_record(
            attempt, spec, Measurement(termination_reason="walltime"), observation, None,
        ))
        third_claim = state.claim(third.id, environment.environment_id)
    with open_state(path) as state:
        recovered = final_record(
            third_claim, None, Measurement(), Observation(), None, interruption="controller_exit",
        )
        state.recover([recovered[0]])
        assert first.id not in state.pending(retry_failed=True)
        assert second.id not in state.pending(retry_failed=False)
        assert second.id in state.pending(retry_failed=True)
        assert third.id in state.pending(retry_failed=False)
        retry = state.claim(second.id, environment.environment_id)
        assert retry.attempt_no == 2
        state.finish(*final_record(retry, spec, Measurement(exit_code=0, wall_time_s=62), observation, result))
        assert len(state.records(all_attempts=True)) == 4
        with pytest.raises(MiprismError, match="finalized"):
            state.finish(recovered[0])

    json_path, count = export_results(path, "jsonl")
    csv_path, csv_count = export_results(path, "csv")
    assert count == csv_count == 3
    structured = [json.loads(line) for line in json_path.read_text().splitlines()]
    with csv_path.open(newline="") as handle:
        flat = list(csv.DictReader(handle))
    assert [row["run_id"] for row in structured] == [row["run_id"] for row in flat]
    assert structured[0]["execution"]["outcome"] == "returned"
    assert flat[0]["solver_status"] == "time_limit"
    assert flat[0]["primal_bound"] == ""
    assert structured[2]["execution"]["error_code"] == "controller_exit"
    assert structured[2]["finished_at"] is None
    primary, count = export_results(path, "jsonl", view="primary")
    assert count == 3
    assert json.loads(primary.read_text().splitlines()[1])["execution"]["outcome"] == "wall_timeout"


def test_toml_relative_path(tmp_path):
    path = tmp_path / "test.toml"
    path.write_text('[instances]\npath = "models"\n[[solvers]]\nname = "highs"\n')
    assert read_config(path).instances.path == str(Path(tmp_path) / "models")
