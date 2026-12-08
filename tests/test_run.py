import csv
import json
from pathlib import Path

import pytest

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
from miprism.scheduler import finish_record, record_for
from miprism.solvers import NativeOutput, SolverInfo, SolverResult
from miprism.storage import create_experiment, export_results, open_state, read_plan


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


def test_task_expansion_and_saved_toml(plan, tmp_path):
    assert len(plan.tasks) == 5 * 3 * 2 * 3
    assert len(
        {(task.instance_index, task.solver, task.threads, task.seed) for task in plan.tasks}
    ) == len(plan.tasks)
    directory = create_experiment(tmp_path, plan, {"environment_id": "initial"})
    assert read_config(directory / "experiment.toml") == plan.config
    assert read_plan(directory) == plan


def test_invalid_native_override_fails_before_probe(plan, monkeypatch):
    monkeypatch.setattr(
        "miprism.planner.inspect_solver", lambda _: pytest.fail("unexpected solver probe")
    )
    config = plan.config.model_copy(
        update={"solvers": (SolverConfig(name="gurobi", parameters={"THREAD_S": 16}),)}
    )
    with pytest.raises(MiprismError, match="conflicts with the benchmark"):
        validate_solvers(config)


def test_resume_preserves_history_and_both_exports_agree(plan, tmp_path):
    path = create_experiment(tmp_path, plan, {"environment_id": "initial"})
    spec = RunSpec(cpus=(0,), memory=2**30, wall_limit=90, container=False)
    with open_state(path) as state:
        first, second, third = plan.tasks[:3]
        initial = record_for(path, plan, first, "initial", spec, 1)
        attempt = state.claim(first.id, initial)
        result = SolverResult(
            solver_status="time_limit",
            native_status="kTimeLimit",
            solver_runtime_s=60,
            has_solution=False,
            primal_bound=None,
            dual_bound=123,
            relative_gap=None,
        )
        finish_record(
            initial,
            Measurement(exit_code=0, wall_time_s=64),
            NativeOutput(data=result),
            None,
            False,
        )
        state.finish(first.id, attempt, initial)
        failed = record_for(path, plan, second, "initial", spec, 1)
        attempt = state.claim(second.id, failed)
        finish_record(failed, Measurement(termination_reason="walltime"), None, None, False)
        state.finish(second.id, attempt, failed)
        state.claim(third.id, record_for(path, plan, third, "initial", spec, 1))
    with open_state(path) as state:
        state.recover()
        assert first.id not in state.pending(retry_failed=True)
        assert second.id not in state.pending(retry_failed=False)
        assert second.id in state.pending(retry_failed=True)
        assert third.id in state.pending(retry_failed=False)
        retry = record_for(path, plan, second, "initial", spec, 1)
        assert state.claim(second.id, retry) == 2
        finish_record(
            retry, Measurement(exit_code=0, wall_time_s=62), NativeOutput(data=result), None, False
        )
        state.finish(second.id, 2, retry)
        assert len(state.records(all_attempts=True)) == 4

    json_path, count = export_results(path, "jsonl")
    csv_path, csv_count = export_results(path, "csv")
    assert count == csv_count == 3
    structured = [json.loads(line) for line in json_path.read_text().splitlines()]
    with csv_path.open(newline="") as handle:
        flat = list(csv.DictReader(handle))
    assert [row["run_id"] for row in structured] == [row["run_id"] for row in flat]
    assert structured[0]["result"]["execution_status"] == "completed"
    assert flat[0]["solver_status"] == "time_limit"
    assert flat[0]["primal_bound"] == ""
    assert structured[2]["execution"]["termination_reason"] == "controller_exit"


def test_toml_relative_path(tmp_path):
    path = tmp_path / "test.toml"
    path.write_text('[instances]\npath = "models"\n[[solvers]]\nname = "highs"\n')
    assert read_config(path).instances.path == str(Path(tmp_path) / "models")
