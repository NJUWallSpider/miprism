import pytest

from miprism.executor import Measurement, RunSpec
from miprism.scheduler import final_record
from miprism.solvers import NativeOutput, extended
from miprism.storage import Claim
from miprism.worker import Observation


def test_gurobi_is_readable_on_the_wire_and_rejected_for_new_tasks():
    from pydantic import ValidationError

    from miprism.config import SolverConfig
    from miprism.protocol.models import Solver

    with pytest.raises(ValidationError, match="new tasks require HiGHS or SCIP"):
        SolverConfig(name="gurobi")
    old = Solver(name="gurobi", version="13.0.0", build_id=None)
    assert Solver.model_validate_json(old.model_dump_json()) == old


@pytest.mark.parametrize(
    "termination,outcome",
    [
        ("cputime", "cpu_timeout"),
        ("walltime", "wall_timeout"),
        ("memory", "memory_limit"),
    ],
)
def test_external_limits_remain_distinct_with_a_complete_native_payload(termination, outcome):
    from miprism.protocol.models import SolverResult

    spec = RunSpec(cpus=(0,), memory=2**32, wall_limit=60, container=False)
    claim = Claim(
        1,
        1,
        "3d9b0a7e-2ea4-4fd1-8c6b-47bbf8a7c901",
        "165c4127-88a9-4bd8-a627-106fd0cb4d11",
        "2026-12-08T08:00:00.000Z",
    )
    result = SolverResult(
        status="time_limit",
        native_status="TIME_LIMIT",
        solver_runtime_s=1.0,
        has_incumbent=True,
        primal_bound=extended(-2),
        dual_bound=extended(-1),
        native_relative_gap=extended(None),
        evidence="solver_reported",
    )
    observed, _ = final_record(
        claim,
        spec,
        Measurement(termination_reason=termination, exit_signal=9),
        Observation(phase="solve", cpu_ids=(0,)),
        NativeOutput(data=result),
    )
    assert observed.execution.outcome == outcome
    assert observed.result == result
    assert observed.measurement.wall_time_s is None
