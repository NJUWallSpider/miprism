from types import SimpleNamespace

import pytest

from miprism.executor import Measurement, RunSpec
from miprism.scheduler import final_record
from miprism.solvers import Gurobi, NativeOutput, extended
from miprism.storage import Claim
from miprism.worker import Observation


@pytest.mark.parametrize(
    "code,native,status",
    [
        (2, "OPTIMAL", "optimal"),
        (9, "TIME_LIMIT", "time_limit"),
        (12, "NUMERIC", "numerical_error"),
        (16, "WORK_LIMIT", "other_limit"),
        (17, "MEM_LIMIT", "memory_limit"),
        (99, "99", "unknown"),
    ],
)
def test_gurobi_maps_native_status_and_retains_number_semantics(code, native, status):
    adapter = Gurobi.__new__(Gurobi)
    adapter.api = SimpleNamespace(GRB=SimpleNamespace(INFINITY=1e100), GurobiError=ValueError)
    attributes = {"Runtime": 0.0, "ObjVal": 0.0, "ObjBound": -1e100, "MIPGap": 1e100}
    adapter.model = SimpleNamespace(
        optimize=lambda: None,
        Status=code,
        SolCount=1,
        getAttr=attributes.__getitem__,
    )
    result = adapter.solve(1)
    assert (result.native_status, result.status) == (native, status)
    assert result.solver_runtime_s == 0.0 and result.primal_bound.value == 0.0
    assert result.dual_bound.kind == "neg_inf" and result.native_relative_gap.kind == "pos_inf"
    assert result.evidence == "solver_reported"
    adapter.model.SolCount = 0
    assert adapter.solve(1).primal_bound.kind == "unknown"


def test_gurobi_probes_remote_settings_without_guessing_a_local_session():
    reads = []
    adapter = Gurobi.__new__(Gurobi)
    adapter.api = SimpleNamespace(GurobiError=ValueError)

    def settings(name):
        reads.append(name)
        return "remote" if name == "CSManager" else ""

    adapter.environment = SimpleNamespace(getParam=settings)
    assert adapter.remote_solving == "remote"
    assert reads == ["ComputeServer", "CSManager"]
    adapter.environment = SimpleNamespace(getParam=lambda name: "")
    assert adapter.remote_solving == "unknown"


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
