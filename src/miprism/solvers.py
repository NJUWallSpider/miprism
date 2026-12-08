import math
from pathlib import Path
from typing import Literal

from pydantic import Field

from miprism.common import MiprismError
from miprism.config import BenchmarkConfig, Model, SolverConfig, SolverName, SolverValue

NAMES: tuple[SolverName, ...] = ("highs", "gurobi", "scip")
LABELS = {"highs": "HiGHS", "gurobi": "Gurobi", "scip": "SCIP"}


class SolverInfo(Model):
    name: SolverName
    version: str | None = None
    available: bool = False
    concurrent: bool = False
    detail: str | None = None


class ModelInfo(Model):
    rows: int
    columns: int
    nonzeros: int | None
    binary_variables: int
    integer_variables: int
    continuous_variables: int
    objective_sense: Literal["minimize", "maximize"]


class SolverResult(Model):
    solver_status: str
    native_status: str
    solver_runtime_s: float | None
    has_solution: bool
    primal_bound: float | None
    dual_bound: float | None
    relative_gap: float | None


class SolverProbe(Model):
    solver: SolverConfig
    parameter_sets: tuple[dict[str, SolverValue], ...] = ()
    require_concurrent: bool = False


def effective_options(
    solver: SolverConfig, benchmark: BenchmarkConfig, threads: int, seed: int
) -> dict[str, SolverValue]:
    match solver.name:
        case "highs":
            standard: dict[str, SolverValue] = {
                "threads": threads,
                "time_limit": benchmark.time_limit,
                "mip_rel_gap": benchmark.relative_gap,
                "random_seed": seed,
                "parallel": "on" if threads > 1 else "off",
                "output_flag": False,
                "log_file": "",
                "write_model_to_file": False,
                "write_solution_to_file": False,
            }
        case "gurobi":
            standard = {
                "Threads": threads,
                "TimeLimit": benchmark.time_limit,
                "MIPGap": benchmark.relative_gap,
                "Seed": seed,
                "OutputFlag": 0,
                "LogFile": "",
                "ResultFile": "",
            }
        case "scip":
            standard = {
                "limits/time": float(benchmark.time_limit),
                "limits/gap": benchmark.relative_gap,
                "randomization/randomseedshift": seed,
                "timing/clocktype": 2,
                "parallel/maxnthreads": threads,
                "parallel/minnthreads": threads,
                "display/verblevel": 0,
            }
    keys = {normalize(solver.name, name): name for name in standard}
    reserved_gurobi = {
        "wlsaccessid",
        "wlssecret",
        "licenseid",
        "csauthtoken",
        "serverpassword",
        "computeserver",
        "cloudaccessid",
        "cloudsecretkey",
        "csmanager",
        "csrouter",
        "csgroup",
        "csapikey",
        "csapisecret",
        "threadlimit",
        "grbapplname",
        "tuneoutput",
    }
    native = {}
    for name, value in solver.parameters.items():
        key = normalize(solver.name, name)
        if key in keys:
            original = keys[key]
            if standard[original] != value:
                raise MiprismError(
                    f"{solver.name}: {name} conflicts with the benchmark configuration"
                )
        elif solver.name == "gurobi" and key in reserved_gurobi:
            raise MiprismError(f"{name} must be configured in the Gurobi environment")
        elif key in native:
            raise MiprismError(f"{solver.name}: duplicate parameter {name}")
        else:
            native[key] = value
    return standard | native


def normalize(solver: SolverName, key: str) -> str:
    return key.lower().replace("_", "") if solver == "gurobi" else key


def finite(value: float | None, limit: float = math.inf) -> float | None:
    if value is None or not math.isfinite(value) or abs(value) >= limit:
        return None
    return float(value)


class Highs:
    def __init__(self) -> None:
        import highspy

        self.api = highspy
        self.model = highspy.Highs()
        self.model.setOptionValue("output_flag", False)

    @property
    def version(self) -> str:
        return self.model.version()

    def configure(self, options: dict[str, SolverValue]) -> None:
        for name, value in options.items():
            if self.model.setOptionValue(name, value) != self.api.HighsStatus.kOk:
                raise MiprismError(f"HiGHS rejected {name}={value!r}")

    def read(self, path: Path) -> ModelInfo:
        if self.model.readModel(str(path)) == self.api.HighsStatus.kError:
            raise MiprismError(f"HiGHS could not read {path.name}")
        lp = self.model.getLp()
        var_types = self.api.HighsVarType
        integers = sum(
            kind in (var_types.kInteger, var_types.kSemiInteger, var_types.kImplicitInteger)
            for kind in lp.integrality_
        )
        binary = sum(
            kind == var_types.kInteger and lower == 0 and upper == 1
            for kind, lower, upper in zip(lp.integrality_, lp.col_lower_, lp.col_upper_)
        )
        return ModelInfo(
            rows=lp.num_row_,
            columns=lp.num_col_,
            nonzeros=self.model.getNumNz(),
            binary_variables=binary,
            integer_variables=integers - binary,
            continuous_variables=lp.num_col_ - integers,
            objective_sense="minimize" if lp.sense_ == self.api.ObjSense.kMinimize else "maximize",
        )

    def solve(self, threads: int) -> SolverResult:
        if self.model.run() == self.api.HighsStatus.kError:
            raise MiprismError("HiGHS encountered an error during optimization")
        status = self.model.getModelStatus().name
        state = {
            "kOptimal": "optimal",
            "kInfeasible": "infeasible",
            "kUnbounded": "unbounded",
            "kUnboundedOrInfeasible": "infeasible_or_unbounded",
            "kTimeLimit": "time_limit",
            "kIterationLimit": "iteration_limit",
            "kObjectiveBound": "objective_limit",
            "kObjectiveTarget": "objective_limit",
            "kSolutionLimit": "solution_limit",
            "kInterrupt": "interrupted",
            "kMemoryLimit": "memory_limit",
            "kHighsInterrupt": "interrupted",
        }.get(status, "unknown")
        info = self.model.getInfo()
        has_solution = (
            info.primal_solution_status == self.api.SolutionStatus.kSolutionStatusFeasible
        )
        bound = finite(info.objective_function_value, self.api.kHighsInf) if has_solution else None
        mip = bool(self.model.getLp().integrality_)
        return SolverResult(
            solver_status=state,
            native_status=status,
            solver_runtime_s=finite(self.model.getRunTime()),
            has_solution=has_solution,
            primal_bound=bound,
            dual_bound=finite(info.mip_dual_bound, self.api.kHighsInf)
            if mip
            else bound
            if state == "optimal"
            else None,
            relative_gap=finite(info.mip_gap, self.api.kHighsInf) if mip and has_solution else None,
        )


class Gurobi:
    def __init__(self) -> None:
        import gurobipy

        self.api = gurobipy
        self.environment = gurobipy.Env(empty=True)
        self.environment.setParam("OutputFlag", 0)
        self.environment.start()
        self.model = gurobipy.Model(env=self.environment)
        self.options: dict[str, SolverValue] = {}

    @property
    def version(self) -> str:
        return ".".join(map(str, self.api.gurobi.version()))

    def configure(self, options: dict[str, SolverValue]) -> None:
        for name, value in options.items():
            # Parameter abbreviations and wildcards would make conflict checks ambiguous.
            info = self.model.getParamInfo(name)
            if info is None or normalize("gurobi", info[0]) != normalize("gurobi", name):
                raise MiprismError(f"Unknown Gurobi parameter: {name}")
            self.model.setParam(info[0], value)
        self.options = options

    def read(self, path: Path) -> ModelInfo:
        self.model.dispose()
        self.model = self.api.read(str(path), env=self.environment)
        self.configure(self.options)
        grb = self.api.GRB
        total = self.model.NumVars
        binary = self.model.NumBinVars
        integer = self.model.NumIntVars - binary
        return ModelInfo(
            rows=self.model.NumConstrs,
            columns=total,
            nonzeros=self.model.NumNZs,
            binary_variables=binary,
            integer_variables=integer,
            continuous_variables=total - binary - integer,
            objective_sense="minimize" if self.model.ModelSense == grb.MINIMIZE else "maximize",
        )

    def attribute(self, name: str) -> float | None:
        try:
            return finite(self.model.getAttr(name), self.api.GRB.INFINITY)
        except (AttributeError, self.api.GurobiError):
            return None

    def solve(self, threads: int) -> SolverResult:
        self.model.optimize()
        code = self.model.Status
        native = {
            2: "OPTIMAL",
            3: "INFEASIBLE",
            4: "INF_OR_UNBD",
            5: "UNBOUNDED",
            6: "CUTOFF",
            7: "ITERATION_LIMIT",
            8: "NODE_LIMIT",
            9: "TIME_LIMIT",
            10: "SOLUTION_LIMIT",
            11: "INTERRUPTED",
            12: "NUMERIC",
            13: "SUBOPTIMAL",
            15: "USER_OBJ_LIMIT",
            16: "WORK_LIMIT",
            17: "MEM_LIMIT",
        }.get(code, str(code))
        state = {
            "INF_OR_UNBD": "infeasible_or_unbounded",
            "MEM_LIMIT": "memory_limit",
            "USER_OBJ_LIMIT": "objective_limit",
        }.get(native, native.lower())
        has_solution = self.model.SolCount > 0
        return SolverResult(
            solver_status=state,
            native_status=native,
            solver_runtime_s=self.attribute("Runtime"),
            has_solution=has_solution,
            primal_bound=self.attribute("ObjVal") if has_solution else None,
            dual_bound=self.attribute("ObjBound"),
            relative_gap=self.attribute("MIPGap") if has_solution else None,
        )


class Scip:
    def __init__(self) -> None:
        from pyscipopt import Model as ScipModel

        self.model = ScipModel()
        self.model.hideOutput()

    @property
    def version(self) -> str:
        model = self.model
        return f"{model.getMajorVersion()}.{model.getMinorVersion()}.{model.getTechVersion()}"

    def configure(self, options: dict[str, SolverValue]) -> None:
        for name, value in options.items():
            self.model.setParam(name, value)

    def check_concurrent(self) -> None:
        self.configure({"parallel/maxnthreads": 2, "parallel/minnthreads": 2, "limits/time": 1.0})
        x = self.model.addVar(vtype="B", obj=1)
        self.model.addCons(x >= 1)
        self.model.solveConcurrent()
        if self.model.getStatus() not in ("optimal", "timelimit"):
            raise MiprismError("SCIP did not return a result for the concurrent probe")

    def read(self, path: Path) -> ModelInfo:
        self.model.readProblem(str(path))
        nonzeros = 0
        for constraint in self.model.getConss(transformed=False):
            count = self.model.getConsNVars(constraint)
            if count is None:
                break
            nonzeros += count
        else:
            return self.model_info(nonzeros)
        return self.model_info(None)

    def model_info(self, nonzeros: int | None) -> ModelInfo:
        return ModelInfo(
            rows=self.model.getNConss(),
            columns=self.model.getNVars(),
            nonzeros=nonzeros,
            binary_variables=self.model.getNBinVars(),
            integer_variables=self.model.getNIntVars(),
            continuous_variables=self.model.getNContVars(),
            objective_sense=self.model.getObjectiveSense(),
        )

    def solve(self, threads: int) -> SolverResult:
        if threads > 1:
            self.model.solveConcurrent()
        else:
            self.model.optimize()
        status = self.model.getStatus()
        state = {
            "timelimit": "time_limit",
            "gaplimit": "gap_limit",
            "memlimit": "memory_limit",
            "inforunbd": "infeasible_or_unbounded",
            "userinterrupt": "interrupted",
            "sollimit": "solution_limit",
            "nodelimit": "node_limit",
        }.get(status, status)
        solution = self.model.getBestSol()
        infinity = self.model.infinity()
        return SolverResult(
            solver_status=state,
            native_status=status,
            solver_runtime_s=finite(self.model.getSolvingTime()),
            has_solution=solution is not None,
            primal_bound=finite(self.model.getSolObjVal(solution), infinity)
            if solution is not None
            else None,
            dual_bound=finite(self.model.getDualbound(), infinity),
            relative_gap=finite(self.model.getGap(), infinity) if solution is not None else None,
        )


def adapter_for(name: SolverName) -> Highs | Gurobi | Scip:
    return {"highs": Highs, "gurobi": Gurobi, "scip": Scip}[name]()


def probe(request: SolverProbe) -> SolverInfo:
    name = request.solver.name
    try:
        adapter = adapter_for(name)
    except Exception as exc:
        return SolverInfo(name=name, detail=str(exc))
    concurrent = name != "scip"
    detail = None
    if name == "scip" and (not request.parameter_sets or request.require_concurrent):
        try:
            Scip().check_concurrent()
            concurrent = True
        except Exception as exc:
            detail = f"Concurrent SCIP unavailable: {exc}"
            if request.require_concurrent:
                return SolverInfo(name=name, version=adapter.version, detail=detail)
    for options in request.parameter_sets:
        adapter.configure(options)
    return SolverInfo(
        name=name, version=adapter.version, available=True, concurrent=concurrent, detail=detail
    )


class NativeOutput(Model):
    data: SolverResult | None = None
    error: str | None = Field(default=None, max_length=1600)
