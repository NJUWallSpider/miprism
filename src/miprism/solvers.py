import math
from pathlib import Path
from typing import Literal

from pydantic import Field

from miprism.common import MiprismError
from miprism.config import BenchmarkConfig, Model, SolverConfig, SolverName, SolverValue
from miprism.protocol.models import (
    ExtendedNumber,
    ModelObservation,
    Number,
    SolverResult,
    SpecialNumber,
)

NAMES: tuple[SolverName, ...] = ("highs", "gurobi", "scip")
LABELS = {"highs": "HiGHS", "gurobi": "Gurobi", "scip": "SCIP"}
ADAPTER_VERSION = "1.0.0"

HIGHS_STATUS = {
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
}
GUROBI_STATUS = {
    1: ("LOADED", "unknown"),
    2: ("OPTIMAL", "optimal"),
    3: ("INFEASIBLE", "infeasible"),
    4: ("INF_OR_UNBD", "infeasible_or_unbounded"),
    5: ("UNBOUNDED", "unbounded"),
    6: ("CUTOFF", "objective_limit"),
    7: ("ITERATION_LIMIT", "iteration_limit"),
    8: ("NODE_LIMIT", "node_limit"),
    9: ("TIME_LIMIT", "time_limit"),
    10: ("SOLUTION_LIMIT", "solution_limit"),
    11: ("INTERRUPTED", "interrupted"),
    12: ("NUMERIC", "numerical_error"),
    13: ("SUBOPTIMAL", "unknown"),
    14: ("INPROGRESS", "unknown"),
    15: ("USER_OBJ_LIMIT", "objective_limit"),
    16: ("WORK_LIMIT", "other_limit"),
    17: ("MEM_LIMIT", "memory_limit"),
}
SCIP_STATUS = {
    "optimal": "optimal",
    "infeasible": "infeasible",
    "unbounded": "unbounded",
    "timelimit": "time_limit",
    "gaplimit": "gap_limit",
    "memlimit": "memory_limit",
    "inforunbd": "infeasible_or_unbounded",
    "userinterrupt": "interrupted",
    "terminate": "interrupted",
    "sollimit": "solution_limit",
    "bestsollimit": "solution_limit",
    "nodelimit": "node_limit",
    "totalnodelimit": "node_limit",
    "stallnodelimit": "node_limit",
    "restartlimit": "other_limit",
    "primallimit": "objective_limit",
    "duallimit": "objective_limit",
}


class SolverInfo(Model):
    name: SolverName
    version: str | None = None
    available: bool = False
    concurrent: bool = False
    detail: str | None = None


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


def extended(
    value: float | None, infinity: float = math.inf, *, gap: bool = False
) -> ExtendedNumber:
    if value is None or math.isnan(value) or gap and value < 0:
        return SpecialNumber(kind="unknown")
    if abs(value) >= infinity:
        return SpecialNumber(kind="neg_inf" if value < 0 else "pos_inf")
    return Number(kind="finite", value=float(value))


class NativeSolverError(MiprismError):
    def __init__(self, message: str, result: SolverResult):
        super().__init__(message)
        self.result = result


class Highs:
    remote_solving = "local"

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

    def applied(self, options: dict[str, SolverValue]) -> dict[str, SolverValue]:
        observed = {}
        for name in options:
            status, value = self.model.getOptionValue(name)
            if status != self.api.HighsStatus.kOk:
                raise MiprismError(f"HiGHS could not read the applied parameter {name}")
            observed[name] = value
        return observed

    def read(self, path: Path) -> ModelObservation:
        if self.model.readModel(str(path)) == self.api.HighsStatus.kError:
            raise MiprismError(f"HiGHS could not read {path.name}")
        lp = self.model.getLp()
        var_types = self.api.HighsVarType
        simple = all(
            kind in (var_types.kInteger, var_types.kContinuous) for kind in lp.integrality_
        )
        integers = sum(kind == var_types.kInteger for kind in lp.integrality_)
        binary = sum(
            kind == var_types.kInteger and lower == 0 and upper == 1
            for kind, lower, upper in zip(lp.integrality_, lp.col_lower_, lp.col_upper_)
        )
        return ModelObservation(
            source="solver_api:highs",
            stage="loaded_pre_optimize",
            rows=lp.num_row_,
            columns=lp.num_col_,
            nonzeros=self.model.getNumNz(),
            binary_variables=binary,
            integer_variables=integers - binary if simple else None,
            continuous_variables=lp.num_col_ - integers if simple else None,
            objective_sense="minimize" if lp.sense_ == self.api.ObjSense.kMinimize else "maximize",
        )

    def solve(self, threads: int) -> SolverResult:
        failed = self.model.run() == self.api.HighsStatus.kError
        status = self.model.getModelStatus().name
        info = self.model.getInfo()
        has_incumbent = (
            (info.primal_solution_status == self.api.SolutionStatus.kSolutionStatusFeasible)
            if info.valid
            else None
        )
        mip = bool(self.model.getLp().integrality_)
        result = SolverResult(
            status=HIGHS_STATUS.get(status, "unknown"),
            native_status=status,
            solver_runtime_s=finite(self.model.getRunTime()),
            has_incumbent=has_incumbent,
            primal_bound=extended(info.objective_function_value if has_incumbent else None),
            dual_bound=extended(info.mip_dual_bound if mip and info.valid else None),
            native_relative_gap=extended(info.mip_gap if mip and info.valid else None, gap=True),
            evidence="solver_reported",
        )
        if failed:
            raise NativeSolverError("HiGHS encountered an error during optimization", result)
        return result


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

    @property
    def remote_solving(self) -> Literal["remote", "unknown"]:
        # An environment can obtain server settings during start(). Never read credential values.
        for name in ("ComputeServer", "CSManager", "WorkerPool", "CloudPool"):
            try:
                if self.environment.getParam(name):
                    return "remote"
            except (AttributeError, self.api.GurobiError):
                continue
        return "unknown"

    def configure(self, options: dict[str, SolverValue]) -> None:
        for name, value in options.items():
            # Parameter abbreviations and wildcards would make conflict checks ambiguous.
            info = self.model.getParamInfo(name)
            if info is None or normalize("gurobi", info[0]) != normalize("gurobi", name):
                raise MiprismError(f"Unknown Gurobi parameter: {name}")
            self.model.setParam(info[0], value)
        self.options = options

    def applied(self, options: dict[str, SolverValue]) -> dict[str, SolverValue]:
        observed = {}
        for name in options:
            information = self.model.getParamInfo(name)
            if information is None:
                raise MiprismError(f"Gurobi could not read the applied parameter {name}")
            observed[information[0]] = information[2]
        return observed

    def read(self, path: Path) -> ModelObservation:
        self.model.dispose()
        self.model = self.api.read(str(path), env=self.environment)
        self.configure(self.options)
        grb = self.api.GRB
        variables = self.model.getAttr("VType", self.model.getVars())
        simple = all(kind in (grb.BINARY, grb.INTEGER, grb.CONTINUOUS) for kind in variables)
        return ModelObservation(
            source="solver_api:gurobi",
            stage="loaded_pre_optimize",
            rows=self.model.NumConstrs,
            columns=self.model.NumVars,
            nonzeros=self.model.NumNZs,
            binary_variables=variables.count(grb.BINARY),
            integer_variables=variables.count(grb.INTEGER) if simple else None,
            continuous_variables=variables.count(grb.CONTINUOUS) if simple else None,
            objective_sense="minimize" if self.model.ModelSense == grb.MINIMIZE else "maximize",
        )

    def attribute(self, name: str) -> float | None:
        try:
            return self.model.getAttr(name)
        except (AttributeError, self.api.GurobiError):
            return None

    def solve(self, threads: int) -> SolverResult:
        self.model.optimize()
        code = self.model.Status
        native, status = GUROBI_STATUS.get(code, (str(code), "unknown"))
        incumbent = self.model.SolCount > 0
        infinity = self.api.GRB.INFINITY
        return SolverResult(
            status=status,
            native_status=native,
            solver_runtime_s=finite(self.attribute("Runtime")),
            has_incumbent=incumbent,
            primal_bound=extended(self.attribute("ObjVal") if incumbent else None, infinity),
            dual_bound=extended(self.attribute("ObjBound"), infinity),
            native_relative_gap=extended(self.attribute("MIPGap"), infinity, gap=True),
            evidence="solver_reported",
        )


class Scip:
    remote_solving = "local"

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

    def applied(self, options: dict[str, SolverValue]) -> dict[str, SolverValue]:
        return {name: self.model.getParam(name) for name in options}

    def check_concurrent(self) -> None:
        self.configure({"parallel/maxnthreads": 2, "parallel/minnthreads": 2, "limits/time": 1.0})
        x = self.model.addVar(vtype="B", obj=1)
        self.model.addCons(x >= 1)
        self.model.solveConcurrent()
        if self.model.getStatus() not in ("optimal", "timelimit"):
            raise MiprismError("SCIP did not return a result for the concurrent probe")

    def read(self, path: Path) -> ModelObservation:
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

    def model_info(self, nonzeros: int | None) -> ModelObservation:
        binary, integer, continuous = (
            self.model.getNBinVars(),
            self.model.getNIntVars(),
            self.model.getNContVars(),
        )
        simple = binary + integer + continuous == self.model.getNVars()
        return ModelObservation(
            source="solver_api:scip",
            stage="loaded_pre_optimize",
            rows=self.model.getNConss(),
            columns=self.model.getNVars(),
            nonzeros=nonzeros,
            binary_variables=binary,
            integer_variables=integer if simple else None,
            continuous_variables=continuous if simple else None,
            objective_sense=self.model.getObjectiveSense(),
        )

    def solve(self, threads: int) -> SolverResult:
        if threads > 1:
            self.model.solveConcurrent()
        else:
            self.model.optimize()
        status = self.model.getStatus()
        solution = self.model.getBestSol()
        infinity = self.model.infinity()
        return SolverResult(
            status=SCIP_STATUS.get(status, "unknown"),
            native_status=status,
            solver_runtime_s=finite(self.model.getSolvingTime()),
            has_incumbent=solution is not None,
            primal_bound=extended(
                self.model.getSolObjVal(solution) if solution is not None else None, infinity
            ),
            dual_bound=extended(self.model.getDualbound(), infinity),
            native_relative_gap=extended(self.model.getGap(), infinity, gap=True),
            evidence="solver_reported",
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
    error_code: str | None = None
    error: str | None = Field(default=None, max_length=1600)
