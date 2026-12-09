import hashlib
import json
import re
import unicodedata
from collections.abc import Iterable
from functools import lru_cache
from importlib.resources import files

from miprism.protocol.canonical import canonical, digest
from miprism.protocol.models import (
    Configuration,
    CustomSuiteExperiment,
    Environment,
    Experiment,
    Instance,
    Parameters,
    Run,
)

POLICY_VERSION = 1
PUBLIC_SOLVERS = {"highs", "scip"}
PUBLIC_SUITES = ("smoke", "quick-v1", "miplib2017-v2")

# These are solver controls whose names, value types and string vocabularies are known.
NUMERIC = {
    "highs": frozenset(
        {
            "threads",
            "time_limit",
            "random_seed",
            "mip_rel_gap",
            "mip_abs_gap",
            "mip_max_nodes",
            "mip_max_leaves",
            "mip_max_improving_sols",
            "mip_min_logging_interval",
            "mip_feasibility_tolerance",
            "mip_heuristic_effort",
            "simplex_iteration_limit",
            "ipm_iteration_limit",
            "primal_feasibility_tolerance",
            "dual_feasibility_tolerance",
        }
    ),
    "scip": frozenset(
        {
            "limits/time",
            "limits/gap",
            "limits/absgap",
            "limits/nodes",
            "limits/totalnodes",
            "limits/solutions",
            "limits/bestsol",
            "limits/memory",
            "timing/clocktype",
            "parallel/maxnthreads",
            "parallel/minnthreads",
            "randomization/randomseedshift",
            "randomization/permutationseed",
            "randomization/lpseed",
            "display/verblevel",
            "presolving/maxrounds",
            "separating/maxrounds",
            "separating/maxroundsroot",
            "numerics/feastol",
        }
    ),
}
BOOLEAN = {
    "highs": frozenset({"output_flag", "log_to_console"}),
    "scip": frozenset({"randomization/permutevars", "randomization/permuteconss"}),
}
ENUMS = {
    "highs": {
        "parallel": {"choose", "on", "off"},
        "presolve": {"choose", "on", "off"},
        "solver": {"choose", "simplex", "ipm", "pdlp"},
    },
}
DISABLED_IO = {
    "highs": {"log_file": "", "write_model_to_file": False, "write_solution_to_file": False},
    "gurobi": {"logfile": "", "resultfile": ""},
}
SENSITIVE_NAME = re.compile(
    r"token|licen[cs]|password|passwd|secret|apikey|auth|accessid|compute.?server|"
    r"csmanager|csrouter|csgroup|workerpool|cloudpool|credential|privatekey|proxy|environment",
    re.IGNORECASE,
)
PARAMETER_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*")
PRIVATE_TEXT = re.compile(
    r"[/\\]|(^|\s)~|\b[A-Za-z]:(?=\S)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}|"
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b|\b(?:[a-fA-F0-9]{2}:){5}[a-fA-F0-9]{2}\b|"
    r"\b(?:bearer\s|(?:token|password|secret|api[_-]?key)\s*=|sk-[A-Za-z0-9])",
    re.IGNORECASE,
)


def safe_text(*values: str | None) -> None:
    if any(value and PRIVATE_TEXT.search(value) for value in values):
        raise ValueError("exchange text contains a path, address or credential")


def custom_suite_name(value: str) -> str:
    name = unicodedata.normalize("NFC", value.strip())
    if not name or len(name) > 80 or any(unicodedata.category(char).startswith("C") for char in name):
        raise ValueError("enter a suite name of 1–80 printable characters")
    if name.casefold() in PUBLIC_SUITES:
        raise ValueError("choose a name distinct from the registered suites")
    safe_text(name)
    return name


def custom_suite_digest(name: str, instances: Iterable[Instance]) -> str:
    return digest(canonical({
        "name": name,
        "instances": [
            {"instance_id": row.instance_id, "uncompressed_bytes": row.uncompressed_bytes}
            for row in sorted(instances, key=lambda item: item.instance_id)
        ],
    }))


def parameters_safe(solver: str, parameters: Parameters, *, public: bool) -> None:
    for parameter, value in parameters.items():
        name = parameter.lower().replace("_", "") if solver == "gurobi" else parameter
        disabled = DISABLED_IO.get(solver, {})
        if name in disabled and type(value) is type(disabled[name]) and value == disabled[name]:
            continue
        if not PARAMETER_NAME.fullmatch(parameter) or SENSITIVE_NAME.search(name):
            raise ValueError("parameter name is ineligible for exchange")
        if isinstance(value, str):
            if value not in ENUMS.get(solver, {}).get(name, set()):
                raise ValueError("string parameter is outside the exchange allowlist")
        elif public:
            names = BOOLEAN if type(value) is bool else NUMERIC
            if name not in names.get(solver, ()):
                raise ValueError("parameter is outside the public allowlist")


def catalog_manifest_digest(document: dict) -> str:
    # Match the existing suite identity, including defaults and excluding equivalent gzip bytes.
    document = {"index_sha256": None, "downloads": [], **document}
    document["downloads"] = [{"sha256": None, **item} for item in document["downloads"]]
    document["instances"] = [
        {key: value for key, value in item.items() if key != "gzip"}
        for item in document["instances"]
    ]
    encoded = json.dumps(document, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


@lru_cache(maxsize=1)
def public_catalog() -> dict[tuple[str, int, str, str], tuple[str, int]]:
    catalog = {}
    data = files("miprism").joinpath("data")
    for suite in PUBLIC_SUITES:
        source = json.loads(data.joinpath(f"{suite}.json").read_bytes())
        identity = f"sha256:{catalog_manifest_digest(source)}"
        for case in source["instances"]:
            key = (suite, source["version"], identity, case["name"])
            catalog[key] = (f"sha256:{case['sha256']}", case["bytes"])
    return catalog


def check_experiment(value: Experiment) -> None:
    safe_text(value.label, value.producer.name, value.producer.version)
    if value.protocol_ref is not None:
        safe_text(value.protocol_ref.version)
    if isinstance(value, CustomSuiteExperiment):
        if custom_suite_name(value.custom_suite.name) != value.custom_suite.name:
            raise ValueError("custom suite name must be normalized")


def check_instance(value: Instance, *, public: bool) -> None:
    safe_text(value.name, *(reference.entry_name for reference in value.catalog_refs))
    if not public:
        return
    catalog = public_catalog()
    expected = (value.instance_id, value.uncompressed_bytes)
    if not value.catalog_refs or not any(
        ref.entry_name == value.name for ref in value.catalog_refs
    ):
        raise ValueError(
            "public instances require a matching registered name and catalog reference"
        )
    for ref in value.catalog_refs:
        key = (ref.suite_id, ref.suite_version, ref.manifest_digest, ref.entry_name)
        if catalog.get(key) != expected:
            raise ValueError(
                "public instance does not match the registered suite, name, hash and size"
            )


def check_configuration(value: Configuration, *, public: bool) -> None:
    safe_text(value.solver.version, value.solver.build_id)
    solver = value.solver.name
    if public and solver not in PUBLIC_SOLVERS:
        raise ValueError("public packages currently accept HiGHS and SCIP configurations")
    parameters_safe(solver, value.native_overrides, public=public)


def check_environment(value: Environment) -> None:
    safe_text(
        value.os,
        value.architecture,
        value.kernel,
        value.cpu_model,
        value.virtualization,
        value.runner.name,
        value.runner.version,
        value.execution_engine.name,
        value.execution_engine.version,
        value.python_version,
    )


def check_run(value: Run, config: Configuration, *, public: bool) -> None:
    safe_text(value.actual.solver_version, value.actual.adapter_version)
    if value.result:
        safe_text(value.result.native_status)
    if public and value.actual.remote_solving == "remote":
        raise ValueError("remote solving is ineligible for the public profile")
    if value.actual.applied_parameters is not None:
        parameters_safe(config.solver.name, value.actual.applied_parameters, public=public)
