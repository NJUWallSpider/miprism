import math
import os
import re
import shlex
import tomllib
from pathlib import Path
from typing import Annotated, Literal

import tomli_w
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from miprism.common import MiprismError, atomic_write, file_lock
from miprism.protocol.models import MAX_TASKS, SAFE_INT
from miprism.protocol.policy import SENSITIVE_NAME, custom_suite_name

SolverName = Literal["highs", "scip"]
SolverValue = bool | int | float | str
SuiteName = Literal["smoke", "quick-v1", "miplib2017-v2"]
PositiveInt = Annotated[int, Field(gt=0)]
Seed = Annotated[int, Field(ge=0)]

DEFAULT_TIME = 60
DEFAULT_MEMORY = "4GiB"
DEFAULT_GAP = 0.0001


def user_config_dir() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "miprism"


def _read_settings(path: Path) -> dict:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as exc:
        raise MiprismError(f"Cannot read settings at {path}: {exc}") from exc


def _absolute_runs_dir(path: Path, *, relative_to: Path | None = None) -> Path:
    try:
        expanded = path.expanduser()
        resolved = (relative_to / expanded if relative_to is not None else expanded).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise MiprismError(f"Invalid runs directory {path}: {exc}") from exc
    if resolved.exists() and not resolved.is_dir():
        raise MiprismError(f"Runs directory is not a directory: {resolved}")
    return resolved


def resolve_runs_dir(override: Path | None = None) -> Path:
    if override is not None:
        return _absolute_runs_dir(override)
    settings_path = user_config_dir() / "settings.toml"
    value = _read_settings(settings_path).get("runs_dir")
    if value is None:
        return _absolute_runs_dir(miprism_home() / "runs")
    if not isinstance(value, str) or not value.strip():
        raise MiprismError(f"runs_dir must be a nonempty path in {settings_path}")
    return _absolute_runs_dir(Path(value), relative_to=settings_path.parent)


def miprism_home() -> Path:
    value = os.environ.get("MIPRISM_HOME")
    path = Path(value).expanduser() if value else Path.home() / ".miprism"
    if not path.is_absolute():
        raise MiprismError("MIPRISM_HOME must be an absolute directory")
    return path.resolve()


def save_default_runs_dir(path: Path) -> Path:
    resolved = _absolute_runs_dir(path)
    settings_path = user_config_dir() / "settings.toml"
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(settings_path.with_suffix(".lock")):
        settings = _read_settings(settings_path)
        settings["runs_dir"] = str(resolved)
        atomic_write(settings_path, tomli_w.dumps(settings))
    return resolved


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


def parse_bytes(value: str) -> int:
    match = re.fullmatch(r"\s*([1-9][0-9]*)\s*(B|KiB|MiB|GiB|TiB)?\s*", value, re.IGNORECASE)
    if not match:
        raise ValueError("memory must be a positive byte count or use KiB, MiB, GiB or TiB")
    units = {"b": 0, "kib": 1, "mib": 2, "gib": 3, "tib": 4}
    return int(match[1]) * 1024 ** units[(match[2] or "B").lower()]


def format_bytes(size: int) -> str:
    for unit, scale in (("TiB", 1024**4), ("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)):
        if size >= scale:
            return f"{size / scale:.2f} {unit}"
    return f"{size} B"


class InstanceConfig(Model):
    suite: SuiteName | None = None
    path: str | None = Field(default=None, min_length=1)
    suite_name: str | None = None

    @field_validator("suite_name")
    @classmethod
    def normalize_suite_name(cls, value: str | None) -> str | None:
        return custom_suite_name(value) if value is not None else None

    @model_validator(mode="after")
    def check_source(self) -> "InstanceConfig":
        if self.suite is None and self.path is None:
            raise ValueError("specify a built-in suite or a local instances path")
        if self.suite == "smoke" and self.path is not None:
            raise ValueError("smoke uses the five models included with miprism")
        if self.suite is not None and self.suite_name is not None:
            raise ValueError("suite_name is reserved for custom instances")
        return self


class BenchmarkConfig(Model):
    threads: tuple[PositiveInt, ...] = Field(default=(1,), min_length=1)
    seeds: tuple[Seed, ...] = Field(default=(0,), min_length=1)
    time_limit: PositiveInt = DEFAULT_TIME
    wall_limit: PositiveInt | None = None
    memory_limit: str = DEFAULT_MEMORY
    relative_gap: float = Field(default=DEFAULT_GAP, ge=0, le=1)
    repetitions: int = Field(default=1, ge=1, le=MAX_TASKS)

    @field_validator("threads", "seeds")
    @classmethod
    def unique_values(cls, values: tuple[int, ...]) -> tuple[int, ...]:
        if len(set(values)) != len(values):
            raise ValueError("values must be unique")
        return values

    @field_validator("memory_limit")
    @classmethod
    def valid_memory(cls, value: str) -> str:
        parse_bytes(value)
        return value

    @property
    def memory_bytes(self) -> int:
        return parse_bytes(self.memory_limit)

    @property
    def wall_seconds(self) -> int:
        return self.wall_limit if self.wall_limit is not None else self.time_limit + 30


class ExecutionConfig(Model):
    jobs: PositiveInt = 1
    container: bool = False
    cpu_policy: Literal["physical"] = "physical"
    numa_policy: Literal["local-preferred"] = "local-preferred"


class FeatureBudget(Model):
    time_limit_s: PositiveInt = 120
    memory_limit: str = "2GiB"

    @field_validator("memory_limit")
    @classmethod
    def valid_memory(cls, value: str) -> str:
        parse_bytes(value)
        return value

    @property
    def memory_bytes(self) -> int:
        return parse_bytes(self.memory_limit)


class ObservabilityConfig(Model):
    profile: Literal["standard-v1", "off"] = "standard-v1"
    features: Literal["model-features-v1"] = "model-features-v1"
    progress_min_interval_ms: Literal[1000] = 1000
    resource_interval_ms: Literal[1000] = 1000
    feature_budget: FeatureBudget = Field(default_factory=FeatureBudget)

    @property
    def enabled(self) -> bool:
        return self.profile == "standard-v1"


class SolverConfig(Model):
    name: SolverName
    parameters: dict[str, SolverValue] = Field(default_factory=dict)

    @field_validator("name", mode="before")
    @classmethod
    def supported_solver(cls, value):
        if value == "gurobi":
            raise ValueError("Gurobi experiments can be read, but new tasks require HiGHS or SCIP")
        return value

    @field_validator("parameters")
    @classmethod
    def valid_parameters(cls, values: dict[str, SolverValue]) -> dict[str, SolverValue]:
        for key, value in values.items():
            if not key.strip() or SENSITIVE_NAME.search(key):
                raise ValueError("empty and credential-related solver parameters are invalid")
            if (type(value) is int and abs(value) > SAFE_INT) or (
                isinstance(value, float) and not math.isfinite(value)
            ):
                raise ValueError("solver parameter is outside the supported numeric range")
        return values


class ExperimentConfig(Model):
    schema_version: Literal[2] = 2
    name: str = Field(default="benchmark", min_length=1, max_length=120)
    instances: InstanceConfig
    benchmark: BenchmarkConfig = Field(default_factory=BenchmarkConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    observability: ObservabilityConfig = Field(default_factory=ObservabilityConfig)
    solvers: tuple[SolverConfig, ...] = Field(min_length=1)

    @model_validator(mode="before")
    @classmethod
    def upgrade_config(cls, value):
        if isinstance(value, dict) and value.get("schema_version") == 1:
            return value | {"schema_version": 2}
        return value

    @field_validator("solvers")
    @classmethod
    def unique_solvers(cls, solvers: tuple[SolverConfig, ...]) -> tuple[SolverConfig, ...]:
        if len({solver.name for solver in solvers}) != len(solvers):
            raise ValueError("configure each solver once")
        return solvers

    def with_absolute_paths(self, base: Path) -> "ExperimentConfig":
        if self.instances.path is None:
            return self
        path = (base / Path(self.instances.path).expanduser()).resolve()
        return self.model_copy(
            update={"instances": self.instances.model_copy(update={"path": str(path)})}
        )

    def toml(self) -> str:
        return tomli_w.dumps(self.model_dump(mode="json", exclude_none=True))


def read_config(path: Path) -> ExperimentConfig:
    path = path.expanduser().resolve()
    try:
        with path.open("rb") as handle:
            config = ExperimentConfig.model_validate(tomllib.load(handle))
        return config.with_absolute_paths(path.parent)
    except (OSError, ValueError, ValidationError) as exc:
        raise MiprismError(f"{path}\n{exc}") from exc


def native_options(options: list[str]) -> dict[str, SolverValue]:
    values: dict[str, SolverValue] = {}
    for option in options:
        key, separator, value = option.partition("=")
        if not separator or not key or not value or key in values:
            raise MiprismError(f"Use --param KEY=VALUE once per parameter: {option!r}")
        try:
            parsed = tomllib.loads(f"value = {value}")["value"]
        except tomllib.TOMLDecodeError:
            parsed = value
        if type(parsed) not in (bool, int, float, str):
            raise MiprismError(f"Expected a scalar parameter: {option!r}")
        values[key] = parsed
    return values


def values_from_csv(value: str) -> tuple[str, ...]:
    items = tuple(item.strip() for item in value.split(","))
    if not all(items):
        raise MiprismError(f"Expected a comma-separated list of values: {value!r}")
    return items


def experiment_command(config: ExperimentConfig, runs_dir: Path) -> str:
    benchmark = config.benchmark
    arguments = ["miprism", "run"]
    source = config.instances
    if source.suite:
        arguments += ["--suite", source.suite]
    if source.path:
        arguments += ["--suite-path" if source.suite else "--instances", source.path]
    if source.suite_name:
        arguments += ["--suite-name", source.suite_name]
    arguments += [
        "--solver",
        ",".join(solver.name for solver in config.solvers),
        "--threads",
        ",".join(map(str, benchmark.threads)),
        "--seed",
        ",".join(map(str, benchmark.seeds)),
        "--repetitions",
        str(benchmark.repetitions),
        "--time-limit",
        str(benchmark.time_limit),
        "--wall-limit",
        str(benchmark.wall_seconds),
        "--memory-limit",
        benchmark.memory_limit,
        "--gap",
        str(benchmark.relative_gap),
        "--jobs",
        str(config.execution.jobs),
        "--name",
        config.name,
        "--runs-dir",
        str(runs_dir),
    ]
    if config.execution.container:
        arguments.append("--container")
    observation = config.observability
    if not observation.enabled:
        arguments += ["--observe", "off"]
    if observation.feature_budget != FeatureBudget():
        arguments += [
            "--feature-time-limit", str(observation.feature_budget.time_limit_s),
            "--feature-memory-limit", observation.feature_budget.memory_limit,
        ]
    return shlex.join(arguments)
