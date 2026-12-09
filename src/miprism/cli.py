import os
import shlex
import shutil
import signal
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, cast

import typer
from pydantic import ValidationError

from miprism import __version__, publication
from miprism.common import Cancelled, MiprismError, json_text
from miprism.config import (
    BenchmarkConfig,
    ExecutionConfig,
    ExperimentConfig,
    InstanceConfig,
    SolverConfig,
    SuiteName,
    format_bytes,
    native_options,
    read_config,
    resolve_runs_dir,
    save_default_runs_dir,
    values_from_csv,
)
from miprism.delegation import SYSTEMCTL, systemd_setup_command, user_manager_needs_refresh
from miprism.engine import Engine
from miprism.experiments import experiment_path, experiments, explicit_path, pack_experiment
from miprism.hardware import Hardware, get_hardware
from miprism.planner import Plan, available_solvers, create_plan
from miprism.protocol.bundle import BundleError, validate_bundle
from miprism.protocol.models import Profile
from miprism.scheduler import Progress, RunOutcome, run_new
from miprism.scheduler import resume as resume_experiment
from miprism.storage import View, export_results, open_state, solver_counts
from miprism.suites import (
    SUITES,
    download,
    download_offer,
    manifest_for,
    register,
    registered_path,
    resolve,
)

app = typer.Typer(
    help="Reproducible MILP benchmarking on Linux.",
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
)
app.command()(publication.login)
app.command()(publication.logout)
app.command()(publication.publish)
app.add_typer(publication.app, name="publication")


@app.callback(invoke_without_command=True)
def cli(version: Annotated[bool, typer.Option("--version", is_eager=True)] = False) -> None:
    if version:
        typer.echo(__version__)
        raise typer.Exit()


@contextmanager
def errors() -> Iterator[None]:
    try:
        yield
    except (KeyboardInterrupt, Cancelled):
        typer.echo("Cancelled.", err=True)
        raise typer.Exit(130) from None
    except (MiprismError, ValidationError, OSError, sqlite3.Error) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None


@contextmanager
def stop_signals() -> Iterator[threading.Event]:
    stop = threading.Event()

    def request_stop(signum, frame) -> None:
        stop.set()

    signals = (signal.SIGINT, signal.SIGTERM)
    previous = {sig: signal.signal(sig, request_stop) for sig in signals}
    try:
        yield stop
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def use_tui(no_tui: bool) -> bool:
    return (
        not no_tui
        and sys.stdin.isatty()
        and sys.stdout.isatty()
        and os.environ.get("TERM") not in {None, "", "dumb"}
    )


def progress_text(progress: Progress) -> str:
    counts = progress.counts
    return (
        f"{progress.done}/{progress.total} · {counts['running']} running · "
        f"{counts['failed']} failed · {counts['interrupted']} interrupted"
    )


class TextProgress:
    def __init__(self) -> None:
        self.previous = ""
        self.last_time = 0.0

    def __call__(self, progress: Progress) -> None:
        text = progress_text(progress)
        now = time.monotonic()
        if text != self.previous and (now - self.last_time >= 2 or progress.done == progress.total):
            typer.echo(text, err=True)
            self.previous = text
            self.last_time = now


def finish(outcome: RunOutcome) -> None:
    if outcome.stopped:
        message = "Execution resources changed." if outcome.resource_changed else "Stopped."
        typer.echo(f"{message} The experiment can be resumed.", err=True)
    typer.echo(str(outcome.path))
    if outcome.code:
        raise typer.Exit(outcome.code)


def doctor_measurement(hardware: Hardware, *, container: bool) -> dict:
    engine = Engine()
    verify = "miprism doctor" + (" --container" if container else "")
    try:
        return engine.verify(hardware, container=container, check_wall=True)
    except MiprismError as exc:
        if engine.root is not None:
            raise
        command = systemd_setup_command()
        if command is not None:
            admin = (
                "Give this command to your administrator to configure delegation for your account.\n\n"
                f"{shlex.join(command)}\n\nThen run as your regular account: {verify}"
            )
            if shutil.which("sudo") is None or not (sys.stdin.isatty() and sys.stderr.isatty()):
                raise MiprismError(f"{exc}\n\n{admin}") from exc
            typer.echo(str(exc), err=True)
            if not typer.confirm(
                "Do you have sudo access to configure delegation?", default=False, err=True
            ):
                raise MiprismError(admin) from exc
            typer.echo("Applying this account's systemd delegation via sudo.", err=True)
            if subprocess.run(command, check=False).returncode:
                raise MiprismError(f"sudo did not complete the setup.\n{admin}") from exc
        elif not user_manager_needs_refresh():
            raise

    typer.echo("Refreshing this account's systemd user manager.", err=True)
    try:
        refreshed = subprocess.run([SYSTEMCTL, "--user", "daemon-reexec"], check=False, timeout=20)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise MiprismError(f"Could not refresh the user manager. Run: {verify}\n{exc}") from exc
    if refreshed.returncode:
        raise MiprismError(
            f"Could not refresh the user manager. Run from your login shell: {verify}"
        )
    try:
        return Engine().verify(get_hardware(), container=container, check_wall=True)
    except MiprismError as exc:
        raise MiprismError(
            f"BenchExec verification after refreshing the user manager failed.\n{exc}\n"
            f"After the systemd delegation is active, run: {verify}"
        ) from exc


@app.command()
def doctor(
    container: Annotated[bool, typer.Option("--container")] = False,
) -> None:
    """Check Linux hardware, solver availability and real BenchExec enforcement."""
    with errors():
        hardware = get_hardware()
        typer.echo(
            f"{hardware.model} · {len(hardware.physical)} physical CPUs · "
            f"{format_bytes(hardware.memory_budget)} available memory"
        )
        for info in available_solvers():
            typer.echo(
                f"{info.name:8} {info.version or 'unavailable'} {info.detail or ''}".rstrip()
            )
        measurement = doctor_measurement(hardware, container=container)
        typer.echo(
            f"BenchExec self-test passed (CPU affinity, wall limit and memory). "
            f"Peak memory {format_bytes(measurement['peak_memory_bytes'])}."
        )


@app.command()
def solvers() -> None:
    """List installed solvers and usable licenses."""
    for info in available_solvers():
        version = f" {info.version}" if info.version else ""
        capability = " · concurrent" if info.name == "scip" and info.concurrent else ""
        detail = f" · {info.detail}" if info.detail else ""
        status = "available" if info.available else "unavailable"
        typer.echo(f"{info.name:8} {status}{version}{capability}{detail}")


@app.command("suites")
def list_suites() -> None:
    """List the packaged benchmark catalogs."""
    with errors():
        for suite in SUITES:
            manifest = manifest_for(suite)
            local = registered_path(manifest) if suite != "smoke" else None
            location = (
                "bundled"
                if suite == "smoke"
                else f"registered at {local}"
                if local
                else "no registered path"
            )
            typer.echo(f"{suite:16} {len(manifest.instances):3} cases · {location}")


@app.command()
def fetch(
    suite: Annotated[str, typer.Argument(help="Built-in suite ID")],
    suite_path: Annotated[
        Path | None, typer.Option(help="Existing dataset directory or ZIP")
    ] = None,
    no_local: Annotated[
        bool, typer.Option("--no-local", help="No usable local dataset is available")
    ] = False,
    download_to: Annotated[
        Path | None, typer.Option(help="Explicit parent directory for the suite")
    ] = None,
    preview: Annotated[
        bool, typer.Option("--preview", help="Print a download preview without downloading")
    ] = False,
    confirm: Annotated[str | None, typer.Option(help="Confirmation code from --preview")] = None,
    no_tui: Annotated[bool, typer.Option("--no-tui")] = False,
    recheck: Annotated[
        bool, typer.Option("--recheck", help="Read and verify the model bytes again")
    ] = False,
) -> None:
    """Verify a local suite first, or download a suite after explicit confirmation."""
    with errors():
        if suite not in SUITES:
            raise MiprismError(f"Unknown suite {suite!r}. Use 'miprism suites'.")
        manifest = manifest_for(cast(SuiteName, suite))
        scripted = no_local or download_to is not None or preview or confirm is not None
        if scripted:
            if (
                suite_path is not None
                or not no_local
                or download_to is None
                or preview == (confirm is not None)
            ):
                raise MiprismError(
                    "已有本地算例路径？Use --suite-path PATH if available. "
                    "To download, pass --no-local --download-to ROOT with --preview "
                    "or with --confirm CODE from the preview."
                )
            offer = download_offer(manifest, download_to)
            if preview:
                typer.echo(json_text(offer.details() | {"confirm": offer.code}), nl=False)
                return
            typer.echo(offer.description(), err=True)
            verified = download(offer, confirm or "")
        elif suite_path is not None or suite == "smoke":
            verified = resolve(
                InstanceConfig(suite=suite, path=str(suite_path) if suite_path else None),
                recheck=recheck,
            )
        elif use_tui(no_tui):
            from miprism.ui import FetchApp

            verified = FetchApp(manifest, recheck=recheck).run()
            if verified is None:
                raise typer.Exit(130)
        else:
            verified = resolve(InstanceConfig(suite=suite), recheck=recheck)
        register(verified)
        typer.echo(f"Verified {len(verified.instances)} cases at {verified.source}")


@app.command("plan")
def preview_experiment(experiment: Annotated[Path, typer.Argument(help="Experiment TOML")]) -> None:
    """Validate configuration, dataset, solver parameters and resource budget."""
    with errors():
        hardware = get_hardware()
        plan, _ = create_plan(read_config(experiment), hardware)
        result = {
            "name": plan.config.name,
            "instances": len(plan.instances),
            "tasks": len(plan.tasks),
            "jobs_requested": plan.config.execution.jobs,
            "jobs_with_largest_thread_count": plan.concurrency(hardware),
            "memory_per_task_bytes": plan.config.benchmark.memory_bytes,
            "solver_time_limit_s": plan.config.benchmark.time_limit,
            "wall_limit_s": plan.config.benchmark.wall_seconds,
            "solvers": {name: solver.version for name, solver in plan.solvers.items()},
        }
        typer.echo(json_text(result), nl=False)


@app.command()
def run(
    experiment: Annotated[Path | None, typer.Argument(help="Experiment TOML")] = None,
    suite: Annotated[str | None, typer.Option(help="Built-in suite ID")] = None,
    suite_path: Annotated[Path | None, typer.Option(help="Local directory or official ZIP")] = None,
    instances: Annotated[
        Path | None, typer.Option(help="Custom .mps/.mps.gz file or directory")
    ] = None,
    suite_name: Annotated[str | None, typer.Option(help="Name of the custom instance group")] = None,
    solver: Annotated[str | None, typer.Option(help="Comma-separated solver names")] = None,
    threads: Annotated[str | None, typer.Option(help="Comma-separated thread counts")] = None,
    seed: Annotated[str | None, typer.Option(help="Comma-separated random seeds")] = None,
    repetitions: Annotated[int | None, typer.Option(help="Independent repeats per plan combination")] = None,
    time_limit: Annotated[int | None, typer.Option(help="Solver time limit in seconds")] = None,
    wall_limit: Annotated[
        int | None, typer.Option(help="BenchExec wall time limit in seconds")
    ] = None,
    memory_limit: Annotated[str | None, typer.Option(help="Memory per task, e.g. 4GiB")] = None,
    gap: Annotated[float | None, typer.Option(help="Relative MIP gap fraction")] = None,
    jobs: Annotated[int | None, typer.Option(help="Maximum concurrent tasks")] = None,
    param: Annotated[
        list[str] | None, typer.Option(help="Native KEY=VALUE for a single solver")
    ] = None,
    container: Annotated[bool | None, typer.Option("--container/--no-container")] = None,
    name: Annotated[str | None, typer.Option(help="Experiment name")] = None,
    runs_dir: Annotated[
        Path | None, typer.Option(help="Result directory for this run only")
    ] = None,
    set_default_runs_dir: Annotated[
        Path | None, typer.Option(help="Save a default result directory and exit")
    ] = None,
    no_tui: Annotated[bool, typer.Option("--no-tui")] = False,
) -> None:
    """Start a benchmark with a TUI, a TOML file or explicit flags."""
    settings = (
        suite,
        suite_path,
        instances,
        suite_name,
        solver,
        threads,
        seed,
        repetitions,
        time_limit,
        wall_limit,
        memory_limit,
        gap,
        jobs,
        param or None,
        container,
        name,
    )
    with errors():
        if set_default_runs_dir is not None:
            if any(value is not None for value in (experiment, runs_dir, *settings)):
                raise MiprismError("Use --set-default-runs-dir without experiment arguments.")
            destination = save_default_runs_dir(set_default_runs_dir)
            typer.echo(f"Default runs directory saved: {destination}")
            return
        runs_dir = resolve_runs_dir(runs_dir)
        tui = use_tui(no_tui)
        hardware = get_hardware()
        if experiment is not None:
            if any(value is not None for value in settings):
                raise MiprismError("Choose an experiment TOML or pass configuration flags.")
            config = read_config(experiment)
        elif suite is None and instances is None:
            if tui and all(value is None for value in settings):
                from miprism.ui import ConfigureApp

                outcome = ConfigureApp(hardware, runs_dir).run_workflow()
                if outcome is None:
                    raise typer.Exit(130)
                finish(outcome)
                return
            raise MiprismError("Specify a TOML file, --suite SUITE or --instances PATH.")
        else:
            if instances is not None and (suite is not None or suite_path is not None):
                raise MiprismError(
                    "Use --instances for custom models, or --suite with --suite-path."
                )
            if instances is not None and suite_name is None and tui:
                suite_name = typer.prompt("Custom suite name")
            names = values_from_csv(solver if solver is not None else "highs")
            if param and len(names) != 1:
                raise MiprismError(
                    "With multiple solvers, set native parameters in an experiment TOML."
                )
            parameters = native_options(param or [])
            source = suite_path if suite else instances
            benchmark_options = {
                "threads": values_from_csv(threads) if threads else None,
                "seeds": values_from_csv(seed) if seed else None,
                "repetitions": repetitions,
                "time_limit": time_limit,
                "wall_limit": wall_limit,
                "memory_limit": memory_limit,
                "relative_gap": gap,
            }
            config = ExperimentConfig(
                name=name or suite or suite_name or "custom",
                instances=InstanceConfig(
                    suite=suite, path=str(source) if source is not None else None,
                    suite_name=suite_name,
                ),
                benchmark=BenchmarkConfig(
                    **{key: value for key, value in benchmark_options.items() if value is not None}
                ),
                execution=ExecutionConfig(
                    jobs=1 if jobs is None else jobs, container=bool(container)
                ),
                solvers=tuple(SolverConfig(name=key, parameters=parameters) for key in names),
            ).with_absolute_paths(Path.cwd())
        with stop_signals() as preparation_stop:
            planned, resolved = create_plan(config, hardware, cancelled=preparation_stop.is_set)
            if preparation_stop.is_set():
                raise Cancelled("Run cancelled")
        register(resolved)
        start_runtime(tui, planned, hardware, runs_dir)


def start_runtime(tui: bool, plan: Plan, hardware, runs_dir: Path) -> None:
    if tui:
        from miprism.ui import RuntimeApp

        outcome = RuntimeApp(
            lambda stop, update: run_new(plan, hardware, runs_dir, stop, update)
        ).run_workflow()
        if outcome is None:
            raise typer.Exit(130)
    else:
        with stop_signals() as stop:
            outcome = run_new(plan, hardware, runs_dir, stop, TextProgress())
    finish(outcome)


@app.command()
def status(
    experiment: Annotated[str, typer.Argument(help="Experiment ID, short prefix or directory")],
    runs_dir: Annotated[Path | None, typer.Option(help="Search a different run repository")] = None,
) -> None:
    """Read the committed experiment state."""
    with errors(), open_state(locate_experiment(experiment, runs_dir), writable=False) as state:
        state.connection.execute("BEGIN")
        name, identity = state.experiment()
        typer.echo(json_text({
            "experiment_id": identity.experiment_id, "name": name, "created_at": identity.created_at,
            "tasks": state.counts(), "solver_results": solver_counts(state.records()),
        }), nl=False)


@app.command()
def resume(
    experiment: Annotated[str, typer.Argument(help="Experiment ID, short prefix or directory")],
    retry_failed: Annotated[bool, typer.Option("--retry-failed")] = False,
    no_tui: Annotated[bool, typer.Option("--no-tui")] = False,
    runs_dir: Annotated[Path | None, typer.Option(help="Search a different run repository")] = None,
) -> None:
    """Resume unfinished tasks and optionally retry failed tasks."""
    with errors():
        directory = locate_experiment(experiment, runs_dir)
        with open_state(directory, writable=False):
            pass
        hardware = get_hardware()

        def action(stop, update):
            return resume_experiment(directory, hardware, stop, update, retry_failed=retry_failed)

        if use_tui(no_tui):
            from miprism.ui import RuntimeApp

            outcome = RuntimeApp(action).run_workflow()
            if outcome is None:
                raise typer.Exit(130)
        else:
            with stop_signals() as stop:
                outcome = action(stop, TextProgress())
        finish(outcome)


@app.command("export")
def export(
    experiment: Annotated[str, typer.Argument(help="Experiment ID, short prefix or directory")],
    format: Annotated[str, typer.Option("--format", help="csv or jsonl")] = "csv",
    all_attempts: Annotated[bool, typer.Option("--all-attempts")] = False,
    view: Annotated[str, typer.Option(help="latest, primary or all attempts")] = "latest",
    runs_dir: Annotated[Path | None, typer.Option(help="Search a different run repository")] = None,
) -> None:
    """Export committed results from SQLite."""
    with errors():
        if format not in {"csv", "jsonl"}:
            raise MiprismError("--format must be csv or jsonl")
        if view not in {"latest", "primary", "all"} or (all_attempts and view == "primary"):
            raise MiprismError("Choose a view of latest, primary or all; --all-attempts conflicts with primary.")
        target, count = export_results(
            locate_experiment(experiment, runs_dir), format, all_attempts=all_attempts, view=cast(View, view)
        )
        typer.echo(f"{target} · {count} records")


def locate_experiment(reference: str, root: Path | None) -> Path:
    path = explicit_path(reference)
    return path if path is not None else experiment_path(resolve_runs_dir(root), reference)


@app.command()
def runs(
    as_json: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON")] = False,
    no_tui: Annotated[bool, typer.Option("--no-tui")] = False,
    runs_dir: Annotated[Path | None, typer.Option(help="Search a different run repository")] = None,
) -> None:
    """List experiments in the local run repository."""
    with errors():
        root = resolve_runs_dir(runs_dir)
        entries = experiments(root)
        if as_json:
            typer.echo(json_text([
                {"experiment_id": row.experiment_id, "name": row.name, "created_at": row.created_at,
                 "path": str(row.path), "tasks": row.tasks, "publication": row.publication}
                for row in entries
            ]), nl=False)
        elif entries and use_tui(no_tui):
            from miprism.ui import ExperimentsApp

            ExperimentsApp(entries).run()
        elif entries:
            for row in entries:
                done = row.tasks["completed"] + row.tasks["failed"]
                typer.echo(f"{row.experiment_id}  {done}/{sum(row.tasks.values())}  {row.publication}  {row.name}")
        else:
            typer.echo(f"No MBP experiments in {root}")


@app.command()
def pack(
    experiment: Annotated[str | None, typer.Argument(help="Experiment ID, short prefix or directory")] = None,
    latest: Annotated[bool, typer.Option("--latest", help="Select the most recently created experiment")] = False,
    profile: Annotated[str, typer.Option(help="public or private")] = "public",
    output: Annotated[Path | None, typer.Option(help="Output ZIP path")] = None,
    public_label: Annotated[str | None, typer.Option(help="Explicit label to include in the public plan")] = None,
    no_tui: Annotated[bool, typer.Option("--no-tui")] = False,
    runs_dir: Annotated[Path | None, typer.Option(help="Search a different run repository")] = None,
) -> None:
    """Create a cumulative MBP snapshot offline."""
    with errors():
        if experiment is not None and latest:
            raise MiprismError("Choose an experiment or --latest.")
        if profile not in {"public", "private"}:
            raise MiprismError("--profile must be public or private")
        if experiment is not None:
            folder = locate_experiment(experiment, runs_dir)
        elif latest or use_tui(no_tui):
            entries = experiments(resolve_runs_dir(runs_dir))
            if not entries:
                raise MiprismError("There are no MBP experiments in the selected run repository.")
            if latest:
                folder = entries[0].path
            else:
                from miprism.ui import ExperimentsApp

                folder = ExperimentsApp(entries, select=True).run()
                if folder is None:
                    raise Cancelled("Selection cancelled")
        else:
            raise MiprismError("Specify an experiment ID, directory or --latest.")
        try:
            target, identity = pack_experiment(
                folder, profile=cast(Profile, profile), output=output, public_label=public_label,
            )
        except BundleError as exc:
            raise MiprismError(str(exc)) from None
        typer.echo(f"{target}\n{identity}")


def load_bundle(file: Path, as_json: bool):
    try:
        return validate_bundle(file.expanduser())
    except BundleError as exc:
        if as_json:
            typer.echo(json_text({"valid": False, "errors": [exc.detail]}), nl=False)
        else:
            typer.echo(str(exc), err=True)
        raise typer.Exit(1) from None


@app.command()
def inspect(
    file: Annotated[Path, typer.Argument(help="MBP bundle ZIP")],
    as_json: Annotated[bool, typer.Option("--json", help="Print machine-readable JSON")] = False,
) -> None:
    """Inspect a validated bundle and its coverage offline."""
    bundle = load_bundle(file, as_json)
    summary = bundle.summary()
    if as_json:
        typer.echo(json_text(summary), nl=False)
        return
    experiment = bundle.snapshot.experiment
    typer.echo(f"{bundle.bundle_id} · MBP {bundle.manifest.protocol_version} · {bundle.manifest.profile}")
    typer.echo(f"{experiment.label or experiment.experiment_id} · {experiment.producer.name} {experiment.producer.version}")
    typer.echo(
        f"{summary['attempted_tasks']}/{summary['planned_tasks']} tasks attempted · "
        f"{summary['attempts']} attempts · {summary['environments']} environments"
    )
    for key, label in (("outcomes", "All attempts"), ("primary_outcomes", "First attempts"), ("latest_outcomes", "Latest attempts")):
        counts = ", ".join(f"{outcome} {count}" for outcome, count in sorted(summary[key].items()))
        typer.echo(f"{label} · {counts or 'none'}")


@app.command()
def validate(
    file: Annotated[Path, typer.Argument(help="MBP bundle ZIP")],
    as_json: Annotated[bool, typer.Option("--json", help="Print machine-readable results and errors")] = False,
) -> None:
    """Validate MBP encoding, policy and references offline."""
    bundle = load_bundle(file, as_json)
    if as_json:
        typer.echo(json_text({"valid": True, "bundle_id": bundle.bundle_id, "profile": bundle.manifest.profile}), nl=False)
    else:
        typer.echo(f"Valid MBP {bundle.manifest.protocol_version} {bundle.manifest.profile} bundle · {bundle.bundle_id}")
