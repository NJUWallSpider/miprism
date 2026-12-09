"""User credentials and account-scoped publication history for the CLI."""

import hashlib
import http.client
import os
import sqlite3
import stat
import tempfile
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated

import typer

from miprism.common import MiprismError, json_text
from miprism.config import format_bytes, resolve_runs_dir
from miprism.experiments import experiment_path, experiments, pack_experiment
from miprism.protocol.bundle import BundleError
from miprism.protocol.canonical import canonical
from miprism.protocol.models import CustomSuiteExperiment, timestamp
from miprism.protocol.package import INDEX, Package, validate_exchange
from miprism.protocol.package_publish import PackageClient, check_budget, get_capabilities
from miprism.protocol.publish import Client, Consent, PublishError, Receipt, origin_for

DEFAULT_SERVER = "https://118.195.234.214"

app = typer.Typer(no_args_is_help=True, help="Check publication receipts.")
Server = Annotated[str | None, typer.Option("--server", help="Override the publication origin")]
Reference = Annotated[str | None, typer.Argument(help="Experiment ID, run directory or MBP package")]
Latest = Annotated[bool, typer.Option("--latest", help="Select the latest local experiment")]


@contextmanager
def publication_errors():
    try:
        yield
    except (BundleError, MiprismError, PublishError, http.client.HTTPException, OSError, sqlite3.Error) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from None


def user_directory(variable: str, fallback: str) -> Path:
    return Path(os.environ.get(variable, Path.home() / fallback)).expanduser() / "miprism"


def credentials_dir() -> Path:
    return user_directory("XDG_CONFIG_HOME", ".config") / "publication"


def origin(value: str | None) -> str:
    chosen = value or os.environ.get("MIPRISM_SERVER")
    current = credentials_dir() / "server"
    if not chosen and current.is_file():
        chosen = current.read_text().strip()
    try:
        return origin_for(chosen or DEFAULT_SERVER, loopback=allow_loopback())
    except ValueError as exc:
        raise PublishError("Invalid publication origin.") from exc


def allow_loopback() -> bool:
    return os.getenv("MIPRISM_ALLOW_LOOPBACK_HTTP") == "1"


def private_write(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(value + "\n")
            output.flush()
            os.fsync(output.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def token_path(server: str) -> Path:
    return credentials_dir() / (hashlib.sha256(server.encode()).hexdigest() + ".token")


def system_credentials(action, *args):
    try:
        import keyring
        from keyring.errors import KeyringError
    except ImportError:
        return None
    try:
        return action(keyring, *args)
    except KeyringError:
        return None


def saved_token(server: str) -> str | None:
    token = system_credentials(lambda keyring: keyring.get_password("miprism", server))
    if token:
        return token
    path = token_path(server)
    if path.exists():
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "r") as handle:
            info = os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.getuid():
                raise PublishError("Restrict the publication credential file to your account.")
            return handle.read(4097).strip()
    return None


def make_client(server: str | None) -> Client:
    server = origin(server)
    token = os.getenv("MIPRISM_PUBLISH_TOKEN") or saved_token(server)
    if not token:
        raise PublishError("Run miprism login or set MIPRISM_PUBLISH_TOKEN.")
    return Client(server, token, allow_loopback_http=allow_loopback())


def login(server: Server = None) -> None:
    """Connect a scoped token created on the website."""
    with publication_errors():
        server = origin(server)
        token = os.getenv("MIPRISM_PUBLISH_TOKEN")
        use_environment = bool(token)
        if not token:
            typer.echo(f"Create a publish token at {server}/account", err=True)
            token = typer.prompt("Publish token", hide_input=True)
        Client(server, token, allow_loopback_http=allow_loopback()).account()
        if not use_environment:
            def store(keyring):
                keyring.set_password("miprism", server, token)
                return True

            if system_credentials(store):
                token_path(server).unlink(missing_ok=True)
            else:
                private_write(token_path(server), token)
                typer.echo("System credential storage unavailable. Saved a mode 0600 token file.", err=True)
        private_write(credentials_dir() / "server", server)
        typer.echo(f"Authenticated with {server}")


def logout(server: Server = None) -> None:
    """Remove locally saved publication credentials."""
    with publication_errors():
        server = origin(server)
        system_credentials(lambda keyring: keyring.delete_password("miprism", server))
        token_path(server).unlink(missing_ok=True)
        typer.echo(f"Removed saved credentials for {server}")


@contextmanager
def history():
    path = user_directory("XDG_STATE_HOME", ".local/state") / "publications.sqlite3"
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    descriptor = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    os.close(descriptor)
    with closing(sqlite3.connect(path, timeout=10)) as connection, connection:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS publications (
                origin TEXT NOT NULL, account_id TEXT NOT NULL, bundle_id TEXT NOT NULL,
                experiment_id TEXT NOT NULL, consent_version TEXT, confirmed_at TEXT,
                checked_at TEXT NOT NULL, receipt BLOB,
                PRIMARY KEY (origin, account_id, bundle_id)
            )
        """)
        yield connection


def save_receipt(server, account, identity, experiment, consent=None, receipt=None) -> None:
    with history() as db:
        db.execute("""
            INSERT INTO publications VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (origin, account_id, bundle_id) DO UPDATE SET
                checked_at = excluded.checked_at,
                consent_version = COALESCE(publications.consent_version, excluded.consent_version),
                confirmed_at = COALESCE(publications.confirmed_at, excluded.confirmed_at),
                receipt = COALESCE(excluded.receipt, publications.receipt)
        """, (server, account, identity, experiment, consent.version if consent else None,
              consent.confirmed_at if consent else None, timestamp(),
              canonical(receipt) if receipt else None))


def select_experiment(reference: str | None, latest: bool, runs_dir: Path | None) -> Path:
    directory = resolve_runs_dir(runs_dir)
    if latest and reference is None:
        entries = experiments(directory)
        if not entries:
            raise MiprismError("No MBP experiments in the selected run repository.")
        return entries[0].path
    if not latest and reference:
        return experiment_path(directory, reference)
    raise MiprismError("Choose an experiment, a bundle path, or --latest.")


def bundle_argument(reference: str | None, latest: bool) -> Path | None:
    if reference and (reference.lower().endswith((".zip", ".miprism-package"))
                      or (Path(reference).expanduser() / INDEX).is_file()):
        if latest:
            raise MiprismError("Choose a bundle path or --latest.")
        return Path(reference).expanduser()
    return None


def show_receipt(receipt: Receipt, as_json: bool) -> None:
    if as_json:
        typer.echo(json_text(receipt.model_dump(mode="json")), nl=False)
        return
    typer.echo(f"{receipt.receipt_id} · {receipt.publication_state} · {receipt.bundle_id}")
    if receipt.experiment_url:
        typer.echo(receipt.experiment_url)


def publish(
    reference: Reference = None,
    latest: Latest = False,
    server: Server = None,
    runs_dir: Annotated[Path | None, typer.Option(help="Search a different run repository")] = None,
    accept_policy: Annotated[str | None, typer.Option(help="Confirm this exact policy version")] = None,
    public_features: Annotated[bool | None, typer.Option("--public-features/--withhold-features")] = None,
    public_telemetry: Annotated[bool | None, typer.Option("--public-telemetry/--withhold-telemetry")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Preview and publish a frozen public MBP snapshot."""
    with publication_errors():
        path = bundle_argument(reference, latest)
        experiment_path = None
        if path is None:
            experiment_path = select_experiment(reference, latest, runs_dir)
            path, _ = pack_experiment(experiment_path, public_features=public_features, public_telemetry=public_telemetry)
        elif public_features is not None or public_telemetry is not None:
            raise PublishError("Disclosure choices are already frozen in this package.")
        bundle = validate_exchange(path)
        snapshot = bundle.snapshot
        if bundle.manifest.profile != "public" or not snapshot.runs:
            raise PublishError("Publication requires a public bundle with a terminal attempt.")
        budget = None
        if isinstance(bundle, Package):
            typer.echo(
                f"MBP 1.2 public package · {path}\n"
                f"{format_bytes(bundle.index_bytes)} index · {bundle.blobs} blobs · {format_bytes(bundle.blob_bytes)}\n"
                f"L1 features {'included' if bundle.manifest.disclosure.features else 'withheld'} · "
                f"L2 telemetry {'included' if bundle.manifest.disclosure.telemetry else 'withheld'}\n"
                "The exchange contains L0 results. Model files, raw logs and full native statistics stay local.",
                err=True,
            )
            try:
                budget = get_capabilities(origin(server))
                if budget is not None:
                    check_budget(bundle, budget)
            except (PublishError, OSError, http.client.HTTPException) as exc:
                raise PublishError(f"{exc} Local package saved at {path}") from exc
            if budget is None:
                raise PublishError(f"The server does not support MBP 1.2. Local package saved at {path}")
        client = make_client(server)
        account = client.account()
        if isinstance(snapshot.experiment, CustomSuiteExperiment):
            typer.echo(f"Custom suite · {snapshot.experiment.custom_suite.name}", err=True)
        typer.echo(
            f"{bundle.bundle_id}\n"
            f"{len(snapshot.tasks)} planned · {len(snapshot.runs)} attempts · "
            f"{len(snapshot.environments)} environments\n"
            f"Terms {account.consent_version} · {account.terms_url}", err=True,
        )
        if accept_policy is not None and accept_policy != account.consent_version:
            raise PublishError(f"Review and confirm the current terms with --accept-policy {account.consent_version}.")
        if accept_policy is None:
            if not os.isatty(0):
                raise PublishError(f"Scripts must confirm the terms with --accept-policy {account.consent_version}.")
            if not typer.confirm("I have permission to publish and accept these terms", err=True):
                raise typer.Exit(130)
        consent = Consent(version=account.consent_version, confirmed_at=timestamp())

        def record(server_origin, frozen_bundle, authorization, receipt):
            save_receipt(server_origin, account.account_id, frozen_bundle.bundle_id,
                         frozen_bundle.snapshot.experiment.experiment_id, authorization, receipt)

        if isinstance(bundle, Package):
            result = PackageClient(client, account.account_id).deliver(path, bundle, consent, budget, record)
        else:
            result = client.deliver(path, consent, record)
        if experiment_path is not None:
            from miprism.storage import open_state

            with open_state(experiment_path) as state:
                state.save_publication(client.origin, bundle.bundle_id, consent, result)
        show_receipt(result, as_json)


@app.command()
def status(
    reference: Reference = None,
    latest: Latest = False,
    server: Server = None,
    runs_dir: Annotated[Path | None, typer.Option(help="Search a different run repository")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Refresh the receipt for a previously submitted snapshot."""
    with publication_errors():
        path = bundle_argument(reference, latest)
        client = make_client(server)
        account = client.account()
        if path is not None:
            bundle = validate_exchange(path)
            receipt = (PackageClient(client, account.account_id).lookup(bundle.bundle_id, bundle)
                       if isinstance(bundle, Package) else client.lookup(bundle))
        else:
            from miprism.storage import STORE_VERSION, open_state

            experiment_path = select_experiment(reference, latest, runs_dir)
            with open_state(experiment_path, writable=False) as state:
                version = state.version
            experiment = experiment_path.name
            with history() as db:
                row = db.execute("""
                    SELECT bundle_id FROM publications
                    WHERE origin = ? AND account_id = ? AND experiment_id = ?
                    ORDER BY checked_at DESC, bundle_id LIMIT 1
                """, (client.origin, account.account_id, experiment)).fetchone()
            if row is None:
                raise PublishError("No local submission for this account. Pass the original bundle path.")
            receipt = (PackageClient(client, account.account_id).lookup(row[0])
                       if version == STORE_VERSION else client.lookup_id(row[0]))
        if receipt is None:
            raise PublishError("No receipt for this bundle and account.")
        save_receipt(client.origin, account.account_id, receipt.bundle_id, receipt.experiment_id,
                     receipt=receipt)
        show_receipt(receipt, as_json)
