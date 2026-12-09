import os
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from miprism.common import MiprismError, file_lock
from miprism.protocol import policy
from miprism.protocol.bundle import BundleError, validate_bundle, write_bundle
from miprism.protocol.canonical import canonical, digest
from miprism.protocol.models import PAYLOADS, Profile
from miprism.storage import directory_sync, experiment_id, open_state


@dataclass(frozen=True)
class ExperimentEntry:
    experiment_id: str
    name: str
    created_at: str
    path: Path
    tasks: dict[str, int]
    publication: str


def folders(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(
        path
        for path in root.iterdir()
        if experiment_id(path.name) and not path.is_symlink() and (path / "state.sqlite").is_file()
    )


def experiments(root: Path) -> list[ExperimentEntry]:
    result = []
    for path in folders(root):
        try:
            with open_state(path, writable=False) as state:
                state.connection.execute("BEGIN")
                name, experiment = state.experiment()
                if experiment.experiment_id == path.name:
                    result.append(
                        ExperimentEntry(
                            experiment.experiment_id,
                            name,
                            experiment.created_at,
                            path,
                            state.counts(),
                            state.receipt_status(),
                        )
                    )
        except (MiprismError, sqlite3.Error, ValueError, TypeError):
            # UUID directories can coexist with other stores in a user-selected root.
            continue
    return sorted(result, key=lambda row: (row.created_at, row.experiment_id), reverse=True)


def explicit_path(reference: str) -> Path | None:
    path = Path(reference).expanduser()
    if path.is_absolute() or "/" in reference or reference in {".", ".."} or path.is_dir():
        return path.resolve()
    return None


def experiment_path(root: Path, reference: str) -> Path:
    explicit = explicit_path(reference)
    if explicit is not None:
        return explicit
    matches = [path for path in folders(root) if path.name.startswith(reference)]
    if len(matches) > 1:
        raise MiprismError(
            f"Ambiguous experiment prefix {reference!r}; use a longer ID or a directory path."
        )
    if not matches:
        raise MiprismError(f"No experiment matches {reference!r} in {root}")
    return matches[0]


def reuse(path: Path, identity: str) -> bool:
    if not path.exists() and not path.is_symlink():
        return False
    try:
        if validate_bundle(path).bundle_id == identity:
            return True
    except BundleError:
        pass
    raise MiprismError(f"Output already exists at {path}; choose a new --output path.")


def pack_experiment(
    path: Path,
    *,
    profile: Profile = "public",
    output: Path | None = None,
    public_label: str | None = None,
) -> tuple[Path, str]:
    path = path.expanduser().resolve()
    if profile != "public" and public_label is not None:
        raise MiprismError("--public-label requires --profile public")
    # Check the format before creating the lock file, including for archived runs.
    with open_state(path, writable=False):
        pass
    with file_lock(path / ".run.lock", blocking=False), open_state(path) as state:
        db = state.connection
        db.execute("BEGIN")
        if state.unfinalized():
            raise MiprismError(
                "Experiment has unfinished attempts. Resume it to recover the journal before packing."
            )
        frozen = None
        if profile == "public":
            frozen = db.execute(
                "SELECT policy_version, label, plan_digest FROM public_projection"
            ).fetchone()
            if frozen:
                version, label, _ = frozen
                if version != policy.POLICY_VERSION:
                    raise MiprismError(
                        "This experiment requires a different public projection policy version."
                    )
                if public_label is not None and public_label != label:
                    raise MiprismError("The experiment already has a frozen public label.")
                public_label = label
        snapshot = state.snapshot(label=public_label)
        parent = path / "bundles" if output is None else output.expanduser().absolute().parent
        parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=parent, prefix=".miprism-bundle-", delete=False
        ) as handle:
            temporary = Path(handle.name)
        try:
            identity = write_bundle(temporary, snapshot, profile)
            bundle = validate_bundle(temporary)
            target = parent / (f"{identity}.miprism.zip" if output is None else output.name)
            present = reuse(target, identity)
            if not present:
                with temporary.open("rb") as handle:
                    os.fsync(handle.fileno())
            if profile == "public":
                plan_digest = digest(
                    canonical({key: bundle.manifest.files[key].sha256 for key in PAYLOADS[:4]})
                )
                if frozen and frozen[2] != plan_digest:
                    raise MiprismError(
                        "This snapshot differs from the experiment's frozen public plan."
                    )
                if frozen is None:
                    db.execute(
                        "INSERT INTO public_projection VALUES (1, ?, ?, ?)",
                        (
                            policy.POLICY_VERSION,
                            public_label,
                            plan_digest,
                        ),
                    )
            # Persist the validated public projection before exposing a package to another process.
            db.commit()
            if not present:
                try:
                    os.link(temporary, target)
                except FileExistsError:
                    reuse(target, identity)
                directory_sync(parent)
        finally:
            temporary.unlink(missing_ok=True)
    return target, identity
