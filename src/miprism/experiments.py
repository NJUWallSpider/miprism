import os
import shutil
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from miprism.common import MiprismError, file_lock
from miprism.protocol import policy
from miprism.protocol.bundle import BundleError, validate_bundle, write_bundle
from miprism.protocol.canonical import canonical, digest
from miprism.protocol.chunks import chunk_name
from miprism.protocol.models import PAYLOADS, Profile
from miprism.protocol.observability import Observation, WithheldFeature
from miprism.protocol.package import (
    INDEX,
    Disclosure,
    read_directory,
    validate_exchange,
    write_index,
    write_wrapper,
)
from miprism.storage import STORE_VERSION, State, directory_sync, experiment_id, open_state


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
        if validate_exchange(path).bundle_id == identity:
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
    archive: bool = False,
    public_features: bool | None = None,
    public_telemetry: bool | None = None,
) -> tuple[Path, str]:
    path = path.expanduser().resolve()
    if profile != "public" and public_label is not None:
        raise MiprismError("--public-label requires --profile public")
    if profile != "public" and (public_features is not None or public_telemetry is not None):
        raise MiprismError("Disclosure options require --profile public")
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
        if state.version == STORE_VERSION:
            return pack_observations(
                state, profile, output, public_label, archive, public_features, public_telemetry,
            )
        if archive or public_features is not None or public_telemetry is not None:
            raise MiprismError("The archive and disclosure options apply to MBP 1.2 experiments")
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


def pack_observations(state: State, profile, output, label, archive, features, telemetry):
    db = state.connection
    locked = None
    if profile == "public":
        locked = db.execute("SELECT policy_version, label, plan_digest FROM public_projection").fetchone()
        consent = db.execute("SELECT features, telemetry FROM public_observability").fetchone()
        if locked:
            version, existing_label, _ = locked
            if version != policy.POLICY_VERSION or consent is None:
                raise MiprismError("Public projection uses a different exchange policy")
            if label is not None and label != existing_label:
                raise MiprismError("The experiment already has a frozen public label.")
            label = existing_label
            if ((features is not None and features != bool(consent[0])) or
                    (telemetry is not None and telemetry != bool(consent[1]))):
                raise MiprismError("The experiment already has frozen public disclosure choices")
            features, telemetry = map(bool, consent)
    snapshot = state.snapshot(label=label)
    default = profile == "private" or all(row.catalog_refs for row in snapshot.instances)
    disclosure = Disclosure(features=default if features is None else features,
                            telemetry=default if telemetry is None else telemetry)
    plan = state.observation_plan()
    profiles = tuple(
        row if disclosure.features else WithheldFeature(instance_id=row.instance_id)
        for row in state.feature_profiles()
    )

    def observation(run_id):
        stored = state.observation(run_id)
        if stored.profile == "off" or disclosure.telemetry:
            return stored
        return Observation(run_id=run_id, profile=stored.profile, coverage="withheld", coverage_reason="withheld")

    observations = tuple(observation(row.run_id) for row in snapshot.runs)
    folder = state.path
    parent = folder / "bundles" if output is None else output.expanduser().absolute().parent
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with tempfile.TemporaryDirectory(prefix=".miprism-package-", dir=parent) as temporary:
        work = Path(temporary)
        stage = work / "package"
        blobs = stage / "blobs"
        blobs.mkdir(parents=True, mode=0o700)
        identity = write_index(stage / INDEX, snapshot, profile, plan, profiles, observations, disclosure)
        for obs in observations:
            for stream in obs.streams:
                for chunk in stream.chunks:
                    name = chunk_name(chunk.sha256)
                    source = folder / "observations" / obs.run_id / "blobs" / name
                    if not (blobs / name).exists():
                        # Transfer to a new inode so external access to bundles cannot
                        # mutate the authoritative experiment data through a hard link.
                        shutil.copyfile(source, blobs / name, follow_symlinks=False)
        package = read_directory(stage)
        suffix = ".miprism-package.zip" if archive else ".miprism-package"
        target = parent / (f"{folder.name}-{identity[7:]}{suffix}" if output is None else output.name)
        if target.exists() and ((archive and not target.is_file()) or (not archive and not target.is_dir())):
            raise MiprismError(f"Output already exists with a different package format at {target}.")
        present = reuse(target, identity)
        if locked and locked[2] != package.manifest.plan_digest:
            raise MiprismError("This snapshot differs from the experiment's frozen public plan.")
        if not present:
            for file in [stage / INDEX, *blobs.iterdir()]:
                with file.open("rb") as handle:
                    os.fsync(handle.fileno())
            directory_sync(blobs)
            directory_sync(stage)
            if archive:
                wrapper = work / "archive.zip"
                write_wrapper(stage, wrapper)
                if validate_exchange(wrapper).bundle_id != identity:
                    raise MiprismError("Portable archive differs from its validated package")
                with wrapper.open("rb") as handle:
                    os.fsync(handle.fileno())
        if profile == "public" and locked is None:
            db.execute("INSERT INTO public_projection VALUES (1, ?, ?, ?)",
                       (policy.POLICY_VERSION, label, package.manifest.plan_digest))
            db.execute("INSERT INTO public_observability VALUES (1, ?, ?)",
                       (disclosure.features, disclosure.telemetry))
        db.commit()
        if not present:
            try:
                if archive:
                    os.link(wrapper, target)
                else:
                    stage.rename(target)
            except FileExistsError:
                reuse(target, identity)
            directory_sync(parent)
    return target, identity
