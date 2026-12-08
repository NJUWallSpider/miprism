import gzip
import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import threading
import zipfile
import zlib
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, BinaryIO
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import urlopen

from pydantic import Field, field_validator

from miprism.common import Cancelled, MiprismError, atomic_write, file_lock, json_text
from miprism.config import InstanceConfig, Model, PositiveInt, SuiteName, format_bytes
from miprism.verification import (
    Fingerprint,
    FingerprintKey,
    file_stamp,
    load_fingerprints,
    remember_fingerprints,
)

DATA = Path(__file__).parent / "data"
SUITES: tuple[SuiteName, ...] = ("smoke", "quick-v1", "miplib2017-v2")
SHA256 = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
CHUNK_SIZE = 1024 * 1024


class Digest(Model):
    bytes: PositiveInt
    sha256: SHA256


class Case(Digest):
    name: str
    gzip: Digest | None = None


class Payload(Model):
    filename: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    url: str
    bytes: PositiveInt
    sha256: SHA256 | None = None

    @field_validator("url")
    @classmethod
    def https_url(cls, value: str) -> str:
        url = urlsplit(value)
        if url.scheme != "https" or not url.hostname or url.username or url.password:
            raise ValueError("download sources must use HTTPS")
        return value

    @field_validator("filename")
    @classmethod
    def safe_filename(cls, filename: str) -> str:
        if filename in {".", ".."}:
            raise ValueError("expected a filename")
        return filename


class Manifest(Model):
    id: SuiteName
    version: PositiveInt
    name: str
    source: str
    index_sha256: SHA256 | None = None
    downloads: tuple[Payload, ...] = ()
    instances: tuple[Case, ...] = Field(min_length=1)

    @property
    def digest(self) -> str:
        # A known equivalent gzip encoding does not change the suite's MPS identity.
        payload = json_text(
            self.model_dump(mode="json", exclude={"instances": {"__all__": {"gzip"}}}),
            compact=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()


class Instance(Model):
    name: str
    path: Path
    member: str | None = None
    bytes: int
    sha256: SHA256
    source_bytes: int
    mtime_ns: int
    source_stamp: str | None = None
    staging_bytes: int = 0

    def check_source(self) -> None:
        info = self.path.stat()
        if self.source_stamp is not None:
            unchanged = file_stamp(info) == self.source_stamp
        else:
            unchanged = (info.st_size, info.st_mtime_ns) == (self.source_bytes, self.mtime_ns)
        if not unchanged:
            raise MiprismError(f"Input changed since verification: {self.path}")


@dataclass(frozen=True)
class ResolvedSuite:
    source: Path
    instances: tuple[Instance, ...]
    manifest: Manifest | None


def manifest_for(suite: SuiteName) -> Manifest:
    try:
        return Manifest.model_validate_json((DATA / f"{suite}.json").read_bytes())
    except (OSError, ValueError) as exc:
        raise MiprismError(f"Cannot load the {suite} release manifest: {exc}") from exc


def registry_path() -> Path:
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "miprism" / "suites.json"


def read_registry() -> dict:
    try:
        result = json.loads(registry_path().read_bytes())
        return result if isinstance(result, dict) else {}
    except (OSError, ValueError):
        return {}


def registered_path(manifest: Manifest) -> Path | None:
    registry = read_registry()
    entry = registry.get(manifest.id)
    if isinstance(entry, dict) and entry.get("manifest") == manifest.digest:
        source = entry.get("path")
        if isinstance(source, str):
            return Path(source)
    # Quick is drawn from the full suite, so an existing full copy is also useful.
    if manifest.id == "quick-v1":
        return registered_path(manifest_for("miplib2017-v2"))
    return None


def register(resolved: ResolvedSuite) -> None:
    manifest = resolved.manifest
    if manifest is None or manifest.id == "smoke":
        return
    path = registry_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with file_lock(path.with_suffix(".lock")):
        registry = read_registry()
        entry = {"path": str(resolved.source), "manifest": manifest.digest}
        if registry.get(manifest.id) == entry:
            return
        registry[manifest.id] = entry
        atomic_write(path, json_text(registry))


def model_name(filename: str) -> str | None:
    if filename.endswith(".mps.gz"):
        return filename.removesuffix(".mps.gz") or None
    if filename.endswith(".mps"):
        return filename.removesuffix(".mps") or None
    return None


@contextmanager
def model_stream(
    path: Path, archive: zipfile.ZipFile | None, member: str | None, stamp: str
) -> Iterator[BinaryIO]:
    if archive is not None and member is not None:
        with archive.open(member) as file:
            yield file
    else:
        with path.open("rb") as file:
            if file_stamp(os.fstat(file.fileno())) != stamp:
                raise ValueError("file changed during verification")
            yield file


def fingerprint(
    stream: BinaryIO, *, maximum: int | None = None, cancelled: Callable[[], bool] = lambda: False
) -> tuple[int, str]:
    checksum = hashlib.sha256()
    size = 0
    while chunk := stream.read(CHUNK_SIZE):
        if cancelled():
            raise Cancelled("算例核验已取消")
        size += len(chunk)
        if maximum is not None and size > maximum:
            raise ValueError(f"exceeds the expected size of {maximum} bytes")
        checksum.update(chunk)
    return size, checksum.hexdigest()


@dataclass(frozen=True)
class Candidate:
    name: str
    path: Path
    member: str | None
    staging_bytes: int
    info: os.stat_result
    expected: Case | None

    @property
    def key(self) -> FingerprintKey:
        return str(self.path), self.member or "", file_stamp(self.info)

    def instance(self, digest: Fingerprint) -> Instance:
        return Instance(
            name=self.name,
            path=self.path,
            member=self.member,
            bytes=digest[0],
            sha256=digest[1],
            source_bytes=self.info.st_size,
            mtime_ns=self.info.st_mtime_ns,
            source_stamp=self.key[2],
            staging_bytes=self.staging_bytes,
        )


READ_ERRORS = (
    OSError,
    ValueError,
    EOFError,
    KeyError,
    zipfile.BadZipFile,
    RuntimeError,
    zlib.error,
)


def check_cancelled(cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise Cancelled("算例核验已取消")


def read_fingerprint(
    candidate: Candidate, archive: zipfile.ZipFile | None, cancelled: Callable[[], bool]
) -> Fingerprint:
    check_cancelled(cancelled)
    case = candidate.expected
    maximum = case.bytes if case else None
    filename = candidate.member or candidate.path.name
    with model_stream(candidate.path, archive, candidate.member, candidate.key[2]) as file:
        if filename.endswith(".gz"):
            digest = None
            packed = case.gzip if case else None
            packed_size = candidate.staging_bytes if candidate.member else candidate.info.st_size
            if packed is not None and packed.bytes == packed_size:
                if fingerprint(file, maximum=packed.bytes, cancelled=cancelled) == (
                    packed.bytes,
                    packed.sha256,
                ):
                    digest = (case.bytes, case.sha256)
                else:
                    file.seek(0)
            if digest is None:
                with gzip.GzipFile(fileobj=file) as stream:
                    digest = fingerprint(stream, maximum=maximum, cancelled=cancelled)
        else:
            digest = fingerprint(file, maximum=maximum, cancelled=cancelled)
    if file_stamp(candidate.path.stat()) != candidate.key[2]:
        raise ValueError("file changed during verification")
    if digest[0] == 0 or case is not None and digest != (case.bytes, case.sha256):
        raise ValueError("size or SHA-256 mismatch")
    return digest


def verify_candidates(
    source: Path,
    candidates: list[Candidate],
    archive: zipfile.ZipFile | None,
    cancelled: Callable[[], bool],
    *,
    recheck: bool = False,
) -> tuple[Instance, ...]:
    indexed = {} if recheck else load_fingerprints(candidate.key for candidate in candidates)
    results = {}
    pending = []
    errors = []
    for candidate in candidates:
        check_cancelled(cancelled)
        case = candidate.expected
        digest = indexed.get(candidate.key)
        if digest is not None and (case is None or digest == (case.bytes, case.sha256)):
            results[candidate.key] = digest
        else:
            pending.append(candidate)

    stop = threading.Event()

    def verify(candidate: Candidate) -> Fingerprint | str:
        try:
            return read_fingerprint(candidate, archive, lambda: stop.is_set() or cancelled())
        except READ_ERRORS as exc:
            return f"{candidate.name}: {exc}"

    workers = min(
        8,
        len(pending),
        len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1),
    )
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            try:
                computed = list(pool.map(verify, pending))
            except (KeyboardInterrupt, Cancelled):
                stop.set()
                raise
    else:
        computed = [verify(candidate) for candidate in pending]
    new = []
    for candidate, answer in zip(pending, computed, strict=True):
        if isinstance(answer, str):
            errors.append(answer)
        else:
            results[candidate.key] = answer
            new.append((candidate.key, answer))
    if errors:
        raise MiprismError(f"Suite verification failed for {source}\n" + "\n".join(errors))
    check_cancelled(cancelled)
    remember_fingerprints(new)
    return tuple(candidate.instance(results[candidate.key]) for candidate in candidates)


def all_models(root: Path) -> Iterator[Path]:
    if root.is_file() and model_name(root.name):
        yield root
    elif root.is_dir():
        for directory, subdirs, filenames in os.walk(root, followlinks=False):
            subdirs.sort()
            for filename in sorted(filenames):
                path = Path(directory) / filename
                if model_name(filename) and path.is_file():
                    yield path


def source_for(config: InstanceConfig, manifest: Manifest | None) -> Path:
    if config.path is not None:
        return Path(config.path).expanduser()
    if manifest is None:
        raise MiprismError("Specify a local model or directory with --instances PATH")
    if manifest.id == "smoke":
        return DATA / "smoke"
    registered = registered_path(manifest)
    if registered is not None:
        return registered
    raise MiprismError(
        f"已有本地算例路径？Pass --suite-path PATH, or use 'miprism fetch {manifest.id}'.\n"
        f"For scripted downloads, use 'miprism fetch {manifest.id} --no-local "
        "--download-to ROOT --preview', then repeat with --confirm CODE."
    )


def resolve(
    config: InstanceConfig, *, cancelled: Callable[[], bool] = lambda: False, recheck: bool = False
) -> ResolvedSuite:
    manifest = manifest_for(config.suite) if config.suite else None
    return verify_source(
        manifest, source_for(config, manifest), cancelled=cancelled, recheck=recheck
    )


def verify_source(
    manifest: Manifest | None,
    source: Path,
    *,
    cancelled: Callable[[], bool] = lambda: False,
    recheck: bool = False,
) -> ResolvedSuite:
    try:
        source = source.expanduser().resolve(strict=True)
        if source.is_dir() and manifest is not None and (source / "benchmark.zip").is_file():
            if not any(all_models(source)):
                source = (source / "benchmark.zip").resolve(strict=True)
        if manifest is not None and source.is_file() and source.suffix.lower() == ".zip":
            with source.open("rb") as file, zipfile.ZipFile(file) as archive:
                info = os.fstat(file.fileno())
                entries: dict[str, list[tuple[Path, str | None, int]]] = defaultdict(list)
                for entry in archive.infolist():
                    name = PurePosixPath(entry.filename)
                    mode = stat.S_IFMT(entry.external_attr >> 16)
                    if (
                        name.is_absolute()
                        or ".." in name.parts
                        or "\\" in entry.filename
                        or mode not in {0, stat.S_IFDIR, stat.S_IFREG}
                    ):
                        raise MiprismError(f"Invalid ZIP member: {entry.filename!r}")
                    case = model_name(name.name)
                    if case is not None and not entry.is_dir():
                        entries[case].append((source, entry.filename, entry.file_size))
                instances = verify_entries(
                    source,
                    manifest,
                    entries,
                    archive,
                    cancelled,
                    archive_info=info,
                    recheck=recheck,
                )
                if file_stamp(source.stat()) != file_stamp(info):
                    raise ValueError("ZIP archive changed during verification")
        else:
            entries = defaultdict(list)
            for file in all_models(source):
                name = model_name(file.name)
                if name is not None:
                    entries[name].append((file.resolve(strict=True), None, 0))
            if manifest is not None and not source.is_dir():
                raise MiprismError(f"Specify a suite directory or ZIP archive: {source}")
            instances = verify_entries(source, manifest, entries, None, cancelled, recheck=recheck)
        return ResolvedSuite(source, instances, manifest)
    except READ_ERRORS as exc:
        raise MiprismError(f"Cannot read {source}: {exc}") from exc


def verify_entries(
    source: Path,
    manifest: Manifest | None,
    entries: dict[str, list[tuple[Path, str | None, int]]],
    archive: zipfile.ZipFile | None,
    cancelled: Callable[[], bool],
    *,
    archive_info: os.stat_result | None = None,
    recheck: bool = False,
) -> tuple[Instance, ...]:
    expected = {case.name: case for case in manifest.instances} if manifest else {}
    candidates = []
    errors = []
    for name in expected if manifest else entries:
        check_cancelled(cancelled)
        choices = entries.get(name, [])
        if not choices:
            errors.append(f"{name}: missing")
            continue
        if manifest is not None and len(choices) > 1:
            errors.append(f"{name}: multiple matching files")
            continue
        case = expected.get(name)
        for path, member, staging_bytes in choices:
            try:
                info = archive_info if archive_info is not None else path.stat()
                candidates.append(Candidate(name, path, member, staging_bytes, info, case))
            except OSError as exc:
                errors.append(f"{name}: {exc}")
    if errors:
        raise MiprismError(f"Suite verification failed for {source}\n" + "\n".join(errors))
    if not candidates:
        raise MiprismError(f"No .mps or .mps.gz models found at {source}")
    return verify_candidates(source, candidates, archive, cancelled, recheck=recheck)


def reverify(
    instances: tuple[Instance, ...],
    *,
    suite: SuiteName | None = None,
    cancelled: Callable[[], bool] = lambda: False,
) -> tuple[Instance, ...]:
    reference = {}
    if suite is not None:
        try:
            reference = {case.name: case for case in manifest_for(suite).instances}
        except MiprismError:
            # The saved MPS digests are sufficient if the suite is no longer installed.
            pass
    unchanged = {}
    regular = []
    archives = defaultdict(list)
    stats = {}

    def expected(instance: Instance) -> Case:
        case = reference.get(instance.name)
        if case and (case.bytes, case.sha256) == (instance.bytes, instance.sha256):
            return case
        return Case(name=instance.name, bytes=instance.bytes, sha256=instance.sha256)

    for instance in instances:
        check_cancelled(cancelled)
        try:
            info = stats.get(instance.path)
            if info is None:
                info = stats[instance.path] = instance.path.stat()
        except OSError as exc:
            raise MiprismError(
                f"Cannot resume with {instance.name} at {instance.path}: {exc}"
            ) from exc
        key = instance.path, instance.member, instance.name
        if instance.source_stamp == file_stamp(info):
            unchanged[key] = instance
        elif instance.member is not None:
            archives[instance.path].append(instance)
        else:
            regular.append(
                Candidate(instance.name, instance.path, None, 0, info, expected(instance))
            )

    reread = (
        list(verify_candidates(Path("saved plan"), regular, None, cancelled)) if regular else []
    )
    for path, members in archives.items():
        try:
            with path.open("rb") as file, zipfile.ZipFile(file) as archive:
                info = os.fstat(file.fileno())
                candidates = [
                    Candidate(
                        item.name,
                        path,
                        item.member,
                        archive.getinfo(item.member).file_size,
                        info,
                        expected(item),
                    )
                    for item in members
                ]
                reread.extend(verify_candidates(path, candidates, archive, cancelled))
                if file_stamp(path.stat()) != file_stamp(info):
                    raise ValueError("ZIP archive changed during verification")
        except READ_ERRORS as exc:
            raise MiprismError(f"Cannot resume with {path}: {exc}") from exc
    unchanged.update(((item.path, item.member, item.name), item) for item in reread)
    return tuple(unchanged[(item.path, item.member, item.name)] for item in instances)


@dataclass(frozen=True)
class DownloadOffer:
    manifest: Manifest
    root: Path
    destination: Path

    @property
    def download_bytes(self) -> int:
        return sum(payload.bytes for payload in self.manifest.downloads)

    def details(self) -> dict:
        return {
            "suite": self.manifest.id,
            "version": self.manifest.version,
            "manifest_sha256": self.manifest.digest,
            "source": self.manifest.source,
            "destination": str(self.destination),
            "instances": len(self.manifest.instances),
            "download_bytes": self.download_bytes,
            "uncompressed_model_bytes": sum(case.bytes for case in self.manifest.instances),
            "required_free_bytes": self.download_bytes,
            "files": [payload.model_dump(mode="json") for payload in self.manifest.downloads],
        }

    @property
    def code(self) -> str:
        return hashlib.sha256(json_text(self.details(), compact=True).encode()).hexdigest()

    def description(self) -> str:
        count = len(self.manifest.instances)
        size = format_bytes(self.download_bytes)
        total = format_bytes(sum(case.bytes for case in self.manifest.instances))
        return (
            f"{self.manifest.name} · {count} 算例\n"
            f"来源  {self.manifest.source}\n"
            f"写入  {self.destination}\n"
            f"下载  {size}（{self.download_bytes:,} 字节）\n"
            f"解压后算例  {total}\n"
            f"所需可用空间  {size}\n"
            f"暂存目录位于 {self.root}"
        )


def download_offer(manifest: Manifest, root: Path) -> DownloadOffer:
    if not manifest.downloads:
        raise MiprismError(f"{manifest.id} is included with miprism")
    root = root.expanduser().resolve()
    destination = (root / manifest.id).resolve()
    caches = {Path.home() / ".cache"}
    if cache := os.environ.get("XDG_CACHE_HOME"):
        caches.add(Path(cache).expanduser())
    if any(
        path.is_relative_to(cache.resolve()) for path in (root, destination) for cache in caches
    ):
        raise MiprismError(f"Choose a data directory outside the cache: {root}")
    if destination.parent != root or destination.name != manifest.id:
        raise MiprismError(f"The suite destination is redirected by a symbolic link: {destination}")
    return DownloadOffer(manifest, root, destination)


def download(
    offer: DownloadOffer, code: str, *, cancelled: Callable[[], bool] = lambda: False
) -> ResolvedSuite:
    current = download_offer(offer.manifest, offer.root)
    if not re.fullmatch("[a-f0-9]{64}", code) or current.code != code:
        raise MiprismError(
            "Confirmation does not match the suite, sizes and destination. Preview again."
        )
    try:
        if cancelled():
            raise Cancelled("下载已取消")
        current.root.mkdir(parents=True, exist_ok=True)
        with file_lock(current.root / f".{current.manifest.id}.lock"):
            # Recheck the destination after acquiring the lock and before writing the payload.
            if download_offer(current.manifest, current.root).code != code:
                raise MiprismError("Download destination changed. Preview again.")
            if current.destination.exists():
                return verify_source(current.manifest, current.destination, cancelled=cancelled)
            available = shutil.disk_usage(current.root).free
            if available < current.download_bytes:
                raise MiprismError(
                    f"{current.root} has {format_bytes(available)} free. "
                    f"The download needs {format_bytes(current.download_bytes)}."
                )
            with tempfile.TemporaryDirectory(
                prefix=f".{current.manifest.id}-", dir=current.root
            ) as temp:
                staging = Path(temp)
                for payload in current.manifest.downloads:
                    transfer(payload, staging / payload.filename, cancelled)
                verified = verify_source(current.manifest, staging, cancelled=cancelled)
                if cancelled():
                    raise Cancelled("下载已取消")
                if current.destination.exists() or current.destination.is_symlink():
                    raise MiprismError(
                        f"The destination was created during download: {current.destination}"
                    )
                staging.rename(current.destination)
                return ResolvedSuite(
                    current.destination / verified.source.relative_to(staging),
                    tuple(
                        instance.model_copy(
                            update={
                                "path": current.destination / instance.path.relative_to(staging)
                            }
                        )
                        for instance in verified.instances
                    ),
                    current.manifest,
                )
    except (OSError, URLError) as exc:
        raise MiprismError(f"Download failed for {current.destination}: {exc}") from exc


def transfer(payload: Payload, target: Path, cancelled: Callable[[], bool]) -> None:
    if cancelled():
        raise Cancelled("下载已取消")
    checksum = hashlib.sha256()
    remaining = payload.bytes
    with urlopen(payload.url, timeout=15) as source, target.open("xb") as destination:
        if urlsplit(source.geturl()).scheme != "https":
            raise MiprismError(f"Download redirected outside HTTPS: {payload.url}")
        while chunk := source.read(min(remaining + 1, CHUNK_SIZE)):
            if cancelled():
                raise Cancelled("下载已取消")
            remaining -= len(chunk)
            if remaining < 0:
                break
            checksum.update(chunk)
            destination.write(chunk)
        if remaining or payload.sha256 and checksum.hexdigest() != payload.sha256:
            raise MiprismError(f"Download size or SHA-256 mismatch for {payload.filename}")
        destination.flush()
        os.fsync(destination.fileno())
