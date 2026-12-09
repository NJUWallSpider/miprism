"""Run and cache independent, bounded feature extraction jobs."""

import contextlib
import fcntl
import sqlite3
import subprocess
import sys
import threading
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path

from miprism.common import Cancelled, MiprismError, atomic_write, directory_sync
from miprism.config import FeatureBudget, miprism_home
from miprism.engine import Engine
from miprism.executor import RunSpec
from miprism.features.reader import FeatureJob
from miprism.hardware import Hardware
from miprism.protocol.canonical import canonical, digest, read_canonical
from miprism.protocol.models import timestamp
from miprism.protocol.observability import (
    FEATURE_REGISTRY_DIGEST,
    FeatureArtifact,
    FeatureMeasurement,
    FeaturePayload,
    Reader,
    feature_artifact,
    feature_config_digest,
)
from miprism.suites import Instance


def inspect_reader() -> Reader:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "miprism.features.reader"],
            capture_output=True,
            timeout=15,
            check=True,
        )
        return Reader.model_validate_json(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise MiprismError(
            "The canonical HiGHS reader is unavailable. Install miprism[highs] or miprism[scip]."
        ) from exc


def cache_key(instance_id: str, reader: Reader, config_id: str) -> str:
    return digest(
        canonical(
            {
                "instance_id": instance_id,
                "reader": reader.model_dump(mode="json"),
                "config_id": config_id,
                "registry": FEATURE_REGISTRY_DIGEST,
            }
        )
    )[7:]


def load_feature(path: Path, feature_id: str) -> FeatureArtifact:
    if path.is_symlink() or not path.is_file():
        raise ValueError("missing or invalid feature object")
    with path.open("rb") as handle:
        data = handle.read(256 * 1024 + 1)
    if len(data) > 256 * 1024:
        raise ValueError("feature artifact exceeds size limit")
    artifact = FeatureArtifact.model_validate(read_canonical(data))
    if artifact.feature_id != feature_id:
        raise ValueError("feature object identity differs")
    return artifact


@contextlib.contextmanager
def extraction_lock(path: Path, stop: threading.Event):
    with path.open("a+b") as handle:
        while not stop.is_set():
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                stop.wait(0.1)
            else:
                yield handle
                return
    raise Cancelled("Feature extraction cancelled")


class FeatureCache:
    def __init__(self, reader: Reader, budget: FeatureBudget):
        self.path = miprism_home() / "features"
        self.reader = reader
        self.budget = budget
        self.config_id = feature_config_digest(budget.time_limit_s, budget.memory_bytes)
        for name in ("objects", ".locks", ".workers"):
            (self.path / name).mkdir(parents=True, exist_ok=True, mode=0o700)
        with self.database() as index:
            index.execute("PRAGMA journal_mode=WAL")
            index.execute(
                "CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, feature_id TEXT NOT NULL)"
            )

    @contextlib.contextmanager
    def database(self):
        with contextlib.closing(sqlite3.connect(self.path / "index.sqlite", timeout=10)) as db:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db

    def object_path(self, feature_id: str) -> Path:
        return self.path / "objects" / f"{feature_id[7:]}.json"

    def get(self, key: str) -> FeatureArtifact | None:
        with self.database() as db:
            stored = db.execute("SELECT feature_id FROM features WHERE key=?", (key,)).fetchone()
        if stored is None:
            return None
        feature_id = stored[0]
        if (
            not isinstance(feature_id, str)
            or len(feature_id) != 71
            or any(ch not in "0123456789abcdef" for ch in feature_id[7:])
        ):
            raise MiprismError("Feature cache contains an invalid artifact reference")
        try:
            artifact = load_feature(self.object_path(feature_id), feature_id)
        except (OSError, ValueError):
            return None
        if (
            artifact.status == "complete"
            and cache_key(artifact.instance_id, artifact.reader, artifact.config_id) == key
        ):
            return artifact
        return None

    def extract(
        self,
        instance: Instance,
        hardware: Hardware,
        engine: Engine,
        stop: threading.Event,
        lock_fd: int,
    ):
        measurement = FeatureMeasurement(wall_time_s=None, cpu_time_s=None, peak_memory_bytes=None)
        empty = {"features": {}, "distributions": {}, "missing_reasons": {}, "approximation": {}}
        data = {"status": "failed", "reason": "resource_limit"}
        if hardware.physical and self.budget.memory_bytes <= hardware.memory_budget:
            cpus, nodes = hardware.select({cpu.id for cpu in hardware.physical}, 1)
            spec = RunSpec(
                operation="features",
                cpus=cpus,
                numa=nodes,
                memory=self.budget.memory_bytes,
                wall_limit=self.budget.time_limit_s,
                container=False,
            )
            try:
                runner = engine.launch(
                    self.path / ".workers",
                    spec,
                    FeatureJob(instance=instance, reader=self.reader),
                    lock_fd,
                )
                try:
                    while runner.process.poll() is None:
                        if stop.wait(0.05):
                            runner.stop()
                            raise Cancelled("Feature extraction cancelled")
                    result = runner.result()
                    measurement = FeatureMeasurement(
                        wall_time_s=result.wall_time_s,
                        cpu_time_s=result.cpu_time_s,
                        peak_memory_bytes=result.peak_memory_bytes,
                    )
                    if result.termination_reason:
                        data = {
                            "status": "failed",
                            "reason": (
                                "resource_limit"
                                if result.termination_reason in {"walltime", "cputime", "memory"}
                                else "execution_aborted"
                            ),
                        }
                    elif result.exit_code == 0:
                        file = runner.result_file("feature-result.json")
                        with file.open("rb") as handle:
                            raw = handle.read(256 * 1024 + 1)
                        if len(raw) > 256 * 1024:
                            raise ValueError("feature result exceeds budget")
                        from json import loads

                        data = loads(raw)
                    else:
                        data = {"status": "failed", "reason": "execution_aborted"}
                finally:
                    runner.close()
            except (MiprismError, OSError, ValueError) as exc:
                if isinstance(exc, Cancelled):
                    raise
                data = {"status": "failed", "reason": "execution_aborted"}
        base = {
            "instance_id": f"sha256:{instance.sha256}",
            "reader": self.reader,
            "config_id": self.config_id,
            "extracted_at": timestamp(),
            "measurement": measurement,
        }
        try:
            payload = FeaturePayload.model_validate(empty | data | base)
        except (TypeError, ValueError):
            payload = FeaturePayload(
                **(empty | base | {"status": "failed", "reason": "invalid_value"})
            )
        return feature_artifact(payload)

    def resolve(
        self, instance: Instance, hardware: Hardware, engine: Engine, stop: threading.Event
    ):
        key = cache_key(f"sha256:{instance.sha256}", self.reader, self.config_id)
        instance.check_source()
        with extraction_lock(self.path / ".locks" / key, stop) as lock:
            if artifact := self.get(key):
                instance.check_source()
                return artifact, True
            artifact = self.extract(instance, hardware, engine, stop, lock.fileno())
            if artifact.status == "complete":
                target = self.object_path(artifact.feature_id)
                atomic_write(target, canonical(artifact).decode())
                directory_sync(target.parent)
                with self.database() as db:
                    db.execute(
                        "INSERT OR REPLACE INTO features VALUES (?, ?)", (key, artifact.feature_id)
                    )
            return artifact, False


def prepare_features(
    instances: Iterable[Instance],
    reader: Reader,
    budget: FeatureBudget,
    hardware: Hardware,
    engine: Engine,
    stop: threading.Event,
    *,
    existing: set[str] | None = None,
    record: Callable[[FeatureArtifact, bool, Counter], None] = lambda *_: None,
) -> Counter:
    result = Counter(dict.fromkeys(("hit", "miss", "failed", "bound"), 0))
    unique = {}
    for instance in instances:
        unique.setdefault(instance.sha256, instance)
    existing = existing or set()
    pending = {key: value for key, value in unique.items() if f"sha256:{key}" not in existing}
    result["bound"] = len(unique) - len(pending)
    if not pending:
        return result
    cache = FeatureCache(reader, budget)
    for instance in pending.values():
        if stop.is_set():
            raise Cancelled("Feature extraction cancelled")
        artifact, hit = cache.resolve(instance, hardware, engine, stop)
        result["hit" if hit else "miss"] += 1
        result["failed"] += artifact.status != "complete"
        record(artifact, hit, result.copy())
    return result
