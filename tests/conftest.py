import gzip
import hashlib
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pytest

from miprism.hardware import Cpu, Hardware
from miprism.suites import Case, Manifest, Payload


@dataclass(frozen=True)
class FixtureSuite:
    manifest: Manifest
    directory: Path
    model: bytes
    bundle: bytes


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    model = b"NAME TINY\nROWS\n N OBJ\nENDATA\n"
    compressed = gzip.compress(model, mtime=55)
    path = tmp_path / "source"
    path.mkdir()
    (path / "tiny.mps.gz").write_bytes(compressed)
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("benchmark/tiny.mps.gz", compressed)
    bundle = buffer.getvalue()
    return FixtureSuite(
        Manifest(
            id="miplib2017-v2",
            version=1,
            name="Tiny fixture",
            source="https://example.test",
            downloads=(
                Payload(
                    filename="benchmark.zip",
                    url="https://example.test/benchmark.zip",
                    bytes=len(bundle),
                    sha256=hashlib.sha256(bundle).hexdigest(),
                ),
            ),
            instances=(
                Case(name="tiny", bytes=len(model), sha256=hashlib.sha256(model).hexdigest()),
            ),
        ),
        path,
        model,
        bundle,
    )


@pytest.fixture
def hardware():
    cpus = (
        Cpu(0, "0", "0", "0", 0),
        Cpu(1, "0", "0", "1", 0),
        Cpu(2, "0", "0", "2", 1),
        Cpu(3, "0", "0", "3", 1),
    )
    return Hardware("test CPU", (0, 1, 2, 3), cpus, 16 * 1024**3, 16 * 1024**3, frozenset({0, 1}))
