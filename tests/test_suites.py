import gzip
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from miprism import cli, suites
from miprism.common import Cancelled, MiprismError
from miprism.worker import stage_model


class Response(io.BytesIO):
    def geturl(self):
        return "https://example.test/benchmark.zip"


def test_directory_and_archive_verify_decompressed_bytes(sample, tmp_path, monkeypatch):
    monkeypatch.setattr(suites, "urlopen", lambda *_args, **_kw: pytest.fail("unexpected network"))
    source = suites.verify_source(sample.manifest, sample.directory)
    original = source.instances[0]
    assert original.path == sample.directory / "tiny.mps.gz"
    assert original.sha256 == sample.manifest.instances[0].sha256
    original.path.write_bytes(gzip.compress(sample.model, mtime=99))
    assert (
        suites.verify_source(sample.manifest, sample.directory).instances[0].sha256
        == original.sha256
    )
    archive = tmp_path / "local.zip"
    archive.write_bytes(sample.bundle)
    direct = suites.verify_source(sample.manifest, archive)
    assert direct.source == archive
    assert direct.instances[0].member == "benchmark/tiny.mps.gz"
    workspace = tmp_path / "worker"
    workspace.mkdir()
    staged = stage_model(direct.instances[0], workspace)
    assert gzip.decompress(staged.read_bytes()) == sample.model
    assert list(workspace.iterdir()) == [staged]
    assert list(sample.directory.iterdir()) == [original.path]


def test_known_gzip_is_verified_without_inflating_and_keeps_manifest_identity(sample, monkeypatch):
    path = sample.directory / "tiny.mps.gz"
    raw = path.read_bytes()
    case = sample.manifest.instances[0].model_copy(
        update={"gzip": suites.Digest(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())}
    )
    manifest = sample.manifest.model_copy(update={"instances": (case,)})
    assert manifest.digest == sample.manifest.digest
    with monkeypatch.context() as patches:
        patches.setattr(suites.gzip, "GzipFile", lambda **_: pytest.fail("unexpected inflation"))
        assert (
            suites.verify_source(manifest, sample.directory, recheck=True).instances[0].sha256
            == case.sha256
        )
    path.write_bytes(gzip.compress(sample.model, mtime=99))
    assert suites.verify_source(manifest, sample.directory).instances[0].sha256 == case.sha256


def test_local_index_reuses_unique_files_and_rechecks_same_size_restored_mtime(sample, monkeypatch):
    path = sample.directory / "tiny.mps.gz"
    path.unlink()
    path = sample.directory / "tiny.mps"
    path.write_bytes(sample.model)
    peer = sample.directory / "peer.mps"
    peer.write_bytes(sample.model)
    peer_case = sample.manifest.instances[0].model_copy(update={"name": "peer"})
    manifest = sample.manifest.model_copy(
        update={"instances": (*sample.manifest.instances, peer_case)}
    )
    calls = []
    original = suites.read_fingerprint

    def record(candidate, archive, cancelled):
        calls.append(candidate.name)
        return original(candidate, archive, cancelled)

    monkeypatch.setattr(suites, "read_fingerprint", record)
    initial = suites.verify_source(manifest, sample.directory)
    assert sorted(calls) == ["peer", "tiny"]
    calls.clear()
    assert suites.verify_source(manifest, sample.directory).instances == initial.instances
    assert suites.reverify(initial.instances) == initial.instances
    assert calls == []
    suites.verify_source(manifest, sample.directory, recheck=True)
    assert sorted(calls) == ["peer", "tiny"]
    calls.clear()
    old = path.stat()
    path.write_bytes(sample.model.replace(b"TINY", b"EVIL"))
    os.utime(path, ns=(old.st_atime_ns, old.st_mtime_ns))
    assert path.stat().st_ino == old.st_ino
    assert path.stat().st_mtime_ns == old.st_mtime_ns
    with pytest.raises(MiprismError, match="tiny: size or SHA-256 mismatch"):
        suites.verify_source(manifest, sample.directory)
    assert calls == ["tiny"]
    with pytest.raises(MiprismError, match="Input changed since verification"):
        initial.instances[0].check_source()


def test_zip_index_invalidates_when_the_archive_changes(sample, tmp_path, monkeypatch):
    path = tmp_path / "benchmark.zip"
    path.write_bytes(sample.bundle)
    first = suites.verify_source(sample.manifest, path)
    with monkeypatch.context() as patches:
        patches.setattr(suites, "read_fingerprint", lambda *args: pytest.fail("unexpected reread"))
        assert suites.verify_source(sample.manifest, path).instances == first.instances
        assert suites.reverify(first.instances) == first.instances
    with zipfile.ZipFile(path, "w") as zip_file:
        zip_file.writestr("benchmark/tiny.mps.gz", gzip.compress(sample.model, mtime=99))
    reread = suites.reverify(first.instances)
    assert reread[0].source_stamp != first.instances[0].source_stamp
    assert reread[0].sha256 == first.instances[0].sha256


def test_release_manifests():
    smoke = suites.manifest_for("smoke")
    quick = suites.manifest_for("quick-v1")
    full = suites.manifest_for("miplib2017-v2")
    assert len(smoke.instances) == 5
    assert len(quick.instances) == 10
    assert len(full.instances) == 240
    reference = {case.name: case for case in full.instances}
    assert all(reference[case.name] == case for case in quick.instances)
    assert {payload.filename for payload in quick.downloads} == {
        case.name + ".mps.gz" for case in quick.instances
    }


def test_corrupt_missing_duplicate_and_unsafe_zip(sample, tmp_path):
    file = sample.directory / "tiny.mps.gz"
    file.write_bytes(gzip.compress(b"changed"))
    with pytest.raises(MiprismError, match=r"tiny: size or SHA-256 mismatch"):
        suites.verify_source(sample.manifest, sample.directory)
    (sample.directory / "tiny.mps").write_bytes(sample.model)
    with pytest.raises(MiprismError, match=r"tiny: multiple"):
        suites.verify_source(sample.manifest, sample.directory)
    file.unlink()
    (sample.directory / "tiny.mps").unlink()
    with pytest.raises(MiprismError, match=r"tiny: missing"):
        suites.verify_source(sample.manifest, sample.directory)
    target = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(target, "w") as archive:
        archive.writestr("../tiny.mps", sample.model)
    with pytest.raises(MiprismError, match=r"Invalid ZIP member"):
        suites.verify_source(sample.manifest, target)


def test_headless_confirmation_and_registration(sample, tmp_path, monkeypatch):
    calls = []

    def open_source(url, **kwargs):
        calls.append(url)
        return Response(sample.bundle)

    monkeypatch.setattr(cli, "manifest_for", lambda _: sample.manifest)
    monkeypatch.setattr(suites, "urlopen", open_source)
    runner = CliRunner()
    root = tmp_path / "data with spaces"
    arguments = ["fetch", sample.manifest.id]
    transfer = arguments + ["--no-local", "--download-to", str(root)]
    assert runner.invoke(cli.app, arguments).exit_code == 2
    assert runner.invoke(cli.app, arguments + ["--download-to", str(root)]).exit_code == 2
    assert runner.invoke(cli.app, transfer + ["--confirm", "0" * 64]).exit_code == 2
    preview = runner.invoke(cli.app, transfer + ["--preview"])
    assert preview.exit_code == 0, preview.output
    details = json.loads(preview.stdout)
    assert details["destination"] == str(root / sample.manifest.id)
    assert details["download_bytes"] == len(sample.bundle)
    assert details["uncompressed_model_bytes"] == len(sample.model)
    assert not root.exists()
    assert not calls
    moved = arguments + ["--no-local", "--download-to", str(tmp_path / "different")]
    assert runner.invoke(cli.app, moved + ["--confirm", details["confirm"]]).exit_code == 2
    result = runner.invoke(cli.app, transfer + ["--confirm", details["confirm"]])
    assert result.exit_code == 0, result.output
    target = root / sample.manifest.id / "benchmark.zip"
    assert target.read_bytes() == sample.bundle
    assert suites.registered_path(sample.manifest) == target
    assert calls == [sample.manifest.downloads[0].url]


def test_cache_guard_covers_aliases(sample, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cache = tmp_path / ".cache"
    cache.mkdir()
    alias = tmp_path / "looks-safe"
    alias.symlink_to(cache, target_is_directory=True)
    for root in (cache / "new", alias / "new", tmp_path / "cache"):
        with pytest.raises(MiprismError, match="outside the cache"):
            suites.download_offer(sample.manifest, root)


def test_cancel_failure_and_low_space_do_not_publish(sample, tmp_path, monkeypatch):
    root = tmp_path / "data"
    offer = suites.download_offer(sample.manifest, root)
    usage = suites.shutil.disk_usage
    monkeypatch.setattr(suites.shutil, "disk_usage", lambda _: SimpleNamespace(free=0))
    monkeypatch.setattr(suites, "urlopen", lambda *_args, **_kw: pytest.fail("unexpected network"))
    with pytest.raises(MiprismError, match=r"has 0 B free"):
        suites.download(offer, offer.code)
    monkeypatch.setattr(suites.shutil, "disk_usage", usage)
    monkeypatch.setattr(suites, "urlopen", lambda *_args, **_kw: Response(b"wrong"))
    with pytest.raises(MiprismError, match="SHA-256 mismatch"):
        suites.download(offer, offer.code)
    cancelled = False

    def open_source(*_args, **_kw):
        nonlocal cancelled
        cancelled = True
        return Response(sample.bundle)

    monkeypatch.setattr(suites, "urlopen", open_source)
    with pytest.raises(Cancelled):
        suites.download(offer, offer.code, cancelled=lambda: cancelled)
    assert not offer.destination.exists()
    assert not list(root.glob(f".{offer.manifest.id}-*"))
    assert suites.registered_path(sample.manifest) is None


def test_preview_version_is_part_of_the_consent(sample, tmp_path, monkeypatch):
    offer = suites.download_offer(sample.manifest, tmp_path / "data")
    changed = suites.download_offer(sample.manifest.model_copy(update={"version": 2}), offer.root)
    monkeypatch.setattr(suites, "urlopen", lambda *_args, **_kw: pytest.fail("unexpected network"))
    with pytest.raises(MiprismError, match="Confirmation does not match"):
        suites.download(changed, offer.code)
