import functools
import socket
import threading
import uuid
import zipfile
from collections import Counter, deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path

import pytest
from typer.testing import CliRunner

from miprism import cli
from miprism.protocol.canonical import canonical
from miprism.protocol.chunks import chunk_name, read_chunk
from miprism.protocol.models import CustomSuite, CustomSuiteExperiment, timestamp
from miprism.protocol.package import (
    INDEX,
    Disclosure,
    read_index,
    referenced,
    validate_blobs,
    validate_exchange,
    write_index,
)
from miprism.protocol.package_publish import CAPABILITIES, SESSIONS, PackageClient, get_capabilities
from miprism.protocol.policy import custom_suite_digest
from miprism.protocol.publish import API, Client, Consent, PublishError

GOLDEN = Path(
    str(
        files("miprism.protocol").joinpath(
            "conformance/synthetic-observability.miprism-package.zip"
        )
    )
)
ALICE = "165c4127-88a9-4bd8-a627-106fd0cb4d11"
BOB = "165c4127-88a9-4bd8-a627-106fd0cb4d12"
TERMS = "local-test-policy"


def package(path, *, prefix=None, conflict=False):
    template = validate_exchange(GOLDEN)
    original = template.snapshot
    instances = tuple(
        row.model_copy(update={"name": f"custom-{row.instance_id[7:19]}", "catalog_refs": []})
        for row in original.instances
    )
    label = "Synthetic publish test"
    group = CustomSuite(name=label, manifest_digest=custom_suite_digest(label, instances))
    experiment = CustomSuiteExperiment(**original.experiment.model_dump(), custom_suite=group)
    runs = original.runs[:prefix]
    if conflict:
        runs = (runs[0].model_copy(update={"finalized_at": "2026-12-09T01:00:00.000Z"}), *runs[1:])
    ids = {run.run_id for run in runs}
    env = {run.environment_id for run in runs}
    snapshot = replace(
        original,
        experiment=experiment,
        instances=instances,
        runs=runs,
        environments=tuple(row for row in original.environments if row.environment_id in env),
    )
    observations = tuple(row for row in template.observations if row.run_id in ids)
    blobs = path / "blobs"
    blobs.mkdir(parents=True)
    with zipfile.ZipFile(GOLDEN) as archive:
        for row in observations:
            for stream in row.streams:
                for ref in stream.chunks:
                    name = chunk_name(ref.sha256)
                    (blobs / name).write_bytes(archive.read(f"blobs/{name}"))
    write_index(
        path / INDEX,
        snapshot,
        "public",
        template.observation_plan,
        template.features,
        observations,
        Disclosure(features=True, telemetry=True),
    )
    return validate_exchange(path)


@pytest.fixture
def server():
    sessions, exports, receipts, blobs = {}, {}, {}, {}
    fault, requests = deque(), Counter()
    lock = threading.Lock()

    def refs(index):
        return {
            ref.sha256: (obs.run_id, stream.kind, ref) for obs, stream, ref in referenced(index)
        }

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def response(self, status, payload=None):
            data = canonical(payload) if payload is not None else b""
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def owner(self):
            return {"Bearer alice": ALICE, "Bearer bob": BOB}.get(self.headers.get("Authorization"))

        def do_GET(self):
            if self.path == CAPABILITIES:
                if fault and fault[0] == "unsupported":
                    return self.response(404)
                return self.response(
                    200,
                    {
                        "protocol_versions": ["1.0", "1.1", "1.2"],
                        "mbp_1_2": {
                            "index_bytes": 16 * 1024**2,
                            "index_expanded_bytes": 64 * 1024**2,
                            "tasks": 10_000,
                            "attempts": 20_000,
                            "blob_bytes": 5 * 1024**2,
                            "package_bytes": 64 * 1024**2,
                            "expanded_blob_bytes": 256 * 1024**2,
                        },
                    },
                )
            receipt = receipts.get((self.owner(), self.path.removeprefix(f"{API}/")))
            return self.response(200, receipt) if receipt else self.response(404)

        def upload_key(self):
            return self.owner(), self.headers.get("Idempotency-Key")

        def do_POST(self):
            key = self.upload_key()
            requests["post"] += 1
            if not key[0] or self.headers.get("Miprism-Consent-Version") != TERMS:
                return self.response(403)
            data = self.rfile.read(int(self.headers["Content-Length"]))
            route = self.path.removeprefix(f"{SESSIONS}/")
            with lock:
                if fault and fault[0] in (429, 503):
                    return self.response(fault.popleft())
                if key in receipts:
                    return self.response(200, receipts[key])
                if self.path == SESSIONS:
                    index = read_index(data)
                    if index.bundle_id != key[1]:
                        return self.response(400)
                    session = sessions.setdefault(key, (str(uuid.uuid4()), index, {}))
                    missing = sorted(
                        sha
                        for sha in refs(index)
                        if (key[0], sha) not in blobs and sha not in session[2]
                    )
                    return self.response(
                        201,
                        {"upload_id": session[0], "bundle_id": key[1], "missing_blobs": missing},
                    )
                if key not in sessions or route != sessions[key][0] + "/commit":
                    return self.response(404)
                _, index, uploaded = sessions[key]
                members = refs(index)

                def blob(name, limit):
                    sha = name.split(".", 1)[0]
                    return (uploaded[sha] if sha in uploaded else blobs[key[0], sha])[:limit]

                try:
                    verified = validate_blobs(index, {chunk_name(sha) for sha in members}, blob)
                except (KeyError, ValueError):
                    return self.response(422)
                snapshot = verified.snapshot
                experiment = snapshot.experiment.experiment_id
                experiment_key = (key[0], experiment)
                frozen, existing = exports.get(experiment_key, (verified.manifest.plan_digest, {}))
                if frozen != verified.manifest.plan_digest:
                    return self.response(409)
                staged = existing.copy()
                objects = {
                    **{f"runs/{row.run_id}": canonical(row) for row in snapshot.runs},
                    **{
                        f"observations/{row.run_id}": canonical(row)
                        for row in verified.observations
                    },
                    **{f"features/{row.instance_id}": canonical(row) for row in verified.features},
                    **{
                        f"env/{row.environment_id}": canonical(row) for row in snapshot.environments
                    },
                }
                for member, content in objects.items():
                    if member in staged and staged[member] != content:
                        return self.response(409)
                    staged[member] = content
                receipt = {
                    "bundle_id": key[1],
                    "experiment_id": experiment,
                    "protocol_version": "1.2",
                    "account_id": key[0],
                    "consent_version": TERMS,
                    "blobs": verified.blobs,
                    "receipt_id": f"receipt-{len(receipts) + 1}",
                    "received_at": timestamp(),
                    "publication_state": "pending_review",
                    "experiment_url": None,
                    "accepted": {
                        "tasks": len(snapshot.tasks),
                        "runs": len(snapshot.runs),
                        "environments": len(snapshot.environments),
                    },
                }
                exports[experiment_key] = (frozen, staged)
                receipts[key] = receipt
                blobs.update({(key[0], sha): data for sha, data in uploaded.items()})
                if fault and fault[0] == "lost":
                    fault.popleft()
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                return self.response(201, receipt)

        def do_PUT(self):
            key = self.upload_key()
            if self.headers.get("Content-Type") != "application/zstd" or key not in sessions:
                return self.response(404)
            with lock:
                upload, index, captured = sessions[key]
                route, _, sha = self.path.rpartition("/blobs/")
                candidates = refs(index)
                if route != f"{SESSIONS}/{upload}" or sha not in candidates:
                    return self.response(404)
                data = self.rfile.read(int(self.headers["Content-Length"]))
                run_id, stream, ref = candidates[sha]
                list(read_chunk(data, ref, run_id, stream))
                requests[f"put:{key[0]}"] += 1
                captured[sha] = data
                return self.response(204)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as http:
        thread = threading.Thread(
            target=functools.partial(http.serve_forever, poll_interval=0.02), daemon=True
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{http.server_port}", fault, exports, requests
        finally:
            http.shutdown()
            thread.join()


def test_block_upload_retries_and_account_isolation(tmp_path, server):
    origin, faults, exports, requests = server
    new_path, old_path, conflict_path = (tmp_path / name for name in ("new", "old", "conflict"))
    new, old, conflict = (
        package(new_path),
        package(old_path, prefix=2),
        package(conflict_path, conflict=True),
    )
    sleeps, calls = [], []
    alice = PackageClient(
        Client(origin, "alice", allow_loopback_http=True, sleep=sleeps.append), ALICE
    )
    bob = PackageClient(Client(origin, "bob", allow_loopback_http=True), BOB)
    consent = Consent(version=TERMS, confirmed_at=timestamp())
    budgets = get_capabilities(origin)

    def record(*args):
        calls.append(args[-1])

    faults.extend([429, 503, "lost"])
    first = alice.deliver(new_path, new, consent, budgets, record)
    assert first.account_id == ALICE and requests[f"put:{ALICE}"] == new.blobs
    assert sleeps == [1, 2] and calls == [None, first]
    assert alice.deliver(new_path, new, consent, budgets, record) == first
    assert requests[f"put:{ALICE}"] == new.blobs
    assert (
        alice.deliver(old_path, old, consent, budgets, record).accepted.runs < first.accepted.runs
    )
    assert requests[f"put:{ALICE}"] == new.blobs
    saved = exports.copy()
    with pytest.raises(PublishError, match="409"):
        alice.deliver(conflict_path, conflict, consent, budgets, record)
    assert exports == saved
    assert bob.lookup(new.bundle_id) is None
    second = bob.deliver(new_path, new, consent, budgets, record)
    assert second.account_id == BOB and requests[f"put:{BOB}"] == new.blobs


def test_missing_capability_leaves_package_local_without_credentials(tmp_path, server, monkeypatch):
    origin, faults, _, requests = server
    path = tmp_path / "public.miprism-package"
    built = package(path)
    faults.append("unsupported")
    monkeypatch.setenv("MIPRISM_ALLOW_LOOPBACK_HTTP", "1")
    monkeypatch.delenv("MIPRISM_PUBLISH_TOKEN", raising=False)
    output = CliRunner().invoke(cli.app, ["publish", str(path), "--server", origin])
    assert output.exit_code == 2 and "Local package saved at" in output.output
    assert validate_exchange(path).bundle_id == built.bundle_id
    assert requests["post"] == 0
