import json
import socket
import threading
import uuid
from collections import deque
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from miprism import publication
from miprism.experiments import pack_experiment
from miprism.protocol.bundle import validate_bundle, write_bundle
from miprism.protocol.canonical import canonical
from miprism.protocol.models import timestamp
from miprism.protocol.publish import API, Client, Consent, PublishError
from miprism.storage import open_state


def test_publication_origin_defaults_to_community_server(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("MIPRISM_SERVER", raising=False)

    assert publication.origin(None) == "https://118.195.234.214"

    saved = publication.credentials_dir() / "server"
    saved.parent.mkdir(parents=True)
    saved.write_text("https://saved.example\n")
    assert publication.origin(None) == "https://saved.example"

    monkeypatch.setenv("MIPRISM_SERVER", "https://environment.example")
    assert publication.origin(None) == "https://environment.example"
    assert publication.origin("https://explicit.example") == "https://explicit.example"


@pytest.fixture
def service():
    receipts = {}
    objects = {}
    fault = deque()
    requests = []
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, payload=None, retry=None):
            body = json.dumps(payload).encode() if payload is not None else b""
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            if retry is not None:
                self.send_header("Retry-After", retry)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

        def owner(self):
            return {"Bearer alice": "alice", "Bearer bob": "bob"}.get(
                self.headers.get("Authorization")
            )

        def do_GET(self):
            owner = self.owner()
            if owner is None:
                return self.reply(401)
            with lock:
                receipt = receipts.get((owner, self.path.removeprefix(f"{API}/")))
            self.reply(200, receipt) if receipt else self.reply(404)

        def do_POST(self):
            owner = self.owner()
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if owner is None:
                return self.reply(401)
            if self.path != API or self.headers.get("Content-Type") != "application/zip":
                return self.reply(415)
            package = validate_bundle(body)
            identity = self.headers.get("Idempotency-Key")
            if identity != package.bundle_id or package.manifest.profile != "public":
                return self.reply(422)
            snapshot = package.snapshot
            experiment = snapshot.experiment.experiment_id
            if not snapshot.runs:
                return self.reply(422)
            with lock:
                requests.append((identity, body))
                action = fault.popleft() if fault else None
                if action == 429:
                    return self.reply(429, retry="4")
                if action == 503:
                    return self.reply(503)
                key = (owner, identity)
                if key in receipts:
                    return self.reply(200, receipts[key])
                plan = tuple(
                    package.manifest.files[name].sha256
                    for name in (
                        "experiment.json",
                        "instances.jsonl",
                        "configurations.jsonl",
                        "tasks.jsonl",
                    )
                )
                previous, runs, ordinal, environments = objects.get(
                    (owner, experiment), (plan, {}, {}, {})
                )
                if plan != previous:
                    return self.reply(409)
                staged_runs, staged_ordinal, staged_environments = (
                    runs.copy(),
                    ordinal.copy(),
                    environments.copy(),
                )
                for env in snapshot.environments:
                    body = canonical(env)
                    if (
                        env.environment_id in staged_environments
                        and staged_environments[env.environment_id] != body
                    ):
                        return self.reply(409)
                    staged_environments[env.environment_id] = body
                for run in snapshot.runs:
                    body = canonical(run)
                    number = (run.task_id, run.attempt_no)
                    if (
                        staged_ordinal.get(number, run.run_id) != run.run_id
                        or staged_runs.get(run.run_id, body) != body
                    ):
                        return self.reply(409)
                    staged_ordinal[number] = run.run_id
                    staged_runs[run.run_id] = body
                receipt = {
                    "bundle_id": identity,
                    "experiment_id": experiment,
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
                objects[owner, experiment] = (
                    plan,
                    staged_runs,
                    staged_ordinal,
                    staged_environments,
                )
                receipts[key] = receipt
            if action == "drop":
                self.connection.shutdown(socket.SHUT_RDWR)
                return
            self.reply(201, receipt)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", fault, requests, objects
        finally:
            server.shutdown()
            thread.join()


def test_receipts_retry_replay_reverse_order_conflict_and_ownership(
    service,
    smoke_store,
    environment,
    commit_run,
    tmp_path,
):
    origin, fault, requests, objects = service
    delays = []
    alice = Client(origin, "alice", allow_loopback_http=True, sleep=delays.append)
    consent = Consent(version="community-policy-v1", confirmed_at=timestamp())

    def record(server, bundle, consent, receipt):
        with open_state(smoke_store) as state:
            state.save_publication(server, bundle.bundle_id, consent, receipt)

    commit_run(smoke_store, environment, returned=False)
    older, _ = pack_experiment(smoke_store)
    commit_run(smoke_store, environment)
    newer, identity = pack_experiment(smoke_store)
    fault.extend([429, 503, "drop"])
    receipt = alice.deliver(newer, consent, record)
    assert delays == [4, 2]
    assert receipt.bundle_id == identity
    assert receipt.accepted.runs == 2
    assert requests[:3] == [(identity, newer.read_bytes())] * 3
    assert alice.deliver(newer, consent, record) == receipt
    assert alice.deliver(older, consent, record).accepted.runs == 1
    assert set(objects["alice", smoke_store.name][2]) == {(1, 1), (1, 2)}
    bundle = validate_bundle(newer)
    bob = Client(origin, "bob", allow_loopback_http=True)
    assert bob.lookup(bundle) is None
    assert alice.lookup(bundle) == receipt
    denied = Client(origin, "invalid", allow_loopback_http=True)
    with pytest.raises(PublishError, match="401"):
        denied.deliver(newer, consent, record)
    new_environment = environment.model_copy(update={"environment_id": str(uuid.uuid4())})
    extra = commit_run(smoke_store, new_environment, task=2)
    old = bundle.snapshot.runs[-1]
    altered = old.model_copy(
        update={"measurement": old.measurement.model_copy(update={"wall_time_s": 99.0})}
    )
    # The service stages new environments before detecting a run conflict.
    rejected = tmp_path / "conflict.miprism.zip"
    snapshot = replace(
        bundle.snapshot,
        environments=(*bundle.snapshot.environments, new_environment),
        runs=(extra, bundle.snapshot.runs[0], altered),
    )
    write_bundle(rejected, snapshot, "public")
    with pytest.raises(PublishError, match="409"):
        alice.deliver(rejected, consent, record)
    assert set(objects["alice", smoke_store.name][2]) == {(1, 1), (1, 2)}
    assert new_environment.environment_id not in objects["alice", smoke_store.name][3]
    with open_state(smoke_store, writable=False) as state:
        statuses = dict(
            state.connection.execute("SELECT bundle_id, state FROM publication_receipts")
        )
        assert statuses[bundle.bundle_id] == "accepted"
        assert len(statuses) == 3 and set(statuses.values()) == {"accepted", "pending"}
        consent_versions = {
            version
            for (version,) in state.connection.execute(
                "SELECT consent_version FROM publication_receipts"
            )
        }
        assert consent_versions == {consent.version}
