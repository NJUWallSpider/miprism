"""Capability negotiation, frozen uploads and receipts for MBP 1.2."""

import http.client
import json
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import quote

from pydantic import Field, ValidationError

from miprism.protocol.canonical import canonical, unique_keys
from miprism.protocol.chunks import chunk_name, read_chunk, regular_file
from miprism.protocol.models import UUID, Digest, Hex, Positive, Text, UInt, WireModel
from miprism.protocol.observability import CHUNK_COMPRESSED_BYTES
from miprism.protocol.package import (
    INDEX,
    INDEX_BYTES,
    MAX_BLOBS,
    Package,
    bounded_zip,
    directory,
    read_index,
    referenced,
)
from miprism.protocol.publish import API, Client, PublishError, Receipt, http_request, retry_after

CAPABILITIES = f"{API}/capabilities"
SESSIONS = f"{API}/sessions"


class Budgets(WireModel):
    index_bytes: Positive
    index_expanded_bytes: Positive
    tasks: Positive
    attempts: Positive
    blob_bytes: Positive
    package_bytes: Positive
    expanded_blob_bytes: Positive


class Capabilities(WireModel):
    protocol_versions: Annotated[list[Text], Field(min_length=1, max_length=20)]
    mbp_1_2: Budgets | None = None


class Session(WireModel):
    upload_id: UUID
    bundle_id: Digest
    missing_blobs: Annotated[list[Hex], Field(max_length=MAX_BLOBS)]


class PackageReceipt(Receipt):
    protocol_version: Literal["1.2"]
    account_id: UUID
    consent_version: Text
    blobs: UInt


def retrying(request, sleep=time.sleep, receipt=None):
    for attempt in range(3):
        hint = None
        try:
            status, body, hint = request()
        except (OSError, http.client.HTTPException):
            status, body = 0, b""
        if status and status != 429 and not 500 <= status <= 599:
            return status, body, None
        if receipt is not None and status != 429:
            try:
                recovered = receipt()
            except (OSError, http.client.HTTPException):
                recovered = None
            except PublishError as exc:
                if exc.status != 429 and not (exc.status and 500 <= exc.status <= 599):
                    raise
                recovered = None
            if recovered is not None:
                return 200, b"", recovered
        delay = max(2**attempt, retry_after(hint))
        if attempt == 2 or delay > 30:
            break
        sleep(delay)
    raise PublishError("Publication request is unconfirmed. Retry the same frozen package.")


def get_capabilities(origin: str) -> Budgets | None:
    status, data, _ = retrying(lambda: http_request(origin, "GET", CAPABILITIES))
    if status in (404, 405):
        return None
    if status != 200:
        raise PublishError(f"Publication capability query failed with HTTP {status}.", status)
    try:
        response = Capabilities.model_validate(json.loads(data, object_pairs_hook=unique_keys))
    except (ValueError, RecursionError):
        raise PublishError("Invalid publication capability response.") from None
    if "1.2" not in response.protocol_versions:
        return None
    if response.mbp_1_2 is None:
        raise PublishError("The server advertises MBP 1.2 without upload budgets.")
    return response.mbp_1_2


def check_budget(package: Package, budgets: Budgets):
    limits = {
        "compressed index": (package.index_bytes, budgets.index_bytes),
        "expanded index": (
            sum(file.bytes for file in package.manifest.files.values())
            + len(canonical(package.manifest)),
            budgets.index_expanded_bytes,
        ),
        "tasks": (len(package.snapshot.tasks), budgets.tasks),
        "attempts": (len(package.snapshot.runs), budgets.attempts),
        "compressed package": (package.index_bytes + package.blob_bytes, budgets.package_bytes),
        "expanded blobs": (package.raw_blob_bytes, budgets.expanded_blob_bytes),
    }
    for name, (actual, maximum) in limits.items():
        if actual > maximum:
            raise PublishError(f"Server {name} budget exceeded ({actual:,} > {maximum:,}).")


@contextmanager
def inputs(path: Path):
    if path.is_dir():
        with directory(path) as root, directory("blobs", parent=root) as blobs:
            with regular_file(INDEX, directory=root) as index:
                index_data = index.read(INDEX_BYTES + 1)

            def read(name):
                with regular_file(name, directory=blobs) as blob:
                    return blob.read(CHUNK_COMPRESSED_BYTES + 1)

            yield index_data, read
    else:
        with regular_file(path) as handle, bounded_zip(handle) as archive:
            with archive.open(INDEX) as index:
                index_data = index.read(INDEX_BYTES + 1)

            def read(name):
                with archive.open(f"blobs/{name}") as blob:
                    return blob.read(CHUNK_COMPRESSED_BYTES + 1)

            yield index_data, read


class PackageClient:
    def __init__(self, client: Client, account_id: str):
        self.client = client
        self.account_id = account_id

    def receipt(self, data, identity, package=None, consent=None):
        receipt = self.client._receipt(data, identity, package, model=PackageReceipt)
        if receipt.account_id != self.account_id or (
            consent and receipt.consent_version != consent.version
        ):
            raise PublishError("MBP 1.2 receipt belongs to different authorization.")
        if package is not None and receipt.blobs != package.blobs:
            raise PublishError("MBP 1.2 receipt blob count differs from the frozen package.")
        return receipt

    def lookup(self, identity, package=None, consent=None):
        status, data, _ = self.client._request("GET", f"{API}/{quote(identity, safe=':')}")
        if status == 404:
            return None
        if status != 200:
            raise PublishError(f"Publication receipt query failed with HTTP {status}.", status)
        return self.receipt(data, identity, package, consent)

    def deliver(self, path, package, consent, budgets, record):
        check_budget(package, budgets)
        if package.manifest.profile != "public" or not package.snapshot.runs:
            raise PublishError("Publication requires a public package with a terminal attempt.")
        identity = package.bundle_id

        def submit(method, route, data, content_type, limit=64 * 1024, recover=False):
            status, reply, receipt = retrying(
                lambda: self.client._request(
                    method,
                    route,
                    body=data,
                    bundle_id=identity,
                    consent=consent,
                    content_type=content_type,
                    limit=limit,
                ),
                self.client._sleep,
                (lambda: self.lookup(identity, package, consent)) if recover else None,
            )
            if status not in (200, 201, 204):
                raise PublishError(f"MBP 1.2 upload refused with HTTP {status}.", status)
            return reply, receipt

        record(self.client.origin, package, consent, None)
        refs = {
            ref.sha256: (obs.run_id, stream.kind, ref) for obs, stream, ref in referenced(package)
        }
        with inputs(path) as (index, read):
            if read_index(index).bundle_id != identity:
                raise PublishError("The package index changed after validation.")
            body, recovered = submit(
                "POST",
                SESSIONS,
                index,
                "application/zip",
                limit=MAX_BLOBS * 70 + 4096,
                recover=True,
            )
            if recovered:
                record(self.client.origin, package, consent, recovered)
                return recovered
            try:
                response = json.loads(body, object_pairs_hook=unique_keys)
                if isinstance(response, dict) and "receipt_id" in response:
                    receipt = self.receipt(body, identity, package, consent)
                    record(self.client.origin, package, consent, receipt)
                    return receipt
                session = Session.model_validate(response)
            except (ValueError, ValidationError, RecursionError):
                raise PublishError("Invalid MBP 1.2 upload-session response.") from None
            keys = set(session.missing_blobs)
            if (
                session.bundle_id != identity
                or len(keys) != len(session.missing_blobs)
                or not keys <= refs.keys()
            ):
                raise PublishError("The server requested blobs outside the frozen package.")
            route = f"{SESSIONS}/{session.upload_id}"
            for sha in sorted(keys):
                run_id, stream, ref = refs[sha]
                body = read(chunk_name(sha))
                if len(body) > budgets.blob_bytes:
                    raise PublishError("A compressed blob exceeds the server's negotiated budget.")
                for _ in read_chunk(body, ref, run_id, stream):
                    pass
                submit("PUT", f"{route}/blobs/{sha}", body, "application/zstd")
            body, recovered = submit(
                "POST", f"{route}/commit", b"{}", "application/json", recover=True
            )
        receipt = recovered or self.receipt(body, identity, package, consent)
        record(self.client.origin, package, consent, receipt)
        return receipt
