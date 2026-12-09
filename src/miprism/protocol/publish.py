"""HTTP client for publishing immutable MBP snapshots."""

import http.client
import ipaddress
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Literal
from urllib.parse import quote, urlsplit

from pydantic import ValidationError

from miprism.protocol.bundle import MAX_ZIP_BYTES, Bundle, validate_bundle
from miprism.protocol.canonical import unique_keys
from miprism.protocol.models import UUID, Digest, Text, Timestamp, UInt, WireModel

API = "/api/v1/bundles"
ACCOUNT_API = "/api/v1/auth/me"
MAX_RESPONSE = 64 * 1024


class Consent(WireModel):
    version: Text
    confirmed_at: Timestamp


class Accepted(WireModel):
    tasks: UInt
    runs: UInt
    environments: UInt


class Receipt(WireModel):
    bundle_id: Digest
    experiment_id: UUID
    receipt_id: Text
    received_at: Timestamp
    publication_state: Literal["published", "pending_review", "rejected", "withdrawn"]
    accepted: Accepted
    experiment_url: Text | None


class PublicationAccount(WireModel):
    account_id: UUID
    consent_version: Text
    terms_url: Text


class PublishError(RuntimeError):
    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def retry_after(header: str | None) -> float:
    if header is None:
        return 0.0
    if header.isdecimal() and len(header) <= 10:
        return float(header)
    try:
        date = parsedate_to_datetime(header)
        return max(0.0, (date.astimezone(UTC) - datetime.now(UTC)).total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 0.0


def origin_for(server: str, *, loopback: bool = False) -> str:
    url = urlsplit(server)
    trusted_scheme = url.scheme == "https"
    if loopback and url.scheme == "http" and url.hostname:
        try:
            trusted_scheme = ipaddress.ip_address(url.hostname).is_loopback
        except ValueError:
            pass
    if (
        not trusted_scheme
        or not url.hostname
        or url.username
        or url.password
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise PublishError("A publication server must be an HTTPS origin.")
    port = url.port or (443 if url.scheme == "https" else 80)
    hostname = url.hostname.lower()
    host = f"[{hostname}]" if ":" in hostname else hostname
    if (url.scheme, port) not in {("https", 443), ("http", 80)}:
        host = f"{host}:{port}"
    return f"{url.scheme}://{host}"


def http_request(origin, method, route, *, body=None, headers=None, limit=MAX_RESPONSE):
    server = urlsplit(origin)
    connection_type = http.client.HTTPSConnection if server.scheme == "https" else http.client.HTTPConnection
    connection = connection_type(server.hostname, server.port, timeout=30)
    try:
        connection.request(method, route, body=body, headers=headers or {})
        response = connection.getresponse()
        header = response.getheader("Retry-After")
        data = response.read(limit + 1)
        if len(data) > limit:
            raise PublishError("Publication response exceeds its size limit.", response.status)
        return response.status, data, header
    finally:
        connection.close()


class Client:
    def __init__(
        self,
        server: str,
        token: str,
        *,
        allow_loopback_http: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.origin = origin_for(server, loopback=allow_loopback_http)
        if re.fullmatch(r"[A-Za-z0-9._~+/-]+={0,2}", token) is None or len(token) > 4096:
            raise PublishError("Invalid publish-scoped token format.")
        self._token = token
        self._sleep = sleep

    def _request(
        self, method: str, route: str, *, bundle_id: str | None = None,
        consent: Consent | None = None, body: bytes | None = None,
        content_type: str = "application/zip", limit: int = MAX_RESPONSE,
    ):
        headers = {"Authorization": f"Bearer {self._token}"}
        if body is not None and bundle_id is not None and consent is not None:
            headers.update({
                "Content-Type": content_type,
                "Idempotency-Key": bundle_id,
                "Miprism-Consent-Version": consent.version,
            })
        return http_request(self.origin, method, route, body=body, headers=headers, limit=limit)

    def _receipt(self, data: bytes, bundle_id: str, bundle: Bundle | None = None, *, model=Receipt) -> Receipt:
        try:
            value = model.model_validate(json.loads(data, object_pairs_hook=unique_keys))
        except (ValueError, ValidationError, RecursionError):
            raise PublishError("Server returned an invalid publication receipt.") from None
        if value.bundle_id != bundle_id:
            raise PublishError("Publication receipt does not match the validated snapshot.")
        if bundle is not None:
            accepted = value.accepted
            snapshot = bundle.snapshot
            expected = (len(snapshot.tasks), len(snapshot.runs), len(snapshot.environments))
            if (
                value.experiment_id != snapshot.experiment.experiment_id
                or (accepted.tasks, accepted.runs, accepted.environments) != expected
            ):
                raise PublishError("Publication receipt does not match the validated snapshot.")
        if value.publication_state == "published":
            if value.experiment_url is None:
                raise PublishError("Published receipt is missing the experiment URL.")
            url = urlsplit(value.experiment_url)
            if (
                origin_for(f"{url.scheme}://{url.netloc}", loopback=self.origin.startswith("http:"))
                != self.origin
            ):
                raise PublishError("Publication receipt URL belongs to another origin.")
        elif value.experiment_url is not None:
            raise PublishError("A nonpublic receipt cannot contain a public experiment URL.")
        return value

    def lookup(self, bundle: Bundle) -> Receipt | None:
        return self.lookup_id(bundle.bundle_id, bundle=bundle)

    def lookup_id(self, bundle_id: str, *, bundle: Bundle | None = None) -> Receipt | None:
        route = f"{API}/{quote(bundle_id, safe=':')}"
        status, data, _ = self._request("GET", route)
        if status == 200:
            return self._receipt(data, bundle_id, bundle)
        if status == 404:
            return None
        raise PublishError(f"Publication receipt query failed with HTTP {status}.", status)

    def account(self) -> PublicationAccount:
        status, data, _ = self._request("GET", ACCOUNT_API)
        if status != 200:
            raise PublishError(f"Publication authentication failed with HTTP {status}.", status)
        try:
            return PublicationAccount.model_validate(json.loads(data, object_pairs_hook=unique_keys))
        except (ValueError, ValidationError, RecursionError):
            raise PublishError("Server returned invalid publication account information.") from None

    def deliver(
        self,
        path: Path,
        consent: Consent,
        record: Callable[[str, Bundle, Consent, Receipt | None], None],
    ) -> Receipt:
        with path.open("rb") as handle:
            body = handle.read(MAX_ZIP_BYTES + 1)
        bundle = validate_bundle(body)
        if bundle.manifest.profile != "public" or not bundle.snapshot.runs:
            raise PublishError(
                "Publication requires a public bundle with at least one terminal attempt."
            )
        record(self.origin, bundle, consent, None)
        for attempt in range(3):
            header = None
            try:
                status, data, header = self._request(
                    "POST", API, bundle_id=bundle.bundle_id, consent=consent, body=body
                )
            except (OSError, http.client.HTTPException):
                status, data = 0, b""
            if status == 200 or status == 201:
                receipt = self._receipt(data, bundle.bundle_id, bundle)
                record(self.origin, bundle, consent, receipt)
                return receipt
            uncertain = status == 0 or 500 <= status <= 599
            if uncertain:
                try:
                    receipt = self.lookup(bundle)
                except (OSError, http.client.HTTPException):
                    receipt = None
                except PublishError as exc:
                    if exc.status != 429 and not (
                        exc.status is not None and 500 <= exc.status <= 599
                    ):
                        raise
                    receipt = None
                if receipt is not None:
                    record(self.origin, bundle, consent, receipt)
                    return receipt
            if not uncertain and status != 429:
                if status == 403:
                    raise PublishError(
                        "Publication authorization was refused. Check your invitation, token, "
                        "and current terms before retrying.",
                        status,
                    )
                raise PublishError(f"Publication rejected with HTTP {status}.", status)
            delay = max(2**attempt, retry_after(header))
            if attempt == 2 or delay > 30:
                break
            self._sleep(delay)
        raise PublishError("Publication outcome is unconfirmed. Retry the same frozen bundle.")
