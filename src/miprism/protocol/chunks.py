"""Canonical MBP event chunks with bounded compression and validation."""

import hashlib
import io
import os
import stat
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path

import zstandard

from miprism.protocol.bundle import BundleError, parse_object
from miprism.protocol.canonical import canonical
from miprism.protocol.observability import (
    CHUNK_BYTES,
    CHUNK_COMPRESSED_BYTES,
    CHUNK_RECORDS,
    EVENT_BYTES,
    ChunkRef,
    Event,
)


@contextmanager
def regular_file(path, *, directory=None):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise OSError("expected a regular file")
        yield handle


def chunk_name(checksum):
    return f"{checksum}.jsonl.zst"


def read_chunk(data: bytes, ref: ChunkRef, run_id: str, kind: str) -> Iterator[Event]:
    file = f"blobs/{chunk_name(ref.sha256)}"
    if not data or len(data) > CHUNK_COMPRESSED_BYTES:
        raise BundleError("limit", "observation chunk compressed size exceeds its limit", file=file)
    try:
        params = zstandard.get_frame_parameters(data)
        if (
            params.content_size != ref.uncompressed_bytes
            or params.window_size > CHUNK_BYTES
            or params.dict_id
        ):
            raise BundleError(
                "limit", "invalid Zstandard content size, dictionary, or window", file=file
            )
        raw = zstandard.ZstdDecompressor().decompress(
            data,
            max_output_size=ref.uncompressed_bytes,
            allow_extra_data=False,
        )
    except zstandard.ZstdError:
        raise BundleError(
            "compression", "invalid or multiple Zstandard frames", file=file
        ) from None
    if len(raw) != ref.uncompressed_bytes or hashlib.sha256(raw).hexdigest() != ref.sha256:
        raise BundleError("checksum", "chunk hash or expanded size differs from index", file=file)
    elapsed = ref.first_elapsed_ns
    seen = 0
    with io.BytesIO(raw) as stream:
        while line := stream.readline(EVENT_BYTES + 1):
            seen += 1
            if len(line) > EVENT_BYTES or seen > ref.records:
                raise BundleError(
                    "limit", "chunk event length or count exceeds its limit", file=file, line=seen
                )
            if not line.endswith(b"\n"):
                raise BundleError("encoding", "JSONL event must end with LF", file=file, line=seen)
            event = parse_object(line[:-1], Event, file, seen)
            if event.run_id != run_id or event.stream != kind:
                raise BundleError(
                    "reference", "chunk mixes run IDs or streams", file=file, line=seen
                )
            if (
                event.seq != ref.first_seq + seen - 1
                or event.elapsed_ns < elapsed
                or (seen == 1 and event.elapsed_ns != elapsed)
            ):
                raise BundleError(
                    "sequence",
                    "event sequence or timestamp differs from chunk index",
                    file=file,
                    line=seen,
                )
            elapsed = event.elapsed_ns
            yield event
    if seen != ref.records or elapsed != ref.last_elapsed_ns:
        raise BundleError("sequence", "chunk count or end timestamp differs from index", file=file)


def write_chunks(folder: Path, events: Iterable[Event]) -> tuple[ChunkRef, ...]:
    compressor = zstandard.ZstdCompressor(level=3, write_checksum=True, write_content_size=True)
    chunks = []
    raw = bytearray()
    first = previous = None
    count = 0

    def flush():
        sha = hashlib.sha256(raw).hexdigest()
        path = folder / chunk_name(sha)
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(compressor.compress(raw))
                handle.flush()
                os.fsync(handle.fileno())
        chunks.append(
            ChunkRef(
                sha256=sha,
                uncompressed_bytes=len(raw),
                records=count,
                first_seq=first.seq,
                last_seq=previous.seq,
                first_elapsed_ns=first.elapsed_ns,
                last_elapsed_ns=previous.elapsed_ns,
            )
        )

    for event in events:
        line = canonical(event) + b"\n"
        if len(line) > EVENT_BYTES:
            raise BundleError("limit", "observation event exceeds line limit")
        if previous and (event.seq != previous.seq + 1 or event.elapsed_ns < previous.elapsed_ns):
            raise BundleError("sequence", "observations must be ordered before chunking")
        if count and (len(raw) + len(line) > CHUNK_BYTES or count >= CHUNK_RECORDS):
            flush()
            raw.clear()
            first = None
            count = 0
        if first is None:
            first = event
        previous = event
        raw.extend(line)
        count += 1
    if count:
        flush()
    return tuple(chunks)
