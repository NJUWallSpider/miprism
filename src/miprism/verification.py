import os
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

type FingerprintKey = tuple[str, str, str]
type Fingerprint = tuple[int, str]


def file_stamp(info: os.stat_result) -> str:
    # ctime catches edits that preserve both the length and mtime.
    return f"{info.st_dev}:{info.st_ino}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}"


def index_path() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state")
    return base.expanduser() / "miprism" / "fingerprints.sqlite3"


def load_fingerprints(keys: Iterable[FingerprintKey]) -> dict[FingerprintKey, Fingerprint]:
    path = index_path()
    try:
        info = path.stat()
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            return {}
        with closing(
            sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=0.2)
        ) as db:
            found = {}
            for key in keys:
                row = db.execute(
                    "SELECT size, sha256 FROM fingerprints WHERE path=? AND member=? AND stamp=?",
                    key,
                ).fetchone()
                if row and isinstance(row[0], int) and row[0] > 0 and isinstance(row[1], str):
                    if re.fullmatch(r"[a-f0-9]{64}", row[1]):
                        found[key] = row
            return found
    except (OSError, sqlite3.Error):
        return {}


def remember_fingerprints(items: list[tuple[FingerprintKey, Fingerprint]]) -> None:
    if not items:
        return
    path = index_path()
    try:
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=0.2)) as db, db:
            db.execute("""
                CREATE TABLE IF NOT EXISTS fingerprints (
                    path TEXT NOT NULL, member TEXT NOT NULL, stamp TEXT NOT NULL,
                    size INTEGER NOT NULL, sha256 TEXT NOT NULL, PRIMARY KEY (path, member)
                )
            """)
            db.executemany(
                """
                INSERT INTO fingerprints VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(path, member) DO UPDATE
                SET stamp=excluded.stamp, size=excluded.size, sha256=excluded.sha256
            """,
                ((*key, *digest) for key, digest in items),
            )
    except (OSError, sqlite3.Error, OverflowError):
        # The index is optional. An unavailable index only requires rereading data next time.
        pass
