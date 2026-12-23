"""SQLite plumbing: process locks, connections, schema, and verified copies."""

from __future__ import annotations

import contextlib
import fcntl
import os
import sqlite3
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

import sqlite_vec

from .embedding import ModelManifest

SCHEMA_VERSION = 1
BUSY_SECONDS = 5

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
  key TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS lessons (
  id TEXT PRIMARY KEY,
  current_revision INTEGER NOT NULL,
  created_at TEXT NOT NULL,
  archived_at TEXT
);
CREATE TABLE IF NOT EXISTS lesson_revisions (
  lesson_id TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
  revision INTEGER NOT NULL,
  title TEXT NOT NULL,
  content TEXT NOT NULL,
  why TEXT NOT NULL,
  how_to_apply TEXT NOT NULL,
  tags TEXT NOT NULL,
  source TEXT NOT NULL,
  payload_hash TEXT NOT NULL,
  created_at TEXT NOT NULL,
  PRIMARY KEY (lesson_id, revision)
);
CREATE INDEX IF NOT EXISTS idx_revisions_payload ON lesson_revisions(payload_hash);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY,
  lesson_id TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
  text TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_lesson ON chunks(lesson_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(embedding float[{dim}]);
"""


class DatabaseBusyError(RuntimeError):
    """Another process holds the database in a way that excludes this operation."""


class IncompatibleDatabaseError(RuntimeError):
    """The file is not an agentic-memory database this version can use."""


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def make_private_dir(path: Path) -> None:
    """Create a directory only its owner can read. An existing one is left as it is."""
    path.mkdir(parents=True, exist_ok=True, mode=0o700)


# -- process locks ------------------------------------------------------------


def acquire_lock(db_path: Path, *, exclusive: bool) -> IO[str]:
    """Take the lock that keeps restore away from processes using the database.

    Every open store holds it shared, from before the database is opened until
    after it is closed. Restore holds it exclusively. Close the returned file to
    release the lock; the system also releases it when the process dies.
    """
    lock_file = open(f"{db_path}.lock", "a", opener=lambda p, flags: os.open(p, flags, 0o600))  # noqa: SIM115
    try:
        fcntl.flock(lock_file, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
    except OSError as exc:
        lock_file.close()
        raise DatabaseBusyError(
            "the database is in use: stop every agentic-memory server and command that uses it, then retry"
            if exclusive
            else "a restore is running on this database: retry when it has finished"
        ) from exc
    return lock_file


# -- connections and transactions ---------------------------------------------


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, timeout=BUSY_SECONDS, isolation_level=None, check_same_thread=False)
    try:
        if not hasattr(conn, "enable_load_extension"):
            raise RuntimeError(
                "this Python was built without SQLite extension support, which sqlite-vec needs. "
                "Use a uv-managed Python, for example: uv tool install --managed-python ..."
            )
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)
        conn.execute("PRAGMA foreign_keys=ON")
        conn.row_factory = sqlite3.Row
    except BaseException:
        conn.close()
        raise
    return conn


@contextlib.contextmanager
def transaction(conn: sqlite3.Connection, *, write: bool = True) -> Iterator[None]:
    """BEGIN IMMEDIATE serializes writers across processes; a read gets one snapshot."""
    conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


# -- schema -------------------------------------------------------------------


def enable_wal(conn: sqlite3.Connection) -> None:
    """Switch to WAL mode, waiting for other processes that open the database now.

    SQLite does not apply its busy timeout to this switch.
    """
    deadline = time.monotonic() + BUSY_SECONDS
    while True:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            return
        except sqlite3.OperationalError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.02)


def _expected_meta(manifest: ModelManifest) -> dict[str, str]:
    return {
        "schema_version": str(SCHEMA_VERSION),
        "model_hf_repo": manifest.hf_repo,
        "model_hf_revision": manifest.hf_revision,
        "model_embedding_dim": str(manifest.embedding_dim),
    }


def _table_names(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}


def is_empty(conn: sqlite3.Connection) -> bool:
    return not _table_names(conn)


def prepare_schema(conn: sqlite3.Connection, manifest: ModelManifest) -> None:
    """Create the schema in an empty database, then check that it fits this version.

    Creation is one transaction, so an interrupted first start leaves an empty
    file, and two processes that start together agree on one result.
    """
    if is_empty(conn):
        with transaction(conn):
            for statement in _SCHEMA.format(dim=manifest.embedding_dim).split(";"):
                conn.execute(statement)
            initial = {
                **_expected_meta(manifest),
                "database_id": uuid.uuid4().hex[:8],
                "corpus_state": "uninitialized",
                "content_seq": "0",
                "backup_seq": "0",
                "backup_at": "",
                "purge_pending": "0",
            }
            conn.executemany("INSERT OR IGNORE INTO schema_meta(key, value) VALUES (?, ?)", initial.items())
    check_compatible(conn, manifest)


def check_compatible(conn: sqlite3.Connection, manifest: ModelManifest) -> None:
    if not {"schema_meta", "lessons", "lesson_revisions", "chunks"} <= _table_names(conn):
        raise IncompatibleDatabaseError("this file is not an agentic-memory database")
    meta = {row[0]: row[1] for row in conn.execute("SELECT key, value FROM schema_meta")}
    for key, expected in _expected_meta(manifest).items():
        if meta.get(key) != expected:
            raise IncompatibleDatabaseError(
                f"this database does not match the installed agentic-memory: "
                f"{key} is {meta.get(key)!r}, expected {expected!r}"
            )


def check_integrity(conn: sqlite3.Connection) -> None:
    problem = conn.execute("PRAGMA integrity_check(1)").fetchone()[0]
    if problem != "ok":
        raise sqlite3.DatabaseError(f"the database is damaged: {problem}")
    if conn.execute("PRAGMA foreign_key_check").fetchone():
        raise sqlite3.DatabaseError("the database is damaged: a row refers to a missing lesson")


# -- copies -------------------------------------------------------------------


def copy_database(source: sqlite3.Connection, target_path: Path, manifest: ModelManifest) -> None:
    """Write a consistent, verified, self-contained copy of `source` to a new file."""
    os.close(os.open(target_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600))
    try:
        target = connect(target_path)
        try:
            source.backup(target)
            # Without WAL mode the copy is one file that needs no companions.
            target.execute("PRAGMA journal_mode=DELETE")
            check_integrity(target)
            check_compatible(target, manifest)
        finally:
            target.close()
        fsync(target_path)
    except BaseException:
        target_path.unlink(missing_ok=True)
        raise


def fsync(path: Path) -> None:
    """Flush a file, or the entries of a directory, to disk."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
