"""Replace a database with a snapshot.

`db_path` holds a complete database at every moment: the old one until the
atomic rename, the snapshot after it. An interrupted restore therefore needs no
recovery step, only another run. The current database does not have to be
readable, because replacing a damaged one is the main reason to restore.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .database import acquire_lock, connect, copy_database, fsync, make_private_dir
from .embedding import ModelManifest


def restore(db_path: Path, snapshot: Path, manifest: ModelManifest) -> Path | None:
    """Install `snapshot` at `db_path`.

    Returns the directory that keeps a copy of the replaced files, or None when
    there was no database before.
    """
    db_path = db_path.resolve()  # the lock and the log files are next to the real file
    if not snapshot.is_file():
        raise FileNotFoundError(f"snapshot not found: {snapshot}")
    if db_path.exists() and db_path.samefile(snapshot):
        raise ValueError("the snapshot is the database itself")
    make_private_dir(db_path.parent)

    with acquire_lock(db_path, exclusive=True):
        for leftover in db_path.parent.glob(f"{db_path.name}.restoring-*"):
            leftover.unlink()
        incoming = db_path.with_name(f"{db_path.name}.restoring-{uuid.uuid4().hex[:8]}")
        with contextlib.closing(connect(snapshot)) as source:
            copy_database(source, incoming, manifest)

        replaced = _keep_current(db_path)
        # SQLite would apply an old log to the new file.
        _drop_logs(db_path)
        os.replace(incoming, db_path)
        fsync(db_path.parent)
    return replaced


def _keep_current(db_path: Path) -> Path | None:
    files = [p for suffix in ("", "-wal", "-journal") if (p := Path(f"{db_path}{suffix}")).exists()]
    if not files:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    keep_dir = db_path.parent / f"replaced-{stamp}-{uuid.uuid4().hex[:8]}"
    keep_dir.mkdir(mode=0o700)
    for path in files:
        kept = keep_dir / path.name
        shutil.copy2(path, kept)
        fsync(kept)
    fsync(keep_dir)
    return keep_dir


def _drop_logs(db_path: Path) -> None:
    # Merge the log first, so that a crash before the rename loses nothing. A
    # damaged database cannot be merged; its files are already kept.
    if db_path.exists():
        with contextlib.suppress(sqlite3.Error), contextlib.closing(sqlite3.connect(db_path)) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    for suffix in ("-wal", "-shm", "-journal"):
        Path(f"{db_path}{suffix}").unlink(missing_ok=True)
