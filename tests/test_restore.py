from __future__ import annotations

import os
import shutil
import sqlite3
import unittest
from pathlib import Path
from unittest import mock

from common import TempDirTestCase, embedding

from agentic_memory.database import DatabaseBusyError, IncompatibleDatabaseError
from agentic_memory.restore import restore
from agentic_memory.store import BACKUPS_KEPT


class RestoreTests(TempDirTestCase):
    """The snapshot holds "snapshot lesson"; the live database also holds "newer lesson"."""

    def setUp(self) -> None:
        super().setUp()
        store = self.open_store()
        store.lesson_upsert(title="snapshot lesson", content="in both")
        self.snapshot = store.backup(self.tmp / "backups")
        store.lesson_upsert(title="newer lesson", content="only in the live database")
        store.close()

    def restore(self, snapshot: Path | None = None) -> Path | None:
        return restore(self.db_path, snapshot or self.snapshot, embedding().manifest)

    def titles(self, path: Path | None = None) -> list[str]:
        store = self.open_store(path, activate=False)
        try:
            self.assertEqual(store.state, "active")
            return sorted(lesson["title"] for lesson in store.list_lessons())
        finally:
            store.close()

    def leave_unmerged_wal(self) -> None:
        """Put the files on disk that a killed process leaves behind."""
        store = self.open_store()
        store.lesson_upsert(title="wal lesson", content="only in the write-ahead log")
        crashed = self.tmp / "crashed"
        crashed.mkdir()
        for suffix in ("", "-wal"):
            shutil.copy(f"{self.db_path}{suffix}", crashed)
        store.close()
        for path in crashed.iterdir():
            shutil.copy(path, self.db_path.parent)
        self.assertGreater(Path(f"{self.db_path}-wal").stat().st_size, 0)

    def test_restore_replaces_the_database_and_keeps_the_old_one(self) -> None:
        replaced = self.restore()
        self.assertEqual(self.titles(), ["snapshot lesson"])
        self.assertEqual(self.titles(replaced / self.db_path.name), ["newer lesson", "snapshot lesson"])
        self.assertEqual(self.db_path.stat().st_mode & 0o777, 0o600)

    def test_backups_made_before_a_restore_still_count_as_old_ones(self) -> None:
        for _ in range(2):
            store = self.open_store()
            for _ in range(BACKUPS_KEPT):
                newest = store.backup(self.snapshot.parent)
            store.close()
            self.restore(newest)
        self.assertEqual(len(list(self.snapshot.parent.iterdir())), BACKUPS_KEPT)

    def test_restored_database_can_be_searched(self) -> None:
        self.restore()
        self.assertEqual(self.open_store().lesson_search("snapshot lesson")[0]["title"], "snapshot lesson")

    def test_old_write_ahead_log_is_not_replayed_on_the_snapshot(self) -> None:
        self.leave_unmerged_wal()
        replaced = self.restore()
        self.assertEqual(self.titles(), ["snapshot lesson"])
        self.assertIn("wal lesson", self.titles(replaced / self.db_path.name))

    def test_damaged_database_can_be_replaced(self) -> None:
        # Its log is intact but can no longer be merged, so it must be removed.
        self.leave_unmerged_wal()
        self.db_path.write_bytes(b"garbage" * 2000)
        replaced = self.restore()
        self.assertEqual(self.titles(), ["snapshot lesson"])
        self.assertEqual((replaced / self.db_path.name).read_bytes(), b"garbage" * 2000)

    def test_journal_of_a_deleted_database_is_not_applied_to_the_snapshot(self) -> None:
        # A journal with a valid header, left by a process killed while it wrote.
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=DELETE")
        conn.execute("PRAGMA cache_size=1")
        conn.execute("BEGIN IMMEDIATE")
        conn.execute("UPDATE lesson_revisions SET content = content || hex(randomblob(50000))")
        journal = Path(f"{self.db_path}-journal")
        left_behind = journal.read_bytes()
        conn.rollback()
        conn.close()
        self.assertTrue(left_behind.startswith(b"\xd9\xd5\x05\xf9"))
        journal.write_bytes(left_behind)
        self.db_path.unlink()

        replaced = self.restore()
        self.assertEqual(self.titles(), ["snapshot lesson"])
        self.assertEqual([p.name for p in replaced.iterdir()], [journal.name])

    def test_symlinked_database(self) -> None:
        self.leave_unmerged_wal()
        real, self.db_path = self.db_path, self.tmp / "link.sqlite3"
        self.db_path.symlink_to(real)
        store = self.open_store(real)
        with self.assertRaises(DatabaseBusyError):
            self.restore()
        store.close()
        replaced = self.restore()
        self.assertTrue(self.db_path.is_symlink())
        self.assertEqual(self.titles(real), ["snapshot lesson"])
        self.assertIn("wal lesson", self.titles(replaced / real.name))

    def test_restore_on_a_new_machine(self) -> None:
        self.db_path = self.tmp / "new" / "lessons.sqlite3"
        self.assertIsNone(self.restore())
        self.assertEqual(self.titles(), ["snapshot lesson"])

    def test_interrupted_restore_loses_nothing_and_can_be_repeated(self) -> None:
        self.leave_unmerged_wal()
        everything = ["newer lesson", "snapshot lesson", "wal lesson"]
        for step in ("restore.copy_database", "restore._keep_current", "restore._drop_logs", "restore.os.replace"):
            with (
                self.subTest(interrupted_at=step),
                mock.patch(f"agentic_memory.{step}", side_effect=KeyboardInterrupt),
                self.assertRaises(KeyboardInterrupt),
            ):
                self.restore()
            self.assertEqual(self.titles(), everything)
        self.restore()
        self.assertEqual(self.titles(), ["snapshot lesson"])
        self.assertEqual(list(self.db_path.parent.glob("*.restoring-*")), [])

    def test_unusable_snapshots_are_refused_and_change_nothing(self) -> None:
        empty, garbage, foreign = (self.tmp / name for name in ("empty", "garbage", "foreign"))
        empty.touch()
        garbage.write_bytes(b"not a database" * 100)
        conn = sqlite3.connect(foreign)
        conn.execute("CREATE TABLE customers(id)")
        conn.commit()
        conn.close()
        for snapshot, error in (
            (empty, IncompatibleDatabaseError),
            (garbage, sqlite3.DatabaseError),
            (foreign, IncompatibleDatabaseError),
            (self.tmp / "missing", FileNotFoundError),
            (self.db_path, ValueError),
        ):
            with self.subTest(snapshot=snapshot.name), self.assertRaises(error):
                self.restore(snapshot)
        self.assertEqual(self.titles(), ["newer lesson", "snapshot lesson"])
        self.assertEqual([p for p in os.listdir(self.db_path.parent) if "restoring" in p or "replaced" in p], [])

    def test_open_store_and_restore_exclude_each_other(self) -> None:
        store = self.open_store()
        with self.assertRaisesRegex(DatabaseBusyError, "stop every agentic-memory server"):
            self.restore()
        store.close()

        def open_during_restore(*args) -> None:
            with self.assertRaisesRegex(DatabaseBusyError, "restore is running"):
                self.open_store()

        with mock.patch("agentic_memory.restore._drop_logs", side_effect=open_during_restore) as drop:
            self.restore()
        drop.assert_called_once()


if __name__ == "__main__":
    unittest.main()
