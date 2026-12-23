from __future__ import annotations

import multiprocessing
import sqlite3
import threading
import unittest
from unittest import mock

from common import CACHE_DIR, TempDirTestCase, embedding

from agentic_memory.database import DatabaseBusyError, IncompatibleDatabaseError
from agentic_memory.embedding import EmbeddingAdapter
from agentic_memory.store import BACKUPS_KEPT, MAX_LESSON_CHARS, LessonStore


def _mode(path) -> int:
    return path.stat().st_mode & 0o777


def _open_and_save(db_path, barrier, results, number: int) -> None:
    barrier.wait()
    try:
        with LessonStore(db_path, EmbeddingAdapter(CACHE_DIR)) as store:
            store.activate()
            results.put(store.lesson_upsert(title=f"Lesson {number}", content=f"From process {number}")["committed"])
    except Exception as exc:
        results.put(repr(exc))


class OpenTests(TempDirTestCase):
    def test_new_database_refuses_use_until_activated(self) -> None:
        store = self.open_store(activate=False)
        for call in (
            lambda: store.lesson_search("anything"),
            lambda: store.lesson_get("id"),
            lambda: store.lesson_archive("id"),
            lambda: store.lesson_upsert(title="t", content="c"),
        ):
            with self.assertRaisesRegex(ValueError, "Run `agentic-memory setup`"):
                call()
        store.activate()
        self.assertEqual(store.lesson_search("anything"), [])

    def test_missing_database_is_reported(self) -> None:
        with self.assertRaisesRegex(FileNotFoundError, "agentic-memory setup"):
            LessonStore(self.db_path, embedding(), create_if_missing=False)
        self.assertFalse(self.db_path.parent.exists())

    def test_files_are_private_and_existing_directories_are_left_alone(self) -> None:
        self.open_store()
        self.assertEqual(_mode(self.db_path.parent), 0o700)
        for path in self.db_path.parent.iterdir():
            self.assertEqual(_mode(path), 0o600, path)

        shared = self.tmp / "shared"
        shared.mkdir()
        shared.chmod(0o755)
        self.open_store(shared / "lessons.sqlite3")
        self.assertEqual(_mode(shared), 0o755)

    def test_reopening_keeps_state(self) -> None:
        self.open_store().close()
        self.assertEqual(self.open_store(activate=False).state, "active")

    def test_empty_file_from_an_interrupted_start_is_initialized(self) -> None:
        self.db_path.parent.mkdir()
        self.db_path.touch()
        with self.assertRaisesRegex(FileNotFoundError, "agentic-memory setup"):
            LessonStore(self.db_path, embedding(), create_if_missing=False)
        self.assertEqual(self.db_path.stat().st_size, 0)
        self.assertTrue(self.open_store().lesson_upsert(title="t", content="c")["committed"])

    def test_foreign_database_is_refused_and_not_changed(self) -> None:
        self.db_path.parent.mkdir()
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("CREATE TABLE customers(id)")
        conn.close()
        self.db_path.chmod(0o644)
        with self.assertRaisesRegex(IncompatibleDatabaseError, "not an agentic-memory database"):
            LessonStore(self.db_path, embedding())
        self.assertEqual(_mode(self.db_path), 0o644)
        conn = sqlite3.connect(self.db_path)
        self.assertEqual(conn.execute("SELECT name FROM sqlite_master").fetchall(), [("customers",)])
        conn.close()

    def test_other_schema_or_model_is_refused(self) -> None:
        for key in ("schema_version", "model_hf_revision"):
            path = self.tmp / f"{key}.sqlite3"
            store = self.open_store(path)
            store._conn.execute("UPDATE schema_meta SET value = 'other' WHERE key = ?", (key,))
            store.close()
            with self.assertRaisesRegex(IncompatibleDatabaseError, key):
                LessonStore(path, embedding())

    def test_opening_waits_while_another_process_blocks_the_switch_to_wal(self) -> None:
        self.open_store().close()
        other = sqlite3.connect(self.db_path, check_same_thread=False)
        self.addCleanup(other.close)
        other.execute("PRAGMA journal_mode=DELETE")
        other.execute("BEGIN")
        other.execute("SELECT * FROM lessons").fetchall()
        release = threading.Timer(0.3, other.rollback)
        release.start()
        store = self.open_store(activate=False)
        release.join()
        self.assertEqual(store._conn.execute("PRAGMA journal_mode").fetchone()[0], "wal")

    def test_processes_that_start_together_share_one_database(self) -> None:
        context = multiprocessing.get_context("spawn")
        barrier, results = context.Barrier(4), context.Queue()
        processes = [context.Process(target=_open_and_save, args=(self.db_path, barrier, results, n)) for n in range(4)]
        for process in processes:
            process.start()
        outcomes = [results.get(timeout=60) for _ in processes]
        for process in processes:
            process.join()
        self.assertEqual(outcomes, [True] * 4)
        self.assertEqual(self.open_store().stats()["lessons"], 4)


class UpsertTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.store = self.open_store()

    def test_create_then_read(self) -> None:
        saved = self.store.lesson_upsert(
            title=" Title ", content="Content", why="Why", how_to_apply="How", tags=["b", "a", " a ", ""], source="PR 7"
        )
        self.assertEqual((saved["committed"], saved["revision"]), (True, 1))
        lesson = self.store.lesson_get(saved["id"])
        self.assertEqual(lesson["title"], "Title")
        self.assertEqual(lesson["tags"], ["a", "b"])
        self.assertEqual((lesson["why"], lesson["how_to_apply"], lesson["source"]), ("Why", "How", "PR 7"))
        self.assertEqual((lesson["found"], lesson["archived"]), (True, False))

    def test_update_keeps_omitted_fields_and_clears_empty_ones(self) -> None:
        id = self.store.lesson_upsert(title="T", content="old", why="W", tags=["x"], source="S")["id"]
        self.assertEqual(self.store.lesson_upsert(id=id, expected_revision=1, content="new", why="")["revision"], 2)
        lesson = self.store.lesson_get(id)
        self.assertEqual((lesson["title"], lesson["content"], lesson["why"]), ("T", "new", ""))
        self.assertEqual((lesson["tags"], lesson["source"]), (["x"], "S"))
        self.assertEqual(self.store.lesson_get(id, revision=1)["content"], "old")
        self.assertEqual(self.store.lesson_get(id, revision=1)["current_revision"], 2)

    def test_retries_do_not_write_twice(self) -> None:
        first = self.store.lesson_upsert(title="T", content="C", tags=["a", "b"])
        again = self.store.lesson_upsert(title="T", content="C", tags=["b", "a"])
        self.assertEqual((again["id"], again["revision"], again["reason"]), (first["id"], 1, "already_saved"))

        update = {"id": first["id"], "expected_revision": 1, "content": "C2"}
        self.assertEqual(self.store.lesson_upsert(**update)["revision"], 2)
        again = self.store.lesson_upsert(**update)
        self.assertEqual((again["committed"], again["revision"], again["reason"]), (True, 2, "already_saved"))
        self.assertEqual(self.store.stats()["changes_since_backup"], 2)

    def test_conflicts_are_answers_that_say_what_to_do(self) -> None:
        id = self.store.lesson_upsert(title="T", content="C")["id"]
        self.store.lesson_upsert(id=id, expected_revision=1, content="C2")
        self.store.lesson_upsert(id=id, expected_revision=2, content="C3")
        stale = self.store.lesson_upsert(id=id, expected_revision=1, content="mine")
        self.assertEqual((stale["committed"], stale["reason"], stale["current_revision"]), (False, "stale_revision", 3))
        ahead = self.store.lesson_upsert(id=id, expected_revision=9, content="mine")
        self.assertEqual(ahead["reason"], "stale_revision")
        missing = self.store.lesson_upsert(id="nope", expected_revision=1, content="mine")
        self.assertEqual((missing["committed"], missing["reason"]), (False, "not_found"))

    def test_invalid_input(self) -> None:
        for kwargs, message in (
            ({"title": "T"}, "must not be empty"),
            ({"title": "T", "content": " \0 "}, "must not be empty"),
            ({"title": "T", "content": "\u200b" * 3, "id": "x"}, "go together"),
            ({"title": "T", "content": "C", "expected_revision": 1}, "go together"),
            ({"title": "T", "content": "C", "tags": "a,b"}, "list of strings"),
            ({"title": "T", "content": "C" * MAX_LESSON_CHARS}, "limit is"),
            ({"title": "T", "content": "C", "tags": ["t" * MAX_LESSON_CHARS]}, "limit is"),
        ):
            with self.subTest(kwargs=str(kwargs)[:60]), self.assertRaisesRegex(ValueError, message):
                self.store.lesson_upsert(**kwargs)
        self.assertEqual(self.store.stats()["lessons"], 0)

    def test_failure_while_writing_leaves_nothing_behind(self) -> None:
        id = self.store.lesson_upsert(title="T", content="original text")["id"]
        with (
            mock.patch.object(self.store, "_index", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.store.lesson_upsert(id=id, expected_revision=1, content="half written")
        self.assertEqual(self.store.lesson_get(id)["content"], "original text")
        self.assertEqual(self.store.lesson_search("original text")[0]["id"], id)

    def test_similar_lessons_are_pointed_out(self) -> None:
        first = self.store.lesson_upsert(
            title="Run migrations before starting the API", content="The server crashes when the schema is stale."
        )
        self.assertNotIn("similar", first)
        other = self.store.lesson_upsert(title="Use Decimal for prices", content="Floats round wrongly.")
        self.assertNotIn("similar", other)
        second = self.store.lesson_upsert(
            title="Start the API only after the database migrations", content="A stale schema makes the server crash."
        )
        self.assertEqual([(s["id"], s["revision"]) for s in second["similar"]], [(first["id"], 1)])

    def test_concurrent_updates_have_one_winner(self) -> None:
        id = self.store.lesson_upsert(title="T", content="C")["id"]
        stores = [self.store, self.open_store()]
        barrier, results = threading.Barrier(2), []

        def update(store: LessonStore, n: int) -> None:
            barrier.wait()
            results.append(store.lesson_upsert(id=id, expected_revision=1, content=f"from {n}"))

        threads = [threading.Thread(target=update, args=(s, n)) for n, s in enumerate(stores)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(sorted(r["committed"] for r in results), [False, True])
        self.assertEqual(next(r["reason"] for r in results if not r["committed"]), "stale_revision")

    def test_concurrent_creates_of_one_lesson_agree(self) -> None:
        stores = [self.store, self.open_store()]
        barrier, results = threading.Barrier(2), []

        def create(store: LessonStore) -> None:
            barrier.wait()
            results.append(store.lesson_upsert(title="Same", content="lesson"))

        threads = [threading.Thread(target=create, args=(s,)) for s in stores]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertTrue(all(r["committed"] for r in results))
        self.assertEqual(len({r["id"] for r in results}), 1)


class SearchTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.store = self.open_store()

    def test_only_the_current_revision_is_searched(self) -> None:
        id = self.store.lesson_upsert(title="Port", content="The service listens on zanzibar.")["id"]
        self.store.lesson_upsert(id=id, expected_revision=1, content="The service listens on 8080.")
        self.assertEqual(self.store.lesson_search("zanzibar"), [])
        (hit,) = self.store.lesson_search("which port does the service listen on")
        self.assertEqual((hit["id"], hit["revision"]), (id, 2))
        self.assertEqual(hit["snippet"], "The service listens on 8080.")

    def test_long_lesson_appears_once(self) -> None:
        self.store.lesson_upsert(title="Long", content="The deploy script needs the VPN. " * 100)
        self.assertEqual(len(self.store.lesson_search("deploy script VPN", limit=10)), 1)

    def test_fts_syntax_in_a_query_is_plain_text(self) -> None:
        id = self.store.lesson_upsert(title="Ticket", content='Fixed in OPS-77: the "quoted" value.')["id"]
        self.assertEqual(self.store.lesson_search("OPS-77")[0]["id"], id)
        for query in ('"', "(", "*", "NEAR(", "a:b", "x AND", "OR", "-", "nul\0byte", '"quoted"', "🙂"):
            with self.subTest(query=query):
                self.store.lesson_search(query)

    def test_common_words_alone_do_not_match(self) -> None:
        for n in range(8):
            self.store.lesson_upsert(title=f"Topic {n}", content=f"This is the note about subject number {n}.")
        id = self.store.lesson_upsert(title="Proxy", content="This is the note about OPS-9.")["id"]
        self.assertLess(max((r["score"] for r in self.store.lesson_search("the")), default=0), 0.5)
        best = self.store.lesson_search("OPS-9")[0]
        self.assertEqual(best["id"], id)
        self.assertGreater(best["score"] - best["cosine_similarity"], 0.45)

    def test_scores_are_exact_beyond_the_nearest_neighbours(self) -> None:
        self.store.lesson_upsert(title="Bread", content="Knead the dough for ten minutes.")
        self.store.lesson_upsert(title="Ticket", content="OPS-1 was a network problem.")
        exact = {r["id"]: r for r in self.store.lesson_search("OPS-1 dough")}
        with mock.patch("agentic_memory.store.MAX_NEIGHBOURS", 1):
            self.assertEqual({r["id"]: r for r in self.store.lesson_search("OPS-1 dough")}, exact)
        self.assertEqual(len(exact), 2)

    def test_tag_filter(self) -> None:
        a = self.store.lesson_upsert(title="Invoices", content="Use integer cents.", tags=["Billing"])["id"]
        self.store.lesson_upsert(title="Refunds", content="Use integer cents too.", tags=["other"])
        self.assertEqual([r["id"] for r in self.store.lesson_search("integer cents", tag="billing")], [a])
        self.assertEqual([r["id"] for r in self.store.lesson_search("sourdough bread", tag="billing")], [a])
        self.assertEqual(self.store.lesson_search("integer cents", tag="none"), [])

    def test_invalid_arguments(self) -> None:
        for limit in (0, 11):
            with self.assertRaisesRegex(ValueError, "limit"):
                self.store.lesson_search("x", limit=limit)
        for query in ("", " \0 "):
            with self.assertRaisesRegex(ValueError, "query"):
                self.store.lesson_search(query)


class ArchiveAndPurgeTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.store = self.open_store()

    def test_archive_hides_and_update_brings_back(self) -> None:
        id = self.store.lesson_upsert(title="Proxy", content="Use the corporate proxy.")["id"]
        for _ in range(2):
            self.assertEqual(self.store.lesson_archive(id), {"committed": True, "id": id, "archived": True})
        self.assertEqual(self.store.lesson_search("corporate proxy"), [])
        self.assertEqual(self.store.list_lessons(), [])
        self.assertEqual([r["id"] for r in self.store.list_lessons(archived=True)], [id])
        self.assertTrue(self.store.lesson_get(id)["archived"])
        self.assertEqual(self.store.stats()["archived_lessons"], 1)

        self.assertEqual(self.store.lesson_upsert(id=id, expected_revision=1)["revision"], 2)
        self.assertEqual(self.store.lesson_search("corporate proxy")[0]["id"], id)
        self.assertEqual(self.store.lesson_archive("nope")["reason"], "not_found")

    def test_corrected_or_archived_text_does_not_come_back_as_a_new_lesson(self) -> None:
        first = {"title": "Port", "content": "The port is 80."}
        id = self.store.lesson_upsert(**first)["id"]
        self.store.lesson_upsert(id=id, expected_revision=1, content="The port is 8080.")
        old = self.store.lesson_upsert(**first)
        self.assertEqual((old["committed"], old["reason"]), (False, "superseded"))
        self.assertEqual((old["id"], old["current_revision"]), (id, 2))

        self.store.lesson_archive(id)
        for text in (first, first | {"content": "The port is 8080."}):
            again = self.store.lesson_upsert(**text)
            self.assertEqual((again["committed"], again["reason"], again["id"]), (False, "archived", id))
        self.assertEqual(self.store.stats()["lessons"], 0)

    def test_an_active_lesson_wins_over_an_old_version_of_another(self) -> None:
        text = {"title": "T", "content": "first text"}
        changed = self.store.lesson_upsert(**text)["id"]
        other = self.store.lesson_upsert(title="T", content="other text")["id"]
        self.store.lesson_upsert(id=changed, expected_revision=1, content="second text")
        self.store.lesson_upsert(id=other, expected_revision=1, content="first text")
        again = self.store.lesson_upsert(**text)
        self.assertEqual((again["committed"], again["id"], again["revision"]), (True, other, 2))

    def test_purge_leaves_no_trace_in_the_files(self) -> None:
        keep = self.store.lesson_upsert(title="Keep", content="This lesson stays searchable.")["id"]
        id = self.store.lesson_upsert(title="Leak", content="The key is sk-HUNTERZWEI.")["id"]
        self.store.lesson_upsert(id=id, expected_revision=1, content="Rotated.")

        def on_disk() -> bytes:
            return b"".join(p.read_bytes() for p in self.db_path.parent.iterdir()).lower()

        self.assertIn(b"hunterzwei", on_disk())
        self.assertTrue(self.store.purge(id))
        self.assertNotIn(b"hunterzwei", on_disk())
        self.assertFalse(self.store.lesson_get(id)["found"])
        self.assertFalse(self.store.purge(id))
        self.assertEqual(self.store.lesson_search("lesson stays searchable")[0]["id"], keep)

    def test_purge_blocked_by_a_reader_can_be_finished_later(self) -> None:
        id = self.store.lesson_upsert(title="Leak", content="The key is sk-HUNTERZWEI.")["id"]
        reader = sqlite3.connect(self.db_path)
        self.addCleanup(reader.close)
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM lessons").fetchall()
        self.store._conn.execute("PRAGMA busy_timeout=50")
        with self.assertRaisesRegex(DatabaseBusyError, "run the same command again"):
            self.store.purge(id)
        self.assertTrue(self.store.purge_pending)
        reader.rollback()
        self.assertTrue(self.store.purge(id))
        self.assertFalse(self.store.purge_pending)
        files = b"".join(p.read_bytes() for p in self.db_path.parent.iterdir())
        self.assertNotIn(b"hunterzwei", files.lower())
        self.assertFalse(self.store.purge(id))


class BackupTests(TempDirTestCase):
    def setUp(self) -> None:
        super().setUp()
        self.store = self.open_store()
        self.dest = self.tmp / "backups"

    def test_snapshot_is_private_complete_and_counted(self) -> None:
        self.store.lesson_upsert(title="A", content="B")
        self.assertEqual(self.store.stats()["changes_since_backup"], 1)
        path = self.store.backup(self.dest)
        self.assertEqual([p.name for p in self.dest.iterdir()], [path.name])
        self.assertEqual((_mode(self.dest), _mode(path)), (0o700, 0o600))
        self.assertEqual(self.store.stats()["changes_since_backup"], 0)
        self.store.lesson_upsert(title="C", content="D")
        self.assertEqual(self.store.stats()["changes_since_backup"], 1)
        self.assertEqual(self.open_store(path).stats()["lessons"], 1)

    def test_only_old_snapshots_of_this_database_in_this_directory_are_deleted(self) -> None:
        elsewhere = self.store.backup(self.tmp / "usb")
        # Same file name, same destination, other database.
        neighbour = self.open_store(self.tmp / "other" / "lessons.sqlite3").backup(self.dest)
        paths = [self.store.backup(self.dest) for _ in range(BACKUPS_KEPT + 2)]
        self.assertTrue(elsewhere.exists())
        neighbour.unlink()  # fails if it was deleted
        self.assertEqual({p.name for p in self.dest.iterdir()}, {p.name for p in paths[2:]})

    def test_failed_backup_leaves_no_file_and_is_not_counted(self) -> None:
        self.store.lesson_upsert(title="A", content="B")
        with (
            mock.patch("agentic_memory.database.check_compatible", side_effect=sqlite3.DatabaseError("bad copy")),
            self.assertRaises(sqlite3.DatabaseError),
        ):
            self.store.backup(self.dest)
        self.assertEqual(list(self.dest.iterdir()), [])
        self.assertEqual(self.store.stats()["changes_since_backup"], 1)


if __name__ == "__main__":
    unittest.main()
