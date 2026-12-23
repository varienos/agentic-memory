from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from common import CACHE_DIR, TempDirTestCase, embedding

from agentic_memory import __version__, paths
from agentic_memory.__main__ import main
from agentic_memory.store import LessonStore


class CliTests(TempDirTestCase):
    """Runs commands in this process, with a home directory of their own."""

    def setUp(self) -> None:
        super().setUp()
        embedding()  # install the model into the shared test cache
        env = {"HOME": str(self.tmp), paths.PROJECT_ENV: ""}
        patcher = mock.patch.dict(os.environ, env)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_cli(self, command: str, *args: object, code: int = 0) -> tuple[str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            actual = main([command, *map(str, args), "--cache-dir", str(CACHE_DIR)])
        self.assertEqual(actual, code, err.getvalue())
        return out.getvalue(), err.getvalue()

    def import_lessons(self, *lessons: dict, **kwargs) -> str:
        file = self.tmp / "in.jsonl"
        file.write_text("".join(json.dumps(lesson) + "\n" for lesson in lessons), encoding="utf-8")
        return self.run_cli("import", file, **kwargs)[1]

    def doctor(self, *args: str, code: int = 0) -> dict:
        return json.loads(self.run_cli("doctor", "--json", *args, code=code)[0])

    def test_setup_makes_the_project_ready(self) -> None:
        before = self.doctor(code=1)
        self.assertIn("agentic-memory setup", before["problems"][0])
        other = self.doctor("--project", "my-app", code=1)
        self.assertIn("`agentic-memory setup --project my-app --cache-dir", other["problems"][0])
        os.environ[paths.PROJECT_ENV] = ""
        self.assertFalse(paths.data_dir().exists(), "doctor must not create anything")
        for _ in range(2):
            self.run_cli("setup")
        after = self.doctor()
        self.assertEqual((after["corpus_state"], after["model_ok"], after["problems"]), ("active", True, []))
        self.assertIn("no problems found", self.run_cli("doctor")[0])

    def test_doctor_notices_a_damaged_database(self) -> None:
        self.run_cli("setup")
        self.import_lessons(*({"title": f"T{n}", "content": "word " * 300} for n in range(5)))
        # Only lesson text is hit: the counters that doctor prints stay readable.
        data = bytearray(paths.db_path().read_bytes())
        start = data.rindex(b"word word word") // 4096 * 4096
        data[start : start + 4096] = b"\xff" * 4096
        paths.db_path().write_bytes(data)
        report = self.doctor(code=1)
        self.assertEqual(report["lessons"], 5)
        self.assertRegex(" ".join(report["problems"]), "damaged|malformed")

    def test_projects_are_separate(self) -> None:
        self.run_cli("setup")
        self.import_lessons({"title": "T", "content": "C"})
        self.run_cli("setup", "--project", "other")
        self.assertEqual(self.doctor("--project", "other")["lessons"], 0)
        os.environ[paths.PROJECT_ENV] = ""
        self.assertEqual(self.doctor()["lessons"], 1)

    def test_export_import_round_trip(self) -> None:
        self.run_cli("setup")
        lessons = [
            {
                "title": "İlk ders",
                "content": "Önce oku.",
                "why": "W",
                "how_to_apply": "H",
                "tags": ["a"],
                "source": "S",
            },
            {"title": "Second", "content": "Then write."},
        ]
        self.assertIn("imported 2 lessons", self.import_lessons(*lessons))
        file = self.tmp / "out.jsonl"
        file.touch(0o644)
        self.run_cli("export", file)
        self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        self.assertEqual(file.read_text(encoding="utf-8"), self.run_cli("export")[0])

        self.run_cli("setup", "--project", "copy")
        self.assertIn("imported 2 lessons, skipped 0", self.run_cli("import", file, "--project", "copy")[1])
        self.assertIn("imported 0 lessons, skipped 2 known", self.run_cli("import", file, "--project", "copy")[1])
        copied = [json.loads(line) for line in self.run_cli("export", "--project", "copy")[0].splitlines()]
        self.assertEqual({k: copied[0][k] for k in lessons[0]}, lessons[0])
        self.assertEqual(copied[1]["title"], "Second")

    def test_import_does_not_bring_back_corrected_text(self) -> None:
        self.run_cli("setup")
        self.import_lessons({"title": "Port", "content": "The port is 80."})
        old = self.tmp / "old.jsonl"
        self.run_cli("export", old)
        with LessonStore(paths.db_path(), embedding()) as store:
            (lesson,) = store.list_lessons()
            store.lesson_upsert(id=lesson["id"], expected_revision=1, content="The port is 8080.")
        self.assertIn("imported 0 lessons, skipped 1", self.run_cli("import", old)[1])
        self.assertIn("8080", self.run_cli("export")[0])

    def test_import_names_the_bad_line(self) -> None:
        self.run_cli("setup")
        for bad in ({"title": "no content"}, ["not an object"], {"title": "T", "content": "C", "tags": [1]}):
            with self.subTest(bad=bad):
                error = self.import_lessons({"title": "Good", "content": "line"}, bad, code=1)
                self.assertRegex(error, r"in\.jsonl, line 2: ")

    def test_list_and_purge(self) -> None:
        self.run_cli("setup")
        self.import_lessons(
            {"title": "Old", "content": "C", "tags": ["x"]}, {"title": "New", "content": "C", "tags": ["y"]}
        )
        lines = self.run_cli("list")[0].splitlines()
        self.assertEqual([line.split("  ")[2] for line in lines], ["New", "Old"])
        (line,) = self.run_cli("list", "--tag", "x")[0].splitlines()
        self.assertTrue(line.endswith("Old  [x]"))
        id = line.split()[0]

        for answer in ({"return_value": ""}, {"side_effect": EOFError}):
            with mock.patch("builtins.input", **answer):
                self.run_cli("purge", id, code=1)
        self.assertEqual(self.doctor()["lessons"], 2)
        self.run_cli("purge", id, "--yes")
        self.assertEqual(self.doctor()["lessons"], 1)
        self.assertIn("no lesson has the id", self.run_cli("purge", id, "--yes", code=1)[1])

    def test_lesson_text_cannot_control_the_terminal(self) -> None:
        self.run_cli("setup")
        self.import_lessons({"title": "Şehir \x1b[2J\x1b]0;x\x07\nfake row", "content": "C", "tags": ["\x9bA"]})
        (line,) = self.run_cli("list")[0].splitlines()
        self.assertTrue(line.isprintable(), line)
        self.assertIn(r"Şehir \x1b[2J\x1b]0;x\x07\nfake row", line)
        with mock.patch("builtins.input", return_value=""):
            shown = self.run_cli("purge", line.split()[0], code=1)[1]
        self.assertNotIn("\x1b", shown)

    def test_backup_and_restore(self) -> None:
        self.run_cli("setup")
        self.import_lessons({"title": "Before", "content": "C"})
        snapshot = self.run_cli("backup")[0].strip()
        self.assertEqual(Path(snapshot).parent, (paths.data_dir() / "backups").resolve())
        self.import_lessons({"title": "After", "content": "C"})
        self.assertEqual(self.doctor()["changes_since_backup"], 1)
        self.assertIn("is kept in", self.run_cli("restore", snapshot)[1])
        self.assertEqual(self.doctor()["lessons"], 1)

    def test_errors_are_one_line(self) -> None:
        for args in (
            ("backup",),
            ("list",),
            ("restore", self.tmp / "missing"),
            ("doctor", "--project", "../escape"),
            ("import", self.tmp / "missing"),
        ):
            with self.subTest(args=args):
                _, error = self.run_cli(*args, code=1)
                self.assertRegex(error, r"\Aagentic-memory: error: .+\n\Z")

    def test_model_cache_is_shared_between_projects(self) -> None:
        self.assertEqual(paths.model_cache_dir(), self.tmp / ".cache" / "agentic-memory" / "models")
        with mock.patch.dict(os.environ, {"XDG_CACHE_HOME": "/xdg", paths.PROJECT_ENV: "p"}):
            self.assertEqual(str(paths.model_cache_dir()), "/xdg/agentic-memory/models")
            self.assertEqual(paths.db_path().parent.name, "p")

    def test_reader_that_stops_early_causes_no_error(self) -> None:
        self.run_cli("setup")
        with LessonStore(paths.db_path(), embedding()) as store, store._write():
            for id in map(str, range(3000)):
                store._conn.execute("INSERT INTO lessons VALUES (?, 1, 't', NULL)", (id,))
                store._conn.execute(
                    "INSERT INTO lesson_revisions VALUES (?, 1, ?, 'c', '', '', '[]', '', '', 't')", (id, "title " * 10)
                )
        command = f"{shlex.quote(sys.executable)} -m agentic_memory list | head -1"
        run = subprocess.run(command, shell=True, capture_output=True, text=True)
        self.assertEqual((len(run.stdout.splitlines()), run.stderr), (1, ""))

    def test_module_entry_point(self) -> None:
        run = subprocess.run([sys.executable, "-m", "agentic_memory", "--version"], capture_output=True, text=True)
        self.assertEqual(run.stdout.strip(), f"agentic-memory {__version__}")


if __name__ == "__main__":
    unittest.main()
