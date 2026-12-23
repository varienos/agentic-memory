"""The agentic-memory command line. Run `agentic-memory --help` for the commands."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sqlite3
import sys
from pathlib import Path
from typing import Any

from . import __version__, paths
from .embedding import EmbeddingAdapter, ModelIntegrityError, ModelManifest, verify_model_files
from .store import LessonStore


def _log(message: str) -> None:
    print(message, file=sys.stderr)


def _db_path(args: argparse.Namespace) -> Path:
    return args.db or paths.db_path()


def _embedding(args: argparse.Namespace) -> EmbeddingAdapter:
    return EmbeddingAdapter(args.cache_dir or paths.model_cache_dir())


def _setup_command(args: argparse.Namespace) -> str:
    """The exact command that sets up what this process uses."""
    command = ["agentic-memory", "setup"]
    if args.db:
        command += ["--db", str(args.db.absolute())]
    elif paths.project_id() != "default":
        command += ["--project", paths.project_id()]
    if args.cache_dir:
        command += ["--cache-dir", str(args.cache_dir.absolute())]
    return shlex.join(command)


def _open_store(args: argparse.Namespace) -> LessonStore:
    return LessonStore(_db_path(args), _embedding(args), create_if_missing=False, setup_command=_setup_command(args))


def cmd_setup(args: argparse.Namespace) -> int:
    embedding = _embedding(args)
    _log(f"model cache: {embedding.cache_dir}")
    _log("checking the embedding model (about 240 MB, downloaded once) ...")
    embedding.install_model()
    with LessonStore(_db_path(args), embedding) as store:
        store.activate()
        _log(f"database: {store.db_path}")
    _log("ready")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    embedding = _embedding(args)
    db_path = _db_path(args)
    report: dict[str, Any] = {
        "version": __version__,
        "project": None if args.db else paths.project_id(),
        "database": str(db_path),
        "model_cache": str(embedding.cache_dir),
        "model_ok": False,
    }
    problems = []
    try:
        verify_model_files(embedding.cache_dir, embedding.manifest)
        report["model_ok"] = True
    except ModelIntegrityError as exc:
        problems.append(f"{exc}. Run `agentic-memory setup`.")
    try:
        with _open_store(args) as store:
            report |= store.stats()
            store.check()
            if store.purge_pending:
                problems.append("a purge did not finish. Stop the servers and run the same purge again.")
        if report["corpus_state"] != "active":
            problems.append(f"the project is not set up. Run `{_setup_command(args)}`.")
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        problems.append(str(exc))
    report["problems"] = problems

    if args.json:
        print(json.dumps(report, ensure_ascii=False))
    else:
        for key, value in report.items():
            if key != "problems":
                print(f"{key.replace('_', ' '):<22}{'-' if value is None else value}")
        for problem in problems:
            print(f"problem: {problem}")
        if not problems:
            print("no problems found")
    return 1 if problems else 0


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import build_server

    # A missing database is created but not activated, so the client can connect
    # and every tool call explains how to finish the setup.
    with LessonStore(_db_path(args), _embedding(args), setup_command=_setup_command(args)) as store:
        build_server(store).run(transport="stdio")
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    with _open_store(args) as store:
        lessons = store.list_lessons(tag=args.tag, archived=args.archived)
    for lesson in lessons:
        tags = f"  [{', '.join(lesson['tags'])}]" if lesson["tags"] else ""
        print(f"{lesson['id']}  {lesson['updated_at'][:10]}  {_printable(lesson['title'] + tags)}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    with _open_store(args) as store:
        lessons = store.list_lessons(tag=args.tag)
    # Oldest first, so that an import keeps the order.
    lines = "".join(json.dumps(lesson, ensure_ascii=False) + "\n" for lesson in reversed(lessons))
    if args.file:
        with open(args.file, "w", encoding="utf-8", opener=lambda p, f: os.open(p, f, 0o600)) as fh:
            os.chmod(fh.fileno(), 0o600)  # the file may have existed with a wider mode
            fh.write(lines)
    else:
        sys.stdout.write(lines)
    _log(f"exported {len(lessons)} lessons")
    return 0


def cmd_import(args: argparse.Namespace) -> int:
    fields = ("title", "content", "why", "how_to_apply", "tags", "source")
    added = known = 0
    with args.file.open(encoding="utf-8") as fh, _open_store(args) as store:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                lesson = json.loads(line)
                if not isinstance(lesson, dict):
                    raise ValueError("expected a JSON object")
                result = store.lesson_upsert(**{k: lesson[k] for k in fields if k in lesson})
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(
                    f"{args.file}, line {number}: {exc}. Imported {added} lessons before it; a second run skips them."
                ) from exc
            if "reason" in result:  # already saved, corrected since, or archived
                known += 1
            else:
                added += 1
    _log(f"imported {added} lessons, skipped {known} known ones")
    return 0


def _printable(text: str) -> str:
    """Escape control characters: a lesson must not be able to drive the terminal."""
    return "".join(char if char.isprintable() else ascii(char)[1:-1] for char in text)


def _confirm(question: str) -> bool:
    try:
        return input(question).strip().lower() == "y"
    except EOFError:
        return False


def cmd_purge(args: argparse.Namespace) -> int:
    with _open_store(args) as store:
        lesson = store.lesson_get(args.id)
        if lesson["found"]:
            _log(f"{_printable(lesson['title'])} (revision {lesson['current_revision']})")
        if lesson["found"] and not args.yes and not _confirm("Erase this lesson permanently? [y/N] "):
            _log("nothing was erased")
            return 1
        if not store.purge(args.id):
            raise ValueError(f"no lesson has the id {args.id}")
    _log("erased. Backups and exports made earlier still contain it.")
    return 0


def cmd_backup(args: argparse.Namespace) -> int:
    with _open_store(args) as store:
        print(store.backup(args.dest or store.db_path.parent / "backups"))
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    from .restore import restore

    db_path = _db_path(args)
    replaced = restore(db_path, args.snapshot, ModelManifest.load())
    _log(f"restored {db_path}")
    if replaced:
        _log(f"the replaced database is kept in {replaced}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentic-memory", description="Local lesson memory for coding agents.")
    parser.add_argument("--version", action="version", version=f"agentic-memory {__version__}")
    commands = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def command(name: str, func, help: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help, description=help)
        sub.set_defaults(func=func)
        sub.add_argument("--project", help=f"project id (default: ${paths.PROJECT_ENV}, or 'default')")
        sub.add_argument("--db", type=Path, help="use this database file instead of the project's")
        sub.add_argument("--cache-dir", type=Path, help="use this model cache directory")
        return sub

    command("setup", cmd_setup, "Install the embedding model and activate a project.")
    command("serve", cmd_serve, "Run the MCP server on stdio.")

    doctor = command("doctor", cmd_doctor, "Check the model and the database.")
    doctor.add_argument("--json", action="store_true", help="print one JSON object")

    list_ = command("list", cmd_list, "List lessons, most recently changed first.")
    list_.add_argument("--tag", help="only lessons with this tag")
    list_.add_argument("--archived", action="store_true", help="list archived lessons instead")

    export = command("export", cmd_export, "Write lessons as JSON Lines.")
    export.add_argument("file", type=Path, nargs="?", help="output file (default: stdout)")
    export.add_argument("--tag", help="only lessons with this tag")

    import_ = command(
        "import", cmd_import, "Add lessons from a JSON Lines file. Lessons the project already knows are skipped."
    )
    import_.add_argument("file", type=Path)

    purge = command("purge", cmd_purge, "Erase a lesson and its history permanently.")
    purge.add_argument("id")
    purge.add_argument("--yes", action="store_true", help="do not ask for confirmation")

    backup = command("backup", cmd_backup, "Write a verified snapshot and print its path.")
    backup.add_argument("--dest", type=Path, help="directory for the snapshot")

    restore = command("restore", cmd_restore, "Replace the database with a snapshot.")
    restore.add_argument("snapshot", type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.project:
        os.environ[paths.PROJECT_ENV] = args.project
    try:
        code = args.func(args)
        if not sys.stdout.closed:  # the server closes it when the client leaves
            sys.stdout.flush()
        return code
    except BrokenPipeError:
        # The reader has seen enough, as in `agentic-memory list | head`.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except (OSError, RuntimeError, ValueError, sqlite3.Error) as exc:
        _log(f"agentic-memory: error: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
