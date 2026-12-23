"""The lesson store: one SQLite file with vectors, full text, and revisions.

A database starts `uninitialized` and refuses reads and writes until `setup`
activates it. That way a mistyped project id is an error, not an empty memory.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import sqlite3
import threading
import uuid
from collections.abc import Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import sqlite_vec

from .database import (
    DatabaseBusyError,
    acquire_lock,
    check_integrity,
    connect,
    copy_database,
    enable_wal,
    is_empty,
    make_private_dir,
    prepare_schema,
    transaction,
    utc_now,
)
from .embedding import Chunk, EmbeddingAdapter

MAX_LESSON_CHARS = 20_000
MAX_SEARCH_RESULTS = 10
SNIPPET_CHARS = 280
BACKUPS_KEPT = 10

# A result's score is its cosine similarity plus this much for the share of the
# query's words it contains. Rank fusion did worse than vectors alone, because a
# match on "the" got full credit. tests/test_retrieval.py holds the measurements.
WORD_WEIGHT = 0.5
MIN_SCORE = 0.25
MAX_QUERY_WORDS = 64
# The largest k that sqlite-vec accepts. Up to this many chunks, ranking is exact.
MAX_NEIGHBOURS = 4096
# Rewordings of one lesson score above this, other lessons on the same topic below.
SIMILAR_COSINE = 0.65

_CURRENT = "lessons l JOIN lesson_revisions r ON r.lesson_id = l.id AND r.revision = l.current_revision"
_HAS_TAG = "EXISTS (SELECT 1 FROM json_each(r.tags) WHERE value = ? COLLATE NOCASE)"
_FIELDS = ("title", "content", "why", "how_to_apply", "tags", "source")


class LessonStore:
    def __init__(
        self,
        db_path: Path,
        embedding: EmbeddingAdapter,
        *,
        create_if_missing: bool = True,
        setup_command: str = "agentic-memory setup",
    ) -> None:
        # The lock file and the log files must be the same ones for every process.
        self.db_path = Path(db_path).resolve()
        self.embedding = embedding
        self._setup_command = setup_command
        self._lock = threading.RLock()
        missing = FileNotFoundError(f"no database at {self.db_path}. Run `{setup_command}` first.")
        if not create_if_missing and not self.db_path.exists():
            raise missing
        make_private_dir(self.db_path.parent)
        # Before opening the database: restore must not swap the file under us.
        self._process_lock = acquire_lock(self.db_path, exclusive=False)
        try:
            # Private from the first byte. SQLite gives its -wal and -shm files the same mode.
            os.close(os.open(self.db_path, os.O_CREAT | os.O_RDWR, 0o600))
            self._conn = connect(self.db_path)
            try:
                if not create_if_missing and is_empty(self._conn):
                    raise missing
                prepare_schema(self._conn, embedding.manifest)
                self.db_path.chmod(0o600)  # only now is it known to be ours
                enable_wal(self._conn)
            except BaseException:
                self._conn.close()
                raise
        except BaseException:
            self._process_lock.close()
            raise

    def close(self) -> None:
        self._conn.close()
        self._process_lock.close()

    def __enter__(self) -> LessonStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @contextlib.contextmanager
    def _write(self) -> Iterator[None]:
        with self._lock, transaction(self._conn):
            yield

    @contextlib.contextmanager
    def _read(self) -> Iterator[None]:
        with self._lock, transaction(self._conn, write=False):
            yield

    # -- state ----------------------------------------------------------------

    def _meta(self, key: str) -> str:
        return self._conn.execute("SELECT value FROM schema_meta WHERE key = ?", (key,)).fetchone()[0]

    @property
    def state(self) -> str:
        with self._lock:
            return self._meta("corpus_state")

    def activate(self) -> None:
        """Open the database for reads and writes. Used by `setup`, never by a tool."""
        with self._write():
            self._set_meta(corpus_state="active")

    def _require_active(self) -> None:
        if self.state != "active":
            raise ValueError(f"this project is not set up yet. Run `{self._setup_command}`, then retry.")

    def _set_meta(self, **values: object) -> None:
        self._conn.executemany(
            "UPDATE schema_meta SET value = ? WHERE key = ?", [(str(value), key) for key, value in values.items()]
        )

    def _count_change(self) -> None:
        self._set_meta(content_seq=int(self._meta("content_seq")) + 1)

    def check(self) -> None:
        """Raise if the file is damaged."""
        with self._lock:
            check_integrity(self._conn)

    def stats(self) -> dict[str, Any]:
        with self._read():
            total, archived = self._conn.execute("SELECT COUNT(*), COUNT(archived_at) FROM lessons").fetchone()
            return {
                "corpus_state": self._meta("corpus_state"),
                "lessons": total - archived,
                "archived_lessons": archived,
                "last_backup_at": self._meta("backup_at") or None,
                "changes_since_backup": int(self._meta("content_seq")) - int(self._meta("backup_seq")),
            }

    # -- write ----------------------------------------------------------------

    def lesson_upsert(
        self,
        *,
        title: str | None = None,
        content: str | None = None,
        why: str | None = None,
        how_to_apply: str | None = None,
        tags: Sequence[str] | None = None,
        source: str | None = None,
        id: str | None = None,
        expected_revision: int | None = None,
    ) -> dict[str, Any]:
        """Create a lesson, or add a revision to the one named by `id`.

        An update keeps every field that is None. Saving the same thing twice is
        safe: the second call returns the first result. Text that was corrected or
        archived since is refused, so an old import cannot bring it back.
        """
        if (id is None) != (expected_revision is None):
            raise ValueError("id and expected_revision go together: set both to update, neither to create")
        self._require_active()

        given = {
            "title": title,
            "content": content,
            "why": why,
            "how_to_apply": how_to_apply,
            "tags": tags,
            "source": source,
        }
        base: dict[str, Any] = dict.fromkeys(_FIELDS, "") | {"tags": []}
        if id is not None:
            with self._read():
                row = self._revision_row(id, expected_revision)
                if row is None:
                    return self._no_such_revision(id)
                base = {field: row[field] for field in _FIELDS} | {"tags": json.loads(row["tags"])}
        lesson = _normalize(base | {k: v for k, v in given.items() if v is not None})
        payload_hash = _payload_hash(lesson)

        with self._read():
            settled = self._settled_result(id, expected_revision, payload_hash)
        if settled:
            return settled

        # Embedding is slow, so it runs before the write transaction. The
        # decision is taken again inside it, where no other process can write.
        chunks = self.embedding.chunk_lesson(
            lesson["title"], lesson["content"], lesson["why"], lesson["how_to_apply"], lesson["tags"]
        )
        vectors = [_pack(v) for v in self.embedding.embed_batch(c.text for c in chunks)]
        with self._write():
            settled = self._settled_result(id, expected_revision, payload_hash)
            if settled:
                return settled
            now = utc_now()
            if id is None:
                lesson_id, revision = uuid.uuid4().hex, 1
                self._conn.execute(
                    "INSERT INTO lessons(id, current_revision, created_at) VALUES (?, ?, ?)",
                    (lesson_id, revision, now),
                )
            else:
                lesson_id, revision = id, expected_revision + 1
                self._conn.execute(
                    "UPDATE lessons SET current_revision = ?, archived_at = NULL WHERE id = ?",
                    (revision, lesson_id),
                )
            row = lesson | {
                "lesson_id": lesson_id,
                "revision": revision,
                "tags": json.dumps(lesson["tags"], ensure_ascii=False),
                "payload_hash": payload_hash,
                "created_at": now,
            }
            self._conn.execute(
                "INSERT INTO lesson_revisions(lesson_id, revision, title, content, why, how_to_apply, tags, "
                "source, payload_hash, created_at) VALUES (:lesson_id, :revision, :title, :content, :why, "
                ":how_to_apply, :tags, :source, :payload_hash, :created_at)",
                row,
            )
            self._unindex(lesson_id)
            self._index(lesson_id, chunks, vectors)
            self._count_change()

        result: dict[str, Any] = {"committed": True, "id": lesson_id, "revision": revision}
        if id is None and (similar := self._similar(lesson_id, vectors[0])):
            result["similar"] = similar
        return result

    def _settled_result(
        self, id: str | None, expected_revision: int | None, payload_hash: str
    ) -> dict[str, Any] | None:
        """The answer when there is nothing to write, or None when the write may proceed."""
        if id is None:
            row = self._conn.execute(
                "SELECT l.id, l.current_revision, l.archived_at, r.revision FROM lesson_revisions r "
                "JOIN lessons l ON l.id = r.lesson_id WHERE r.payload_hash = ? "
                # An active lesson that says this now, before one that once said it.
                "ORDER BY l.archived_at IS NOT NULL, r.revision != l.current_revision LIMIT 1",
                (payload_hash,),
            ).fetchone()
            if row is None:
                return None
            known = {"id": row["id"], "current_revision": row["current_revision"]}
            advice = "Read it with lesson_get. If the text is right after all, update it with id and expected_revision."
            if row["archived_at"]:
                return _refused("archived", f"A lesson with this text was archived. {advice}", **known)
            if row["revision"] != row["current_revision"]:
                return _refused("superseded", f"This is an old version of an existing lesson. {advice}", **known)
            return _already_saved(row["id"], row["current_revision"])

        row = self._conn.execute(
            f"SELECT l.current_revision, l.archived_at, r.payload_hash FROM {_CURRENT} WHERE l.id = ?", (id,)
        ).fetchone()
        if row is None:
            return self._no_such_revision(id)
        current = row["current_revision"]
        # Equal content is a no-op, or the retry of an update that did land.
        if row["payload_hash"] == payload_hash and not row["archived_at"] and current - expected_revision in (0, 1):
            return _already_saved(id, current)
        if current != expected_revision:
            return self._no_such_revision(id)
        return None

    def _no_such_revision(self, id: str) -> dict[str, Any]:
        row = self._conn.execute("SELECT current_revision FROM lessons WHERE id = ?", (id,)).fetchone()
        if row is None:
            return _refused("not_found", "No lesson has this id.")
        return _refused(
            "stale_revision",
            "expected_revision is not the current revision. Read the lesson again, then retry.",
            current_revision=row["current_revision"],
        )

    def _index(self, lesson_id: str, chunks: list[Chunk], vectors: list[bytes]) -> None:
        for chunk, vector in zip(chunks, vectors, strict=True):
            chunk_id = self._conn.execute(
                "INSERT INTO chunks(lesson_id, text) VALUES (?, ?)", (lesson_id, chunk.text)
            ).lastrowid
            self._conn.execute("INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (chunk_id, chunk.text))
            self._conn.execute("INSERT INTO chunks_vec(rowid, embedding) VALUES (?, ?)", (chunk_id, vector))

    def _unindex(self, lesson_id: str) -> None:
        chunk_ids = self._conn.execute("SELECT id FROM chunks WHERE lesson_id = ?", (lesson_id,)).fetchall()
        for (chunk_id,) in chunk_ids:
            self._conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (chunk_id,))
            self._conn.execute("DELETE FROM chunks_vec WHERE rowid = ?", (chunk_id,))
        self._conn.execute("DELETE FROM chunks WHERE lesson_id = ?", (lesson_id,))

    def _similar(self, lesson_id: str, vector: bytes) -> list[dict[str, Any]]:
        """Other lessons that probably say the same thing as the one just saved."""
        with self._read():
            rows = self._conn.execute(
                "SELECT l.id, l.current_revision AS revision, r.title, MIN(v.distance) AS distance "
                f"FROM {_CURRENT} JOIN chunks c ON c.lesson_id = l.id "
                "JOIN (SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = 20) v ON v.rowid = c.id "
                "WHERE l.id != ? GROUP BY l.id ORDER BY distance LIMIT 3",
                (vector, lesson_id),
            ).fetchall()
        found = [
            {"id": r["id"], "revision": r["revision"], "title": r["title"], "cosine_similarity": _cosine(r["distance"])}
            for r in rows
        ]
        return [f for f in found if f["cosine_similarity"] >= SIMILAR_COSINE]

    def lesson_archive(self, id: str) -> dict[str, Any]:
        """Take a lesson out of search. Its text stays, and an update brings it back."""
        self._require_active()
        with self._write():
            row = self._conn.execute("SELECT archived_at FROM lessons WHERE id = ?", (id,)).fetchone()
            if row is None:
                return _refused("not_found", "No lesson has this id.")
            if row["archived_at"] is None:
                self._conn.execute("UPDATE lessons SET archived_at = ? WHERE id = ?", (utc_now(), id))
                self._unindex(id)
                self._count_change()
        return {"committed": True, "id": id, "archived": True}

    def purge(self, id: str) -> bool:
        """Erase a lesson with all its revisions, and the traces it left in the file.

        False means that no lesson has this id. If another process blocks the
        cleanup, this raises, and the next call finishes it.
        """
        with self._write():
            self._unindex(id)
            if self._conn.execute("DELETE FROM lessons WHERE id = ?", (id,)).rowcount:
                self._count_change()
                self._set_meta(purge_pending=1)
            elif not self.purge_pending:
                return False
        with self._lock:
            try:
                # Deleted text survives in index segments, free pages, and the log until these run.
                self._conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('optimize')")
                self._conn.execute("VACUUM")
                blocked = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
            except sqlite3.OperationalError:
                blocked = True
            if blocked:
                raise DatabaseBusyError(
                    "the lesson is deleted, but another process kept its text from being cleared from the file. "
                    "Stop the agentic-memory servers of this project and run the same command again."
                )
            self._set_meta(purge_pending=0)
        return True

    @property
    def purge_pending(self) -> bool:
        """Whether text of a purged lesson may still be in the file."""
        with self._lock:
            return self._meta("purge_pending") == "1"

    # -- read -----------------------------------------------------------------

    def _revision_row(self, id: str, revision: int | None) -> sqlite3.Row | None:
        return self._conn.execute(
            "SELECT r.*, l.current_revision, l.archived_at FROM lesson_revisions r "
            "JOIN lessons l ON l.id = r.lesson_id "
            "WHERE r.lesson_id = ? AND r.revision = COALESCE(?, l.current_revision)",
            (id, revision),
        ).fetchone()

    def lesson_get(self, id: str, revision: int | None = None) -> dict[str, Any]:
        self._require_active()
        with self._read():
            row = self._revision_row(id, revision)
        if row is None:
            return {"found": False}
        return {
            "found": True,
            "id": row["lesson_id"],
            "revision": row["revision"],
            "current_revision": row["current_revision"],
            "archived": row["archived_at"] is not None,
            "title": row["title"],
            "content": row["content"],
            "why": row["why"],
            "how_to_apply": row["how_to_apply"],
            "tags": json.loads(row["tags"]),
            "source": row["source"],
            "updated_at": row["created_at"],
        }

    def list_lessons(self, *, tag: str | None = None, archived: bool = False) -> list[dict[str, Any]]:
        """Current lessons with their full text, most recently changed first."""
        where, params = f"l.archived_at IS {'NOT ' if archived else ''}NULL", []
        if tag:
            where, params = f"{where} AND {_HAS_TAG}", [tag.strip()]
        with self._read():
            rows = self._conn.execute(
                f"SELECT r.* FROM {_CURRENT} WHERE {where} ORDER BY r.created_at DESC", params
            ).fetchall()
        return [
            {"id": r["lesson_id"], "revision": r["revision"], "updated_at": r["created_at"]}
            | {field: r[field] for field in _FIELDS}
            | {"tags": json.loads(r["tags"])}
            for r in rows
        ]

    def lesson_search(self, query: str, limit: int = 5, tag: str | None = None) -> list[dict[str, Any]]:
        if not 1 <= limit <= MAX_SEARCH_RESULTS:
            raise ValueError(f"limit must be between 1 and {MAX_SEARCH_RESULTS}")
        words = query.replace("\0", " ").split()
        if not words:
            raise ValueError("query must not be empty")
        self._require_active()
        vector = _pack(self.embedding.embed_batch([" ".join(words)])[0])

        within, params = "", []
        if tag and tag.strip():
            within = f"AND rowid IN (SELECT c.id FROM {_CURRENT} JOIN chunks c ON c.lesson_id = l.id WHERE {_HAS_TAG})"
            params = [tag.strip()]
        with self._read():
            neighbours = self._conn.execute(
                f"SELECT rowid, distance FROM chunks_vec WHERE embedding MATCH ? AND k = ? {within} ORDER BY distance",
                (vector, MAX_NEIGHBOURS, *params),
            ).fetchall()
            if not neighbours:
                return []
            cosine = {row["rowid"]: _cosine(row["distance"]) for row in neighbours}
            coverage = self._word_coverage(words, within, params)
            beyond = json.dumps(list(coverage.keys() - cosine.keys()))
            for row in self._conn.execute(
                "SELECT rowid, vec_distance_l2(embedding, ?) AS distance FROM chunks_vec "
                "WHERE rowid IN (SELECT value FROM json_each(?))",
                (vector, beyond),
            ):
                cosine[row["rowid"]] = _cosine(row["distance"])

            # A lesson takes its best chunk for each signal. They may be different
            # chunks, and the number of chunks does not matter.
            best: dict[str, dict[str, Any]] = {}
            for chunk_id, similarity in cosine.items():
                share = coverage.get(chunk_id, 0.0)
                score = similarity + WORD_WEIGHT * share
                lesson_id = self._conn.execute("SELECT lesson_id FROM chunks WHERE id = ?", (chunk_id,)).fetchone()[0]
                top = best.setdefault(
                    lesson_id, {"cosine": similarity, "share": share, "score": score, "chunk": chunk_id}
                )
                top["cosine"] = max(top["cosine"], similarity)
                top["share"] = max(top["share"], share)
                if score > top["score"]:
                    top["score"], top["chunk"] = score, chunk_id

            ranked = [(top["cosine"] + WORD_WEIGHT * top["share"], id, top) for id, top in best.items()]
            ranked.sort(key=lambda item: item[:2], reverse=True)
            # Asking for a tag says enough about relevance.
            floor = -math.inf if within else MIN_SCORE
            return [self._search_result(id, score, top) for score, id, top in ranked[:limit] if score >= floor]

    def _word_coverage(self, words: list[str], within: str, params: list[str]) -> dict[int, float]:
        """For each chunk, the share (0 to 1) of the query's words that it contains.

        A word counts by its rarity, so words found in most lessons hardly matter
        in any language, and no stop word list is needed. A query made of such
        words only gets no full share either: that takes at least the weight of
        one word that a single chunk contains.
        """
        total = self._conn.execute(
            f"SELECT COUNT(*) FROM chunks WHERE TRUE {within.replace('rowid', 'id', 1)}", params
        ).fetchone()[0]
        found: dict[int, float] = {}
        possible = 0.0
        for word in dict.fromkeys(words[:MAX_QUERY_WORDS]):
            if not any(char.isalnum() for char in word):
                continue
            # Quoted, FTS5 syntax in a query is plain text and "OPS-1412" is one phrase.
            phrase = '"' + word.replace('"', '""') + '"'
            rows = self._conn.execute(
                f"SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? {within}", (phrase, *params)
            ).fetchall()
            rarity = math.log((total + 1) / (len(rows) + 0.5))
            possible += rarity
            for (chunk_id,) in rows:
                found[chunk_id] = found.get(chunk_id, 0.0) + rarity
        possible = max(possible, math.log((total + 1) / 1.5))
        return {chunk_id: weight / possible for chunk_id, weight in found.items()}

    def _search_result(self, id: str, score: float, top: dict[str, Any]) -> dict[str, Any]:
        row = self._revision_row(id, None)
        text = self._conn.execute("SELECT text FROM chunks WHERE id = ?", (top["chunk"],)).fetchone()[0]
        return {
            "id": id,
            "revision": row["revision"],
            "title": row["title"],
            "tags": json.loads(row["tags"]),
            "source": row["source"],
            "updated_at": row["created_at"],
            "snippet": text.removeprefix(row["title"]).strip()[:SNIPPET_CHARS],
            "score": round(score, 3),
            "cosine_similarity": top["cosine"],
        }

    # -- backup ---------------------------------------------------------------

    def backup(self, dest_dir: Path) -> Path:
        """Write a verified snapshot and delete this database's oldest ones in the same directory."""
        dest_dir = Path(dest_dir)
        make_private_dir(dest_dir)
        # The id stays the same through a restore, and tells the snapshots of
        # different databases apart when they share a directory.
        prefix = f"{self.db_path.stem}-{self._meta('database_id')}-"
        path = dest_dir / f"{prefix}{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}.sqlite3"
        with self._lock:
            copy_database(self._conn, path, self.embedding.manifest)
        # What the snapshot covers, even if another process has written since.
        with contextlib.closing(sqlite3.connect(path)) as snapshot:
            covered = snapshot.execute("SELECT value FROM schema_meta WHERE key = 'content_seq'").fetchone()[0]
        with self._write():
            self._set_meta(backup_at=utc_now(), backup_seq=covered)
        for old in sorted(dest_dir.glob(f"{prefix}*.sqlite3"))[:-BACKUPS_KEPT]:
            with contextlib.suppress(OSError):
                old.unlink()
        return path


def _normalize(lesson: dict[str, Any]) -> dict[str, Any]:
    if isinstance(lesson["tags"], str):
        raise ValueError("tags must be a list of strings")
    result = {field: str(lesson[field]).replace("\0", "").strip() for field in _FIELDS if field != "tags"}
    result["tags"] = sorted({tag for raw in lesson["tags"] if (tag := raw.replace("\0", "").strip())})
    if not result["title"] or not result["content"]:
        raise ValueError("title and content must not be empty")
    size = sum(len("".join(value)) for value in result.values())
    if size > MAX_LESSON_CHARS:
        raise ValueError(
            f"the lesson has {size} characters and the limit is {MAX_LESSON_CHARS}. Save one lesson per correction."
        )
    return result


def _payload_hash(lesson: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(lesson, sort_keys=True).encode()).hexdigest()


def _already_saved(id: str, revision: int) -> dict[str, Any]:
    return {"committed": True, "id": id, "revision": revision, "reason": "already_saved"}


def _refused(reason: str, message: str, **extra: Any) -> dict[str, Any]:
    return {"committed": False, "reason": reason, "message": message, **extra}


def _pack(vector) -> bytes:
    return sqlite_vec.serialize_float32(vector.tolist())


def _cosine(l2_distance: float) -> float:
    """Cosine similarity of two unit vectors from their Euclidean distance."""
    return round(1.0 - l2_distance**2 / 2.0, 3)
