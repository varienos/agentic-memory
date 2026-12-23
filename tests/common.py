"""Shared fixtures. The tests use the real embedding model, which is downloaded once."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from agentic_memory.embedding import EmbeddingAdapter
from agentic_memory.store import LessonStore

CACHE_DIR = Path(
    os.environ.get("AGENTIC_MEMORY_TEST_CACHE") or Path(tempfile.gettempdir()) / "agentic-memory-test-cache"
)

_embedding: EmbeddingAdapter | None = None


def embedding() -> EmbeddingAdapter:
    global _embedding
    if _embedding is None:
        _embedding = EmbeddingAdapter(CACHE_DIR)
        _embedding.install_model()
    return _embedding


class TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.db_path = self.tmp / "data" / "lessons.sqlite3"

    def open_store(self, path: Path | None = None, *, activate: bool = True) -> LessonStore:
        store = LessonStore(path or self.db_path, embedding())
        self.addCleanup(store.close)
        if activate:
            store.activate()
        return store
