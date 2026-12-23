from __future__ import annotations

import dataclasses
import hashlib
import itertools
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from common import CACHE_DIR, embedding

from agentic_memory.embedding import (
    EmbeddingAdapter,
    EmbeddingIntegrityError,
    ModelIntegrityError,
    ModelManifest,
    verify_model_files,
)

FILES = {"config.json": b"{}", "model.onnx": b"weights"}


class ModelFilesTests(unittest.TestCase):
    """Uses a two-file stand-in for the model, so nothing real is damaged."""

    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = Path(tmp.name)
        self.manifest = dataclasses.replace(
            ModelManifest.load(),
            artifacts={name: hashlib.sha256(data).hexdigest() for name, data in FILES.items()},
        )
        self.snapshot = self.manifest.snapshot_dir(self.cache)

        def download(**kwargs) -> None:
            self.snapshot.mkdir(parents=True, exist_ok=True)
            for name, data in FILES.items():
                # Like the hub client: a file that exists is kept unless forced.
                if kwargs["force_download"] or not (self.snapshot / name).exists():
                    (self.snapshot / name).write_bytes(data)

        patcher = mock.patch("huggingface_hub.snapshot_download", side_effect=download)
        self.download = patcher.start()
        self.addCleanup(patcher.stop)

    def test_install_downloads_the_pinned_revision_once(self) -> None:
        adapter = EmbeddingAdapter(self.cache, self.manifest)
        adapter.install_model()
        adapter.install_model()
        self.download.assert_called_once()
        self.assertEqual(self.download.call_args.kwargs["revision"], self.manifest.hf_revision)

    def test_install_completes_an_interrupted_download(self) -> None:
        self.snapshot.mkdir(parents=True)
        (self.snapshot / "config.json").write_bytes(FILES["config.json"])
        EmbeddingAdapter(self.cache, self.manifest).install_model()
        verify_model_files(self.cache, self.manifest)

    def test_install_replaces_a_damaged_file(self) -> None:
        adapter = EmbeddingAdapter(self.cache, self.manifest)
        adapter.install_model()
        (self.snapshot / "model.onnx").write_bytes(b"damaged")
        with self.assertRaises(ModelIntegrityError):
            verify_model_files(self.cache, self.manifest)
        adapter.install_model()
        verify_model_files(self.cache, self.manifest)

    def test_embedding_never_downloads_and_says_how_to_install(self) -> None:
        with self.assertRaisesRegex(ModelIntegrityError, "agentic-memory setup"):
            EmbeddingAdapter(self.cache, self.manifest).embed_batch(["x"])
        self.download.assert_not_called()


# Prints the setting at the moment onnxruntime is imported, which is when it counts.
WATCH_IMPORT = """
import os, sys
from pathlib import Path

class Watch:
    def find_spec(self, name, *_):
        if name == "onnxruntime":
            print(os.environ.get("ORT_DISABLE_TELEMETRY"))

sys.meta_path.insert(0, Watch())
from agentic_memory.embedding import EmbeddingAdapter
EmbeddingAdapter(Path(sys.argv[1])).embed_batch(["x"])
"""


class EmbedTests(unittest.TestCase):
    def test_onnxruntime_telemetry_is_off_before_the_import(self) -> None:
        embedding()  # installs the model
        env = os.environ | {"ORT_DISABLE_TELEMETRY": "0"}
        command = [sys.executable, "-c", WATCH_IMPORT, str(CACHE_DIR)]
        run = subprocess.run(command, env=env, capture_output=True, text=True)
        self.assertEqual((run.stdout, run.returncode), ("1\n", 0), run.stderr)

    def test_model_is_loaded_from_the_pinned_snapshot(self) -> None:
        adapter = embedding()
        loaded_from = Path(adapter._load().model._model_dir)
        self.assertEqual(loaded_from, adapter.manifest.snapshot_dir(adapter.cache_dir))

    def test_vectors_have_unit_length(self) -> None:
        vectors = embedding().embed_batch(["short text", "ikinci parça"])
        self.assertEqual(vectors.shape, (2, 384))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    def test_empty_batch(self) -> None:
        self.assertEqual(embedding().embed_batch([]).shape, (0, 384))

    def test_unusable_vectors_are_rejected(self) -> None:
        for bad in (np.zeros(3), np.zeros(384), np.full(384, np.nan)):
            adapter = EmbeddingAdapter(Path("unused"))
            adapter._model = mock.Mock(embed=lambda texts, bad=bad: [bad])
            with self.assertRaises(EmbeddingIntegrityError):
                adapter.embed_batch(["x"])


class ChunkTests(unittest.TestCase):
    def assert_covers(self, chunks, text: str) -> None:
        self.assertEqual(chunks[0].char_start, 0)
        self.assertEqual(chunks[-1].char_end, len(text))
        for previous, current in itertools.pairwise(chunks):
            self.assertLessEqual(text[previous.char_end : current.char_start].strip(), "", "text was skipped")

    def test_long_lesson_is_covered_within_the_token_limit(self) -> None:
        content = ("Şu çok uzun bir ders metni: ğüşıöç, API_KEY=abc-123! " * 60).strip()
        chunks = embedding().chunk_lesson("Title", content)
        self.assertGreater(len(chunks), 5)
        self.assertLessEqual(max(c.token_count for c in chunks), 128)
        self.assert_covers(chunks, f"Title\n\n{content}")

    def test_nothing_is_skipped_when_windows_shrink(self) -> None:
        adapter = embedding()
        content = " ".join(f"word{i}" for i in range(400))
        tight = dataclasses.replace(adapter.manifest, tokenizer_max_length=60)
        with mock.patch.object(adapter, "manifest", tight):
            chunks = adapter.chunk_lesson("Title", content)
        self.assertLessEqual(max(c.token_count for c in chunks), 60)
        self.assert_covers(chunks, f"Title\n\n{content}")

    def test_short_lesson_is_one_chunk_that_includes_tags(self) -> None:
        (chunk,) = embedding().chunk_lesson("Title", "Content.", "Why.", "How.", ["OPS-7"])
        self.assertEqual(chunk.text, "Title\n\nContent.\n\nWhy.\n\nHow.\n\nOPS-7")

    def test_truncation_is_restored(self) -> None:
        adapter = embedding()
        adapter.chunk_lesson("Title", "word " * 500)
        self.assertEqual(len(adapter._load().model.tokenizer.encode("word " * 500).ids), 128)

    def test_text_without_tokens_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "no searchable text"):
            embedding().chunk_lesson("\u200b", "\u200b")


if __name__ == "__main__":
    unittest.main()
