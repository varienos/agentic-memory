"""Pinned, hash-verified local embeddings and lesson chunking.

The model is described by model-manifest.json. Every file is downloaded at the
pinned revision and compared with its SHA-256 before it is loaded. Only
`install_model` (the `setup` command) uses the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import warnings
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MANIFEST_PATH = Path(__file__).resolve().parent / "model-manifest.json"


class ModelIntegrityError(RuntimeError):
    """A pinned model file is missing or does not match its SHA-256."""


class EmbeddingIntegrityError(RuntimeError):
    """The model returned a vector that is not usable."""


@dataclass(frozen=True)
class ModelManifest:
    hf_repo: str
    hf_revision: str
    fastembed_model_name: str
    embedding_dim: int
    tokenizer_max_length: int
    artifacts: dict[str, str]  # file name -> SHA-256

    @classmethod
    def load(cls, path: Path = MANIFEST_PATH) -> ModelManifest:
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    def snapshot_dir(self, cache_dir: Path) -> Path:
        """Location used by the huggingface_hub cache layout."""
        repo_dir = "models--" + self.hf_repo.replace("/", "--")
        return cache_dir / repo_dir / "snapshots" / self.hf_revision


def verify_model_files(cache_dir: Path, manifest: ModelManifest) -> None:
    snapshot = manifest.snapshot_dir(cache_dir)
    for name, expected in manifest.artifacts.items():
        path = snapshot / name
        if not path.is_file():
            raise ModelIntegrityError(f"model file is missing: {path}")
        with path.open("rb") as fh:
            actual = hashlib.file_digest(fh, "sha256").hexdigest()
        if actual != expected:
            raise ModelIntegrityError(
                f"model file does not match its pinned SHA-256: {path} (expected {expected}, got {actual})"
            )


@dataclass(frozen=True)
class Chunk:
    text: str
    char_start: int
    char_end: int
    token_count: int


class EmbeddingAdapter:
    """Lazily loaded embedding model. One instance per process is enough."""

    # The model reads at most 128 tokens, special tokens included. A window of
    # 112 leaves room for them and for small differences when a slice of the
    # text is tokenized on its own.
    WINDOW_TOKENS = 112
    OVERLAP_TOKENS = 16

    def __init__(self, cache_dir: Path, manifest: ModelManifest | None = None) -> None:
        self.cache_dir = Path(cache_dir)
        self.manifest = manifest or ModelManifest.load()
        # Guards loading, and the tokenizer: chunking switches its truncation
        # off for a moment, which must not overlap with an embedding call.
        self._lock = threading.RLock()
        self._model = None

    def install_model(self) -> None:
        """Download the pinned model unless a verified copy is already cached."""
        try:
            verify_model_files(self.cache_dir, self.manifest)
            return
        except ModelIntegrityError:
            pass
        self._download()
        try:
            verify_model_files(self.cache_dir, self.manifest)
        except ModelIntegrityError:
            # The hub client trusts files it already has. Replace damaged ones.
            self._download(force=True)
            verify_model_files(self.cache_dir, self.manifest)

    def _download(self, *, force: bool = False) -> None:
        from huggingface_hub import snapshot_download

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id=self.manifest.hf_repo,
            revision=self.manifest.hf_revision,
            cache_dir=str(self.cache_dir),
            allow_patterns=list(self.manifest.artifacts),
            force_download=force,
        )

    def _load(self):
        with self._lock:
            if self._model is None:
                try:
                    verify_model_files(self.cache_dir, self.manifest)
                except ModelIntegrityError as exc:
                    raise ModelIntegrityError(
                        f"{exc}. Run `agentic-memory setup` to install the embedding model."
                    ) from exc

                # Official onnxruntime builds report usage to Microsoft unless this is
                # set before the import. Its upload can also crash the process at exit.
                os.environ["ORT_DISABLE_TELEMETRY"] = "1"
                from fastembed import TextEmbedding  # slow import

                with warnings.catch_warnings():
                    # A note for users of older fastembed releases about pooling.
                    warnings.filterwarnings("ignore", message=".*mean pooling.*")
                    self._model = TextEmbedding(
                        model_name=self.manifest.fastembed_model_name,
                        cache_dir=str(self.cache_dir),
                        specific_model_path=str(self.manifest.snapshot_dir(self.cache_dir)),
                        local_files_only=True,
                    )
            return self._model

    def chunk_lesson(
        self,
        title: str,
        content: str,
        why: str = "",
        how_to_apply: str = "",
        tags: Sequence[str] = (),
    ) -> list[Chunk]:
        """Split the searchable text of a lesson into overlapping token windows.

        Tags are part of that text, so an identifier used only as a tag is found.
        """
        full_text = "\n\n".join(p for p in (title, content, why, how_to_apply, ", ".join(tags)) if p)
        tokenizer = self._load().model.tokenizer
        with self._lock:
            truncation = tokenizer.truncation
            tokenizer.no_truncation()
            try:
                return self._split(tokenizer, full_text)
            finally:
                if truncation:
                    tokenizer.enable_truncation(**truncation)

    def _split(self, tokenizer, full_text: str) -> list[Chunk]:
        offsets = tokenizer.encode(full_text, add_special_tokens=False).offsets
        total = len(offsets)
        if total == 0:
            raise ValueError("the lesson has no searchable text")

        chunks: list[Chunk] = []
        start = 0
        while True:
            size = self.WINDOW_TOKENS
            while True:
                end = min(start + size, total)
                char_start, char_end = offsets[start][0], offsets[end - 1][1]
                text = full_text[char_start:char_end]
                token_count = len(tokenizer.encode(text).ids)
                if token_count <= self.manifest.tokenizer_max_length or size == 1:
                    break
                size = max(1, size - 8)
            chunks.append(Chunk(text, char_start, char_end, token_count))
            if end == total:
                return chunks
            # Continue from the real end of this window: it may have shrunk.
            start = max(end - self.OVERLAP_TOKENS, start + 1)

    def embed_batch(self, texts: Iterable[str]) -> np.ndarray:
        """Return one unit-length float32 vector per text, or raise for the whole batch."""
        texts = list(texts)
        dim = self.manifest.embedding_dim
        if not texts:
            return np.zeros((0, dim), dtype=np.float32)
        model = self._load()
        with self._lock:
            vectors = np.asarray(list(model.embed(texts)), dtype=np.float32)
        if vectors.shape != (len(texts), dim):
            raise EmbeddingIntegrityError(f"unexpected embedding shape {vectors.shape}, expected {(len(texts), dim)}")
        # fastembed returns mean-pooled vectors that are not normalized.
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise EmbeddingIntegrityError("the model returned a zero or non-finite vector")
        return vectors / norms
