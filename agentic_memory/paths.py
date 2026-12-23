"""Project identity and data paths.

The project id comes from AGENTIC_MEMORY_PROJECT (default: "default") when the
process starts. Paths never depend on the working directory, and MCP tools
cannot select a project or a database.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

PROJECT_ENV = "AGENTIC_MEMORY_PROJECT"
_PROJECT_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def project_id() -> str:
    raw = os.environ.get(PROJECT_ENV, "").strip() or "default"
    if not _PROJECT_ID_RE.fullmatch(raw):
        raise ValueError(
            f"invalid project id {raw!r}: use 1 to 64 letters, digits, '.', '_' or '-', starting with a letter or digit"
        )
    return raw


def data_dir() -> Path:
    return Path.home() / ".local" / "share" / "agentic-memory" / project_id()


def db_path() -> Path:
    return data_dir() / "lessons.sqlite3"


def model_cache_dir() -> Path:
    """Shared by every project, so the model is downloaded once per machine."""
    base = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(base) if base else Path.home() / ".cache"
    return root / "agentic-memory" / "models"
