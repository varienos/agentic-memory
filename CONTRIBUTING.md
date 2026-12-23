# Contributing to agentic-memory

Keep the server local and small. A reviewer should be able to reproduce your change without an account or a real lesson database.

## Development setup

Use macOS or Linux and [uv](https://docs.astral.sh/uv/getting-started/installation/). Fork the repository, clone your fork, and run the same checks as CI:

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m unittest discover -s tests
```

The tests use the real embedding model. The first run downloads it (about 240 MB) into a temporary directory; set `AGENTIC_MEMORY_TEST_CACHE` to keep it somewhere else. No test touches your own lessons.

To try your changes in an MCP client without mixing them with your own data, point the server at a separate file:

```bash
uv run agentic-memory setup --db /tmp/agentic-memory-dev/lessons.sqlite3
uv run agentic-memory serve --db /tmp/agentic-memory-dev/lessons.sqlite3
```

## Where to make changes

| Area | Module |
| --- | --- |
| MCP tools and the text the model reads | [server.py](agentic_memory/server.py) |
| Saving, searching, archiving, purging, backups | [store.py](agentic_memory/store.py) |
| Replacing a database safely | [restore.py](agentic_memory/restore.py) |
| Locks, connections, schema, verified copies | [database.py](agentic_memory/database.py) |
| Model installation, chunking, vectors | [embedding.py](agentic_memory/embedding.py) |
| Commands | [\_\_main\_\_.py](agentic_memory/__main__.py) |

## Before submitting

Open an [issue](https://github.com/varienos/agentic-memory/issues) first for a new tool, a new dependency, or a change to the database schema. Follow the [code of conduct](CODE_OF_CONDUCT.md).

- Describe the problem and the smallest example that shows it. A fix needs a test that fails without it.
- For a change to ranking, report the result of `uv run python tests/test_retrieval.py` before and after. Add queries that show the problem instead of tuning constants to the existing ones.
- A change to `SCHEMA_VERSION` or to the model makes existing databases unusable unless it comes with a migration.
- Tool names, descriptions, and errors are read by a model. Say what to do next, and keep them short.
- Update the [README](README.md) and the [changelog](CHANGELOG.md) for user-visible changes.
- Keep real lessons, databases, credentials, and local paths out of the diff. Report vulnerabilities as described in [SECURITY.md](SECURITY.md).
