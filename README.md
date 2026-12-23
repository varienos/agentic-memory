# agentic-memory

[![ci](https://github.com/varienos/agentic-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/varienos/agentic-memory/actions/workflows/ci.yml)

Coding agents forget every correction when a session ends. agentic-memory is a local [MCP](https://modelcontextprotocol.io) server that lets them write lessons down and find them again, from Claude Code, Codex, Cursor, or any other MCP client.

- **Local.** One SQLite file per project. No account, no API key, no telemetry. Only `setup` uses the network, to download the embedding model.
- **Finds by meaning and by words.** "server exits right after boot" finds the lesson about migrations, and `OPS-1412` finds the lesson that mentions that ticket. Queries and lessons can be in different languages.
- **Safe to write to.** Updates create revisions and never overwrite each other, saving the same lesson again does not create a copy, and the server points out lessons that already say something similar.
- **Yours to manage.** List, export, import, back up, restore, and permanently erase from the command line.

## Quick start

You need [uv](https://docs.astral.sh/uv/) on macOS or on Linux with glibc. Windows and Alpine Linux are not supported.

```bash
uv tool install --managed-python --python 3.13 git+https://github.com/varienos/agentic-memory
```

(The `agentic-memory` package on PyPI is a different project.)

```bash
agentic-memory setup
```

`setup` downloads the embedding model once per machine (about 240 MB), verifies it, and activates the project. Later, `uv tool upgrade agentic-memory` installs the newest version. Now add the server to your client.

**Claude Code**

```bash
claude mcp add --scope user agentic-memory -- agentic-memory serve
```

**Codex**

```bash
codex mcp add agentic-memory -- agentic-memory serve
```

Or copy [examples/codex.toml](examples/codex.toml) into `~/.codex/config.toml`.

**Cursor and others**: copy [examples/mcp.json](examples/mcp.json). If the client cannot find the command, use the full path that `which agentic-memory` prints.

### Tell your agent to use it

The server already tells clients when to search and when to save. Agents follow this more reliably when your `CLAUDE.md` or `AGENTS.md` says it too:

```markdown
## Lessons
- Before you start a task, search agentic-memory for lessons about it.
- When I correct you, or you learn something that is not obvious from the code, save a lesson.
- When a lesson turns out to be wrong, update or archive it.
```

## Projects

Every project has its own database, chosen when the server starts. The default project is `default`. To keep a repository's lessons apart, set it up and name it in that repository's MCP configuration:

```bash
agentic-memory setup --project my-app
```

```bash
claude mcp add --scope project agentic-memory -- agentic-memory serve --project my-app
```

The `AGENTIC_MEMORY_PROJECT` environment variable does the same as `--project`. The model cannot choose or switch projects.

## Tools

| Tool | What it does |
| --- | --- |
| `lesson_search` | Finds lessons for a `query`, best first. Optional `limit` (1 to 10) and `tag`. |
| `lesson_get` | Reads one lesson in full, or an older `revision` of it. |
| `lesson_upsert` | Saves a new lesson, or updates the one named by `id` and `expected_revision`. |
| `lesson_archive` | Takes a wrong or outdated lesson out of search. An update brings it back. |

A lesson has a `title` and `content`, and optionally `why`, `how_to_apply`, `tags`, and `source`.

- **Saving.** A lesson is saved only if the result says `committed: true`. Otherwise `reason` and `message` say what to do.
- **Updating.** Fields you leave out keep their value. If somebody else changed the lesson first, the answer is `stale_revision` and nothing is written.
- **Duplicates.** Saving the same text again returns the existing lesson. Text that has been corrected or archived since is refused (`superseded`, `archived`), so an old version cannot come back unnoticed. For a new lesson, `similar` lists existing ones that probably say the same thing.
- **Search scores.** Results are ranked by `score`. Lessons that have nothing to do with the query are mostly left out. `cosine_similarity` alone says little: identifiers, short queries, and queries in another language often stay between 0.2 and 0.4 for the right lesson.
- **Mistakes.** An argument that a tool does not know is an error, not silently ignored.

The model cannot erase a lesson permanently. Only `agentic-memory purge` can.

## Commands

| Command | What it does |
| --- | --- |
| `setup` | Installs the model and activates a project. Safe to repeat; it also repairs a damaged model. |
| `serve` | Runs the MCP server on stdio. |
| `doctor [--json]` | Checks the model and the database. The exit code is 1 if there is a problem. |
| `list [--tag TAG] [--archived]` | Lists lessons, most recently changed first. |
| `export [FILE] [--tag TAG]` | Writes current lessons as JSON Lines, without archived ones and old revisions. |
| `import FILE` | Adds lessons from JSON Lines. Skips lessons the project already has, had in an older version, or archived. |
| `purge ID` | Erases a lesson and its history from the database. |
| `backup [--dest DIR]` | Writes a verified snapshot and prints its path. Keeps this database's last 10 in that directory. |
| `restore SNAPSHOT` | Replaces the database with a snapshot. Stop all servers first. |

All commands accept `--project`, `--db FILE`, and `--cache-dir DIR`.

`restore` keeps the replaced database in a `replaced-…` directory next to the new one. It also works when the current database is damaged, and an interrupted restore can simply be run again.

## Data and privacy

| What | Where |
| --- | --- |
| Lessons | `~/.local/share/agentic-memory/<project>/lessons.sqlite3` |
| Backups | `~/.local/share/agentic-memory/<project>/backups/` |
| Model, shared by all projects | `~/.cache/agentic-memory/models/` (follows `XDG_CACHE_HOME`) |

The database, its backups, and files written by `export FILE` are readable only by you. (`export > file` follows your shell's umask.) Nothing is encrypted. Lessons that your agent reads become part of its conversation, so they reach the provider of its model. If a secret ends up in a lesson, `purge` removes it from the database file, but not from earlier backups and exports. See [SECURITY.md](SECURITY.md).

## How search works

Lessons are split into overlapping windows of 112 tokens and embedded with [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2), which covers about 50 languages. The model is pinned by revision, and every file is checked against its SHA-256 before it is loaded.

A lesson's score is its cosine similarity plus half the share of the query's words it contains. Rare words count more, so a ticket id matters and "the" does not.

[tests/test_retrieval.py](tests/test_retrieval.py) measures this on 20 English and Turkish lessons and 28 queries that mostly avoid the lesson's own wording:

| Ranking | Right lesson first | In the first three |
| --- | --- | --- |
| Vectors only | 22 of 28 | 25 of 28 |
| Vectors and words | 25 of 28 | 26 of 28 |

The set is small, and the word weight was chosen on it, so read this as a regression test and not as a benchmark. With 12,000 synthetic lessons, a search took about 120 ms on an Apple Silicon laptop.

## Development

```bash
git clone https://github.com/varienos/agentic-memory.git
cd agentic-memory
uv sync
uv run python -m unittest discover -s tests
uv run ruff check . && uv run ruff format --check .
```

The first test run downloads the model into a temporary directory. Set `AGENTIC_MEMORY_TEST_CACHE` to keep it somewhere else.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the module overview and the rules for changes, and [CHANGELOG.md](CHANGELOG.md) for what changed.

## License

[MIT](LICENSE). The embedding model is downloaded separately and has its own license (Apache 2.0).
