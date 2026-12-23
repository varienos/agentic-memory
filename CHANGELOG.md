# Changelog

## 0.1.0 (unreleased)

First public release.

- MCP tools `lesson_search`, `lesson_get`, `lesson_upsert`, and `lesson_archive`.
- Search by meaning and by words, with an optional tag filter.
- Revisions with conflict detection, protection against duplicates, and a hint
  when a new lesson resembles an existing one.
- Commands `setup`, `serve`, `doctor`, `list`, `export`, `import`, `purge`,
  `backup`, and `restore`.
- A multilingual embedding model, pinned by revision and verified by SHA-256.
- No network access after `setup`. The telemetry of onnxruntime is turned off.
