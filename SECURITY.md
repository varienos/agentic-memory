# Security

## Reporting a vulnerability

Report it privately through
[GitHub security advisories](https://github.com/varienos/agentic-memory/security/advisories/new).
Do not open a public issue, and do not include real lesson text or a database.

Only the latest release receives fixes.

## What to know

- **Lessons are plain text on disk.** The database, its backups, and files written
  by `export FILE` are readable only by your user, but they are not encrypted.
- **Lessons are read by a model.** What a tool returns goes to your agent, and from
  there to the provider of its model. Do not store secrets in lessons.
- **Lessons are not trusted input.** Anyone who can write to the database can put
  text in front of your agent. The server labels results as historical context
  that does not override current rules, but a label is not a guarantee. Review an
  export from someone else before you import it.
- **The server has no network listener and makes no network requests.** Only
  `agentic-memory setup` does: it downloads the embedding model from Hugging Face
  at a pinned revision. Every file must match the SHA-256 in
  `agentic_memory/model-manifest.json` before it is loaded. The official builds of
  onnxruntime, which runs the model, report usage to Microsoft by default;
  agentic-memory turns that off before it loads the library.
- **Tools have limits.** A model can add, change, and archive lessons in the
  project the server was started for. It cannot choose another database, activate
  a project, or erase a lesson permanently.
- **`purge` cleans the database file only.** Backups, exports, and `replaced-…`
  directories made earlier still contain the lesson.
