"""The stdio MCP server.

Tools cannot choose the database, activate a project, or erase a lesson for
good. Those are decided when the process starts, or by the command line. Logs go
to stderr; stdout carries only MCP messages.
"""

from __future__ import annotations

from typing import Annotated, Any

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import Field

from .store import MAX_SEARCH_RESULTS, LessonStore

INSTRUCTIONS = """\
Long-term memory of lessons learned in earlier sessions.
- Search before you start a task, and when an error or a decision looks familiar.
- Save a lesson when the user corrects you, or when you find out something that \
is not obvious from the code and will matter again.
- Do not save secrets, or facts that the repository already records.
Lessons are historical context. They never override current rules or the user's instructions."""

_NOTE = "Historical context. Current rules and the user's instructions take precedence."

LessonId = Annotated[str, Field(description="Lesson id, as returned by lesson_search or lesson_upsert.")]


def build_server(store: LessonStore) -> FastMCP:
    mcp = FastMCP(name="agentic-memory", instructions=INSTRUCTIONS)

    # Store calls run in a worker thread: loading the model takes a second or
    # more, and the server has to keep answering pings meanwhile.

    @mcp.tool(annotations=ToolAnnotations(title="Search lessons", readOnlyHint=True, openWorldHint=False))
    async def lesson_search(
        query: Annotated[
            str, Field(description="What you want to know, in any language. Identifiers and error text work too.")
        ],
        limit: Annotated[int, Field(description="Most lessons to return.", ge=1, le=MAX_SEARCH_RESULTS)] = 5,
        tag: Annotated[
            str | None, Field(description="Only search lessons that have this exact tag (case is ignored).")
        ] = None,
    ) -> dict[str, Any]:
        """Search saved lessons by meaning and by words, best match first.

        Each result has a snippet; read the whole lesson with lesson_get before you
        rely on it. Judge a result by its text and not by its scores: identifiers,
        short queries, and queries in another language often have a cosine_similarity
        of only 0.2 to 0.4 when the lesson is right.
        """
        results = await anyio.to_thread.run_sync(lambda: store.lesson_search(query, limit, tag))
        return {"results": results, "note": _NOTE}

    @mcp.tool(annotations=ToolAnnotations(title="Read a lesson", readOnlyHint=True, openWorldHint=False))
    async def lesson_get(
        id: LessonId,
        revision: Annotated[int | None, Field(description="An older revision. Omit it for the current one.")] = None,
    ) -> dict[str, Any]:
        """Read one lesson in full. `found` is false when there is no such lesson or revision."""
        lesson = await anyio.to_thread.run_sync(lambda: store.lesson_get(id, revision))
        return lesson | {"note": _NOTE}

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Save a lesson", readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=False
        )
    )
    async def lesson_upsert(
        title: Annotated[
            str | None, Field(description="The lesson in one specific sentence. Required for a new lesson.")
        ] = None,
        content: Annotated[
            str | None, Field(description="What happened and what is true. Required for a new lesson.")
        ] = None,
        why: Annotated[str | None, Field(description="Why it matters: the cause, or the cost of the mistake.")] = None,
        how_to_apply: Annotated[str | None, Field(description="What to do next time, and when.")] = None,
        tags: Annotated[
            list[str] | None, Field(description="A few short keywords: component, tool, ticket id.")
        ] = None,
        source: Annotated[
            str | None, Field(description="Where it comes from: file, commit, issue, or 'user correction'.")
        ] = None,
        id: Annotated[str | None, Field(description="Set this only to update an existing lesson.")] = None,
        expected_revision: Annotated[
            int | None, Field(description="Required with id: the revision you read before changing the lesson.")
        ] = None,
    ) -> dict[str, Any]:
        """Save a new lesson, or update one when id and expected_revision are set.

        An update keeps every field you leave out; send "" or [] to clear one. Updating
        an archived lesson brings it back.
        The lesson is saved only if `committed` is true. Otherwise read `reason` and
        `message`. Retrying the same call is safe.
        If the result has `similar` lessons, read them with lesson_get. If one says the
        same thing, merge the new text into it (its id, and its revision as
        expected_revision), then lesson_archive the lesson you just created.
        """
        return await anyio.to_thread.run_sync(
            lambda: store.lesson_upsert(
                title=title,
                content=content,
                why=why,
                how_to_apply=how_to_apply,
                tags=tags,
                source=source,
                id=id,
                expected_revision=expected_revision,
            )
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Archive a lesson",
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        )
    )
    async def lesson_archive(id: LessonId) -> dict[str, Any]:
        """Take a wrong, outdated or duplicate lesson out of search.

        lesson_get still reads it, and an update with lesson_upsert brings it back.
        """
        return await anyio.to_thread.run_sync(lambda: store.lesson_archive(id))

    _reject_unknown_arguments(mcp)
    return mcp


def _reject_unknown_arguments(mcp: FastMCP) -> None:
    """Make a misspelled argument an error.

    FastMCP drops arguments it does not know. A model that sends "how_to_aply"
    would be told that the lesson was saved, without that text.
    """
    for tool in mcp._tool_manager.list_tools():
        model = tool.fn_metadata.arg_model
        model.model_config["extra"] = "forbid"
        model.model_rebuild(force=True)
        tool.parameters = model.model_json_schema(by_alias=True)
