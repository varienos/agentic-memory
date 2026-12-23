"""Talks to a real server process over stdio."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import unittest

from common import CACHE_DIR, TempDirTestCase, embedding
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agentic_memory.database import DatabaseBusyError
from agentic_memory.restore import restore


class ServerTests(TempDirTestCase):
    def serve_args(self) -> list[str]:
        return ["-m", "agentic_memory", "serve", "--db", str(self.db_path), "--cache-dir", str(CACHE_DIR)]

    def session(self, scenario):
        async def run():
            params = StdioServerParameters(command=sys.executable, args=self.serve_args())
            with open("/dev/null", "w") as quiet:
                async with stdio_client(params, errlog=quiet) as streams, ClientSession(*streams) as session:
                    await session.initialize()
                    return await scenario(session)

        return asyncio.run(run())

    async def call(self, session: ClientSession, tool: str, **arguments):
        result = await session.call_tool(tool, arguments)
        self.assertFalse(result.isError, result.content)
        # Clients that ignore structured output see the same JSON as text.
        self.assertEqual(json.loads(result.content[0].text), result.structuredContent)
        return result.structuredContent

    def test_tools_are_described_for_the_model(self) -> None:
        self.open_store().close()

        async def scenario(session: ClientSession):
            return (await session.list_tools()).tools

        tools = {tool.name: tool for tool in self.session(scenario)}
        self.assertEqual(set(tools), {"lesson_search", "lesson_get", "lesson_upsert", "lesson_archive"})
        for tool in tools.values():
            self.assertTrue(tool.description)
            self.assertIs(tool.inputSchema["additionalProperties"], False)
            for name, schema in tool.inputSchema["properties"].items():
                self.assertIn("description", schema, f"{tool.name}.{name}")
                self.assertNotRegex(name, "db|path|project|cache")
        self.assertTrue(tools["lesson_search"].annotations.readOnlyHint)
        self.assertFalse(tools["lesson_upsert"].annotations.readOnlyHint)
        limit = tools["lesson_search"].inputSchema["properties"]["limit"]
        self.assertEqual((limit["minimum"], limit["maximum"]), (1, 10))

    def test_a_lesson_from_save_to_archive(self) -> None:
        self.open_store().close()

        async def scenario(session: ClientSession):
            self.assertEqual((await self.call(session, "lesson_search", query="vpn"))["results"], [])
            saved = await self.call(
                session,
                "lesson_upsert",
                title="Deploys need the VPN",
                content="SSH times out without it.",
                tags=["ops"],
            )
            self.assertTrue(saved["committed"])
            (hit,) = (await self.call(session, "lesson_search", query="ssh timeout on deploy", tag="ops"))["results"]
            self.assertEqual(hit["id"], saved["id"])

            update = {"id": hit["id"], "expected_revision": hit["revision"], "why": "The host is internal."}
            self.assertEqual((await self.call(session, "lesson_upsert", **update))["revision"], 2)
            lesson = await self.call(session, "lesson_get", id=hit["id"])
            self.assertEqual((lesson["content"], lesson["why"]), ("SSH times out without it.", "The host is internal."))
            self.assertIn("take precedence", lesson["note"])

            await self.call(session, "lesson_archive", id=hit["id"])
            self.assertEqual((await self.call(session, "lesson_search", query="vpn"))["results"], [])

        self.session(scenario)

    def test_errors_tell_the_model_what_to_do(self) -> None:
        async def error(session: ClientSession, tool: str, **arguments) -> str:
            result = await session.call_tool(tool, arguments)
            self.assertTrue(result.isError)
            return result.content[0].text

        async def not_set_up(session: ClientSession):
            self.assertIn("agentic-memory setup", await error(session, "lesson_search", query="x"))

        async def set_up(session: ClientSession):
            self.assertIn("less than or equal to 10", await error(session, "lesson_search", query="x", limit=99))
            self.assertIn("query must not be empty", await error(session, "lesson_search", query=" "))
            self.assertIn("title and content", await error(session, "lesson_upsert", title="x"))
            lesson = {"title": "T", "content": "C"}
            self.assertIn("how_to_aply", await error(session, "lesson_upsert", **lesson, how_to_aply="typo"))
            self.assertIn("tags", await error(session, "lesson_search", query="x", tags=["db"]))
            self.assertEqual((await self.call(session, "lesson_search", query="T C"))["results"], [])

        self.session(not_set_up)
        self.open_store().close()
        self.session(set_up)

    def test_stdout_carries_only_messages_and_restore_waits_for_the_server(self) -> None:
        store = self.open_store()
        snapshot = store.backup(self.tmp / "backups")
        store.close()
        messages = [
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "test", "version": "0"},
                },
            },
            {"method": "notifications/initialized"},
            {"id": 2, "method": "tools/call", "params": {"name": "lesson_search", "arguments": {"query": "x"}}},
        ]
        with subprocess.Popen(
            [sys.executable, *self.serve_args()],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
        ) as server:
            for message in messages:
                server.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
            server.stdin.flush()
            replies = [json.loads(server.stdout.readline()) for _ in range(2)]
            with self.assertRaises(DatabaseBusyError):
                restore(self.db_path, snapshot, embedding().manifest)
            rest, _ = server.communicate(timeout=20)
        self.assertEqual([reply["id"] for reply in replies], [1, 2])
        self.assertEqual((rest, server.returncode), ("", 0))
        restore(self.db_path, snapshot, embedding().manifest)


if __name__ == "__main__":
    unittest.main()
