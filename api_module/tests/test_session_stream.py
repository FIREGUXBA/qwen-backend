import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException, Request

from session_module.schemas import NewSession, Turn
from session_module.store import History
from session_module.stream import chat_response, stop_chat


SID = "chat"
PARTIAL = "道路积水"
TIMEOUT = 2


def sse(payload):
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


class MockVLLMStream(httpx.AsyncByteStream):
    def __init__(self, error=False):
        self.error = error
        self.closed = asyncio.Event()

    async def __aiter__(self):
        yield sse({
            "choices": [{"delta": {"content": PARTIAL}}],
            "usage": {"prompt_tokens": 8, "completion_tokens": 2},
        })
        if self.error:
            yield sse({"error": {"message": "mock vLLM generation error"}})
        else:
            await asyncio.Future()

    async def aclose(self):
        self.closed.set()


class SessionStreamTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.history = History(self.root)
        self.turn = Turn(
            revision=0, create=NewSession(title="测试", mode="chat"),
            userId="question", content="暴雨造成了什么？", replyId="reply",
        )

    async def start_stream(self, *, error=False):
        self.upstream = MockVLLMStream(error=error)
        complete = AsyncMock(return_value=httpx.Response(200, stream=self.upstream))
        state = SimpleNamespace(history=self.history, models=SimpleNamespace(complete=complete), cfg={})
        scope = {
            "type": "http", "asgi": {"spec_version": "2.4"}, "method": "POST",
            "app": SimpleNamespace(state=state),
        }
        self.request = Request(scope)
        self.disconnect = asyncio.Event()
        self.sent = []
        partial_sent = asyncio.Event()

        async def receive():
            await self.disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.body":
                body = message.get("body", b"")
                self.sent.append(body)
                if PARTIAL.encode() in body:
                    partial_sent.set()

        response = chat_response(self.request, SID, self.turn)
        self.task = asyncio.create_task(response(scope, receive, send))
        self.addAsyncCleanup(self.cancel_stream)
        await asyncio.wait_for(partial_sent.wait(), TIMEOUT)
        complete.assert_awaited_once()

    async def cancel_stream(self):
        if not self.task.done():
            self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    def assert_stopped(self, history):
        detail = history.detail(SID)
        self.assertEqual((detail["stage"], detail["revision"]), ("已停止", 1))
        question, reply = detail["messages"]
        self.assertEqual((question["content"], question["selectedChildId"]), (self.turn.content, self.turn.replyId))
        self.assertEqual(reply["content"], PARTIAL)
        self.assertTrue(reply["stopped"])
        self.assertEqual(reply["stats"]["outputTokens"], 2)
        self.assertNotIn("error", reply)

    async def test_stop_keeps_partial_reply_and_closes_upstream(self):
        await self.start_stream()
        await asyncio.wait_for(stop_chat(self.request, SID, self.turn.replyId), TIMEOUT)
        await asyncio.wait_for(self.task, TIMEOUT)
        self.assertTrue(self.upstream.closed.is_set())
        self.assert_stopped(self.history)
        self.assertNotIn(b"[DONE]", b"".join(self.sent))

    async def test_disconnect_keeps_partial_reply_and_closes_upstream(self):
        await self.start_stream()
        self.disconnect.set()
        await asyncio.wait_for(self.task, TIMEOUT)
        self.assertTrue(self.upstream.closed.is_set())
        self.assert_stopped(self.history)

    async def test_restart_recovers_running_reply_from_checkpoint(self):
        saved = asyncio.Event()
        checkpoint = self.history.checkpoint

        def observe_checkpoint(*args, **kwargs):
            checkpoint(*args, **kwargs)
            if kwargs.get("status") == "running":
                saved.set()

        with patch.object(self.history, "checkpoint", side_effect=observe_checkpoint):
            await self.start_stream()
            await asyncio.wait_for(saved.wait(), TIMEOUT)

        self.assertEqual(self.history.detail(SID)["stage"], "生成中")
        restarted = History(self.root)
        self.assert_stopped(restarted)

    async def test_upstream_error_is_streamed_and_persisted(self):
        await self.start_stream(error=True)
        await asyncio.wait_for(self.task, TIMEOUT)
        frames = [line[6:] for line in b"".join(self.sent).splitlines() if line.startswith(b"data: ")]
        self.assertEqual(len(frames), 2)
        error = json.loads(frames[-1])["error"]["message"]
        self.assertTrue(error)
        detail = self.history.detail(SID)
        self.assertEqual(detail["stage"], "生成失败")
        reply = detail["messages"][-1]
        self.assertEqual((reply["content"], reply["error"]), (PARTIAL, error))
        self.assertFalse(reply.get("stopped"))
        self.assertTrue(self.upstream.closed.is_set())

    async def test_concurrent_turn_at_current_revision_conflicts(self):
        await self.start_stream()
        before = self.history.detail(SID)
        followup = Turn(revision=before["revision"], parentId=self.turn.replyId,
                        userId="followup", content="接下来呢？", replyId="next")
        with self.assertRaises(HTTPException) as rejected:
            chat_response(self.request, SID, followup)
        self.assertEqual(rejected.exception.status_code, 409)
        self.assertEqual(self.history.detail(SID), before)
