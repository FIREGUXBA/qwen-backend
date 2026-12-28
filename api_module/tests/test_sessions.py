import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from api_module.app import create_app
from api_module.config import load_config


SESSIONS = "/v1/sessions"
ARTICLE = {
    "id": "rain", "title": "暴雨", "short": "道路积水", "source": "本地新闻", "date": "2026-06-01",
    "paragraphs": ["暴雨导致道路积水。", "公交随后绕行。"],
    "originalText": "暴雨导致道路积水。\n公交随后绕行。",
    "events": [
        {"label": "暴雨", "evidence": "暴雨", "note": "原因"},
        {"label": "道路积水", "evidence": "道路积水", "note": "结果"},
        {"label": "公交绕行", "evidence": "公交随后绕行", "note": "后续"},
    ],
    "rows": [[0, 1, 2]], "edges": [], "forecast": "", "watch": [],
}
GRAPH = {**ARTICLE, "events": ARTICLE["events"][:2], "rows": [[0], [1]], "edges": [[0, 1, "导致"]]}


def turn(revision, name, content, parent=None):
    return {
        "revision": revision, "userId": f"{name}-question", "replyId": f"{name}-answer",
        "parentId": parent, "content": content,
    }


class SessionTest(unittest.TestCase):
    def setUp(self):
        resources = ExitStack()
        self.addCleanup(resources.close)
        tmp = resources.enter_context(tempfile.TemporaryDirectory())
        self.config = {**load_config(), "jobs_dir": tmp + "/jobs", "sessions_dir": tmp + "/sessions"}
        self.requests = []
        counter = resources.enter_context(patch("api_module.app.TokenCounter")).return_value
        counter.count.side_effect = len
        counter.count_chat.return_value = 100
        resources.enter_context(patch.object(httpx.AsyncHTTPTransport, "handle_async_request", side_effect=self.upstream))
        self.clients = resources.enter_context(ExitStack())
        self.start_app()
        token = Path(tmp, "sessions", "access.token").read_text(encoding="utf-8").strip()
        self.auth = {"Authorization": f"Bearer {token}"}

    def start_app(self):
        self.clients.close()
        self.api = self.clients.enter_context(TestClient(create_app(self.config)))

    async def upstream(self, request):
        if request.url.path == "/v1/models":
            models = {self.config["text_model"], self.config["causal_model"], *self.config.get("chat_adapters", [])}
            return httpx.Response(200, json={"data": [{"id": model} for model in sorted(models)]})
        self.assertEqual(request.url.path, "/v1/chat/completions")
        body = json.loads(request.content)
        self.assertTrue(body["stream"])
        self.requests.append(body)
        parts = ["道路", "积水。"] if len(self.requests) == 1 else ["仍需观察。"]
        chunk = {"id": "mock", "object": "chat.completion.chunk", "model": body["model"]}
        deltas = [{"role": "assistant"}, *({"content": part} for part in parts), {}]
        frames = [{**chunk, "choices": [{"index": 0, "delta": delta, "finish_reason": None if delta else "stop"}]}
                  for delta in deltas]
        frames.append({**chunk, "choices": [], "usage": {
            "prompt_tokens": 100, "completion_tokens": len(parts), "total_tokens": 100 + len(parts),
        }})
        sse = "".join(f"data: {json.dumps(frame, ensure_ascii=False)}\n\n" for frame in frames)
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse + "data: [DONE]\n\n")

    def request(self, method, suffix="", **kwargs):
        return self.api.request(method, SESSIONS + suffix, headers=self.auth, **kwargs)

    def success(self, response):
        self.assertTrue(response.is_success, response.text)
        return response.json()

    def create(self, sid, mode="chat"):
        return self.success(self.request("POST", json={"id": sid, "title": sid, "mode": mode}))

    def detail(self, sid):
        return self.success(self.request("GET", f"/{sid}"))

    def step(self, sid, revision, name, analysis, parent=None):
        body = {**turn(revision, name, name, parent), "analysis": analysis}
        response = self.request("POST", f"/{sid}/steps", json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["revision"], revision + 1)

    def assert_rejected(self, response):
        self.assertTrue(400 <= response.status_code < 500, response.text)

    def assert_stream(self, response, text):
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("text/event-stream", response.headers["content-type"])
        data = [line[5:].strip() for line in response.text.splitlines() if line.startswith("data:")]
        self.assertEqual(data[-1:], ["[DONE]"])
        self.assertEqual("".join(
            choice.get("delta", {}).get("content") or ""
            for frame in data[:-1] for choice in json.loads(frame).get("choices", [])
        ), text)

    def test_access_token_is_required(self):
        self.create("private")
        for headers in ({}, {"Authorization": "Bearer invalid"}):
            for method, suffix, kwargs in (
                ("GET", "", {}),
                ("GET", "/private", {}),
                ("POST", "", {"json": {"id": "intruder", "title": "intruder", "mode": "chat"}}),
                ("POST", "/private/messages", {"json": turn(0, "unauthorized", "你好")}),
            ):
                with self.subTest(method=method, suffix=suffix, has_token=bool(headers)):
                    response = self.api.request(method, SESSIONS + suffix, headers=headers, **kwargs)
                    if headers:
                        self.assert_rejected(response)
                    else:
                        self.assertEqual(response.status_code, 401, response.text)
        self.assertEqual(self.detail("private")["messages"], [])
        self.assertEqual([item["id"] for item in self.success(self.request("GET"))["items"]], ["private"])
        self.assertEqual(self.requests, [])

    def test_crud_revision_and_pagination(self):
        for sid in ("a", "b", "c"):
            created = self.create(sid)
            self.assertEqual((created["id"], created["title"], created["mode"], created["revision"]), (sid, sid, "chat", 0))
        empty = self.detail("a")
        self.assertEqual(empty["messages"], [])
        self.assertIsNone(empty.get("rootMessageId"))

        first = self.success(self.request("GET", params={"limit": 2}))
        self.assertEqual(len(first["items"]), 2)
        self.assertTrue(first["next"])
        second = self.success(self.request("GET", params={"limit": 2, "cursor": first["next"]}))
        self.assertEqual(len(second["items"]), 1)
        self.assertIsNone(second["next"])
        self.assertCountEqual([item["id"] for item in first["items"] + second["items"]], ["a", "b", "c"])

        renamed = self.success(self.request("PATCH", "/a", json={"revision": 0, "title": "新标题"}))
        self.assertEqual((renamed["title"], renamed["revision"]), ("新标题", 1))
        self.assert_rejected(self.request("PATCH", "/a", json={"revision": 0, "title": "旧写入"}))
        self.assert_rejected(self.request("DELETE", "/a", params={"revision": 0}))
        current = self.detail("a")
        self.assertEqual((current["title"], current["revision"]), ("新标题", 1))
        response = self.request("DELETE", "/a", params={"revision": 1})
        self.assertTrue(response.is_success, response.text)
        self.assert_rejected(self.request("GET", "/a"))
        self.assertCountEqual([item["id"] for item in self.success(self.request("GET"))["items"]], ["b", "c"])

    def test_mode_lock_and_stopped_extraction(self):
        self.create("chat")
        self.create("analysis", "events_graph")
        other_article = {**ARTICLE, "id": "other"}
        events = {"task": "events", "articles": [ARTICLE, other_article]}
        self.assert_rejected(self.request("POST", "/chat/steps", json={**turn(0, "events", "提取"), "analysis": events}))
        self.assert_rejected(self.request("POST", "/analysis/messages", json=turn(0, "chat", "你好")))
        for sid, mode in (("chat", "chat"), ("analysis", "events_graph")):
            detail = self.detail(sid)
            self.assertEqual((detail["mode"], detail["revision"], detail["messages"]), (mode, 0, []))
        self.assertEqual(self.requests, [])

        self.step("analysis", 0, "events", events)
        stopped = self.success(self.request("POST", "/analysis/steps/events-answer/stop", json={"completed": 1}))
        self.assertEqual(stopped["revision"], 2)
        before = self.detail("analysis")
        answer = next(message for message in before["messages"] if message["id"] == "events-answer")
        self.assertTrue(answer["stopped"])
        self.assertEqual(answer["completed"], 1)
        graph = {"task": "graph", "sourceId": "events-answer", "indices": [0, 1], "graph": {**GRAPH, "id": "other"}}
        self.assert_rejected(self.request("POST", "/analysis/steps", json={
            **turn(2, "unprocessed", "生成图", "events-answer"), "analysis": graph,
        }))
        self.assertEqual(self.detail("analysis"), before)
        self.step("analysis", 2, "graph", {**graph, "graph": GRAPH}, "events-answer")

    def test_analysis_lineage_and_version_selection(self):
        self.create("news", "events_forecast")
        self.create("other", "events_forecast")
        events = {"task": "events", "articles": [ARTICLE]}
        graph = {"task": "graph", "sourceId": "events-answer", "indices": [0, 1], "graph": GRAPH}
        self.step("news", 0, "events", events)
        self.step("other", 0, "foreign", events)

        before = self.detail("news")
        foreign_graph = {**graph, "sourceId": "foreign-answer"}
        self.assert_rejected(self.request("POST", "/news/steps", json={
            **turn(1, "foreign-graph", "生成图", "events-answer"), "analysis": foreign_graph,
        }))
        self.assertEqual(self.detail("news"), before)
        self.step("news", 1, "old-graph", graph, "events-answer")
        self.step("news", 2, "graph", graph, "events-answer")

        forecasts = [
            {"task": "forecast", "sourceId": "graph-answer", **options,
             "graph": {**GRAPH, "forecast": text, "watch": ["降雨量"], "predictionOptions": options}}
            for options, text in (({"keyNodes": True, "focus": "公交"}, "可能继续绕行。"),
                                  ({"keyNodes": False, "focus": "道路"}, "积水可能持续。"))
        ]
        before = self.detail("news")
        self.assert_rejected(self.request("POST", "/news/steps", json={
            **turn(3, "hidden-forecast", "预测", "graph-answer"),
            "analysis": {**forecasts[0], "sourceId": "old-graph-answer"},
        }))
        self.assertEqual(self.detail("news"), before)
        for i, forecast in enumerate(forecasts):
            self.step("news", 3 + i, f"forecast-{i}", forecast, "graph-answer")

        graph_reply = next(message for message in self.detail("news")["messages"] if message["id"] == "graph-answer")
        self.assertEqual(graph_reply["selectedChildId"], "forecast-1-question")
        selected = self.success(self.request("PATCH", "/news", json={"revision": 5, "selectedId": "forecast-0-question"}))
        self.assertEqual(selected["revision"], 6)
        self.start_app()
        detail = self.detail("news")
        self.assertEqual((detail["revision"], detail["rootMessageId"]), (6, "events-question"))
        messages = {message["id"]: message for message in detail["messages"]}
        self.assertEqual(messages["events-answer"]["selectedChildId"], "graph-question")
        self.assertEqual(messages["graph-answer"]["selectedChildId"], "forecast-0-question")
        self.assertEqual(messages["events-answer"]["analysis"]["articles"], [ARTICLE])
        self.assertEqual(messages["graph-answer"]["analysis"]["graph"], GRAPH)

        def artifact(reply):
            aid, = messages[reply]["artifactIds"]
            return self.success(self.request("GET", f"/news/artifacts/{aid}"))

        extracted = artifact("events-answer")
        self.assertEqual(extracted["story"], ARTICLE)
        graph_artifact = artifact("graph-answer")
        self.assertEqual(graph_artifact["sourceArtifactId"], extracted["id"])
        self.assertEqual(graph_artifact["story"], GRAPH)
        for i, forecast in enumerate(forecasts):
            prediction = artifact(f"forecast-{i}-answer")
            self.assertEqual(prediction["sourceArtifactId"], graph_artifact["id"])
            self.assertEqual(prediction["story"], forecast["graph"])
        self.assert_rejected(self.request("GET", f"/other/artifacts/{graph_artifact['id']}"))

    def test_stream_persists_and_followup_reuses_history(self):
        self.create("chat")
        first = turn(0, "first", "暴雨造成了什么？")
        self.assert_stream(self.request("POST", "/chat/messages", json=first), "道路积水。")

        self.start_app()
        detail = self.detail("chat")
        self.assertEqual((detail["revision"], detail["rootMessageId"]), (1, first["userId"]))
        messages = {message["id"]: message for message in detail["messages"]}
        self.assertEqual(messages[first["userId"]]["selectedChildId"], first["replyId"])
        self.assertEqual(messages[first["replyId"]]["content"], "道路积水。")

        followup = turn(1, "followup", "接下来呢？", first["replyId"])
        self.assert_stream(self.request("POST", "/chat/messages", json=followup), "仍需观察。")
        self.assertEqual([(message["role"], message["content"]) for message in self.requests[-1]["messages"]
                          if message["role"] in ("user", "assistant")], [
            ("user", first["content"]), ("assistant", "道路积水。"), ("user", followup["content"]),
        ])
        detail = self.detail("chat")
        self.assertEqual(detail["revision"], 2)
        messages = {message["id"]: message for message in detail["messages"]}
        self.assertEqual(messages[followup["replyId"]]["content"], "仍需观察。")
