import asyncio
import json
import tempfile
import time
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from api_module.app import create_app
from api_module.config import load_config
from vllm_module.serve import DEFAULTS as ENGINE_DEFAULTS, build_argv

DOC = {
    "doc_id": "D1", "doc_name": "降雨", "doc_text": "大雨导致道路积水。",
    "events": [{"事件编号": "a", "原句": "大雨", "来源": "新闻"}, {"事件编号": "b", "原句": "道路积水"}],
    "split": True,
}


class BackendTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        tmp = stack.enter_context(tempfile.TemporaryDirectory())
        self.models = ["qwen3-8b", "causal-best"]
        self.requests = []
        self.block = asyncio.Event()
        self.block.set()
        counter = stack.enter_context(patch("api_module.app.TokenCounter")).return_value
        counter.count.side_effect = len
        counter.count_chat.return_value = 100
        stack.enter_context(patch.object(httpx.AsyncHTTPTransport, "handle_async_request", side_effect=self.upstream))
        self.api = stack.enter_context(TestClient(create_app({**load_config(), "jobs_dir": tmp, "sessions_dir": tmp + '/sessions'})))

    async def upstream(self, request):
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": m} for m in self.models]})
        self.assertEqual(request.url.path, "/v1/chat/completions")
        body = json.loads(request.content)
        self.requests.append(body)
        if body["model"] == "ordered-best":
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"is_causal":true}'}}]})
        if body["model"] == "causal-best":
            await self.block.wait()
            text = '{"is_causal":true,"cause":"事件1","effect":"事件2"}'
            return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})
        if body.get("max_tokens") == -1:
            return httpx.Response(400, json={"error": "bad limit"})
        if body.get("stream"):
            return httpx.Response(200, content=b"data: [DONE]\n\n")
        return httpx.Response(200, json={"id": "1", "model": body["model"], "choices": []})

    def test_models_and_health(self):
        self.assertEqual(self.api.get("/health").json()["models"], self.models)
        self.assertEqual([m["id"] for m in self.api.get("/v1/models").json()["data"]], ["qwen3-8b"])
        self.models.pop()
        self.assertEqual(self.api.get("/health").status_code, 503)

    def test_shared_adapter(self):
        self.models = ["qwen3-8b", "ordered-best"]
        with tempfile.TemporaryDirectory() as tmp, TestClient(create_app({
            "jobs_dir": tmp, "sessions_dir": tmp + '/sessions', "causal_model": "ordered-best", "chat_adapters": ["ordered-best"],
        })) as api:
            self.assertEqual([m["id"] for m in api.get("/v1/models").json()["data"]], self.models)
            body = {"model": "ordered-best", "messages": [{"role": "user", "content": "判断"}]}
            self.assertEqual(api.post("/v1/chat/completions", json=body).status_code, 200)
            self.assertEqual(self.requests[-1]["model"], "ordered-best")
            path = api.post("/v1/causal/jobs", json=DOC).headers["Location"]
            for _ in range(100):
                job = api.get(path).json()
                if job["status"] == "succeeded":
                    break
                time.sleep(0.01)
            self.assertIn("事件1是否导致", self.requests[-1]["messages"][-1]["content"])
            edge, = job["result"]["graph"]["causal_edges"]
            self.assertEqual((edge["cause"], edge["effect"]), ("a", "b"))

    def test_chat_and_stream(self):
        path = "/v1/chat/completions"
        body = {"messages": [{"role": "user", "content": "你好"}], "temperature": 0.2}
        self.assertEqual(self.api.post(path, json={**body, "model": "causal-best"}).status_code, 400)
        self.assertEqual(self.api.post(path, json=body).json()["model"], "qwen3-8b")
        self.assertFalse(self.requests[0]["chat_template_kwargs"]["enable_thinking"])
        self.assertEqual(self.requests[0]["temperature"], 0.2)
        stream = self.api.post(path, json={**body, "stream": True})
        self.assertIn("text/event-stream", stream.headers["content-type"])
        self.assertEqual(stream.text, "data: [DONE]\n\n")
        error = self.api.post(path, json={**body, "stream": True, "max_tokens": -1})
        self.assertEqual(error.status_code, 400)
        self.assertEqual(error.json()["error"], "bad limit")

    def test_prompt_details_flag(self):
        self.assertIn("--enable-prompt-tokens-details", build_argv(ENGINE_DEFAULTS))
        disabled = {**ENGINE_DEFAULTS, "enable_prompt_tokens_details": False}
        self.assertIn("--no-enable-prompt-tokens-details", build_argv(disabled))

    def test_stream_cache_usage(self):
        self.api.app.state.cfg["enable_prompt_tokens_details"] = True
        first = {'choices': [{'delta': {'content': '春'}}], 'usage': {'prompt_tokens': 80}}
        final = {'choices': [], 'usage': {'prompt_tokens': 80, 'completion_tokens': 1}}
        options = {'include_usage': True, 'continuous_usage_stats': True}
        body = {'messages': [{'role': 'user', 'content': '你好'}], 'stream': True, 'stream_options': options}
        for hit in (0, 64):
            if hit:
                final['usage']['prompt_tokens_details'] = {'cached_tokens': hit}
            raw = ''.join(f'data: {json.dumps(obj, ensure_ascii=False)}\r\n\r\n' for obj in [first, final])

            async def chunks():
                for byte in (raw + 'data: [DONE]\n\n').encode():
                    yield bytes([byte])

            with patch.object(self.api.app.state.models.client, 'completions',
                              return_value=httpx.Response(200, content=chunks())) as completions:
                response = self.api.post('/v1/chat/completions', json=body)
            self.assertEqual(completions.call_args.args[0]['stream_options'], options)
            delta, summary, done, _ = response.text.split('\n\n')
            self.assertEqual(json.loads(delta[5:]), first)
            self.assertEqual(json.loads(summary[5:])['usage']['prompt_tokens_details']['cached_tokens'], hit)
            self.assertEqual(done, 'data: [DONE]')

    def test_nonstream_cache_usage_requires_known_engine_support(self):
        body = {'messages': [{'role': 'user', 'content': '你好'}]}
        for enabled in (False, True):
            self.api.app.state.cfg['enable_prompt_tokens_details'] = enabled
            upstream = httpx.Response(200, json={'choices': [], 'usage': {'prompt_tokens': 80}})
            with patch.object(self.api.app.state.models.client, 'completions', return_value=upstream):
                usage = self.api.post('/v1/chat/completions', json=body).json()['usage']
            self.assertEqual(usage.get('prompt_tokens_details'), {'cached_tokens': 0} if enabled else None)

    def test_frozen_sampling_parameters(self):
        body = {
            "model": "qwen3-8b", "messages": [{"role": "user", "content": "判断前序事件"}],
            "chat_template_kwargs": {"enable_thinking": True}, "max_tokens": 6656,
            "temperature": 0.6, "top_p": 0.95, "seed": 731, "stream": False,
        }
        response = self.api.post("/v1/chat/completions", json=body)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(self.requests, [body])

    def test_invalid_job(self):
        path = "/v1/causal/jobs"
        self.assertEqual(self.api.post(path, content="{", headers={"content-type": "application/json"}).status_code, 400)
        for change in ({"split": "false"}, {"events": DOC["events"] * 2}, {"doc_name": " "}):
            self.assertEqual(self.api.post(path, json={**DOC, **change}).status_code, 422)
        self.assertEqual(self.api.get(path + "/missing").status_code, 404)
        self.assertEqual(self.api.delete(path + "/missing").status_code, 404)
        self.assertEqual(self.api.get("/health").json()["jobs"]["total"], 0)

    def wait_status(self, path, status):
        for _ in range(100):
            job = self.api.get(path).json()
            if job["status"] == status:
                return job
            time.sleep(0.01)
        self.fail(job)

    def test_predict_and_split(self):
        created = self.api.post("/v1/causal/jobs", json=DOC)
        self.assertEqual(created.status_code, 202)
        path = created.headers["location"]
        self.assertEqual(path, "/v1/causal/jobs/" + created.json()["job_id"])
        job = self.wait_status(path, "succeeded")
        graph = job["result"]["graph"]
        self.assertEqual(graph["causal_edges"][0]["cause"], "a")
        self.assertEqual(graph["events"][0]["来源"], "新闻")
        self.assertEqual(job["result"]["pattern_library"]["instances"], [])
        self.assertEqual(self.api.delete(path).status_code, 409)

    def test_cancel_running_and_queued(self):
        self.block.clear()
        path = self.api.post("/v1/causal/jobs", json=DOC).headers["location"]
        self.wait_status(path, "running")
        second = self.api.post("/v1/causal/jobs", json=DOC).headers["location"]
        self.assertEqual(self.api.delete(second).json()["status"], "cancelled")
        self.assertEqual(self.api.delete(path).json()["status"], "cancelling")
        self.api.portal.call(self.block.set)
        result = self.wait_status(path, "cancelled")["result"]
        self.assertIn("graph", result)
        self.assertNotIn("pattern_library", result)
