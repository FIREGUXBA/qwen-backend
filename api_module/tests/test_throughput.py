import asyncio
import tempfile
import unittest
from unittest.mock import patch

import httpx

from api_module.app import create_app
from api_module.config import PKG_DIR, load_config
from vllm_module.serve import DEFAULTS, build_argv


class ThroughputTest(unittest.IsolatedAsyncioTestCase):
    async def test_upstream_can_receive_64_requests_before_replying(self):
        # 上游在收到最后一条请求之前不响应，可以发现客户端连接池提前排队的问题。
        received = 0
        ready = asyncio.Event()

        async def upstream(reader, writer):
            nonlocal received
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                length = headers.lower().split(b"content-length: ")[1].split(b"\r\n")[0]
                await reader.readexactly(int(length))
                received += 1
                if received == 64:
                    ready.set()
                await ready.wait()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{}")
                await writer.drain()
            finally:
                writer.close()

        server = await asyncio.start_server(upstream, "127.0.0.1", 0)
        cfg = load_config(str(PKG_DIR / "config.yaml"))
        cfg["vllm_base_url"] = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        async with server:
            with (
                tempfile.TemporaryDirectory() as tmp,
                patch("api_module.app.TokenCounter"),
                patch("api_module.app.ModelService.check_models"),
            ):
                app = create_app({**cfg, "jobs_dir": tmp, "sessions_dir": tmp + '/sessions'})
                transport = httpx.ASGITransport(app=app)
                async with (
                    app.router.lifespan_context(app),
                    httpx.AsyncClient(transport=transport, base_url="http://test") as c,
                ):
                    payload = {"messages": [{"role": "user", "content": "测试"}]}
                    try:
                        batch = asyncio.gather(
                            *(c.post("/v1/chat/completions", json=payload) for _ in range(64))
                        )
                        responses = await asyncio.wait_for(batch, timeout=8)
                        self.assertTrue(all(r.is_success for r in responses))
                    finally:
                        ready.set()

    def test_explicit_scheduler_settings(self):
        argv = build_argv(
            {
                **DEFAULTS,
                "max_num_seqs": 48,
                "max_num_batched_tokens": 4096,
                "enable_prefix_caching": False,
                "enable_chunked_prefill": True,
                "adapters": {"causal-best": "/models/adapter"},
            }
        )
        self.assertEqual(argv[argv.index("--max-num-seqs") + 1], "48")
        self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], "4096")
        self.assertIn("--no-enable-prefix-caching", argv)
        self.assertIn("--enable-chunked-prefill", argv)
        self.assertNotIn("--enforce-eager", argv)
        self.assertIn("causal-best=/models/adapter", argv)
