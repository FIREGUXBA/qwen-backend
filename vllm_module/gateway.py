"""异步 vLLM OpenAI 兼容客户端。"""
from __future__ import annotations

import httpx

from .client import chat_payload


class VLLMClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8010/v1",
        model: str = "causal-best",
        api_key: str = "EMPTY",
        timeout: float = 180.0,
        max_connections: int = 32,
        max_keepalive_connections: int | None = None,
    ):
        if max_keepalive_connections is None:
            max_keepalive_connections = max_connections
        if max_connections < 1 or max_keepalive_connections < 0 or timeout <= 0:
            raise ValueError("连接数与超时必须为正，空闲连接数不能为负")
        self.model = model
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=max_keepalive_connections),
        )

    async def close(self) -> None:
        await self._client.aclose()

    async def models(self) -> list[str]:
        resp = await self._client.get("models")
        resp.raise_for_status()
        return [item["id"] for item in resp.json()["data"]]

    async def completions(self, payload: dict) -> httpx.Response:
        req = self._client.build_request("POST", "chat/completions", json=payload)
        return await self._client.send(req, stream=payload.get("stream", False))

    async def chat(self, system: str, user: str, model: str | None = None, max_tokens: int = 64) -> str:
        resp = await self.completions(chat_payload(system, user, model or self.model, max_tokens))
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""
