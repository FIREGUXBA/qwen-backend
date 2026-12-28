"""vLLM OpenAI 兼容接口的薄客户端。"""
from __future__ import annotations

import httpx


def chat_payload(system: str, user: str, model: str, max_tokens: int) -> dict:
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": False},
    }


class VLLMClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8010/v1",
        model: str = "causal-best",
        api_key: str = "EMPTY",
        timeout: float = 180.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def chat(self, system: str, user: str, model: str | None = None, max_tokens: int = 64) -> str:
        payload = chat_payload(system, user, model or self.model, max_tokens)
        headers = {"Authorization": f"Bearer {self.api_key}"}
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"] or ""

    def health(self) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/models", timeout=10)
            return resp.status_code == 200
        except httpx.RequestError:
            return False
