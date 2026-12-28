import json

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

from .schemas import ChatCompletion, ChatRequest, ModelInfo, Models
from .service import ModelService

router = APIRouter(prefix="/v1", tags=["vLLM"])


def _cache_details(data: str | bytes, *, stream: bool) -> str | None:
    # vLLM 0.11.2 omits a zero cache count. Only the final SSE usage is authoritative.
    try:
        payload = json.loads(data)
    except ValueError:
        return None
    if not isinstance(payload, dict) or (stream and payload.get("choices") != []):
        return None
    usage = payload.get("usage")
    if not isinstance(usage, dict) or "prompt_tokens" not in usage:
        return None
    details = usage.get("prompt_tokens_details") or {}
    if not isinstance(details, dict) or details.get("cached_tokens") is not None:
        return None
    usage["prompt_tokens_details"] = {**details, "cached_tokens": 0}
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


async def _usage_stream(upstream: httpx.Response):
    # vLLM emits one JSON line per event. HTTP chunks can split a UTF-8 character or event.
    async for line in upstream.aiter_lines():
        if line.startswith("data:") and '"usage"' in line:
            normalized = _cache_details(line[5:], stream=True)
            if normalized:
                line = "data: " + normalized
        yield line + "\n"


@router.get("/models", summary="列出可直接调用的文本模型")
async def models(request: Request) -> Models:
    return Models(data=[ModelInfo(id=name) for name in request.app.state.models.chat_models])


@router.post(
    "/chat/completions",
    summary="生成文本，支持 OpenAI 兼容的 SSE 流",
    response_model=ChatCompletion,
    responses={
        200: {"content": {"text/event-stream": {"schema": {"type": "string"}}}},
        400: {"description": "不支持的模型或请求参数"},
        502: {"description": "无法连接 vLLM"},
        504: {"description": "vLLM 响应超时"},
    },
)
async def chat_completions(body: ChatRequest, request: Request) -> Response:
    service: ModelService = request.app.state.models
    try:
        upstream = await service.complete(body)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "vLLM 响应超时") from exc
    except httpx.RequestError as exc:
        raise HTTPException(502, "无法连接 vLLM") from exc

    details = request.app.state.cfg.get("enable_prompt_tokens_details", False)
    if body.stream and upstream.is_success:
        return StreamingResponse(
            _usage_stream(upstream) if details else upstream.aiter_bytes(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(upstream.aclose),
        )
    try:
        content = await upstream.aread()
        if details and upstream.is_success:
            content = _cache_details(content, stream=False) or content
        return Response(
            content=content,
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )
    finally:
        await upstream.aclose()
