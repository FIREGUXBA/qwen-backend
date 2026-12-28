import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

from .schemas import ChatCompletion, ChatRequest, ModelInfo, Models
from .service import ModelService

router = APIRouter(prefix="/v1", tags=["vLLM"])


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

    if body.stream and upstream.is_success:
        return StreamingResponse(
            upstream.aiter_bytes(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            background=BackgroundTask(upstream.aclose),
        )
    try:
        return Response(
            content=await upstream.aread(),
            status_code=upstream.status_code,
            media_type=upstream.headers.get("content-type", "application/json"),
        )
    finally:
        await upstream.aclose()
