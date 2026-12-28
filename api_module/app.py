"""FastAPI 组合入口，负责配置、资源生命周期和健康检查。"""
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from causal_module.data import TokenCounter
from causal_module.jobs import JobManager
from causal_module.router import router as causal_router
from session_module.router import configure as configure_history, router as session_router
from vllm_module.gateway import VLLMClient
from vllm_module.router import router as vllm_router
from vllm_module.service import ModelService

from . import __version__
from .config import DEFAULTS, load_config


class Health(BaseModel):
    status: Literal["ok", "error"]
    models: list[str] | None = None
    jobs: dict
    error: str | None = None


def create_app(config: dict | None = None) -> FastAPI:
    cfg = {**DEFAULTS, **config} if config else load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        client = VLLMClient(
            base_url=cfg["vllm_base_url"],
            timeout=float(cfg["request_timeout"]),
            max_connections=int(cfg["max_connections"]),
            max_keepalive_connections=int(cfg["max_keepalive_connections"]),
        )
        try:
            app.state.models = ModelService(client, cfg["text_model"], cfg["causal_model"], cfg.get("chat_adapters", []))
            await app.state.models.check_models()
            configure_history(app, cfg['sessions_dir'])
            app.state.counter = TokenCounter(cfg["tokenizer_path"])
            jobs = JobManager(
                cfg["jobs_dir"], client,
                model=cfg["causal_model"],
                max_concurrency=int(cfg["causal_concurrency"]),
                max_new_tokens=int(cfg["max_new_tokens"]),
                retries=int(cfg["retries"]),
                retention_days=int(cfg["retention_days"]),
                max_jobs=int(cfg["max_jobs"]),
            )
            await jobs.start()
            app.state.jobs = jobs
            try:
                yield
            finally:
                await jobs.stop()
        finally:
            await client.close()

    app = FastAPI(title="因果预测与 vLLM API", version=__version__, lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    app.state.cfg = cfg
    app.include_router(causal_router)
    app.include_router(vllm_router)
    app.include_router(session_router)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        if any(error["type"] == "json_invalid" for error in exc.errors()):
            return JSONResponse({"detail": "JSON 解析失败"}, status_code=400)
        return await request_validation_exception_handler(request, exc)

    @app.get(
        "/health", tags=["服务状态"], summary="检查推理模型和任务队列",
        response_model_exclude_none=True, responses={503: {"model": Health, "description": "上游不可用或模型缺失"}},
    )
    async def health(response: Response) -> Health:
        jobs = app.state.jobs.summary()
        try:
            models = await app.state.models.check_models()
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            response.status_code = 503
            return Health(status="error", error=str(exc), jobs=jobs)
        return Health(status="ok", models=models, jobs=jobs)

    return app


app = create_app()
