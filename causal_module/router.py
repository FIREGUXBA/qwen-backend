from fastapi import APIRouter, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from .schemas import CausalRequest, Job
from .validation import validate_causal_payload

router = APIRouter(prefix="/v1/causal/jobs", tags=["因果预测"])
NOT_FOUND = {404: {"description": "任务不存在或已清理"}}


@router.post(
    "", status_code=202, summary="提交因果图预测任务",
    responses={
        202: {"headers": {"Location": {"description": "任务查询路径", "schema": {"type": "string"}}}},
        400: {"description": "JSON 解析失败"},
    },
)
async def create_job(body: CausalRequest, request: Request, response: Response) -> Job:
    state = request.app.state
    cfg = state.cfg
    try:
        payload = await run_in_threadpool(
            validate_causal_payload,
            body,
            state.counter,
            max_events=int(cfg["max_events"]),
            max_context_tokens=int(cfg["max_context_tokens"]),
            max_new_tokens=int(cfg["max_new_tokens"]),
            model=cfg["causal_model"],
        )
    except ValueError as exc:
        raise HTTPException(422, exc.args[0]) from exc
    job = await state.jobs.create(payload)
    response.headers["Location"] = str(request.app.url_path_for("get_job", job_id=job["job_id"]))
    return job


@router.get("/{job_id}", summary="查询任务进度与结果", responses=NOT_FOUND, response_model_exclude_unset=True)
async def get_job(job_id: str, request: Request) -> Job:
    try:
        return request.app.state.jobs.get(job_id)
    except KeyError as exc:
        raise HTTPException(404, "任务不存在") from exc


@router.delete(
    "/{job_id}", status_code=202, summary="取消排队中或执行中的任务",
    responses={**NOT_FOUND, 409: {"description": "任务已结束"}},
)
async def cancel_job(job_id: str, request: Request) -> Job:
    try:
        return request.app.state.jobs.cancel(job_id)
    except KeyError as exc:
        raise HTTPException(404, "任务不存在") from exc
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
