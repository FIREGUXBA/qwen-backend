"""文件持久化的单 worker 因果任务队列。"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import uuid
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .predict import predict_graph
from .split import split_graph_dict
from .store import JobStore, now


class JobManager:
    def __init__(
        self,
        jobs_dir: str | Path,
        client,
        *,
        model: str,
        max_concurrency: int,
        max_new_tokens: int,
        retries: int = 1,
        retention_days: int = 7,
        max_jobs: int = 100,
        predict_fn: Callable = predict_graph,
    ):
        self.store = JobStore(jobs_dir)
        self.client = client
        self.model = model
        self.max_concurrency = max_concurrency
        self.max_new_tokens = max_new_tokens
        self.retries = retries
        self.retention_days = retention_days
        self.max_jobs = max_jobs
        self.predict_fn = predict_fn

        self.jobs: dict[str, dict] = {}
        self.cancel_events: dict[str, asyncio.Event] = {}
        self.queue: asyncio.Queue[str] = asyncio.Queue()
        self.worker_task: asyncio.Task | None = None
        self._stop = False

    def _public(self, job: dict) -> dict:
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "progress": job["progress"],
            "warnings": job["warnings"],
            "error": job["error"],
            "created_at": job["created_at"],
            "updated_at": job["updated_at"],
            "result": job["result"],
        }

    async def start(self) -> None:
        for job in self.store.load():
            self.jobs[job["job_id"]] = job
            self.cancel_events[job["job_id"]] = asyncio.Event()
        self._cleanup()
        for job in list(self.jobs.values()):
            if job["status"] == "queued":
                self.queue.put_nowait(job["job_id"])
            elif job["status"] in ("running", "cancelling"):
                job["status"] = "failed"
                job["error"] = "服务重启，任务中断"
                job["updated_at"] = now()
                self.store.save_status(job)
        self.worker_task = asyncio.create_task(self._worker())

    async def stop(self) -> None:
        self._stop = True
        if self.worker_task:
            self.worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self.worker_task
        for job in self.jobs.values():
            if job["status"] in ("running", "cancelling"):
                job["status"] = "failed"
                job["error"] = "服务停止，任务中断"
                job["updated_at"] = now()
                self.store.save_status(job)

    def _cleanup(self) -> None:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.retention_days)).isoformat()
        entries = sorted(self.jobs.values(), key=lambda j: j["created_at"], reverse=True)
        for index, job in enumerate(entries):
            if job["status"] in ("queued", "running", "cancelling"):
                continue
            if index >= self.max_jobs or job["created_at"] < cutoff:
                self.store.delete(job["job_id"])
                self.cancel_events.pop(job["job_id"], None)
                self.jobs.pop(job["job_id"], None)

    async def create(self, request: dict) -> dict:
        job_id = uuid.uuid4().hex
        event_count = len(request["events"])
        total = event_count * (event_count - 1) // 2
        job = {
            "job_id": job_id,
            "status": "queued",
            "progress": {"done": 0, "total": total},
            "warnings": [],
            "error": None,
            "created_at": now(),
            "updated_at": now(),
            "request": request,
            "result": None,
        }
        self.store.create(job)
        self.jobs[job_id] = job
        self.cancel_events[job_id] = asyncio.Event()
        self.queue.put_nowait(job_id)
        return self._public(job)

    def get(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        return self._public(job)

    def cancel(self, job_id: str) -> dict:
        job = self.jobs.get(job_id)
        if job is None:
            raise KeyError(job_id)
        status = job["status"]
        if status == "queued":
            job["status"] = "cancelled"
            job["warnings"].append("任务在排队阶段被取消")
            job["updated_at"] = now()
            self.store.save_status(job)
        elif status in ("running", "cancelling"):
            self.cancel_events[job_id].set()
            job["status"] = "cancelling"
            job["updated_at"] = now()
            self.store.save_status(job)
        elif status in ("succeeded", "failed", "cancelled"):
            raise ValueError(f"任务已结束: {status}")
        return self._public(job)

    def summary(self) -> dict:
        counts = {}
        for job in self.jobs.values():
            counts[job["status"]] = counts.get(job["status"], 0) + 1
        return {"queued": counts.get("queued", 0), "total": len(self.jobs), "by_status": counts}

    def _on_progress(self, job: dict, done: int, total: int) -> None:
        job["progress"] = {"done": done, "total": total}
        job["updated_at"] = now()
        if total == 0 or done == total or done % 20 == 0:
            self.store.save_status(job)

    async def _run(self, job: dict) -> tuple[dict, list[str]]:
        request = job["request"]
        graph = await self.predict_fn(
            request["doc_id"],
            request["doc_name"],
            request["events"],
            request["doc_text"],
            self.client,
            model=self.model,
            max_concurrency=self.max_concurrency,
            max_new_tokens=self.max_new_tokens,
            retries=self.retries,
            on_progress=lambda done, total: self._on_progress(job, done, total),
            is_cancelled=lambda: self.cancel_events[job["job_id"]].is_set(),
        )
        prediction = graph.get("prediction", {})
        failed = prediction.get("invalid", 0) + prediction.get("request_error", 0)
        total = prediction.get("pairs", 0)
        if total and failed == total:
            raise RuntimeError(f"全部事件对推理失败: {failed}/{total}")

        warnings = []
        if failed:
            warnings.append(f"{failed}/{total} 个事件对失败，已跳过")
        if prediction.get("cancelled"):
            warnings.append(f"{prediction['cancelled']} 个事件对因取消未执行")

        result = {"graph": graph}
        if request.get("split") and not self.cancel_events[job["job_id"]].is_set():
            instances, stats = await asyncio.to_thread(split_graph_dict, graph)
            result["pattern_library"] = {"instances": instances, "stats": stats}
        return result, warnings

    async def _worker(self) -> None:
        while not self._stop:
            job_id = await self.queue.get()
            job = self.jobs.get(job_id)
            if job is None or job["status"] != "queued":
                continue
            job["status"] = "running"
            job["updated_at"] = now()
            self.store.save_status(job)
            try:
                result, warnings = await self._run(job)
                job["warnings"].extend(warnings)
                if self.cancel_events[job_id].is_set() or job["status"] == "cancelling":
                    job["status"] = "cancelled"
                    job["warnings"].append("任务已取消，结果为部分图")
                    job["result"] = {"graph": result["graph"]}
                else:
                    job["status"] = "succeeded"
                    job["result"] = result
                self.store.save_graph(job)
            except Exception as exc:
                logging.getLogger(__name__).exception("因果任务 %s 执行失败", job_id)
                job["status"] = "failed"
                job["error"] = str(exc)
            finally:
                job["updated_at"] = now()
                self.store.save_status(job)
