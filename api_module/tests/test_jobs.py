import asyncio
import json
import tempfile
import unittest
from pathlib import Path

from causal_module.jobs import JobManager


async def fake_predict(theme_id, theme_name, events, doc_text, client, **kwargs):
    callback = kwargs.get("on_progress")
    if callback:
        callback(0, 1)
        callback(1, 1)
    return {
        "doc_id": theme_id,
        "doc_name": theme_name,
        "doc_text": doc_text,
        "events": [{"event_id": e["事件编号"], "text": e["原句"], **e} for e in events],
        "causal_edges": [
            {
                "cause": events[0]["事件编号"],
                "effect": events[1]["事件编号"],
                "reason": None,
                "predicted": True,
            }
        ],
        "prediction": {
            "pairs": 1,
            "positive": 1,
            "negative": 0,
            "invalid": 0,
            "request_error": 0,
            "cancelled": 0,
        },
    }


class JobManagerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manager = JobManager(
            self.tmp.name,
            client=None,
            model="causal-best",
            max_concurrency=3,
            max_new_tokens=64,
            predict_fn=fake_predict,
        )
        await self.manager.start()

    async def asyncTearDown(self):
        await self.manager.stop()
        self.tmp.cleanup()

    def request(self, split=False):
        return {
            "doc_id": "D1",
            "doc_name": "标题",
            "doc_text": "正文",
            "events": [{"事件编号": "e1", "原句": "事件一"}, {"事件编号": "e2", "原句": "事件二"}],
            "split": split,
        }

    async def wait_done(self, job_id):
        for _ in range(100):
            await asyncio.sleep(0.02)
            job = self.manager.get(job_id)
            if job["status"] in ("succeeded", "failed", "cancelled"):
                return job
        self.fail("任务未结束")

    async def test_success_with_split(self):
        job = await self.manager.create(self.request(split=True))
        done = await self.wait_done(job["job_id"])
        self.assertEqual(done["status"], "succeeded")
        self.assertIn("pattern_library", done["result"])
        status = json.loads((Path(self.tmp.name) / job["job_id"] / "status.json").read_text())
        self.assertEqual(status["status"], "succeeded")
        result = json.loads((Path(self.tmp.name) / job["job_id"] / "result.json").read_text())
        self.assertNotIn("pattern_library", result)

    async def test_queued_cancel(self):
        job = await self.manager.create(self.request())
        canceled = self.manager.cancel(job["job_id"])
        self.assertIn(canceled["status"], ("cancelled", "cancelling", "succeeded"))

    async def test_restart_running_marked_failed(self):
        with tempfile.TemporaryDirectory() as tmp:
            job_id = "restart-running"
            job_dir = Path(tmp) / job_id
            job_dir.mkdir()
            request = self.request()
            (job_dir / "request.json").write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
            (job_dir / "status.json").write_text(
                json.dumps(
                    {
                        "job_id": job_id,
                        "status": "running",
                        "progress": {"done": 1, "total": 1},
                        "warnings": [],
                        "error": None,
                        "created_at": "2026-01-01T00:00:00+00:00",
                        "updated_at": "2026-01-01T00:00:00+00:00",
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            manager = JobManager(
                tmp,
                client=None,
                model="causal-best",
                max_concurrency=3,
                max_new_tokens=64,
                predict_fn=fake_predict,
            )
            await manager.start()
            job = manager.get(job_id)
            self.assertEqual(job["status"], "failed")
            self.assertIn("重启", job["error"])
            await manager.stop()


if __name__ == "__main__":
    unittest.main()
