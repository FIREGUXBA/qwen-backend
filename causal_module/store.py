"""因果任务的文件存储，兼容既有 request/status/result.json 目录。"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class JobStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    def create(self, job: dict) -> None:
        directory = self.root / job["job_id"]
        directory.mkdir(parents=True, exist_ok=False)
        _write_json(directory / "request.json", job["request"])
        self.save_status(job)

    def save_status(self, job: dict) -> None:
        status = {k: v for k, v in job.items() if k not in ("request", "result")}
        status["doc_id"] = job["request"].get("doc_id")
        status["split"] = bool(job["request"].get("split"))
        _write_json(self.root / job["job_id"] / "status.json", status)

    def save_graph(self, job: dict) -> None:
        _write_json(self.root / job["job_id"] / "result.json", {"graph": job["result"]["graph"]})

    def load(self):
        self.root.mkdir(parents=True, exist_ok=True)
        for directory in self.root.iterdir():
            status_path = directory / "status.json"
            request_path = directory / "request.json"
            if directory.is_symlink() or not status_path.is_file() or not request_path.is_file():
                continue
            status = json.loads(status_path.read_text(encoding="utf-8"))
            request = json.loads(request_path.read_text(encoding="utf-8"))
            if not status or not request or status.get("job_id", directory.name) != directory.name:
                continue
            result_path = directory / "result.json"
            yield {
                "job_id": directory.name,
                "status": status.get("status", "failed"),
                "progress": status.get("progress") or {"done": 0, "total": 0},
                "warnings": status.get("warnings") or [],
                "error": status.get("error"),
                "created_at": status.get("created_at", now()),
                "updated_at": status.get("updated_at", now()),
                "request": request,
                "result": json.loads(result_path.read_text(encoding="utf-8")) if result_path.exists() else None,
            }

    def delete(self, job_id: str) -> None:
        shutil.rmtree(self.root / job_id)
