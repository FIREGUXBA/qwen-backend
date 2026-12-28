"""api_module 配置加载。"""
from __future__ import annotations

import os
from pathlib import Path

import yaml

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("CAUSAL_PROJECT_ROOT", Path.cwd())).resolve()
DEFAULTS = {
    "vllm_base_url": "http://127.0.0.1:8010/v1",
    "text_model": "qwen3-8b",
    "causal_model": "causal-best",
    "tokenizer_path": "models/Qwen3-8B",
    "host": "127.0.0.1",
    "port": 8020,
    "request_timeout": 600.0,
    "max_connections": 128,
    "max_keepalive_connections": 128,
    "causal_concurrency": 3,
    "max_events": 100,
    "max_context_tokens": 32768,
    "max_new_tokens": 64,
    "retries": 1,
    "jobs_dir": "runs/api_jobs",
    "sessions_dir": "runs/sessions",
    "retention_days": 7,
    "max_jobs": 100,
}


def load_config(path: str | None = None) -> dict:
    cfg = dict(DEFAULTS)
    config_path = Path(path or os.environ.get("CAUSAL_API_CONFIG") or PKG_DIR / "config.yaml")
    cfg.update(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
    for key in ("tokenizer_path", "jobs_dir", "sessions_dir"):
        p = Path(str(cfg[key]))
        if not p.is_absolute():
            cfg[key] = str((PROJECT_ROOT / p).resolve())
    return cfg
