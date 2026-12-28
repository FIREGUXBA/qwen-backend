"""causal_module 命令行入口。"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from pathlib import Path

import yaml

from .predict import predict_dataset
from .split import split_graphs

PKG_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(os.environ.get("CAUSAL_PROJECT_ROOT", Path.cwd())).resolve()
DEFAULTS = {
    "base_url": "http://127.0.0.1:8010/v1",
    "api_key": "EMPTY",
    "model": "causal-best",
    "request_timeout": 180.0,
    "max_concurrency": 32,
    "max_input_tokens": 32768,
    "max_new_tokens": 64,
    "prompt_overhead_tokens": 128,
    "tokenizer_path": "models/Qwen3-8B",
    "output_root": "runs",
}


def load_config(path: str | None) -> dict:
    cfg = dict(DEFAULTS)
    config_path = Path(path) if path else PKG_DIR / "config.yaml"
    if config_path.exists():
        cfg.update(yaml.safe_load(config_path.read_text(encoding="utf-8")) or {})
    for key in ("tokenizer_path", "output_root"):
        p = Path(str(cfg[key]))
        if not p.is_absolute():
            cfg[key] = str((PROJECT_ROOT / p).resolve())
    return cfg


def new_run_dir(args, cfg: dict) -> Path:
    if args.out:
        path = Path(args.out)
    else:
        name = time.strftime("%Y%m%d_%H%M%S")
        path = Path(cfg["output_root"]) / name
    if not path.is_absolute():
        path = Path.cwd() / path
    path.mkdir(parents=True, exist_ok=True)
    return path


def predict_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="taihai-complete 根目录或单个主题 json")
    parser.add_argument("--dataset-root", help="单个主题文件对应的 taihai-complete 根目录")
    parser.add_argument("--out", help="run 目录（默认 runs/<时间戳>）")
    parser.add_argument("--config", help="配置文件路径")
    parser.add_argument("--base-url", help="vLLM OpenAI 地址")
    parser.add_argument("--model", help="模型名：causal-best 或 qwen3-8b")
    parser.add_argument("--tokenizer", help="tokenizer 路径，用于截断")
    parser.add_argument("--max-concurrency", type=int)
    parser.add_argument("--max-input-tokens", type=int)
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--themes", help="只跑指定主题，逗号分隔")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 个主题")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有图")


def split_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input", required=True, help="图目录（支持 <doc>/graph.json 与 <doc>.json）或单个图文件")
    parser.add_argument("--out", help="run 目录（默认 runs/<时间戳>）")
    parser.add_argument("--per-theme", action="store_true", help="额外导出 per_theme/")


def _do_predict(args, cfg: dict, run_dir: Path) -> dict:
    input_path = Path(args.input)
    if input_path.is_dir():
        root = input_path
        theme_events = None
        theme_ids = [t.strip() for t in args.themes.split(",") if t.strip()] if args.themes else None
    else:
        events = json.loads(input_path.read_text(encoding="utf-8"))
        theme_id = str(events[0].get("主题编号") or input_path.stem) if events else input_path.stem
        if args.dataset_root:
            root = Path(args.dataset_root)
        elif input_path.parent.name == "分主题事件":
            root = input_path.parent.parent
        else:
            root = input_path.parent
        theme_events = {theme_id: events}
        theme_ids = [theme_id]

    return asyncio.run(
        predict_dataset(
            root,
            run_dir / "graphs",
            tokenizer_path=cfg["tokenizer_path"],
            base_url=cfg["base_url"],
            model=cfg["model"],
            api_key=cfg["api_key"],
            request_timeout=float(cfg["request_timeout"]),
            max_concurrency=int(cfg["max_concurrency"]),
            max_input_tokens=int(cfg["max_input_tokens"]),
            max_new_tokens=int(cfg["max_new_tokens"]),
            prompt_overhead_tokens=int(cfg["prompt_overhead_tokens"]),
            theme_ids=theme_ids,
            theme_events=theme_events,
            overwrite=args.overwrite,
            limit=args.limit,
        )
    )


def _do_split(args, run_dir: Path) -> dict:
    return split_graphs(args.input, run_dir / "pattern_library", per_theme=args.per_theme)


def main() -> None:
    parser = argparse.ArgumentParser(prog="causal_module")
    sub = parser.add_subparsers(dest="command", required=True)

    p_predict = sub.add_parser("predict", help="预测因果图")
    predict_args(p_predict)

    p_split = sub.add_parser("split", help="拆分三结构并输出模式库")
    split_args(p_split)

    p_run = sub.add_parser("run", help="预测因果图并拆分")
    predict_args(p_run)
    p_run.add_argument("--per-theme", action="store_true", help="模式库额外按主题导出")

    args = parser.parse_args()
    cfg = load_config(getattr(args, "config", None))
    if getattr(args, "tokenizer", None):
        cfg["tokenizer_path"] = args.tokenizer
    for key in ("base_url", "model", "tokenizer_path", "max_concurrency", "max_input_tokens", "max_new_tokens"):
        value = getattr(args, key, None)
        if value is not None:
            cfg[key] = value

    run_dir = new_run_dir(args, cfg)
    if args.command == "predict":
        summary = _do_predict(args, cfg, run_dir)
        print(json.dumps(summary, ensure_ascii=False))
    elif args.command == "split":
        _do_split(args, run_dir)
    else:
        summary = _do_predict(args, cfg, run_dir)
        print(json.dumps(summary, ensure_ascii=False))
        split_graphs(str(run_dir / "graphs"), run_dir / "pattern_library", per_theme=args.per_theme)


if __name__ == "__main__":
    main()
