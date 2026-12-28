"""按 config.yaml 启动 vLLM 的 OpenAI 兼容服务。

只负责拼 `vllm serve` 参数，不在本进程加载 torch；便于独立升级 vLLM。
"""
from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path

import yaml

PROJECT_ROOT = Path(os.environ.get("CAUSAL_PROJECT_ROOT", Path.cwd())).resolve()
DEFAULTS = {
    "model": "models/Qwen3-8B",
    "served_model_name": "qwen3-8b",
    "host": "127.0.0.1",
    "port": 8010,
    "cuda_visible_devices": "",
    "tensor_parallel_size": 1,
    "dtype": "bfloat16",
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.75,
    "max_num_seqs": 64,
    "max_num_batched_tokens": 2048,
    "enable_prefix_caching": True,
    "enable_prompt_tokens_details": True,
    "enable_chunked_prefill": True,
    "enforce_eager": False,
    "enable_lora": True,
    "max_lora_rank": 32,
    "adapters": {},
}


def _resolve(path: str) -> str:
    p = Path(path)
    return str(p) if p.is_absolute() else str((PROJECT_ROOT / p).resolve())


def load_config(path: Path) -> dict:
    cfg = dict(DEFAULTS)
    if path.exists():
        cfg.update(yaml.safe_load(path.read_text(encoding="utf-8")) or {})
    cfg["model"] = _resolve(str(cfg["model"]))
    cfg["adapters"] = {k: _resolve(str(v)) for k, v in (cfg.get("adapters") or {}).items()}
    return cfg


def build_argv(cfg: dict) -> list[str]:
    argv = [
        "vllm",
        "serve",
        cfg["model"],
        "--served-model-name",
        str(cfg["served_model_name"]),
        "--host",
        str(cfg["host"]),
        "--port",
        str(cfg["port"]),
        "--tensor-parallel-size",
        str(cfg["tensor_parallel_size"]),
        "--dtype",
        str(cfg["dtype"]),
        "--max-model-len",
        str(cfg["max_model_len"]),
        "--gpu-memory-utilization",
        str(cfg["gpu_memory_utilization"]),
        "--max-num-seqs",
        str(cfg["max_num_seqs"]),
        "--max-num-batched-tokens",
        str(cfg["max_num_batched_tokens"]),
    ]
    for name in ("enable_prefix_caching", "enable_chunked_prefill", "enable_prompt_tokens_details"):
        flag = name.replace("_", "-")
        argv.append(f"--{flag}" if cfg[name] else f"--no-{flag}")
    if cfg["enforce_eager"]:
        argv.append("--enforce-eager")
    if cfg.get("enable_lora"):
        argv += ["--enable-lora", "--max-lora-rank", str(cfg["max_lora_rank"])]
        if cfg["adapters"]:
            argv += ["--max-loras", str(len(cfg["adapters"]))]
            argv.append("--lora-modules")
            argv += [f"{name}={path}" for name, path in cfg["adapters"].items()]
    return argv


def main() -> None:
    parser = argparse.ArgumentParser(description="启动 vLLM OpenAI 兼容服务")
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--tensor-parallel-size", type=int)
    parser.add_argument("--cuda-visible-devices")
    parser.add_argument("--dry-run", action="store_true", help="只打印命令，不启动")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    if args.host:
        cfg["host"] = args.host
    if args.port:
        cfg["port"] = args.port
    if args.tensor_parallel_size:
        cfg["tensor_parallel_size"] = args.tensor_parallel_size
    if args.cuda_visible_devices:
        cfg["cuda_visible_devices"] = args.cuda_visible_devices

    argv = build_argv(cfg)
    exe = Path(sys.executable).with_name("vllm")
    if exe.exists():
        argv[0] = str(exe)
    if args.dry_run:
        print(shlex.join(argv))
        return
    if cfg.get("cuda_visible_devices"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(cfg["cuda_visible_devices"])
    os.execvp(argv[0], argv)


if __name__ == "__main__":
    main()
