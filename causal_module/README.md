# causal_module

因果图预测与三结构拆分模块。两个功能可单独用，也可一起跑：

- `predict`：读取 taihai-complete，穷举事件对，调用 vllm_module 预测因果图
- `split`：把因果图拆成链式/分叉/对撞三种 3 节点 2 边实例库
- `run`：先预测再拆分

## 安装

```bash
pip install -r causal_module/requirements.txt
```

## 前置：启动 vllm_module

```bash
.venv-vllm/bin/python -m vllm_module.serve
```

默认地址 `http://127.0.0.1:8010/v1`，模型名 `causal-best`。

## 命令

```bash
# 全量预测（541 个主题）
python -m causal_module predict --input taihai-complete --out runs/full

# 只跑部分主题
python -m causal_module predict --input taihai-complete --themes D001,D002 --out runs/demo

# 单个主题文件
python -m causal_module predict --input taihai-complete/分主题事件/D001.json --out runs/d001

# 拆分已有图（预测图或金标图都可）
python -m causal_module split --input runs/full/graphs --out runs/full --per-theme

# 预测 + 拆分
python -m causal_module run --input taihai-complete --themes D001 --out runs/demo
```

默认输出结构：

```text
runs/<run_name>/
├── graphs/<主题编号>.json
└── pattern_library/
    ├── instances.jsonl
    ├── stats.json
    ├── README.md
    └── per_theme/          # --per-theme 时
```

## 配置

`causal_module/config.yaml`：

- `base_url`：vLLM 地址
- `model`：默认 `causal-best`；传 `qwen3-8b` 可跑 0-shot
- `max_concurrency`：异步并发请求数
- `max_input_tokens` / `max_new_tokens` / `prompt_overhead_tokens`：上下文预算
- `tokenizer_path`：用于截断的 tokenizer
- `output_root`：默认 `runs`

命令行参数可覆盖配置。

## 输入口径

- 文档标题取主题名称。
- 文档全文优先取该主题“时间线”原文；没有时间线的主题，拼接包含事件原句的新闻原文，超预算截断。
- 事件只保留原句参与判别；`graph.events` 保留台海 complete 的全部原字段。
- 空原句事件保留在 `events`，不参与配对。
- 同一个主题内穷举无序事件对；模型输出 `is_causal=true` 的边写入 `causal_edges`。
- 主题级断点续跑：已存在的 `<主题编号>.json` 默认跳过，`--overwrite` 强制重跑。

## Python API

```python
import asyncio
from causal_module import predict_dataset, split_graphs

summary = asyncio.run(predict_dataset(
    "taihai-complete",
    "runs/demo/graphs",
    tokenizer_path="models/Qwen3-8B",
    theme_ids=["D001"],
    overwrite=True,
))
print(summary)

stats = split_graphs("runs/demo/graphs", "runs/demo/pattern_library")
print(stats["global"])
```

## 测试

```bash
python -m unittest causal_module.tests.test_core
```
