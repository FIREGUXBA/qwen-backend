# vllm_module

独立的 vLLM 模型服务模块。对外提供 OpenAI 兼容 HTTP API：

- 原版基座：`qwen3-8b`
- LoRA 适配器：`causal-best`（默认指向 `outputs/best_adapter`）

## 安装

```bash
uv venv --python 3.12 .venv-vllm
uv pip install --python .venv-vllm/bin/python -r vllm_module/requirements.txt
```

当前固定 `vllm==0.11.2`，与项目使用的 torch 2.9.0 匹配。

## 启动

```bash
.venv-vllm/bin/python -m vllm_module.serve
# 或指定配置/端口
.venv-vllm/bin/python -m vllm_module.serve --config vllm_module/config.yaml --port 8010
```

只查看将要执行的命令：

```bash
python -m vllm_module.serve --dry-run
```

服务默认监听 `127.0.0.1:8010`，接口：

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`

## 配置

`vllm_module/config.yaml`：

- `model`：基座路径，默认 `models/Qwen3-8B`
- `served_model_name`：基座在 API 里的名称，默认 `qwen3-8b`
- `adapters`：名称 → LoRA 路径，默认 `causal-best: outputs/best_adapter`
- `cuda_visible_devices`：指定 GPU，默认 `"1"`（避免占用其他卡）
- `tensor_parallel_size`、`dtype`、`max_model_len`、`gpu_memory_utilization` 控制张量并行、精度、上下文上限和显存预算。
- `max_num_seqs` 控制单次调度的序列数上限。`max_num_batched_tokens` 限制每次迭代的 token 数，单条请求仍可使用 32K 上下文。
- `enable_prefix_caching` 和 `enable_chunked_prefill` 默认开启。`enforce_eager` 默认关闭，以保留 CUDA Graph。

在本机 A100 40GB 上，默认按 0.75 的显存预算、64 条序列和每步 2048 个 token 调度。修改引擎配置后需重启 vLLM。先确认当前任务已完成且目标卡空闲。vLLM 0.11.2 的自动显存估算没有包含随后捕获 CUDA Graph 的全部开销，应同时查看启动日志中的 `GPU KV cache size`、`Graph capturing finished` 以及 `nvidia-smi` 的显存余量。多路长输入可通过 `/metrics` 观察 `vllm:num_preemptions_total` 和 `vllm:num_requests_waiting`。若抢占或排队持续增加，先下调调用端并发。

相对路径按启动工作目录（或环境变量 `CAUSAL_PROJECT_ROOT`）解析。

## 调用示例

```bash
curl http://127.0.0.1:8010/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"causal-best","messages":[{"role":"user","content":"你好"}],"temperature":0}'
```

```python
from vllm_module.client import VLLMClient

client = VLLMClient(base_url="http://127.0.0.1:8010/v1", model="causal-best")
print(client.chat("你是助手", "你好"))
```

注意：Qwen3 默认可能开启 thinking；causal_module 会在请求体中传
`chat_template_kwargs.enable_thinking=false`，自行调用时也要保持同样设置。
