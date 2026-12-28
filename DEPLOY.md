# 从源码部署 Qwen 因果预测后端 · v0.2.2

[项目说明](README.md) · [接口文档](API.md) · [OpenAPI 文件](openapi.json)

## 一键部署共享模型（推荐）

在 Linux GPU 服务器的 `qwen-backend/` 目录执行。推荐 Python 3.12，使用支持 BF16 的 GPU 和与 vLLM 0.11.2 匹配的驱动。基座目录需要完整 Hugging Face 权重、配置和分词器。适配器使用相同 Qwen3-8B 基座训练，默认最大 rank 为 32。

```text
/DATACENTER4/qwen-models/
├── base/Qwen3-8B/
└── adapters/
    ├── causal/                # ordered-best 有序因果二分类
    │   ├── adapter_config.json
    │   └── adapter_model.safetensors
    └── forecast/              # 可选，空目录或不存在时跳过
```

```bash
# 新机器首次安装
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install '.[gpu]'

# 核对设备及文件路径，确认显存充足后启动
nvidia-smi
.venv/bin/python start.py --gpu 2 --dry-run
.venv/bin/python start.py --gpu 2
```

在允许共享的 40 GiB GPU 上，可改用 `.venv/bin/python start.py --gpu 2 --shared-gpu`。此模式允许卡上已有计算进程，要求至少 24 GiB 空闲，使用 50% 显存预算、eager 模式、最多 8 条并行序列和 16384 token 上下文。该预算并非硬性显存隔离，其他作业增长时仍可能显存不足。

可用 `--models-dir /path/to/qwen-models` 指定其他根目录，用 `--vllm-port 8012 --api-port 8022` 修改端口。`--dry-run` 检查文件可读性并输出配置。启动时若 GPU 已有计算进程或端口占用会退出。两个服务只监听本机，任务保存在 `runs/api_jobs/`。按 `Ctrl+C` 或向启动器发送 `SIGTERM` 停止两项服务。更换权重后重启。`forecast/` 放入同名的两个适配器文件后会注册为 `forecast`，非空但文件缺失时启动会报错。

```bash
export BASE=http://127.0.0.1:8022
curl -fsS "$BASE/health"
curl -fsS "$BASE/v1/models"
curl -fsS http://127.0.0.1:8012/v1/models
```

健康状态应为 `ok`，两个列表都应包含 `qwen3-8b` 和 `ordered-best`。按 [API.md](API.md) 发起因果任务。使用有序适配器时请按事件发生顺序提供输入。

## 个人历史的凭证与存储

共享和分开部署均从 API YAML 读取 `sessions_dir`，默认是 `runs/sessions`。相对路径以 `CAUSAL_PROJECT_ROOT` 为基准，未设置时以启动目录为基准。可通过 `CAUSAL_API_CONFIG` 指向自定义 YAML，并将 `sessions_dir` 设为绝对路径。为每个 API 实例分配独立、可持久写入的目录，使用单 worker。

API 启动时在目录内创建 `access.token`（首次生成时文件权限为 `0600`），随后沿用同一文件。该凭证用于 `/v1/sessions` 及其子路径，同一凭证可读写该实例的全部个人历史。请通过可信渠道将凭证交给使用者。`history.db` 是启用 WAL 的 SQLite 数据库，保存会话、问答版本、新闻和分析快照，因果任务的清理规则只作用于 `jobs_dir`。API 重启后，先前仍在生成的对话会标记为已停止，并保留最近一次写入的正文。备份或迁移时可先停 API，再备份整个历史目录。恢复原目录和凭证即可继续访问原历史。

在 API 主机上可用 Bash 验收个人历史。若采用分开部署，将 `BASE` 设为 `http://127.0.0.1:8020`。如已自定义历史目录，先将 `SESSIONS_DIR` 设为实际路径。命令只输出历史列表。

```bash
BASE=${BASE:-http://127.0.0.1:8022}
SESSIONS_DIR=${SESSIONS_DIR:-${CAUSAL_PROJECT_ROOT:-$PWD}/runs/sessions}
HISTORY_TOKEN=$(<"$SESSIONS_DIR/access.token")
curl -fsS --header @<(printf 'Authorization: Bearer %s\n' "$HISTORY_TOKEN") \
  "$BASE/v1/sessions?limit=1"
unset HISTORY_TOKEN
```

远程设备可通过 SSH 转发访问仅监听本机的 API，并使用同一凭证读取历史。共享部署示例为 `ssh -N -L 8022:127.0.0.1:8022 用户名@服务器地址`。浏览器使用历史凭证连接本机转发端口。对外提供服务时在网关使用 HTTPS、认证和访问控制。操作示例见 [个人历史 API](API.md#4-个人历史会话)。

## 分开部署两个模块（旧版 causal-best）

以下命令适用于 Linux 和 Bash。示例使用 Python 3.12，项目要求 Python 3.10 或以上。请在包含 `pyproject.toml` 的仓库根目录 `qwen-backend/` 执行命令。如果使用源码压缩包，请先解压到可写目录并进入包含 `pyproject.toml` 的目录。API 与 vLLM 使用独立虚拟环境。已有可用引擎的部署只需安装 API 环境。

## 1. 准备模型文件

默认按以下布局解析路径。模型和适配器需自行提供，示例中的 `models/`、`outputs/` 与 `pyproject.toml` 同级。

```text
qwen-backend/
├── pyproject.toml
├── api_module/
├── causal_module/
├── vllm_module/
├── models/Qwen3-8B/        # 模型配置、分词器、基座权重及索引
├── outputs/best_adapter/   # adapter_config.json 和 adapter_model.safetensors
└── runs/
    ├── api_jobs/           # 因果任务目录，API 运行时创建
    └── sessions/           # 个人历史目录，API 运行时创建
```

若权重已存放在其他位置，可在两个终端将 `CAUSAL_PROJECT_ROOT` 设为该布局的实际根目录，或在 YAML 中改用绝对路径。未设置该环境变量时默认使用进程启动目录。API 必须能在本地读取与推理模型匹配的分词器，即使引擎在另一台主机上。

## 2. 创建虚拟环境

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install .
```

本机部署引擎时，先通过 `nvidia-smi` 核对驱动、可用显存和设备编号。GPU 运行环境需支持 vLLM 0.11.2 与 BF16。以下命令中引号用于避免 Shell 展开方括号。

```bash
nvidia-smi
python3.12 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install --upgrade pip
.venv-vllm/bin/python -m pip install '.[gpu]'
```

## 3. 在终端 A 启动推理引擎

默认配置选择 GPU 1。下例明确指定 GPU 0，适用于只有一张卡的机器。共享服务器请将两处 `0` 改为可用的设备编号。`--dry-run` 只打印启动命令，不加载权重。

```bash
export CAUSAL_PROJECT_ROOT="$PWD"
.venv-vllm/bin/python -m vllm_module --config "$PWD/vllm_module/config.yaml" --cuda-visible-devices 0 --dry-run
.venv-vllm/bin/python -m vllm_module --config "$PWD/vllm_module/config.yaml" --cuda-visible-devices 0
```

等待引擎启动后，在另一个终端执行 `curl -fsS http://127.0.0.1:8010/v1/models`。默认应同时看到 `qwen3-8b` 和 `causal-best`。后者为 LoRA 名称，目录由 [引擎配置](vllm_module/config.yaml) 的 `adapters` 指定。

## 4. 在终端 B 启动 API

从同一个源码根目录启动。显式指定 `CAUSAL_API_CONFIG`，这样调整解压目录中的配置即可生效。更改配置后需重启相应进程。

```bash
export CAUSAL_PROJECT_ROOT="$PWD"
export CAUSAL_API_CONFIG="$PWD/api_module/config.yaml"
.venv/bin/python -m api_module
```

若接入已有引擎，先编辑 [API 配置](api_module/config.yaml) 的 `vllm_base_url`，地址应以 `/v1` 结尾。`text_model` 与 `causal_model` 必须匹配该引擎的模型列表。上游需支持当前版本的因果方向输出格式。

## 5. 在终端 C 验收

```bash
export BASE=http://127.0.0.1:8020
curl -fsS "$BASE/health"
curl -fsS "$BASE/v1/models"
curl -fsS "$BASE/openapi.json" | python3 -c 'import json,sys; print(json.load(sys.stdin)["info"])'
```

健康检查应返回 `status` 为 `ok`，且 `models` 中包含两个模型。API 的 `/v1/models` 只展示对话可用的基座模型，属于正常行为。继续按 [API.md](API.md) 提交一个文档，确认能够查询到 `succeeded`，并核对 `warnings`、`prediction.invalid`、`prediction.request_error`。接口交互页面位于 `/docs` 和 `/redoc`。

## 6. 配置与维护

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `host`、`port` | `127.0.0.1`，API 8020，引擎 8010 | 两端独立设置。修改引擎端口时同步调整 `vllm_base_url` |
| `tokenizer_path` | `models/Qwen3-8B` | API 本地分词器目录 |
| `max_events`、`causal_concurrency` | 100、3 | 单文档事件上限、任务内部的并行判别对数 |
| `max_context_tokens`、`max_new_tokens` | 32768、64 | API 总上下文预算和为生成预留的 token 数 |
| `max_model_len`、`gpu_memory_utilization` | 32768、0.75 | vLLM 上下文长度与显存预算比例 |
| `jobs_dir`、`retention_days`、`max_jobs` | `runs/api_jobs`、7、100 | 本地任务目录和启动时的历史清理规则 |
| `sessions_dir` | `runs/sessions` | 个人历史 SQLite 和访问凭证所在目录，需要写权限 |

每个 API 实例使用独立 `jobs_dir`，单 worker 运行。服务默认仅本机可访问，个人历史接口验证 Bearer 凭证，其余接口无需凭证。远程调试可在客户端使用 `ssh -N -L 8020:127.0.0.1:8020 用户名@服务器地址`，然后打开本机 `http://127.0.0.1:8020/docs`。线上对外提供访问时应在网关配置认证和访问控制。

停止服务前先完成或取消任务并保存结果，再在终端 B、A 依次按 `Ctrl+C`。重启时顺序相反。模式库只保存在内存中，需要长期使用时请提前导出完整响应。

## 7. 常见问题

| 现象 | 排查方法 |
|---|---|
| API 启动失败或 `/health` 返回 503 | 检查引擎 `/v1/models`、适配器名称、分词器路径及 `vllm_base_url`。本地访问遇到代理错误时，为该进程设置 `NO_PROXY=127.0.0.1,localhost`，若环境使用 SOCKS 代理还需移除该进程不需要的代理变量或安装 `httpx[socks]` |
| 权重或适配器找不到 | 检查当前终端的 `CAUSAL_PROJECT_ROOT`、模型分片及 LoRA 配置文件，确认 `--dry-run` 输出路径正确 |
| GPU 内存不足 | 检查空闲显存，适当调低 `max_num_seqs` 或 `max_model_len`，同步调整 API 的 `max_context_tokens` |
| 请求返回 422 | 检查事件编号唯一性、中文字段名、事件数和全文长度。接口不自动截断 |
| 任务目录被占用 | 检查是否启动了多个进程，给新实例分配独立端口和 `jobs_dir` |

## 8. 本地测试

```bash
.venv/bin/python -m unittest discover -s api_module/tests -v
.venv/bin/python -m unittest discover -s causal_module/tests -v
```

API 单元测试使用模拟上游。需要 `motif/`、`taihai-complete/` 和本地分词器的回归测试在缺少相应文件时会跳过。完整的 GPU 部署验收使用第 5 节的真实调用。
