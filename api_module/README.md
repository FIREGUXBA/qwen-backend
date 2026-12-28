# 因果预测与 vLLM 后端

一个 FastAPI 应用提供因果预测、vLLM 和个人历史接口。调用方统一访问 `http://127.0.0.1:8020`。GPU 推理引擎独立运行，默认地址为 `http://127.0.0.1:8010/v1`。接口示例见 [API 文档](API.md)。

## 安装与启动

使用 Python 3.10 及以上版本，推荐 3.12。从 0.1.0 升级时，建议用新虚拟环境，避免旧的三个发行包与新版覆盖同名 Python 文件。以下命令在存放新版 wheel 的目录执行。

```bash
python -m pip install ./qwen_causal_backend-0.2.2-py3-none-any.whl
# 改为实际存放 models/ 和 outputs/ 的目录
export CAUSAL_PROJECT_ROOT=/path/to/project
```

1. 准备 `models/Qwen3-8B` 和 `outputs/best_adapter`。安装包不含权重、分词器或数据集。已有兼容的 vLLM 服务时，API 所在机器只需要可用的本地分词器。
2. 如果还没有推理服务，在 GPU 机器的独立 Python 环境中安装 `python -m pip install './qwen_causal_backend-0.2.2-py3-none-any.whl[gpu]'`，设置该机器的 `CAUSAL_PROJECT_ROOT`，运行 `vllm-module --dry-run` 检查参数，再运行 `vllm-module`。默认使用 GPU 1，单卡机器可用 `vllm-module --cuda-visible-devices 0`。可通过 `--config 路径` 指定引擎 YAML。
3. 在 API 环境运行 `api-module` 或 `python -m api_module`。启动时会检查 `qwen3-8b`、`causal-best` 和分词器。通过 `curl http://127.0.0.1:8020/health` 验证，再打开 `/docs`。

API 进程默认读取包内 `api_module/config.yaml`。可设置 `CAUSAL_API_CONFIG` 指向自定义 YAML，未提供的字段使用默认值。相对数据路径以 `CAUSAL_PROJECT_ROOT` 为基准，未设置时使用启动目录。例如在旧版旁部署测试实例，可创建以下配置并执行 `CAUSAL_API_CONFIG=./test.yaml api-module`。

```yaml
port: 8021
jobs_dir: runs/api_jobs_test
sessions_dir: runs/sessions_test
vllm_base_url: http://127.0.0.1:8010/v1
tokenizer_path: models/Qwen3-8B
```

并行测试时先用 `curl http://127.0.0.1:8021/health` 验证，再执行 `export BASE=http://127.0.0.1:8021` 运行 API 文档示例。各实例使用独立的任务和会话目录，使用单 worker。`sessions_dir` 默认位于 `runs/sessions`，其中 `access.token` 是个人历史凭证，`history.db` 是 SQLite 数据库。仅历史接口校验凭证，其余接口跨机器部署时应限制访问范围。

## 并发设置

`api_module/config.yaml` 中的 `max_connections` 和 `max_keepalive_connections` 分别限制共享 HTTP 连接池的总连接数和保留的空闲连接数，默认均为 128。`request_timeout` 默认 600 秒，按 HTTPX 各网络阶段计时。`causal_concurrency` 仅限制每个因果任务中的同时判别对数，默认 3。文本接口直接使用共享连接池。思考模式仍由每次请求控制。

### 复测 ForestCast 吞吐

在源码根目录执行。`STUDY` 指向已有的 `runs/evolution-study`，脚本只读输入文件。每条请求使用原来的提示词、采样参数、思考开关和输出上限。每轮使用独立的 `cache_salt`，只复用该轮内的相同前缀。预热后再比较相同样本量、相同并发的轮次。

```bash
STUDY=/path/to/forestCast/runs/evolution-study
python scripts/bench_chat.py "$STUDY/standard.inputs.jsonl" --key item --count 8 --concurrency 8
python scripts/bench_chat.py "$STUDY/standard.inputs.jsonl" --key item --count 128 --ports 8010 8020
python scripts/bench_chat.py "$STUDY/thinking.inputs.jsonl" --key think0 --count 64 --concurrency 32 64
python scripts/bench_chat.py "$STUDY/target.inputs.jsonl" --key think_target00 --count 32 --concurrency 8 16 32
python scripts/bench_chat.py "$STUDY/structure.inputs.jsonl" --key think_duel00 --count 32 --concurrency 16 32
```

每轮输出一行 JSON。`valid_rpm` 只计正常结束且通过任务格式校验的结果，`tps` 统计所有输出 token（含思考）。`p50` 和 `p95` 为客户端耗时秒数。`ttft_ms` 和 `queue_ms` 取自 8010 的指标增量，分别是平均首 token 时间和引擎排队时间，均不含代理连接池等待。`labels` 按输入顺序记录最终判定，便于复核。脚本不会把回放写入实验记录。若上游同时有其他请求，指标可能受干扰。

## 分层与目录

| 层次 | 因果预测 `causal_module` | vLLM `vllm_module` |
|---|---|---|
| 接口 | `router.py` 处理提交、查询、取消，`schemas.py` 定义请求和结果 | `router.py` 处理模型列表与 JSON/SSE，`schemas.py` 定义消息和模型 |
| 业务 | `validation.py` 计算上下文预算，`jobs.py` 调度任务，`predict.py` 和 `split.py` 生成因果图与三元结构 | `service.py` 检查模型可用性、限制文本模型并处理推理参数 |
| 数据与外部服务 | `store.py` 持久化任务，`data.py` 处理数据和分词 | `gateway.py` 封装两组接口共用的异步 HTTP 客户端，`serve.py` 启动推理引擎 |

`api_module/app.py` 组装两组路由，管理生命周期与健康检查。`causal-module` 仍支持离线批处理和已有图拆分。引擎配置、批处理配置与 API 配置分别位于对应目录的 `config.yaml`。

## 从源码构建

在项目根目录或解压后的源码根目录执行以下命令。API 测试使用模拟的 vLLM，数据集回归测试需要本地数据和分词器。

```bash
python -m pip install .
python -m unittest discover -s api_module/tests -v
python -m unittest discover -s causal_module/tests -v
uv build --out-dir dist/backend
python -c 'import json; from api_module.app import app; print(json.dumps(app.openapi(), ensure_ascii=False, indent=2))' > dist/backend/openapi.json
```
