# 因果预测与 vLLM API · 0.2.2

**使用 `start.py` 时**，请先执行 `export BASE=http://127.0.0.1:8022`。下文的 8020 和 `causal-best` 示例对应独立部署。共享模式的 `GET /v1/models` 返回 `qwen3-8b`、`ordered-best` 和已加载的 `forecast`（可选），均可通过 `POST /v1/chat/completions` 的 `model` 选择。省略 `model` 时使用基座。

共享模式的 `/v1/causal/jobs` 使用 `ordered-best`。请按时间先后提交事件。若附带 `文件顺序`、`展示顺序`，服务先按这两个字段排序。同序时保留输入顺序。每对事件只判断前者是否导致后者，正例形成前者指向后者的边。返回的图结构与下文相同。

默认服务地址为 `http://127.0.0.1:8020`。请求体使用 UTF-8 JSON。服务在 `/docs` 提供 Swagger UI，在 `/redoc` 提供阅读版文档，在 `/openapi.json` 提供可导入的 OpenAPI 规范。默认仅监听本机，无需 API Key。参阅 [部署说明](DEPLOY.md) 或导入 [离线 OpenAPI 规范](openapi.json)。

| 模块 | 方法与路径 | 成功响应 |
|---|---|---|
| 因果预测 | `POST /v1/causal/jobs` | `202` 任务快照，`Location` 指向查询路径 |
| 因果预测 | `GET /v1/causal/jobs/{job_id}` | `200` 任务状态、进度与结果 |
| 因果预测 | `DELETE /v1/causal/jobs/{job_id}` | `202` 取消请求已接受 |
| vLLM | `GET /v1/models` | `200` 可直接调用的文本模型列表 |
| vLLM | `POST /v1/chat/completions` | `200` JSON 或 SSE 文本流 |
| 服务状态 | `GET /health` | `200` 上游模型与本地任务统计 |

## 1. 从一篇文档得到因果图

每次提交一篇文档。以下示例使用 Bash、curl 和 Python 3，后续命令沿用同一个终端的 `BASE` 和 `JOB_ID`。如果按 README 在 8021 端口并行测试，请先执行 `export BASE=http://127.0.0.1:8021`，访问文档和配置客户端时也使用该端口。

```bash
BASE=${BASE:-http://127.0.0.1:8020}
JOB_ID=$(curl -fsS "$BASE/v1/causal/jobs" -H 'Content-Type: application/json' -d '{
  "doc_id": "D001",
  "doc_name": "暴雨与交通",
  "doc_text": "持续暴雨导致道路积水，积水使公交线路临时停运。",
  "events": [
    {"事件编号": "e1", "原句": "持续暴雨"},
    {"事件编号": "e2", "原句": "道路积水"},
    {"事件编号": "e3", "原句": "公交线路临时停运"}
  ],
  "split": true
}' | python3 -c 'import json,sys; print(json.load(sys.stdin)["job_id"])')
curl -sS "$BASE/v1/causal/jobs/$JOB_ID"
```

| 请求字段 | 类型 | 约束与含义 |
|---|---|---|
| `doc_id` | string | 必填，非空文档编号。重复提交会创建新任务 |
| `doc_name` | string | 必填，非空标题 |
| `doc_text` | string | 必填，非空全文。接口不会自动截断 |
| `events` | array | 必填，默认 1–100 个事件。每个事件需有非空字符串 `事件编号`、`原句`。编号去除首尾空白后必须唯一 |
| `split` | boolean | 可选，默认 `false`。设为 `true` 时成功后额外生成三种基本结构 |

事件的额外字段随图返回。`event_id` 和 `text` 由 `事件编号`、`原句` 生成。系统用分词器估算包含最长两条原句的提示词长度，默认预留 64 个生成 token，合计超过 32768 时返回 `422`。单个事件可以提交，产生 0 对和空边集。

### 读取任务状态

提交成功后响应头含 `Location: /v1/causal/jobs/{job_id}`。示例响应如下。`202` 只表示已受理。

```json
{
  "job_id": "c9a683542c1b45e199242ecfbc8f31fa",
  "status": "queued",
  "progress": {"done": 0, "total": 3},
  "warnings": [],
  "error": null,
  "created_at": "2026-12-22T06:00:00+00:00",
  "updated_at": "2026-12-22T06:00:00+00:00",
  "result": null
}
```

建议每 1–3 秒查询一次，遇到终态停止。任务依次执行，每个任务默认最多同时判别 3 个事件对。`progress.total` 为 `n × (n − 1) / 2`，`done` 包含已经处理的失败对和因取消跳过的事件对。是否成功以 `status` 为准。

| `status` | 调用方应做什么 |
|---|---|
| `queued`、`running` | 等待或取消。`result` 仍为 `null` |
| `cancelling` | 等待正在推理的请求结束，继续查询 |
| `succeeded` | 读取 `result.graph` 并检查 `warnings`。部分事件对失败时仍可能成功 |
| `failed` | 查看 `error`。所有事件对均失败、服务中断等情况会进入此状态 |
| `cancelled` | 排队时取消通常无结果，运行中取消可能返回部分图 |

### 解析结果

`result.graph` 包含原始文档信息、`events`、`causal_edges` 和 `prediction`。例如以下为可能出现的一条有向边，其中 `cause`、`effect` 分别指向原因和结果的 `event_id`。实际边取决于模型判别。

```json
{"cause": "e1", "effect": "e2", "reason": null, "predicted": true}
```

`prediction` 提供 `model`、`pairs`、`positive`、`negative`、`invalid`、`request_error`、`cancelled`、`skipped_events` 和 `max_concurrency`。例如，`invalid` 表示模型输出无法解析，`request_error` 表示推理请求失败。默认每对失败后重试 1 次。

`split=true` 且任务成功时，`result.pattern_library.instances` 列出 `chain`（A → B → C）、`fork`（B ← A → C）、`collision`（A → C ← B）实例。`stats.global.instances_total` 表示实例总数，`stats.by_form` 按结构统计。没有匹配结构时 `instances` 为空数组。

### 取消与保留

```bash
curl -i -X DELETE "$BASE/v1/causal/jobs/$JOB_ID"
```

取消会保留任务记录。尚在排队时直接返回 `cancelled`，执行中返回 `cancelling`。对终态任务再次取消返回 `409`。

默认在 `runs/api_jobs/{job_id}/` 保存请求、状态和因果图。模式库仅驻留内存，需要长期保留时请保存查询响应。重启后已完成任务的 `result` 中只保留 `graph`，省略 `pattern_library` 字段。排队任务重新入队，运行中和取消中的任务标为失败。启动时清理超过 7 天或排在最近 100 条以外的已结束任务。

如需重新拆分，可在已安装后端的环境中取出图，保存为独立文件，再运行离线命令。请在新目录内操作，以免覆盖旧结果。

```bash
curl -fsS "$BASE/v1/causal/jobs/$JOB_ID" | python3 -c 'import json,sys; json.dump(json.load(sys.stdin)["result"]["graph"], sys.stdout, ensure_ascii=False)' > graph.json
causal-module split --input graph.json --out recovered
# 输出位于 recovered/pattern_library/，包括 instances.jsonl 和 stats.json
```

## 2. 调用 vLLM 文本模型

```bash
BASE=${BASE:-http://127.0.0.1:8020}
curl -sS "$BASE/v1/models"
curl -sS "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "model": "qwen3-8b",
  "messages": [{"role": "user", "content": "用一句话解释因果图。"}],
  "temperature": 0,
  "max_tokens": 64,
  "stream": false
}'
```

模型列表默认返回 `{"object":"list","data":[{"id":"qwen3-8b","object":"model","owned_by":"vllm"}]}`。`causal-best` 供因果任务内部使用。OpenAI 兼容客户端应将 `base_url` 设为 `http://127.0.0.1:8020/v1`。

| 参数 | 说明 |
|---|---|
| `messages` | 必填非空数组。每项必须有 `role`，普通文本对话使用字符串 `content`，也可传上游支持的内容块 |
| `model` | 可省略，默认 `qwen3-8b`。仅允许配置的文本模型 |
| `stream` | 布尔值，默认 `false`。普通响应从 `choices[0].message.content` 取文本 |
| `chat_template_kwargs` | 默认 `enable_thinking=false`，可显式传 `true` |
| 其他字段 | `temperature`、`max_tokens` 等传给 vLLM，具体范围由上游检查 |

复现实验时应显式传入 `chat_template_kwargs.enable_thinking`、采样参数、`seed` 和 `max_tokens`。同一批次尽量连续提交共享系统提示词的请求，以提高前缀缓存命中率。网关连接池默认最多同时连接上游 128 次，实际吞吐取决于请求长度、显存和引擎调度。客户端仍需自行设置连接池、并发数和超时。

流式调用使用 `curl -N` 关闭本地缓冲。

```bash
curl -N "$BASE/v1/chat/completions" -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "你好"}], "max_tokens": 32, "stream": true,
  "stream_options": {"include_usage": true, "continuous_usage_stats": true}
}'
```

成功时响应类型为 `text/event-stream`。逐个处理 `data:` 事件并拼接 `choices[0].delta.content`，跳过没有文本的增量，以 `data: [DONE]` 结束。若连接提前关闭且没有结束标记，应按未完成处理。

开启 `include_usage` 后，`[DONE]` 前有一个 `choices: []` 的统计事件。开启 `continuous_usage_stats` 后，中间事件还会返回累计 token 数，不要逐帧相加。`start.py` 默认启用前缀缓存明细，最终事件和非流式响应的 `usage.prompt_tokens_details.cached_tokens` 为本次请求命中的输入 token 数，未命中为 `0`。命中率为该值除以 `usage.prompt_tokens`。中途断开时可能拿不到最终统计，缺失字段表示未知。

分开部署时先确认 vLLM 0.11.2 带 `--enable-prompt-tokens-details` 启动，再在 API 的 YAML 中配置 `enable_prompt_tokens_details: true`，以便将引擎省略的零命中补为 `0`。未确认上游支持时，API 默认原样转发。

## 3. 健康检查与错误处理

`curl -i "${BASE:-http://127.0.0.1:8020}/health"` 会实时检查上游所需模型。`models` 包含内部模型，与面向文本调用方的 `/v1/models` 范围不同。正常响应示例为 `{"status":"ok","models":["qwen3-8b","causal-best"],"jobs":{"queued":0,"total":0,"by_status":{}}}`。

| HTTP 状态 | 原因与处理 |
|---|---|
| `400` | JSON 语法错误、文本模型不支持或上游拒绝参数，检查请求 |
| `404` | 任务不存在或已清理，检查 `job_id` |
| `409` | 任务已经结束，改用查询接口 |
| `422` | 字段格式、事件数量、编号或上下文超限，修正输入后重新提交 |
| `502` / `504` | 文本调用连接上游失败或等待超时，检查 vLLM 和 `request_timeout` |
| `503` | 健康检查发现上游异常或缺少模型，检查 `error` |

本地请求错误通常通过 `detail` 返回。字段校验错误为包含 `loc` 和 `msg` 的列表，业务校验可能返回字符串或包含 token 统计的对象。上游已返回的 HTTP 错误保留原状态和响应体。异步任务失败时查询接口仍返回 `200`，需读取任务的 `status` 与 `error`。
