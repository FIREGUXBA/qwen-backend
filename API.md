# 因果预测与 vLLM API · 0.2.2

**使用 `start.py` 时**，请先执行 `export BASE=http://127.0.0.1:8022`。下文的 8020 和 `causal-best` 示例对应独立部署。共享模式的 `GET /v1/models` 返回 `qwen3-8b`、`ordered-best` 和已加载的 `forecast`（可选），均可通过 `POST /v1/chat/completions` 的 `model` 选择。省略 `model` 时使用基座。

共享模式的 `/v1/causal/jobs` 使用 `ordered-best`。请按时间先后提交事件。若附带 `文件顺序`、`展示顺序`，服务先按这两个字段排序。同序时保留输入顺序。每对事件只判断前者是否导致后者，正例形成前者指向后者的边。返回的图结构与下文相同。

默认服务地址为 `http://127.0.0.1:8020`。请求体使用 UTF-8 JSON。服务在 `/docs` 提供 Swagger UI，在 `/redoc` 提供阅读版文档，在 `/openapi.json` 提供可导入的 OpenAPI 规范。默认仅监听本机。个人历史接口需提供 Bearer 凭证，其余接口无需 API Key。参阅 [部署说明](DEPLOY.md) 或导入 [离线 OpenAPI 规范](openapi.json)。

| 模块 | 方法与路径 | 成功响应 |
|---|---|---|
| 因果预测 | `POST /v1/causal/jobs` | `202` 任务快照，`Location` 指向查询路径 |
| 因果预测 | `GET /v1/causal/jobs/{job_id}` | `200` 任务状态、进度与结果 |
| 因果预测 | `DELETE /v1/causal/jobs/{job_id}` | `202` 取消请求已接受 |
| vLLM | `GET /v1/models` | `200` 可直接调用的文本模型列表 |
| vLLM | `POST /v1/chat/completions` | `200` JSON 或 SSE 文本流 |
| 个人历史 | `/v1/sessions` 及子路径 | [会话、消息与分析快照](#4-个人历史会话) |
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

## 4. 个人历史会话

`/v1/sessions` 的每个请求都需携带 `Authorization: Bearer <凭证>`，缺失或无效时返回 `401`。同一部署的凭证可读写该实例的全部个人历史，供同一使用者在不同设备上使用。凭证存放在 API 的 `sessions_dir/access.token`，SQLite 数据库 `sessions_dir/history.db` 持久保存会话、消息分支、新闻和分析结果。默认目录为 `runs/sessions`。见 [部署说明](DEPLOY.md#个人历史的凭证与存储)。

| 方法 | 路径 | 成功响应 |
|---|---|---|
| GET | `/v1/sessions?limit=30&cursor=…` | `200`，`items` 和 `next`。按最近活动降序，`limit` 可取 1–100，下一页传回 `next`，为 `null` 时已到末页 |
| POST | `/v1/sessions` | `201`，创建空会话。提供 `title`、`mode`，可选 `id` |
| GET | `/v1/sessions/{sid}` | `200`，会话详情及所有版本的 `messages` |
| PATCH | `/v1/sessions/{sid}` | `200`，传 `revision` 及 `title` 或 `selectedId` 之一，修改标题或选中消息版本 |
| DELETE | `/v1/sessions/{sid}?revision=…` | `204`，删除会话、消息和所属分析材料 |
| POST | `/v1/sessions/{sid}/messages` | `200`，保存本轮问答并返回对话 SSE |
| POST | `/v1/sessions/{sid}/messages/{reply}/stop` | `204`，停止仍在生成的对话回复。通过会话详情确认状态 |
| PATCH | `/v1/sessions/{sid}/messages/{reply}/timing` | `204`，为已有统计的回复补充 `elapsedMs`，可选 `firstTextMs`、`tokensPerSecond` |
| POST | `/v1/sessions/{sid}/steps` | `200`，保存已确认的分析步骤和客户端结果，返回会话摘要 |
| POST | `/v1/sessions/{sid}/steps/{reply}/stop` | `200`，标记当前分支末尾的分析回复已停止，返回会话摘要 |
| GET | `/v1/sessions/{sid}/artifacts/{aid}` | `200`，读取分析结果 `story`、`task`、`replyId` 和上游结果 `sourceArtifactId` |

会话模式在创建时固定。

| `mode` | 用途 | 提交顺序 |
|---|---|---|
| `chat` | 普通对话 | `/messages` |
| `events` | 事件抽取 | `/steps` 的 `events` |
| `graph` | 因果图构建 | 先用 `events` 保存导入的事件清单，再用 `graph` 构图 |
| `events_graph` | 提取与构图 | `events` → `graph` |
| `events_forecast` | 态势预测全流程 | `events` → `graph` → `forecast` |

### 首次提交、版本和续聊

首次调用 `/messages` 或 `/steps` 可在同一请求传 `create: {title, mode}` 和 `revision: 0`，由路径指定新会话 ID。创建会话、写入问答和选择分支在同一个 SQLite 事务完成，首个分析步骤的结果也一并写入。首轮校验失败会整体回滚。普通对话提交后才开始流式生成，生成失败也可查询已保存的问答。若已通过 `POST /v1/sessions` 创建空会话，首次提交时省略 `create`。

续聊先 GET 详情，从 `rootMessageId` 沿每条消息的 `selectedChildId` 找到当前分支。提交新一轮时传最新 `revision`、末尾回复的 ID 作为 `parentId`，并提供新的 `userId`、`replyId` 和 `content`。首轮省略 `parentId`。编辑问题时，从其前一条助手消息分出新版本，编辑首条问题时省略 `parentId`。重新生成时，`parentId` 指向当前分支上的原问题，提供新的 `replyId`，省略 `userId` 和 `content`。重新生成分析回复时还须提交与原请求一致的 `analysis`。历史分支均可从详情读取，并用 `selectedId` 切换。

添加问答或分析步骤、修改标题、切换版本和标记分析停止都会递增会话 `revision`。对话生成进度、终态写入和耗时上报沿用该轮已提交的版本。遇到 `409` 时先重新读取详情，确认版本和当前分支。会话生成中时，追加、改名、切换和删除也会返回 `409`。

对话 SSE 的正文仍在 `choices[0].delta.content`。收到带 `error.message` 的事件或流结束时，可查询详情中的 `stage`、回复正文、`stopped`、`error` 和 `stats`。手动停止或断开 SSE 后，服务保留问题和已生成的正文。续聊时使用所选分支，停止的问答可继续作为上下文，有 `error` 的问答对会被跳过。

以下 Bash 示例沿用 `BASE`，也可将其设为共享部署的 `http://127.0.0.1:8022`。在可信终端输入凭证，输入内容不回显。

```bash
BASE=${BASE:-http://127.0.0.1:8020}
read -rsp '个人历史凭证 ' HISTORY_TOKEN
printf '\n'
export HISTORY_TOKEN
history_curl() {
  curl -fsS --header @<(printf 'Authorization: Bearer %s\n' "$HISTORY_TOKEN") "$@"
}

SID=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
history_curl "$BASE/v1/sessions?limit=10"
history_curl -N "$BASE/v1/sessions/$SID/messages" \
  -H 'Content-Type: application/json' -d '{
    "revision": 0, "create": {"title": "暴雨", "mode": "chat"},
    "userId": "question-1", "replyId": "reply-1", "content": "暴雨造成了什么？"
  }'
history_curl "$BASE/v1/sessions/$SID"
# 本例首轮提交后的 revision 为 1，当前末尾为 reply-1。
history_curl -N "$BASE/v1/sessions/$SID/messages" \
  -H 'Content-Type: application/json' -d '{
    "revision": 1, "parentId": "reply-1", "userId": "question-2",
    "replyId": "reply-2", "content": "接下来要关注什么？"
  }'
```

在第二轮还在生成时，可在另一个终端复用 `history_curl`、`BASE` 和凭证，并将 `SID` 设为同一个会话 ID。

```bash
history_curl -X POST "$BASE/v1/sessions/$SID/messages/reply-2/stop"
history_curl "$BASE/v1/sessions/$SID"
```

### 分析快照、上游引用和停止

客户端在用户确认后提交本地演示结果。`/steps` 校验并保存快照。模型因果推理使用第 1 节的 `/v1/causal/jobs`。每个 `analysis` 通过 `task` 区分，回读详情时可从回复的 `analysis` 恢复界面，用 `artifactIds` 读取对应结果。

| `analysis.task` | 快照内容 |
|---|---|
| `events` | `articles` 为独立文章快照数组，可一次保存 1–100 篇。导入事件清单也使用此步骤 |
| `graph` | `sourceId` 指向当前分支上游的抽取或导入回复，`indices` 是至少两个按升序排列、不重复的原事件下标。`graph` 是选中该篇文章及节点后的快照 |
| `forecast` | `sourceId` 指向当前分支上游且未停止的构图回复。传 `keyNodes`、`focus` 和带预测内容的 `graph`，其 `predictionOptions` 须匹配这两个参数，并沿用上游节点、排布和连线 |

分析的停止发生在客户端。将已保存的当前步骤标为停止时，调用 `/steps/{reply}/stop` 并传 `{"completed": 1}`（示例表示已完成一篇，默认 `0`）。抽取步骤只开放原顺序中已完成篇数对应的结果，后续仍可引用这些文章构图。构图和预测步骤停止时传 `0`。打开历史后，读取当前分支、可用 `artifactIds` 和最新 `revision`，再提交下一项已确认的分析，或切回其他版本。

以下示例复用上面的 `history_curl`，保存一篇客户端事件快照并读取结果。`sourceArtifactId` 在抽取结果中为 `null`，构图和预测结果返回所引用的上游结果 ID。

```bash
NEWS_SID=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
history_curl "$BASE/v1/sessions/$NEWS_SID/steps" \
  -H 'Content-Type: application/json' -d '{
    "revision": 0, "create": {"title": "暴雨新闻", "mode": "events_graph"},
    "userId": "extract-question", "replyId": "extract-reply", "content": "提取新闻事件",
    "analysis": {"task": "events", "articles": [{
      "id": "rain", "title": "暴雨与交通", "short": "道路积水", "source": "示例新闻", "date": "2026-06-01",
      "paragraphs": ["暴雨导致道路积水。"],
      "events": [{"label": "暴雨", "evidence": "暴雨", "note": "天气"},
                 {"label": "道路积水", "evidence": "道路积水", "note": "交通"}],
      "rows": [[0, 1]], "edges": [], "forecast": "", "watch": []
    }]}
  }'
AID=$(history_curl "$BASE/v1/sessions/$NEWS_SID" | python3 -c 'import json,sys; print(next(m for m in json.load(sys.stdin)["messages"] if m["id"] == "extract-reply")["artifactIds"][0])')
history_curl "$BASE/v1/sessions/$NEWS_SID/artifacts/$AID"
```
