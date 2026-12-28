# Qwen 推理与因果预测后端

## 共享模型一键启动

首次部署按 [DEPLOY.md](DEPLOY.md) 安装 GPU 依赖。准备 `base/Qwen3-8B/` 和 `adapters/causal/` 后，从仓库根目录运行以下命令。请先确认 GPU 编号及占用情况。

```bash
.venv/bin/python start.py --gpu 2 --models-dir /DATACENTER4/qwen-models
```

启动器先启动 vLLM（8012），再启动 FastAPI（8022）。在另一终端访问 [健康检查](http://127.0.0.1:8022/health) 或 [接口文档](http://127.0.0.1:8022/docs)。`Ctrl+C` 停止两项服务。共享模式下，因果任务按时间顺序使用 `ordered-best`，通用对话可选择基座或已加载的适配器。

这个源码包提供文档内事件因果图预测、三节点结构拆分和 OpenAI 兼容的文本对话接口。调用方提交文档全文及已抽取的事件，后端将事件两两配对，调用模型判别因果方向，再返回含节点和有向边的图。

| 要做的事 | 从这里开始 |
|---|---|
| 从源码安装、配置权重、启动和排查问题 | [部署说明 DEPLOY.md](DEPLOY.md) |
| 提交任务、查询进度、取回结果、取消或调用文本接口 | [接口文档 API.md](API.md) |
| 保存个人会话、恢复版本、按步骤保存分析结果 | [个人历史 API](API.md#4-个人历史会话) |
| 导入 Apifox、Postman 或生成客户端 | [OpenAPI 规范 openapi.json](openapi.json) |

## 服务与代码入口

独立启动两个模块时沿用旧版端口 8020 和 8010。若已有兼容引擎，可按部署说明直接配置 API。

| 目录 | 职责 | 入口和配置 |
|---|---|---|
| `api_module/` | HTTP 服务、启动检查、健康检查 | [app.py](api_module/app.py) · [config.yaml](api_module/config.yaml) |
| `session_module/` | 个人历史鉴权、会话分支、流式保存和分析快照 | [router.py](session_module/router.py) · [store.py](session_module/store.py) |
| `causal_module/` | 任务调度、事件对推理、图和模式库 | [router.py](causal_module/router.py) · [predict.py](causal_module/predict.py) · [split.py](causal_module/split.py) |
| `vllm_module/` | 模型服务启动及文本请求转发 | [serve.py](vllm_module/serve.py) · [config.yaml](vllm_module/config.yaml) |

## 第一次调用

按 [部署说明](DEPLOY.md) 启动两个服务后，在新终端运行以下命令。默认只返回完整因果图，`split` 设为 `true` 时额外提取三节点结构。

```bash
export BASE=http://127.0.0.1:8022
curl -fsS "$BASE/health"
curl -i "$BASE/v1/causal/jobs" -H 'Content-Type: application/json' -d '{
  "doc_id":"demo-01", "doc_name":"交通通报",
  "doc_text":"暴雨导致道路积水。",
  "events":[{"事件编号":"e1","原句":"暴雨"},{"事件编号":"e2","原句":"道路积水"}],
  "split":false
}'
```

收到 `202` 后，用响应头 `Location` 中的路径向同一服务发起 GET。等 `status` 变成 `succeeded` 后读取 `result.graph.causal_edges`，同时查看 `warnings`。完整的命令行示例见 [接口文档](API.md)。

## 版本范围

模型权重及分词器另备。独立模块仍支持 `causal-best` 的方向判别格式。`split=true` 提供链、分叉和汇聚三种三节点结构，未集成最小费用流完整链拆分。
