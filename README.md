# Qwen 因果预测后端 · v0.2.2

这个源码包提供文档内事件因果图预测、三节点结构拆分和 OpenAI 兼容的文本对话接口。调用方提交文档全文及已抽取的事件，后端将事件两两配对，调用模型判别因果方向，再返回含节点和有向边的图。

| 要做的事 | 从这里开始 |
|---|---|
| 从源码安装、配置权重、启动和排查问题 | [部署说明 DEPLOY.md](DEPLOY.md) |
| 提交任务、查询进度、取回结果、取消或调用文本接口 | [接口文档 API.md](API.md) |
| 导入 Apifox、Postman 或生成客户端 | [OpenAPI 规范 openapi.json](openapi.json) |

## 服务与代码入口

应用默认连接本机 `http://127.0.0.1:8020`，FastAPI 再调用 `http://127.0.0.1:8010/v1` 的 vLLM 引擎。先启动引擎，再启动 API。若已有兼容引擎，可按部署说明直接配置 API。

| 目录 | 职责 | 入口和配置 |
|---|---|---|
| `api_module/` | HTTP 服务、启动检查、健康检查 | [app.py](api_module/app.py) · [config.yaml](api_module/config.yaml) |
| `causal_module/` | 任务调度、事件对推理、图和模式库 | [router.py](causal_module/router.py) · [predict.py](causal_module/predict.py) · [split.py](causal_module/split.py) |
| `vllm_module/` | 模型服务启动及文本请求转发 | [serve.py](vllm_module/serve.py) · [config.yaml](vllm_module/config.yaml) |

## 第一次调用

按 [部署说明](DEPLOY.md) 启动两个服务后，在新终端运行以下命令。默认只返回完整因果图，`split` 设为 `true` 时额外提取三节点结构。

```bash
export BASE=http://127.0.0.1:8020
curl -fsS "$BASE/health"
curl -i "$BASE/v1/causal/jobs" -H 'Content-Type: application/json' -d '{
  "doc_id":"demo-01", "doc_name":"交通通报",
  "doc_text":"暴雨导致道路积水。",
  "events":[{"事件编号":"e1","原句":"暴雨"},{"事件编号":"e2","原句":"道路积水"}],
  "split":false
}'
```

收到 `202` 后，用响应头 `Location` 中的路径向同一服务发起 GET。等 `status` 变成 `succeeded` 后读取 `result.graph.causal_edges`，同时查看 `warnings`。完整的命令行示例见 [接口文档](API.md)。服务运行时也可打开 [Swagger UI](http://127.0.0.1:8020/docs)。

## 版本范围

本包保留 v0.2.2 原始源码，模型权重、分词器、数据集及运行日志需另备。默认因果任务使用 `causal-best`，正例输出需要 `cause` 和 `effect`。`ordered-best` 的有序二分类输出、DAG 去环和最小费用流完整链拆分属于后续实验，未集成到本版接口。`split=true` 提供链、分叉和汇聚三种三节点结构。
