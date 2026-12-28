"""只读回放 ForestCast 的冻结请求。向本机发请求，标准输出每轮一条 JSON。"""

import argparse
import asyncio
import json
import math
import re
import time
import uuid
from pathlib import Path

import httpx


def samples(path, key, count):
    with path.open(encoding="utf-8") as f:
        rows = [r for r in map(json.loads, f) if r["key"] == key]
    if not 0 < count <= len(rows):
        raise ValueError(f"{key} 样本数应在 1 到 {len(rows)} 之间")
    rows = rows[:count]
    for r in rows:
        body = r["body"]
        if (
            body["model"] != "qwen3-8b"
            or body.get("stream")
            or "enable_thinking" not in body["chat_template_kwargs"]
        ):
            raise ValueError("请使用显式指定思考模式的 qwen3-8b 非流式请求")
    return rows


async def metrics(client):
    resp = await client.get("http://127.0.0.1:8010/metrics")
    resp.raise_for_status()
    return {k: float(v) for k, v in re.findall(r"^vllm:(\w+)\{[^}]+\} (\S+)", resp.text, re.MULTILINE)}


def answer(response, row):
    choice = response["choices"][0]
    msg = choice["message"]
    text = msg.get("content") or ""
    if choice["finish_reason"] != "stop":
        return None
    if row["body"]["chat_template_kwargs"]["enable_thinking"] and not (
        "</think>" in text or msg.get("reasoning_content") or msg.get("reasoning")
    ):
        return None
    try:
        obj = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.split("</think>")[-1].strip()))
        if row["key"].startswith("think_target"):
            picks = obj["前序"]
            n = len(json.loads(row["body"]["messages"][-1]["content"])["候选"])
            if (
                isinstance(picks, list)
                and all(type(i) is int and 1 <= i <= n for i in picks)
                and len(set(picks)) == len(picks)
            ):
                return "".join(map(str, sorted(picks))) or "无"
            return None
        opts = (
            row["body"]
            .get("response_format", {})
            .get("json_schema", {})
            .get("schema", {})
            .get("properties", {})
        )
        labels = opts.get("判定", {}).get("enum", ["直接承接", "无直接关系", "证据不足"])
        if row["key"].startswith("think_duel"):
            labels = ["仅甲", "仅乙", "两者均有", "均无", "无法确定"]
        if obj["判定"] in labels and isinstance(obj["依据"], str):
            return obj["判定"]
    except (KeyError, TypeError, ValueError):
        return None


async def measure(client, rows, port, concurrency):
    # 每轮使用独立缓存命名空间，保留轮内共享前缀，避免重复回放的整条命中。
    salt = uuid.uuid4().hex
    limit = asyncio.Semaphore(concurrency)
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    async def send(row):
        async with limit:
            start = time.monotonic()
            try:
                resp = await client.post(url, json={**row["body"], "cache_salt": salt})
                resp.raise_for_status()
                data = resp.json()
                return (
                    time.monotonic() - start,
                    data["usage"]["completion_tokens"],
                    answer(data, row),
                    None,
                )
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
                return time.monotonic() - start, 0, None, str(exc)[:120]

    before = await metrics(client)
    if before["num_requests_running"] or before["num_requests_waiting"]:
        raise RuntimeError("vLLM 正在处理其他请求，请在空闲时测量")
    start = time.monotonic()
    results = await asyncio.gather(*(send(row) for row in rows))
    elapsed = time.monotonic() - start
    after = await metrics(client)
    diff = {k: v - before[k] for k, v in after.items() if k in before}
    times, tokens, answers, errors = zip(*results)
    valid = len(rows) - answers.count(None)
    return {
        "key": rows[0]["key"],
        "port": port,
        "concurrency": concurrency,
        "n": len(rows),
        "valid": valid,
        "errors": len(rows) - errors.count(None),
        "first_error": next((e for e in errors if e), None),
        "seconds": round(elapsed, 3),
        "tokens": sum(tokens),
        "tps": round(sum(tokens) / elapsed, 1),
        "valid_rpm": round(60 * valid / elapsed, 1),
        "p50": round(sorted(times)[math.ceil(0.5 * len(rows)) - 1], 3),
        "p95": round(sorted(times)[math.ceil(0.95 * len(rows)) - 1], 3),
        "queue_ms": round(
            1000 * diff["request_queue_time_seconds_sum"] / max(1, diff["request_queue_time_seconds_count"]),
            2,
        ),
        "ttft_ms": round(
            1000
            * diff["time_to_first_token_seconds_sum"]
            / max(1, diff["time_to_first_token_seconds_count"]),
            2,
        ),
        "cache_pct": round(
            100 * diff["prefix_cache_hits_total"] / max(1, diff["prefix_cache_queries_total"]),
            1,
        ),
        "preemptions": int(diff["num_preemptions_total"]),
        "measured": int(diff["request_queue_time_seconds_count"]),
        "labels": answers,
    }


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--key", required=True, help="item、think_duel00、think0 或 think_target00")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--ports", nargs="+", type=int, choices=[8010, 8020], default=[8020])
    parser.add_argument(
        "--concurrency",
        nargs="+",
        type=int,
        choices=range(1, 65),
        default=[8, 16, 32, 64],
    )
    args = parser.parse_args()
    rows = samples(args.inputs, args.key, args.count)
    async with httpx.AsyncClient(
        timeout=600,
        trust_env=False,
        limits=httpx.Limits(max_connections=80, max_keepalive_connections=80),
    ) as client:
        for c in args.concurrency:
            for port in args.ports:
                result = await measure(client, rows, port, c)
                print(json.dumps(result, ensure_ascii=False), flush=True)
                if result["errors"] or result["measured"] != result["n"]:
                    raise SystemExit("有请求失败或其他流量干扰，当前轮次不可用")


if __name__ == "__main__":
    asyncio.run(main())
