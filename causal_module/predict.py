"""预测因果图：穷举事件对，调用 vLLM 判别，输出 graph.json 结构。"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import Callable
from itertools import combinations
from pathlib import Path

from vllm_module.gateway import VLLMClient

from .data import (
    TokenCounter,
    build_doc_text,
    list_theme_ids,
    load_theme_events,
    load_theme_table,
    ordered_events,
)
from .prompt import SYSTEM_PROMPT, build_user_prompt

SLOTS = ("事件1", "事件2")


def strip_code_fences(text: str) -> str:
    text = re.sub(r"```(?:json)?", "", text or "")
    return text.replace("```", "").strip()


def normalize_slot(value):
    if not isinstance(value, str):
        return None
    compact = re.sub(r"\s+", "", value)
    return compact if compact in SLOTS else None


def parse_output(raw: str, *, model: str = ""):
    """返回 (parsed, error)，与 scripts/eval_lib.py 口径一致。"""
    if not raw or not raw.strip():
        return None, "empty"
    text = strip_code_fences(raw)
    obj = None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                return None, "json_parse_error"
        else:
            return None, "no_json"
    if not isinstance(obj, dict):
        return None, "not_object"
    is_causal = obj.get("is_causal")
    if not isinstance(is_causal, bool):
        return None, "bad_is_causal"
    if model == "ordered-best" and is_causal:
        return {"is_causal": True, "cause": "事件1", "effect": "事件2"}, None
    cause = normalize_slot(obj.get("cause"))
    effect = normalize_slot(obj.get("effect"))
    if is_causal:
        if cause is None or effect is None or cause == effect:
            return None, "bad_slots"
        return {"is_causal": True, "cause": cause, "effect": effect}, None
    return {"is_causal": False, "cause": None, "effect": None}, None


def _event_id(event: dict) -> str:
    return str(event.get("事件编号") or event.get("event_id") or "").strip()


def _event_text(event: dict) -> str:
    return str(event.get("原句") or event.get("text") or "").strip()


def _graph_event(event: dict) -> dict:
    item = dict(event)
    item["event_id"] = _event_id(event)
    item["text"] = _event_text(event)
    return item


def _pair_edge(pair: tuple[dict, dict], parsed: dict) -> tuple[str, str] | None:
    ids = (_event_id(pair[0]), _event_id(pair[1]))
    cause = ids[0] if parsed["cause"] == "事件1" else ids[1]
    effect = ids[0] if parsed["effect"] == "事件1" else ids[1]
    if not cause or not effect or cause == effect:
        return None
    return cause, effect


async def predict_graph(
    theme_id: str,
    theme_name: str,
    events: list[dict],
    doc_text: str,
    client: VLLMClient,
    *,
    model: str,
    max_concurrency: int,
    max_new_tokens: int,
    retries: int = 0,
    on_progress: Callable[[int, int], None] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
) -> dict:
    ordered = ordered_events(events)
    usable = [e for e in ordered if _event_id(e) and _event_text(e)]
    pairs = list(combinations(usable, 2))
    sem = asyncio.Semaphore(max_concurrency)
    done = 0

    def cancelled() -> bool:
        return bool(is_cancelled and is_cancelled())

    async def judge(pair: tuple[dict, dict]):
        nonlocal done
        async with sem:
            if cancelled():
                result = ("cancelled", None, "cancelled")
            else:
                result = None
                last_error = None
                for _ in range(retries + 1):
                    if cancelled():
                        result = ("cancelled", None, "cancelled")
                        break
                    try:
                        raw = await client.chat(
                            SYSTEM_PROMPT,
                            build_user_prompt(
                                theme_name, doc_text, _event_text(pair[0]), _event_text(pair[1]), model=model
                            ),
                            model=model,
                            max_tokens=max_new_tokens,
                        )
                        parsed, error = parse_output(raw, model=model)
                    except Exception as exc:  # noqa: BLE001 - 单对错误按既有重试策略处理
                        last_error = f"request_error: {exc}"
                        continue
                    if error:
                        last_error = error
                        continue
                    if not parsed["is_causal"]:
                        result = ("negative", None, None)
                        break
                    edge = _pair_edge(pair, parsed)
                    if edge is None:
                        last_error = "bad_edge"
                        continue
                    result = ("positive", edge, None)
                    break
                if result is None:
                    status = "request_error" if str(last_error).startswith("request_error") else "invalid"
                    result = (status, None, last_error)
        done += 1
        if on_progress:
            on_progress(done, len(pairs))
        return result

    if on_progress:
        on_progress(0, len(pairs))
    results = await asyncio.gather(*(judge(p) for p in pairs))
    counts = {"positive": 0, "negative": 0, "invalid": 0, "request_error": 0, "cancelled": 0}
    edges = []
    seen = set()
    for status, edge, _ in results:
        counts[status] += 1
        if status == "positive" and edge not in seen:
            seen.add(edge)
            edges.append({"cause": edge[0], "effect": edge[1], "reason": None, "predicted": True})

    return {
        "doc_id": theme_id,
        "doc_name": theme_name,
        "doc_text": doc_text,
        "events": [_graph_event(e) for e in ordered],
        "causal_edges": edges,
        "prediction": {
            "model": model,
            "pairs": len(pairs),
            "positive": counts["positive"],
            "negative": counts["negative"],
            "invalid": counts["invalid"],
            "request_error": counts["request_error"],
            "cancelled": counts["cancelled"],
            "skipped_events": len(ordered) - len(usable),
            "max_concurrency": max_concurrency,
        },
    }


def _doc_budget(
    counter: TokenCounter,
    theme_name: str,
    events: list[dict],
    max_input_tokens: int,
    max_new_tokens: int,
    margin: int,
    model: str,
) -> int:
    """按 chat template 实测最长两个事件的开销，再给 doc_text 留预算。"""
    usable = [e for e in ordered_events(events) if _event_text(e)]
    longest = sorted(usable, key=lambda e: counter.count(_event_text(e)), reverse=True)[:2]
    if len(longest) < 2:
        return max(1, max_input_tokens - max_new_tokens - margin - 64)
    probe = build_user_prompt(
        theme_name, "", _event_text(longest[0]), _event_text(longest[1]), model=model
    )
    overhead = counter.count_chat(SYSTEM_PROMPT, probe)
    return max(1, max_input_tokens - max_new_tokens - overhead - margin)


def _write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


async def predict_dataset(
    dataset_root: str | Path,
    out_dir: str | Path,
    *,
    tokenizer_path: str,
    base_url: str = "http://127.0.0.1:8010/v1",
    model: str = "causal-best",
    api_key: str = "EMPTY",
    request_timeout: float = 180.0,
    max_concurrency: int = 32,
    max_input_tokens: int = 32768,
    max_new_tokens: int = 64,
    prompt_overhead_tokens: int = 128,
    theme_ids: list[str] | None = None,
    theme_events: dict[str, list[dict]] | None = None,
    overwrite: bool = False,
    limit: int = 0,
) -> dict:
    root = Path(dataset_root)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    table = load_theme_table(root)
    ids = theme_ids or list_theme_ids(root)
    if limit:
        ids = ids[:limit]

    counter = TokenCounter(tokenizer_path)
    client = VLLMClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        timeout=request_timeout,
        max_connections=max_concurrency,
    )
    summary = {"themes": 0, "skipped": 0, "done": 0, "failed": 0, "edges": 0}
    errors_path = out / "errors.jsonl"
    if overwrite and errors_path.exists():
        errors_path.unlink()
    started = time.time()
    try:
        for i, theme_id in enumerate(ids, 1):
            summary["themes"] += 1
            target = out / f"{theme_id}.json"
            if target.exists() and not overwrite:
                summary["skipped"] += 1
                continue
            try:
                events = (
                    theme_events[theme_id]
                    if theme_events and theme_id in theme_events
                    else load_theme_events(root, theme_id)
                )
                theme_name = table.get(theme_id, {}).get("主题名称", theme_id)
                doc_budget = _doc_budget(
                    counter,
                    theme_name,
                    events,
                    max_input_tokens,
                    max_new_tokens,
                    prompt_overhead_tokens,
                    model,
                )
                doc_text = build_doc_text(root, theme_id, events, counter, doc_budget)
                graph = await predict_graph(
                    theme_id,
                    theme_name,
                    events,
                    doc_text,
                    client,
                    model=model,
                    max_concurrency=max_concurrency,
                    max_new_tokens=max_new_tokens,
                )
                _write_json(target, graph)
                summary["done"] += 1
                summary["edges"] += len(graph["causal_edges"])
                print(
                    f"[predict] {i}/{len(ids)} {theme_id} events={len(events)} "
                    f"edges={len(graph['causal_edges'])}",
                    flush=True,
                )
            except Exception as exc:
                logging.getLogger(__name__).exception("主题 %s 预测失败", theme_id)
                summary["failed"] += 1
                await asyncio.to_thread(_append_error, errors_path, theme_id, str(exc))
                print(f"[predict] {i}/{len(ids)} {theme_id} FAILED: {exc}", flush=True)
    finally:
        await client.close()

    summary["seconds"] = round(time.time() - started, 1)
    return summary


def _append_error(path: Path, theme_id: str, error: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"theme": theme_id, "error": error}, ensure_ascii=False) + "\n")
