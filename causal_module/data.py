"""读取 taihai-complete，并构造预测用的 doc_name / doc_text。"""
from __future__ import annotations

import json
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_theme_table(root: Path) -> dict[str, dict]:
    path = root / "主题.jsonl"
    if not path.exists():
        return {}
    return {row["主题编号"]: row for row in read_jsonl(path)}


def list_theme_ids(root: Path) -> list[str]:
    table = load_theme_table(root)
    if table:
        return sorted(table)
    event_dir = root / "分主题事件"
    if event_dir.is_dir():
        return sorted(p.stem for p in event_dir.glob("*.json"))
    raise FileNotFoundError(f"{root} 下找不到 主题.jsonl 或 分主题事件/")


def load_theme_events(root: Path, theme_id: str) -> list[dict]:
    path = root / "分主题事件" / f"{theme_id}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    path = root / "事件.jsonl"
    if path.exists():
        return [e for e in read_jsonl(path) if e.get("主题编号") == theme_id]
    raise FileNotFoundError(f"找不到主题 {theme_id} 的事件")


def load_sources(root: Path, theme_id: str) -> list[dict]:
    path = root / "原文索引.jsonl"
    if not path.exists():
        return []
    return [r for r in read_jsonl(path) if r.get("主题编号") == theme_id]


def _read_source(root: Path, item: dict) -> str:
    path = root / str(item.get("相对路径", ""))
    if not item.get("相对路径") or not path.exists():
        return ""
    return path.read_text(encoding="utf-8", errors="ignore")


class TokenCounter:
    def __init__(self, tokenizer_path: str):
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    def count(self, text: str) -> int:
        return len(self._tok.encode(text, add_special_tokens=False))

    def count_chat(self, system: str, user: str) -> int:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        try:
            ids = self._tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            ids = self._tok.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        elif hasattr(ids, "input_ids"):
            ids = ids.input_ids
        if ids and isinstance(ids[0], list):
            ids = ids[0]
        return len(ids)

    def truncate(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0:
            return ""
        ids = self._tok.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        return self._tok.decode(ids[:max_tokens], skip_special_tokens=True)


def build_doc_text(
    root: Path,
    theme_id: str,
    events: list[dict],
    counter: TokenCounter,
    max_tokens: int,
) -> str:
    """时间线优先；没有时间线的 N 类主题拼接命中事件原句的新闻。"""
    sources = load_sources(root, theme_id)
    if not sources:
        return ""
    timeline = [s for s in sources if s.get("原文类型") == "时间线"]

    if timeline:
        ordered = timeline
    else:
        questions = [str(e.get("原句") or e.get("text") or "").strip() for e in events]
        questions = [q for q in questions if q]
        scored = []
        for i, item in enumerate(sources):
            text = _read_source(root, item)
            hit = sum(1 for q in questions if q in text)
            scored.append((hit, i, item))
        matched = [item for hit, _, item in scored if hit > 0]
        pool = matched or [item for _, _, item in scored]
        indexed = [(item.get("发布时间UTC") or "9999", i, item) for i, item in enumerate(pool)]
        indexed.sort(key=lambda x: (x[0], x[1]))
        ordered = [item for _, _, item in indexed]

    parts: list[str] = []
    used = 0
    for item in ordered:
        if used >= max_tokens:
            break
        text = _read_source(root, item)
        if not text.strip():
            continue
        piece = counter.truncate(text, max_tokens - used)
        if not piece:
            break
        parts.append(piece)
        used += counter.count(piece)
    return "\n\n".join(parts)


def ordered_events(events: list[dict]) -> list[dict]:
    return sorted(
        events,
        key=lambda e: (
            e.get("文件顺序", 10**9),
            e.get("展示顺序", 10**9),
        ),
    )
