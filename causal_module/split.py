"""把因果图拆成三种基本结构（链式/分叉/对撞），形成逐文档实例库。

口径严格复刻 motif/split_motifs.py：3 节点 2 边、非诱导枚举、允许实例重叠；
三节点集合内除实例两条边之外的其余边记入 extra_edges，closed=存在 extra_edges。
只使用 causal_edges；temporal_edges 与 manual_review_edges 不参与。
输入：图目录（<doc_id>/graph.json 或 <doc_id>.json）或单个图文件；
输出：instances.jsonl、stats.json、README.md，可选 per_theme/。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

FORM_CHAIN = "chain"
FORM_FORK = "fork"
FORM_COLLISION = "collision"
FORMS = (FORM_CHAIN, FORM_FORK, FORM_COLLISION)
FORM_RANK = {form: i for i, form in enumerate(FORMS)}
ROLE_ORDER = {
    FORM_CHAIN: ["cause", "middle", "result"],
    FORM_FORK: ["source", "child_a", "child_b"],
    FORM_COLLISION: ["parent_a", "parent_b", "sink"],
}
OUTLIER_DEGREE = 10


def theme_of(doc_id: str) -> str:
    m = re.match(r"([A-Z]+)", doc_id)
    return m.group(1) if m else "OTHER"


def load_doc(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    fallback = path.parent.name if path.name == "graph.json" else path.stem
    return _normalize_doc(raw, fallback)


def _normalize_doc(raw: dict, fallback: str) -> dict:
    doc_id = str(raw.get("doc_id") or fallback).strip()

    events: dict[str, str] = {}
    for ev in raw.get("events") or []:
        eid = str(ev.get("event_id") or "").strip()
        if not eid:
            raise ValueError(f"{doc_id}: 事件缺少 event_id")
        if eid in events:
            raise ValueError(f"{doc_id}: event_id 重复 {eid}")
        events[eid] = str(ev.get("text") or "")

    edges_raw = 0
    dropped = Counter()
    seen = set()
    edges = []
    for item in raw.get("causal_edges") or []:
        if not isinstance(item, dict):
            dropped["not_object"] += 1
            continue
        edges_raw += 1
        cause = str(item.get("cause") or "").strip()
        effect = str(item.get("effect") or "").strip()
        if not cause or not effect:
            dropped["missing_endpoint"] += 1
            continue
        if cause == effect:
            dropped["self_loop"] += 1
            continue
        if cause not in events or effect not in events:
            dropped["endpoint_not_found"] += 1
            continue
        if (cause, effect) in seen:
            dropped["duplicate"] += 1
            continue
        seen.add((cause, effect))
        edges.append(
            {
                "cause": cause,
                "effect": effect,
                "reason": item.get("reason"),
            }
        )

    return {
        "doc_id": doc_id,
        "theme": theme_of(doc_id),
        "events": events,
        "edges": edges,
        "edges_raw": edges_raw,
        "edges_dropped": dict(dropped),
    }


def make_instance(doc: dict, form: str, ordered: list[str], edge_map: dict) -> dict:
    texts = doc["events"]
    node_set = set(ordered)
    if form == FORM_CHAIN:
        pairs = [(ordered[0], ordered[1]), (ordered[1], ordered[2])]
    elif form == FORM_FORK:
        pairs = [(ordered[0], ordered[1]), (ordered[0], ordered[2])]
    else:
        pairs = [(ordered[0], ordered[2]), (ordered[1], ordered[2])]

    extra = sorted(
        (c, e) for (c, e) in edge_map if c in node_set and e in node_set and (c, e) not in pairs
    )
    payload = json.dumps(
        {"doc_id": doc["doc_id"], "form": form, "node_ids": ordered},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    instance_id = "mi_" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return {
        "instance_id": instance_id,
        "doc_id": doc["doc_id"],
        "theme": doc["theme"],
        "form": form,
        "role_order": ROLE_ORDER[form],
        "node_ids": ordered,
        "node_texts": [texts[nid] for nid in ordered],
        "edges": [edge_map[p] for p in pairs],
        "extra_edges": [edge_map[(c, e)] for (c, e) in extra],
        "closed": bool(extra),
    }


def enumerate_doc(doc: dict) -> list[dict]:
    texts = doc["events"]
    edge_map = {(e["cause"], e["effect"]): e for e in doc["edges"]}
    out = defaultdict(set)
    inn = defaultdict(set)
    for cause, effect in edge_map:
        out[cause].add(effect)
        inn[effect].add(cause)

    def nk(nid: str) -> tuple:
        return (texts[nid], nid)

    instances = []
    for center in sorted(texts):
        children = sorted(out.get(center, ()), key=nk)
        parents = sorted(inn.get(center, ()), key=nk)
        for child_a, child_b in combinations(children, 2):
            instances.append(make_instance(doc, FORM_FORK, [center, child_a, child_b], edge_map))
        for parent_a, parent_b in combinations(parents, 2):
            instances.append(make_instance(doc, FORM_COLLISION, [parent_a, parent_b, center], edge_map))
        for parent in parents:
            for child in children:
                if parent == child:
                    continue
                instances.append(make_instance(doc, FORM_CHAIN, [parent, center, child], edge_map))
    return instances


def weak_component_sizes(node_ids: list[str], edges: list[dict]) -> dict[str, int]:
    parent = {nid: nid for nid in node_ids}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for e in edges:
        ra, rb = find(e["cause"]), find(e["effect"])
        if ra != rb:
            parent[ra] = rb
    sizes = Counter(find(nid) for nid in node_ids)
    return {nid: sizes[find(nid)] for nid in node_ids}


def find_graph_paths(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    nested = sorted(source.glob("*/graph.json"))
    if nested:
        return nested
    flat = sorted(p for p in source.glob("*.json") if p.name != "stats.json")
    if not flat:
        raise SystemExit(f"未在 {source} 下找到 graph.json 或 <doc_id>.json")
    return flat


def build_library(graphs_dir: Path | None = None, paths: list[Path] | None = None) -> tuple[list[dict], dict]:
    if paths is None:
        if graphs_dir is None:
            raise ValueError("graphs_dir 与 paths 至少要给一个")
        paths = sorted(graphs_dir.glob("*/graph.json"))
    if not paths:
        raise SystemExit(f"未在 {graphs_dir} 下找到任何 <doc_id>/graph.json")

    return _build_library([load_doc(p) for p in paths])


def _build_library(docs: list[dict]) -> tuple[list[dict], dict]:
    all_instances: list[dict] = []
    instances_by_doc: dict[str, list[dict]] = {}
    for doc in docs:
        insts = enumerate_doc(doc)
        insts.sort(key=lambda r: (FORM_RANK[r["form"]], r["instance_id"]))
        instances_by_doc[doc["doc_id"]] = insts
        all_instances.extend(insts)
    all_instances.sort(key=lambda r: (r["doc_id"], FORM_RANK[r["form"]], r["instance_id"]))

    dropped_total = Counter()
    edges_raw_total = 0
    edges_total = 0
    events_total = 0
    covered_any: set[tuple] = set()
    covered_by_form = {form: set() for form in FORMS}
    uncovered_component_lt_3 = 0
    uncovered_not_enumerated = 0

    for doc in docs:
        doc_id = doc["doc_id"]
        events_total += len(doc["events"])
        edges_raw_total += doc["edges_raw"]
        edges_total += len(doc["edges"])
        dropped_total.update(doc["edges_dropped"])
        for inst in instances_by_doc[doc_id]:
            for e in inst["edges"]:
                key = (doc_id, e["cause"], e["effect"])
                covered_any.add(key)
                covered_by_form[inst["form"]].add(key)
        comp = weak_component_sizes(sorted(doc["events"]), doc["edges"])
        for e in doc["edges"]:
            key = (doc_id, e["cause"], e["effect"])
            if comp[e["cause"]] < 3:
                uncovered_component_lt_3 += 1
            elif key not in covered_any:
                uncovered_not_enumerated += 1

    by_form = {}
    for form in FORMS:
        insts = [r for r in all_instances if r["form"] == form]
        closed = sum(1 for r in insts if r["closed"])
        by_form[form] = {
            "instances": len(insts),
            "closed": closed,
            "open": len(insts) - closed,
            "docs": len({r["doc_id"] for r in insts}),
            "edges_covered": len(covered_by_form[form]),
        }

    outliers = []
    for doc in docs:
        out = Counter()
        inn = Counter()
        for e in doc["edges"]:
            out[e["cause"]] += 1
            inn[e["effect"]] += 1
        for nid in sorted(set(out) | set(inn)):
            od, idg = out.get(nid, 0), inn.get(nid, 0)
            if max(od, idg) < OUTLIER_DEGREE:
                continue
            collisions = idg * (idg - 1) // 2
            forks = od * (od - 1) // 2
            chains = od * idg
            outliers.append(
                {
                    "doc_id": doc["doc_id"],
                    "event_id": nid,
                    "in_degree": idg,
                    "out_degree": od,
                    "chains": chains,
                    "forks": forks,
                    "collisions": collisions,
                }
            )
    outliers.sort(key=lambda r: (r["doc_id"], r["event_id"]))

    stats = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "global": {
            "docs": len(docs),
            "events": events_total,
            "edges_raw": edges_raw_total,
            "edges_valid": edges_total,
            "edges_dropped": dict(dropped_total),
            "docs_with_edges": sum(1 for d in docs if d["edges"]),
            "docs_with_instances": sum(1 for d in docs if instances_by_doc[d["doc_id"]]),
            "instances_total": len(all_instances),
            "edge_coverage": {
                "covered": len(covered_any),
                "uncovered_component_lt_3": uncovered_component_lt_3,
                "uncovered_not_enumerated": uncovered_not_enumerated,
            },
        },
        "by_form": by_form,
        "outliers": outliers,
        "outlier_threshold_degree": OUTLIER_DEGREE,
    }
    return all_instances, stats


def render_readme(stats: dict) -> str:
    g = stats["global"]
    forms = stats["by_form"]
    rows = "\n".join(
        "| {form} | {instances} | {closed} | {open} | {docs} | {edges} |".format(
            form=form,
            instances=forms[form]["instances"],
            closed=forms[form]["closed"],
            open=forms[form]["open"],
            docs=forms[form]["docs"],
            edges=forms[form]["edges_covered"],
        )
        for form in FORMS
    )
    cov = g["edge_coverage"]
    return f"""# 因果图三结构实例库

由 `causal_module` 的拆分功能从因果图生成，口径复刻自
`sft/motif/motif_split.py`（事件演化基本形式拆解）。输入既可以是预测因果图，也可以是金标图。

## 口径

- 边集合：只用 `causal_edges`；`temporal_edges` 与 `manual_review_edges` 不参与。
- 三种形式：链式 `chain`（cause→middle→result）、分叉 `fork`（source→child_a、source→child_b）、
  对撞 `collision`（parent_a→sink、parent_b→sink）。
- 3 节点 2 边、非诱导枚举：不要求第三条边不存在；三节点集合内除实例两条边外的其余边记入
  `extra_edges`，`closed=true` 表示存在这类第三边（实例嵌在更密的结构中）。
- 允许实例重叠（不同实例可共享节点/边）；跳过二点环（A→B→A 不构成链）。
- 每条边在组件内至多被 2 边结构覆盖一次判定：弱连通组件小于 3 个节点的边无法入模，计入
  `edge_coverage.uncovered_component_lt_3`。
- 不做 pattern 聚合：按事件精确文本统计，不做跨文档模式归并。

## 文件与字段

### `instances.jsonl`

每个 3 节点 2 边实例一行（UTF-8 JSON）。`role_order[i]`、`node_ids[i]`、`node_texts[i]`
按位置一一对应。

| 字段 | 类型 | 说明 |
|---|---|---|
| `instance_id` | string | 实例稳定 ID：`mi_` + `sha256`（`doc_id`、`form`、`node_ids` 的规范化 JSON）前 16 位十六进制。 |
| `doc_id` | string | 来源文档 ID（如 `D001`、`EC023`），同一批文档内唯一。 |
| `theme` | string | 文档主题，取 `doc_id` 开头连续大写字母：`M` / `NE` / `NM` / `E` / `D` / `P` / `I` / `EC`。 |
| `form` | string | 结构形态：`chain`（链式）/ `fork`（分叉）/ `collision`（对撞）。 |
| `role_order` | string[3] | 角色名，决定 `node_ids` / `node_texts` 的顺序，取值见下方角色表。 |
| `node_ids` | string[3] | 三个事件的文档内 ID（如 `E8`）；仅文档内唯一，跨文档会复用。 |
| `node_texts` | string[3] | 与 `node_ids` 对齐的事件原文。 |
| `edges` | object[2] | 构成该形态的两条主边，顺序固定（见角色表），每条边字段见下表。 |
| `extra_edges` | object[] | 同一三节点集合内、除两条主边外的其余金标边（可能 0 条或多条），按 `(cause, effect)` 排序；边字段同 `edges`。 |
| `closed` | bool | `extra_edges` 非空时为 `true`（实例嵌在更密的结构中）；为 `false` 时三节点内只有两条主边（即 open）。 |

`edges` / `extra_edges` 中的边对象：

| 字段 | 类型 | 说明 |
|---|---|---|
| `cause` | string | 原因事件 ID，属于本实例 `node_ids`。 |
| `effect` | string | 结果事件 ID，属于本实例 `node_ids`。 |
| `reason` | string \\| null | 源图 `causal_edges` 的标注理由，缺失时为 `null`。 |

角色顺序与两条主边的方向：

| `form` | `role_order` | `edges` 两条主边 |
|---|---|---|
| `chain` | `cause`, `middle`, `result` | `cause→middle`、`middle→result` |
| `fork` | `source`, `child_a`, `child_b` | `source→child_a`、`source→child_b` |
| `collision` | `parent_a`, `parent_b`, `sink` | `parent_a→sink`、`parent_b→sink` |

### `stats.json`

全局与按形态两级统计，附高出入度锚点离群清单（度 ≥ {stats['outlier_threshold_degree']}）。

## 统计

| 形态 | 实例数 | closed | open | 涉及文档 | 覆盖边数 |
|---|---|---|---|---|---|
{rows}

- 文档 {g['docs']} 篇，事件 {g['events']}，因果边 {g['edges_valid']}（原始 {g['edges_raw']}），实例 {g['instances_total']}。
- 边覆盖：{cov['covered']} / {g['edges_valid']}；未覆盖 {cov['uncovered_component_lt_3']} 条（均属组件<3节点），
  not_enumerated {cov['uncovered_not_enumerated']} 条。
- 有边文档 {g['docs_with_edges']} 篇，有实例文档 {g['docs_with_instances']} 篇。

## 复现

```bash
python -m causal_module split --input <图目录或图文件> --out runs/<run_name>
```
"""


def split_graph_dict(graph: dict) -> tuple[list[dict], dict]:
    """不落盘地把单张图拆成三结构实例与统计。"""
    return _build_library([_normalize_doc(graph, "graph")])


def split_graphs(source: str | Path, out_dir: str | Path, per_theme: bool = False) -> dict:
    paths = find_graph_paths(Path(source))
    instances, stats = build_library(paths=paths)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "instances.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in instances)
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
        f.write("\n")
    (out / "README.md").write_text(render_readme(stats), encoding="utf-8")

    if per_theme:
        groups = defaultdict(list)
        for row in instances:
            groups[row["doc_id"]].append(row)
        theme_dir = out / "per_theme"
        theme_dir.mkdir(exist_ok=True)
        for doc_id, rows in groups.items():
            (theme_dir / f"{doc_id}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )

    g = stats["global"]
    parts = " ".join(f"{form}={stats['by_form'][form]['instances']}" for form in FORMS)
    print(
        f"[split] docs={g['docs']} events={g['events']} edges={g['edges_valid']} "
        f"instances={g['instances_total']}({parts}) -> {out}",
        flush=True,
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="因果图 → 三结构实例库")
    parser.add_argument("--input", required=True, help="图目录或单个图文件")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--per-theme", action="store_true", help="额外按主题导出")
    args = parser.parse_args()
    split_graphs(args.input, args.out, per_theme=args.per_theme)


if __name__ == "__main__":
    main()
