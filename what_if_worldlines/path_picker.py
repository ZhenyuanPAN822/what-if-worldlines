# -*- coding: utf-8 -*-
"""路径采样器 — 从 worldline_tree.json 抽取 9 + 9 张最有意思的「世界线档案」。

策略：
  1. 走遍所有叶子（ending 节点），按 ending_type 分桶（success / fail；cutoff 弃用）。
  2. 每条路径回溯到根，分离 pre_fork（真实主干）/ branch（hypo + ending）。
  3. 用三维分打分：depth_norm × amp_norm × pivot_count_norm。
  4. 按 fork_event_id 分组，round-robin 取 top → 自然 diversity（同一 fork 不会霸占整批）。

无 LLM 调用，纯 local。
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any


def _walk_paths(node: dict, ancestors: list[dict], out: list[list[dict]]) -> None:
    """DFS：把每个叶子（无 children）当作一条路径终点，收集 root→leaf 的节点链。"""
    chain = ancestors + [node]
    kids = node.get("children") or []
    if not kids:
        out.append(chain)
        return
    for c in kids:
        _walk_paths(c, chain, out)


def _split_path(chain: list[dict]) -> tuple[list[dict], list[dict]]:
    """把一条路径切成 (pre_fork_real, branch)：
    - pre_fork_real：真实主干 + 真正的 fork 触发点（最后一个 real 节点）
    - branch：fork 点之后的 hypo + ending 节点
    """
    pre = []
    branch = []
    fork_found = False
    for n in chain:
        if not fork_found and n.get("kind") == "real":
            pre.append(n)
            if n.get("is_fork_point"):
                fork_found = True
        else:
            branch.append(n)
    return pre, branch


def _score_path(branch: list[dict]) -> dict:
    """对一条 branch 算分。
    - depth_norm：叶子的 layer / 10（约束在 [0,1]）
    - amp_norm：branch 内 cca 振幅 / 100
    - pivot_norm：A/B 选择数量 / 8
    总分：0.5 depth + 0.3 amp + 0.2 pivots，加一个 0~0.05 的随机抖动避免平手时永远同样的排序。
    """
    if not branch:
        return {"score": 0.0, "depth": 0, "amp": 0, "pivots": 0}
    leaf = branch[-1]
    layer = leaf.get("layer") or 0
    ccas = [n.get("confidence_cannot_achieve") for n in branch
            if n.get("confidence_cannot_achieve") is not None]
    amp = max(ccas) - min(ccas) if ccas else 0
    pivots = sum(1 for n in branch if n.get("option"))
    depth_norm = min(1.0, layer / 10.0)
    amp_norm = min(1.0, amp / 100.0)
    pivot_norm = min(1.0, pivots / 8.0)
    score = 0.5 * depth_norm + 0.3 * amp_norm + 0.2 * pivot_norm
    return {
        "score": score,
        "depth": layer,
        "amp": amp,
        "pivots": pivots,
        "depth_norm": depth_norm,
        "amp_norm": amp_norm,
        "pivot_norm": pivot_norm,
    }


def _option_signature(branch: list[dict], n: int = 2) -> tuple:
    """branch 前 n 步的选项（A/B）签名，用于 diversity 比较。"""
    return tuple(x.get("option", "") for x in branch[:n] if x.get("option"))


def _build_card_skeleton(chain: list[dict]) -> dict | None:
    """从一条 root→leaf 链构造一个卡片骨架（不含 LLM 文案）。"""
    pre, branch = _split_path(chain)
    if not branch:
        return None
    leaf = branch[-1]
    etype = leaf.get("ending_type", "")
    if etype not in ("success", "fail"):
        return None  # cutoff 不出档案
    fork_node = pre[-1] if pre else None
    score_info = _score_path(branch)

    return {
        "ending_type": etype,
        "ending_name": leaf.get("ending_name", ""),
        "fork_event_id": fork_node.get("event_id") if fork_node else None,
        "fork_event_name": fork_node.get("event_name", "") if fork_node else "",
        "fork_event_date": fork_node.get("event_date", "") if fork_node else "",
        "fork_real_user": fork_node.get("real_user", "") if fork_node else "",
        "fork_real_partner": fork_node.get("real_partner", "") if fork_node else "",
        "pre_fork": [
            {
                "event_name": n.get("event_name", ""),
                "event_date": n.get("event_date", ""),
                "real_user": n.get("real_user", ""),
                "real_partner": n.get("real_partner", ""),
            }
            for n in pre[:-1]  # 不含 fork 触发点本身
        ],
        "branch_steps": [
            {
                "layer": n.get("layer"),
                "option": n.get("option", ""),
                "attitude": n.get("attitude", ""),
                "beat": n.get("beat", ""),
                "user_text": n.get("user_text", ""),
                "partner_response": n.get("partner_response", ""),
                "cca": n.get("confidence_cannot_achieve"),
                "reasoning": n.get("reasoning", ""),
            }
            for n in branch if n.get("kind") == "hypo"
        ],
        "final_layer": leaf.get("layer"),
        "final_cca": (
            [n.get("confidence_cannot_achieve") for n in branch
             if n.get("confidence_cannot_achieve") is not None] or [None]
        )[-1],
        "option_path": [n.get("option", "") for n in branch if n.get("option")],
        "score_info": score_info,
        "leaf_id": leaf.get("id"),
    }


def _round_robin_by_fork(cards: list[dict], k: int) -> list[dict]:
    """按 fork_event_id 分组，round-robin 取分数最高的，直到 k 个。"""
    if not cards:
        return []
    groups: dict[Any, list[dict]] = defaultdict(list)
    for c in cards:
        groups[c["fork_event_id"]].append(c)
    for fid in groups:
        groups[fid].sort(key=lambda c: -c["score_info"]["score"])

    # 同一 fork 内再做选项前缀 diversity：去掉 option_path 前 2 项重复的
    for fid, items in groups.items():
        seen_sigs: set[tuple] = set()
        prioritized: list[dict] = []
        leftovers: list[dict] = []
        for c in items:
            sig = tuple(c["option_path"][:2])
            if sig in seen_sigs:
                leftovers.append(c)
            else:
                seen_sigs.add(sig)
                prioritized.append(c)
        groups[fid] = prioritized + leftovers  # 先选项独特的，再补重复的

    fork_ids = sorted(groups.keys(), key=lambda f: -groups[f][0]["score_info"]["score"])
    result: list[dict] = []
    idx = 0
    while len(result) < k and any(groups[f] for f in fork_ids):
        fid = fork_ids[idx % len(fork_ids)]
        if groups[fid]:
            result.append(groups[fid].pop(0))
        idx += 1
        if idx > len(fork_ids) * 20:  # 安全阀
            break
    return result[:k]


def pick_archive(tree: dict, k_per_side: int = 4) -> dict:
    """主入口：给一棵 worldline_tree（dict），返回 {"success": [9 cards], "fail": [9 cards]}。

    每张 card 是一个 skeleton dict，待 LLM 后续写入 title/hook/story。
    """
    all_paths: list[list[dict]] = []
    _walk_paths(tree, [], all_paths)
    cards = [c for c in (_build_card_skeleton(p) for p in all_paths) if c]
    succ = [c for c in cards if c["ending_type"] == "success"]
    fail = [c for c in cards if c["ending_type"] == "fail"]

    return {
        "success": _round_robin_by_fork(succ, k_per_side),
        "fail": _round_robin_by_fork(fail, k_per_side),
        "stats": {
            "total_leaves": len(all_paths),
            "success_total": len(succ),
            "fail_total": len(fail),
        },
    }


def main() -> None:
    """CLI 兜底：python -m what_if_worldlines.path_picker <tree.json> [k]"""
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m what_if_worldlines.path_picker <tree.json> [k]")
        sys.exit(1)
    tree_path = Path(sys.argv[1])
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    arch = pick_archive(tree, k_per_side=k)
    print(f"stats: {arch['stats']}")
    print(f"\n=== Success ({len(arch['success'])}) ===")
    for c in arch["success"]:
        s = c["score_info"]
        print(f"  [{c['fork_event_id']}] {c['ending_name']} "
              f"L{c['final_layer']} cca={c['final_cca']} "
              f"score={s['score']:.2f} (d={s['depth']} amp={s['amp']} p={s['pivots']}) "
              f"path={'-'.join(c['option_path'])}")
    print(f"\n=== Fail ({len(arch['fail'])}) ===")
    for c in arch["fail"]:
        s = c["score_info"]
        print(f"  [{c['fork_event_id']}] {c['ending_name']} "
              f"L{c['final_layer']} cca={c['final_cca']} "
              f"score={s['score']:.2f} (d={s['depth']} amp={s['amp']} p={s['pivots']}) "
              f"path={'-'.join(c['option_path'])}")


if __name__ == "__main__":
    main()
