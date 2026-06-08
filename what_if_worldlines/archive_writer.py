# -*- coding: utf-8 -*-
"""档案卡片重写器 — 把 path_picker 选出的 9+9 路径骨架交给 LLM 重写成「视觉小说结局」。

每张卡输出 {title, hook, story}，并发跑（受 BRANCH_CONCURRENCY 约束）。
"""
from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

from openai import AsyncOpenAI

from .config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    LLM_MODEL,
    PROJECT_ROOT,
    BRANCH_CONCURRENCY,
)
from .llm import LlmCfg, default_cfg

PROMPTS_DIR = PROJECT_ROOT / "prompts"


def _persona_block(pu: dict, pp: dict, user_name: str, partner_name: str) -> str:
    def one(p: dict | None, name: str) -> str:
        p = p or {}
        s = p.get("speech_style", {}) or {}
        e = p.get("emotion_patterns", {}) or {}
        a = p.get("attachment_style", {}) or {}
        return (
            f"- {name}：依恋偏向 {a.get('type', '?')}；"
            f"说话风格 {s.get('msg_length', '?')}/{s.get('emoji_style', '?')}；"
            f"焦虑时 {e.get('anger_pattern', '?')}；开心时 {e.get('happy_pattern', '?')}；"
            f"口头禅 {','.join((s.get('catchphrases') or [])[:4])}"
        )
    return f"{one(pu, user_name)}\n{one(pp, partner_name)}"


def _pre_fork_text(pre_fork: list[dict]) -> str:
    if not pre_fork:
        return "（暂无早期铺垫资料）"
    lines = []
    for n in pre_fork[-6:]:  # 最多取最近 6 个，避免 prompt 过长
        lines.append(f"  · {n.get('event_date', '?')}：{n.get('event_name', '?')}")
    return "\n".join(lines)


def _branch_steps_text(steps: list[dict], user_name: str, partner_name: str) -> str:
    if not steps:
        return "（这条线在分叉点直接收尾）"
    lines = []
    for s in steps:
        layer = s.get("layer", "?")
        opt = s.get("option") or "·"
        att = s.get("attitude") or ""
        beat = s.get("beat") or ""
        ut = (s.get("user_text") or "").strip().replace("\n", " ")[:120]
        pr = (s.get("partner_response") or "").strip().replace("\n", " ")[:120]
        cca = s.get("cca")
        rsn = (s.get("reasoning") or "").strip().replace("\n", " ")[:140]
        head = f"  L{layer} [{opt}/{att}] {beat}"
        body = f"    {user_name}（设想）：{ut}\n    {partner_name}（回应）：{pr}"
        meta = f"    内心读数：距离 {cca}/100。判定：{rsn}" if cca is not None else f"    判定：{rsn}"
        lines.append("\n".join([head, body, meta]))
    return "\n".join(lines)


def _ending_zh(ending_type: str) -> str:
    return {"success": "他们走到了一起（成局）",
            "fail": "他们没能走到一起（殇局）",
            "cutoff": "故事悬在半空（未完）"}.get(ending_type, ending_type)


def _build_user_prompt(
    card: dict,
    *,
    persona_block: str,
    user_name: str,
    partner_name: str,
    goal: str,
) -> str:
    tmpl = (PROMPTS_DIR / "archive_card.txt").read_text(encoding="utf-8")
    return tmpl.format(
        persona_block=persona_block,
        goal=goal,
        user_name=user_name,
        partner_name=partner_name,
        fork_event_name=card.get("fork_event_name", "?"),
        fork_event_date=card.get("fork_event_date", "?"),
        fork_real_user=(card.get("fork_real_user", "") or "").strip().replace("\n", " ")[:160],
        fork_real_partner=(card.get("fork_real_partner", "") or "").strip().replace("\n", " ")[:160],
        pre_fork_context=_pre_fork_text(card.get("pre_fork", [])),
        branch_steps=_branch_steps_text(card.get("branch_steps", []), user_name, partner_name),
        ending_type_zh=_ending_zh(card.get("ending_type", "")),
        seed_name=card.get("ending_name", "") or "（无）",
        final_layer=card.get("final_layer", "?"),
        final_cca=card.get("final_cca", "?"),
    )


def _parse_json(text: str) -> dict | None:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    a, b = text.find("{"), text.rfind("}")
    if 0 <= a < b:
        try:
            return json.loads(text[a:b + 1])
        except json.JSONDecodeError:
            return None
    return None


async def _rewrite_one(
    client: AsyncOpenAI,
    sem: asyncio.Semaphore,
    card: dict,
    *,
    persona_block: str,
    user_name: str,
    partner_name: str,
    goal: str,
    idx: int,
    total: int,
    cfg: LlmCfg,
) -> dict:
    user_prompt = _build_user_prompt(
        card, persona_block=persona_block, user_name=user_name,
        partner_name=partner_name, goal=goal,
    )
    last_err: Exception | None = None
    for attempt in range(4):
        try:
            async with sem:
                resp = await client.chat.completions.create(
                    model=cfg.model,
                    messages=[
                        {"role": "system",
                         "content": "你是擅长写视觉小说结局的中文编剧。只输出 JSON，不要代码块。"},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.85,
                    max_tokens=1400,
                )
            parsed = _parse_json(resp.choices[0].message.content or "")
            if parsed and parsed.get("title") and parsed.get("story"):
                card["title"] = (parsed.get("title") or "").strip()[:24]
                card["hook"] = (parsed.get("hook") or "").strip()[:60]
                card["context"] = (parsed.get("context") or "").strip()
                card["real_choice"] = (parsed.get("real_choice") or "").strip()
                card["counterfactual"] = (parsed.get("counterfactual") or "").strip()
                card["story"] = (parsed.get("story") or "").strip()
                # 同步覆盖原始 ending_name（保留 LLM 起的新名）
                if parsed.get("title"):
                    card["ending_name"] = card["title"]
                print(f"  [card {idx}/{total}] {card['ending_type']:>7} → 「{card['title']}」")
                return card
        except Exception as e:
            last_err = e
            print(f"  [card {idx}/{total}] retry {attempt + 1}/4 失败：{type(e).__name__}: {e}")
            await asyncio.sleep(min(20, 3 * (attempt + 1)))
    # 兜底：fallback 用 seed_name
    print(f"  [card {idx}/{total}] 失败，使用兜底名: {last_err}")
    card["title"] = card.get("ending_name") or ("命定的相遇" if card.get("ending_type") == "success" else "未抵达的远方")
    card["hook"] = ""
    card["story"] = ""
    return card


async def rewrite_archive(
    archive: dict,
    persona_user: dict,
    persona_partner: dict,
    user_name: str,
    partner_name: str,
    goal: str,
    concurrency: int = BRANCH_CONCURRENCY,
    progress_cb: Any = None,
    llm_cfg: LlmCfg | None = None,
) -> dict:
    """对 pick_archive 输出的 {success: [...], fail: [...]} 做 LLM 重写，原地更新每张卡。"""
    persona_block = _persona_block(persona_user, persona_partner, user_name, partner_name)
    cfg = llm_cfg or default_cfg()
    client = cfg.make_client()
    sem = asyncio.Semaphore(max(1, concurrency))

    cards = list(archive.get("success", [])) + list(archive.get("fail", []))
    total = len(cards)
    if progress_cb:
        progress_cb({"phase": "writing", "done": 0, "total": total})

    done = 0
    lock = asyncio.Lock()

    async def runner(i: int, c: dict) -> dict:
        nonlocal done
        out = await _rewrite_one(
            client, sem, c, persona_block=persona_block,
            user_name=user_name, partner_name=partner_name, goal=goal,
            idx=i + 1, total=total, cfg=cfg,
        )
        async with lock:
            done += 1
            if progress_cb:
                progress_cb({"phase": "writing", "done": done, "total": total})
        return out

    await asyncio.gather(*(runner(i, c) for i, c in enumerate(cards)))
    return archive


def main() -> None:
    """CLI：python -m what_if_worldlines.archive_writer <job_dir> [k_per_side] [tree_override]
    从 job 目录读 worldline_tree.json + distillations + meta，写 archive.json。
    k_per_side 默认 9；tree_override 可指定一个外部 tree.json 路径（用于烟雾测试）。
    """
    import sys
    if len(sys.argv) < 2:
        print("Usage: python -m what_if_worldlines.archive_writer <job_dir> [k] [tree_override]")
        sys.exit(1)
    from .path_picker import pick_archive

    jd = Path(sys.argv[1])
    k = int(sys.argv[2]) if len(sys.argv) > 2 else 9
    tree_path = Path(sys.argv[3]) if len(sys.argv) > 3 else (jd / "worldlines" / "worldline_tree.json")
    tree = json.loads(tree_path.read_text(encoding="utf-8"))
    meta = json.loads((jd / "meta.json").read_text(encoding="utf-8"))
    # 同时兼容 distillations 平铺 (旧) 和 distillations/user|partner (新) 两种布局
    pu_p1 = jd / "distillations" / "user" / "persona.json"
    pp_p1 = jd / "distillations" / "partner" / "persona.json"
    pflat = jd / "distillations" / "persona.json"
    pu = json.loads(pu_p1.read_text(encoding="utf-8")) if pu_p1.exists() else (
        json.loads(pflat.read_text(encoding="utf-8")) if pflat.exists() else {})
    pp = json.loads(pp_p1.read_text(encoding="utf-8")) if pp_p1.exists() else pu

    archive = pick_archive(tree, k_per_side=k)
    print(f"\n[Archive] 路径采样: success={len(archive['success'])} fail={len(archive['fail'])}")
    print(f"[Archive] 调 LLM 重写 18 张卡...")
    archive = asyncio.run(rewrite_archive(
        archive,
        persona_user=pu, persona_partner=pp,
        user_name=meta.get("user_name", ""),
        partner_name=meta.get("partner_name", ""),
        goal=meta.get("goal", "建立恋爱关系"),
    ))
    out = jd / "archive.json"
    out.write_text(json.dumps(archive, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[Archive] 写入 → {out}")


if __name__ == "__main__":
    main()
