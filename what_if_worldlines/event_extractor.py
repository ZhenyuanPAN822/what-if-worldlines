# -*- coding: utf-8 -*-
"""关键事件提取引擎 — 从聊天记录中自动识别关系转折节点。

流程：
  1. 将消息聚合为 turns（参考 rcl preprocess 逻辑）
  2. 采样代表性 turns
  3. 调用 LLM 识别关键事件（带聊天原文证据）
  4. 输出结构化事件列表
"""

from __future__ import annotations

import asyncio
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

from openai import AsyncOpenAI

from .config import (
    OPENAI_API_KEY,
    OPENAI_BASE_URL,
    LLM_MODEL,
    PROJECT_ROOT,
    OUTPUT_DIR,
)
from .llm import LlmCfg, default_cfg

PROMPTS_DIR = PROJECT_ROOT / "prompts"

# Turn 聚合参数
GAP_SECONDS = 10 * 60  # 10 分钟内同一人连续发言 → 合并为一个 turn
MAX_TURN_SAMPLES = 100  # 最多采样 turn 数
MAX_TURN_CHARS = 12000  # turn 文本最大字符数


def aggregate_turns(messages: list[dict], gap_seconds: int = GAP_SECONDS) -> list[dict]:
    """将消息聚合为 turns（连续同一人发言合并）

    Returns:
        turns 列表: [{turn_id, sender, ts_first, ts_last, n_msgs, text, original_is}]
    """
    if not messages:
        return []

    turns = []
    cur = [messages[0]]

    for m in messages[1:]:
        prev = cur[-1]
        same_sender = m["sender"] == prev["sender"]
        try:
            gap = (datetime.fromisoformat(m["timestamp"])
                   - datetime.fromisoformat(prev["timestamp"])).total_seconds()
        except ValueError:
            gap = 99999
        if same_sender and gap <= gap_seconds:
            cur.append(m)
        else:
            turns.append(_finalize_turn(cur, len(turns) + 1))
            cur = [m]
    if cur:
        turns.append(_finalize_turn(cur, len(turns) + 1))

    return turns


def _finalize_turn(msgs: list[dict], turn_id: int) -> dict:
    text = "\n".join((m.get("message", "") or "").rstrip("\n") for m in msgs)
    return {
        "turn_id": turn_id,
        "sender": msgs[0]["sender"],
        "ts_first": msgs[0]["timestamp"],
        "ts_last": msgs[-1]["timestamp"],
        "n_msgs": len(msgs),
        "char_total": sum(len(m.get("message", "") or "") for m in msgs),
        "original_is": [m["i"] for m in msgs],
        "text": text,
    }


def sample_turns(turns: list[dict], max_samples: int = MAX_TURN_SAMPLES,
                 max_chars: int = MAX_TURN_CHARS) -> str:
    """对 turns 采样并格式化"""
    if len(turns) <= max_samples:
        sampled = turns
    else:
        step = max(1, len(turns) // max_samples)
        sampled = turns[::step]

    lines = []
    total_chars = 0
    for t in sampled:
        text = t["text"][:200]  # 每条 turn 最多 200 字符
        line = f"[T{t['turn_id']}] {t['ts_first']} {t['sender']}: {text}"
        total_chars += len(line)
        if total_chars > max_chars:
            lines.append("... (后续消息已截断) ...")
            break
        lines.append(line)

    return "\n".join(lines)


async def _call_llm(system_prompt: str, user_prompt: str,
                    model: str | None = None,
                    llm_cfg: LlmCfg | None = None) -> list:
    """调用 LLM"""
    cfg = llm_cfg or default_cfg()
    model = model or cfg.model
    client = cfg.make_client()

    last_err = None
    for attempt in range(8):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=4096,
            )
            return _parse_llm_json(response.choices[0].message.content or "")
        except Exception as e:
            last_err = e
            wait = min(30, 3 * (attempt + 1))
            print(f"  [retry {attempt+1}/8] LLM 失败 {type(e).__name__}，{wait}s 后重试")
            await asyncio.sleep(wait)
    raise last_err


def _parse_llm_json(text: str) -> list:
    """解析 LLM JSON 输出"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
        if isinstance(result, dict) and "events" in result:
            return result["events"]
        return [result]
    except json.JSONDecodeError:
        pass

    # 尝试提取 [...]
    bracket_start = text.find("[")
    bracket_end = text.rfind("]")
    if bracket_start >= 0 and bracket_end > bracket_start:
        try:
            return json.loads(text[bracket_start:bracket_end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"无法从 LLM 回复中解析 JSON 数组: {text[:500]}")


async def extract_events(
    messages: list[dict],
    max_events: int = 15,
    output_dir: str | Path | None = None,
    llm_cfg: LlmCfg | None = None,
) -> list[dict]:
    """从聊天记录中提取关键关系事件

    Args:
        messages: 消息列表
        max_events: 最多提取的事件数
        output_dir: 输出目录

    Returns:
        事件列表: [{id, name, type, date, significance, evidence, emotional_trajectory}]
    """
    output_dir = Path(output_dir or OUTPUT_DIR / "events")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: 聚合 turns
    turns = aggregate_turns(messages)
    print(f"\n[Event Extract] 聚合了 {len(turns)} 个 turns (共 {len(messages)} 条消息)")

    # Step 2: 采样 + 格式化
    chat_text = sample_turns(turns)
    print(f"  采样文本长度: {len(chat_text)} 字符")

    # Step 3: 加载 prompt 模板
    prompt_path = PROMPTS_DIR / "event_extractor.txt"
    if not prompt_path.exists():
        raise FileNotFoundError(f"Prompt 文件不存在: {prompt_path}")
    prompt = prompt_path.read_text(encoding="utf-8")

    # Step 4: 调用 LLM
    print(f"  调用 LLM 识别关键事件 (最多 {max_events} 个)...")
    user_prompt = prompt.format(chat_turns=chat_text)

    events = await _call_llm(
        system_prompt="你是一位资深的感情关系分析师。请用中文输出分析结果，JSON key 保持英文。",
        user_prompt=user_prompt, llm_cfg=llm_cfg,
    )

    # 限制数量
    if len(events) > max_events:
        events = events[:max_events]

    # 重新编号
    for i, e in enumerate(events):
        e["id"] = i + 1

    # Step 5: 保存
    events_path = output_dir / "events.json"
    events_path.write_text(
        json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"  提取了 {len(events)} 个关键事件 → {events_path}")

    return events


def format_events_text(events: list[dict]) -> str:
    """格式化事件列表为可读文本"""
    lines = []
    for e in events:
        lines.append(f"\n## 节点 {e['id']}: {e.get('name', '?')}")
        lines.append(f"  类型: {e.get('type', '?')}")
        lines.append(f"  时间: {e.get('date', '?')}")
        lines.append(f"  重要性: {e.get('significance', '?')}")
        evidence = e.get("evidence", [])
        if evidence:
            lines.append("  证据:")
            for ev in evidence[:3]:
                lines.append(f"    [{ev.get('speaker', '?')}] {ev.get('text', '?')[:80]}")
        lines.append(f"  走势: {e.get('emotional_trajectory', '?')}")
    return "\n".join(lines)
