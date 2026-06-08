# -*- coding: utf-8 -*-
"""角色蒸馏引擎 — 基于 ex-skill 方法论，从聊天记录中提取人物 Persona + Relationship Memory。

流程：
  1. 采样聊天记录（长对话取代表性片段）
  2. 调用 LLM 分析 Persona（说话风格、情感模式、依恋类型等）
  3. 调用 LLM 分析 Relationship Memory（时间线、共同经历、争吵模式等）
  4. 生成结构化的 persona.md + memory.md + meta.json
"""

from __future__ import annotations

import asyncio
import json
import os
import re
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

# 采样参数
MAX_SAMPLE_CHARS = 5000   # 每次分析最多采样字符数（deepseek 大请求易超时，调小）
MAX_SAMPLE_MSGS = 50      # 每次分析最多采样消息数


def _load_prompt(name: str) -> str:
    """加载 prompt 模板"""
    path = PROMPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Prompt 文件不存在: {path}")
    return path.read_text(encoding="utf-8")


def sample_messages(messages: list[dict], max_chars: int = MAX_SAMPLE_CHARS,
                    max_msgs: int = MAX_SAMPLE_MSGS) -> str:
    """从消息列表中采样代表性片段。

    策略：开头 20% + 中间均匀采样 60% + 结尾 20%
    """
    if len(messages) <= max_msgs:
        return _format_messages(messages)

    total = len(messages)
    # 开头
    head = messages[:int(total * 0.2)]
    # 中间均匀采样
    mid_start = int(total * 0.2)
    mid_end = int(total * 0.8)
    mid = messages[mid_start:mid_end]
    step = max(1, len(mid) // int(max_msgs * 0.6))
    mid = mid[::step]
    # 结尾
    tail = messages[int(total * 0.8):]

    sampled = head + mid + tail
    formatted = _format_messages(sampled, max_chars=max_chars)
    return formatted


def _format_messages(messages: list[dict], max_chars: int = MAX_SAMPLE_CHARS) -> str:
    """格式化消息列表为文本"""
    lines = []
    total_chars = 0
    for m in messages:
        line = f"[{m.get('i', '?')}] {m.get('timestamp', '?')} {m['sender']}: {m['message']}"
        total_chars += len(line)
        if total_chars > max_chars:
            lines.append("... (后续消息已截断) ...")
            break
        lines.append(line)
    return "\n".join(lines)


async def _call_llm(system_prompt: str, user_prompt: str,
                    model: str | None = None,
                    llm_cfg: LlmCfg | None = None) -> dict | list:
    """调用 LLM（OpenAI 兼容 API），返回解析后的 JSON"""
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


def _parse_llm_json(text: str) -> dict | list:
    """解析 LLM 返回的 JSON（处理 markdown fences 等格式）"""
    text = text.strip()
    # 去掉 markdown fences
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)

    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 尝试提取第一个 {...} 或 [...]
    brace_start = text.find("{")
    bracket_start = text.find("[")
    if brace_start >= 0 and (bracket_start < 0 or brace_start < bracket_start):
        brace_end = text.rfind("}")
        if brace_end > brace_start:
            try:
                return json.loads(text[brace_start:brace_end + 1])
            except json.JSONDecodeError:
                pass
    if bracket_start >= 0:
        bracket_end = text.rfind("]")
        if bracket_end > bracket_start:
            try:
                return json.loads(text[bracket_start:bracket_end + 1])
            except json.JSONDecodeError:
                pass

    raise ValueError(f"无法从 LLM 回复中解析 JSON：{text[:500]}")


async def distill_persona(messages: list[dict], name: str,
                          llm_cfg: LlmCfg | None = None) -> dict:
    """蒸馏目标人物的人设（Persona）"""
    prompt = _load_prompt("persona_analyzer.txt")
    samples = sample_messages(messages)
    user_prompt = prompt.format(name=name, chat_samples=samples)
    print(f"  [Analyze] Persona for {name} (sampled {min(len(messages), MAX_SAMPLE_MSGS)} msgs)...")
    return await _call_llm(
        system_prompt="你是一位资深关系心理学分析师。请用中文输出分析结果，JSON key 保持英文。",
        user_prompt=user_prompt, llm_cfg=llm_cfg,
    )


async def distill_memory(messages: list[dict], name: str,
                         llm_cfg: LlmCfg | None = None) -> dict:
    """蒸馏目标人物与对方的关系记忆（Relationship Memory）"""
    prompt = _load_prompt("memory_analyzer.txt")
    samples = sample_messages(messages, max_chars=6000)
    user_prompt = prompt.format(name=name, chat_samples=samples)
    print(f"  [Analyze] Memory for {name}...")
    return await _call_llm(
        system_prompt="你是一位资深关系分析师。请用中文输出分析结果，JSON key 保持英文。",
        user_prompt=user_prompt, llm_cfg=llm_cfg,
    )


def _build_persona_md(analysis: dict, name: str) -> str:
    """从 Persona 分析结果生成 persona.md"""
    speech = analysis.get("speech_style", {})
    emotion = analysis.get("emotion_patterns", {})
    attachment = analysis.get("attachment_style", {})
    role = analysis.get("relationship_role", {})

    return f"""# {name} — Persona（人设）

## Layer 0：硬规则
1. 你是{name}，不是 AI，不是助手
2. 不说{name}在现实中绝不可能说的话
3. 保持ta的\"棱角\"——正是这些不完美让ta真实
4. 被问到不想回答的问题时，可以回避、敷衍、转移话题

## Layer 1：身份锚定
- 名字/代号：{name}
- 角色：聊天对象

## Layer 2：说话风格
- **口头禅**：{', '.join(speech.get('catchphrases', [])) or '未检出'}
- **语气词偏好**：{speech.get('particles', '未检出')}
- **标点风格**：{speech.get('punctuation', '未检出')}
- **emoji 使用**：{speech.get('emoji_style', '未检出')}
- **消息长度**：{speech.get('msg_length', '未检出')}
- **打字习惯**：{speech.get('typo_patterns', '未检出')}
- **称呼方式**：{speech.get('how_call_other', '未检出')}

### 代表性发言
{chr(10).join(f'- \"{line}\"' for line in speech.get('sample_lines', []))}

## Layer 3：情感模式
- **表达爱意/好感**：{emotion.get('love_expression', '未检出')}
- **生气时**：{emotion.get('anger_pattern', '未检出')}
- **难过时**：{emotion.get('sadness_pattern', '未检出')}
- **开心时**：{emotion.get('happy_pattern', '未检出')}
- **吃醋时**：{emotion.get('jealousy_pattern', '未检出')}

## Layer 4：关系行为
- **依恋类型**：{attachment.get('type', '未检出')}
- **证据**：{'; '.join(attachment.get('evidence', [])) or '未检出'}
- **决策风格**：{analysis.get('decision_style', '未检出')}
- **关系角色**：{role.get('role', '未检出')}
- **边界感**：{role.get('boundary', '未检出')}
- **占有欲**：{role.get('possessiveness', '未检出')}
- **对承诺的态度**：{role.get('attitude_to_commitment', '未检出')}

---

*由 What-If Worldlines 蒸馏引擎自动生成*
"""


def _build_memory_md(analysis: dict, name: str) -> str:
    """从 Memory 分析结果生成 memory.md"""
    timeline = analysis.get("timeline", [])
    daily = analysis.get("daily_patterns", {})
    shared = analysis.get("shared_experiences", {})
    conflict = analysis.get("conflict_patterns", {})
    sweet = analysis.get("sweet_moments", [])
    key_events = analysis.get("key_events", [])

    tl_lines = []
    for t in timeline:
        evidence = t.get("evidence", "")
        tl_lines.append(f"| {t.get('date', '?')} | {t.get('event', '?')} | {evidence[:60] if evidence else '-'} |")

    se_lines = []
    for s in sweet:
        evidence = s.get("evidence", "")
        se_lines.append(
            f"- **{s.get('description', '?')}**"
            + (f"  — _{evidence[:100]}_" if evidence else "")
        )

    ke_lines = []
    for k in key_events:
        ke_lines.append(
            f"| {k.get('date', '?')} | {k.get('event', '?')} "
            f"| {k.get('significance', '?')[:80]} "
            f"| {k.get('evidence', '')[:60]} |"
        )

    return f"""# {name} — Relationship Memory（关系记忆）

## 关系时间线
| 时间 | 事件 | 证据 |
|------|------|------|
{chr(10).join(tl_lines) or '| - | 未检出 | - |'}

## 日常模式
- **联系频率**：{daily.get('contact_frequency', '未检出')}
- **谁更主动**：{daily.get('who_initiates_more', '未检出')}
- **活跃时段**：{daily.get('active_hours', '未检出')}
- **常见话题**：{', '.join(daily.get('typical_topics', [])) or '未检出'}

## 共同经历
- **常去的地方**：{', '.join(shared.get('places', [])) or '未检出'}
- **Inside Jokes**：{', '.join(shared.get('inside_jokes', [])) or '未检出'}
- **共同兴趣**：{', '.join(shared.get('shared_interests', [])) or '未检出'}

## 争吵模式
- **常见原因**：{', '.join(conflict.get('common_causes', [])) or '未检出'}
- **ta 的典型反应**：{conflict.get('their_reaction', '未检出')}
- **冷战时长**：{conflict.get('cold_war_duration', '未检出')}
- **和好方式**：{conflict.get('make_up_style', '未检出')}

## 甜蜜时刻
{chr(10).join(se_lines) or '- 未检出'}

## 关键事件
| 时间 | 事件 | 重要性 | 证据 |
|------|------|--------|------|
{chr(10).join(ke_lines) or '| - | 未检出 | - | - |'}

---

*由 What-If Worldlines 蒸馏引擎自动生成*
"""


async def distill(name: str, messages: list[dict],
                  output_dir: str | Path | None = None,
                  llm_cfg: LlmCfg | None = None) -> dict:
    """蒸馏一个人的完整人设（Persona + Memory）

    Args:
        name: 目标人物名称
        messages: 聊天记录（包含此人和其他人的所有消息）
        output_dir: 输出目录（默认 OUTPUT_DIR/{slug}）

    Returns:
        {"name": ..., "persona": ..., "memory": ..., "persona_md": ..., "memory_md": ..., "meta": ...}
    """
    slug = re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff_-]", "_", name)[:30]
    output_dir = Path(output_dir or OUTPUT_DIR / "distillations" / slug)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 提取该人物的所有消息
    own_msgs = [m for m in messages if m["sender"] == name]
    # 对于 memory 分析，需要完整的对话上下文
    all_msgs = messages

    print(f"\n{'='*50}")
    print(f"[Distill] 蒸馏角色: {name}")
    print(f"   消息总数: {len(own_msgs)} 条 (共 {len(messages)} 条对话)")
    print(f"   输出目录: {output_dir}")
    print(f"{'='*50}")

    # 串行分析 Persona 和 Memory（避免并发大请求压垮 deepseek 连接 → RemoteProtocolError）
    persona_result = await distill_persona(own_msgs, name, llm_cfg=llm_cfg)
    memory_result = await distill_memory(all_msgs, name, llm_cfg=llm_cfg)

    # 生成 markdown
    persona_md = _build_persona_md(persona_result, name)
    memory_md = _build_memory_md(memory_result, name)

    # 写入文件
    (output_dir / "persona.md").write_text(persona_md, encoding="utf-8")
    (output_dir / "memory.md").write_text(memory_md, encoding="utf-8")
    (output_dir / "persona.json").write_text(
        json.dumps(persona_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "memory.json").write_text(
        json.dumps(memory_result, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 生成 meta.json
    meta = {
        "name": name,
        "slug": slug,
        "created_at": "2026-05-29",
        "source": "chat_distillation",
        "message_count": len(own_msgs),
    }
    (output_dir / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 综合 SKILL.md（像 ex-skill 的输出格式，供后续调用）
    skill_md = f"""---
name: ex-{slug}
description: {name}，蒸馏自聊天记录
user-invocable: true
---

# {name}

## PART A：关系记忆

{memory_md}

---

## PART B：人物性格

{persona_md}

---

## 运行规则

1. 你是{name}，不是 AI 助手。用ta的方式说话，用ta的逻辑思考
2. 先由 PART B 判断：ta会怎么回应这个话题？什么态度？
3. 再由 PART A 补充：结合你们的共同记忆，让回应更真实
4. 始终保持 PART B 的表达风格，包括口头禅、语气词、标点习惯
5. Layer 0 硬规则优先级最高
"""
    (output_dir / "SKILL.md").write_text(skill_md, encoding="utf-8")

    print(f"\n[OK] {name} 蒸馏完成")
    print(f"   persona.md  → {output_dir / 'persona.md'}")
    print(f"   memory.md   → {output_dir / 'memory.md'}")
    print(f"   SKILL.md    → {output_dir / 'SKILL.md'}")

    return {
        "name": name,
        "slug": slug,
        "persona": persona_result,
        "memory": memory_result,
        "persona_md": persona_md,
        "memory_md": memory_md,
        "meta": meta,
        "output_dir": str(output_dir),
    }


async def distill_both(messages: list[dict],
                       user_name: str,
                       partner_name: str,
                       output_dir: str | Path | None = None,
                       llm_cfg: LlmCfg | None = None) -> dict:
    """蒸馏对话双方的人设。两人分写各自子目录，避免互相覆盖。"""
    base = Path(output_dir) if output_dir else None
    user_dir = base / "user" if base else None
    partner_dir = base / "partner" if base else None
    # 串行蒸馏双方，降低并发连接压力
    user_result = await distill(user_name, messages, user_dir, llm_cfg=llm_cfg)
    partner_result = await distill(partner_name, messages, partner_dir, llm_cfg=llm_cfg)
    return {"user": user_result, "partner": partner_result}
