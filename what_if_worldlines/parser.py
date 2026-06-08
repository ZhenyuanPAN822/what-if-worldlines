# -*- coding: utf-8 -*-
"""消息解析模块 — 复用 rcl 的微信 CSV 解析逻辑。

支持的输入格式：
  - PyWxDump CSV（微信导出，含 localId/TalkerId/StrContent 等字段）
  - 通用 timestamp,sender,message CSV
  - JSON 数组 [{timestamp, sender, message}]
  - TXT 行格式：YYYY-MM-DD HH:MM[:SS] sender: message
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

TXT_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}(?::\d{2})?)\s+(\S+?):\s+(.*)$"
)


def _parse_datetime(ts: str) -> str:
    """标准化时间戳为 ISO 8601 格式"""
    ts = ts.strip()
    # 已有 'T' -> 直接返回
    if "T" in ts:
        if ts.endswith("Z"):
            ts = ts[:-1]
        return ts
    # 微信 StrTime / CreateTime 格式
    for fmt in [
        "%Y-%m-%d %H:%M:%S",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y/%m/%d %H:%M",
    ]:
        try:
            return datetime.strptime(ts, fmt).isoformat()
        except ValueError:
            continue
    # Unix timestamp（秒）
    try:
        ts_int = int(ts)
        if ts_int > 1e12:
            ts_int //= 1000
        return datetime.utcfromtimestamp(ts_int).isoformat()
    except (ValueError, OSError):
        pass
    return ts


def parse_csv(filepath: Path) -> list[dict]:
    """解析 CSV 文件为消息列表"""
    messages = []
    with open(filepath, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 检测 PyWxDump 格式
            sender = _detect_sender(row)
            msg_text = _detect_message(row)
            ts = _detect_timestamp(row)

            if not msg_text or not sender:
                continue

            messages.append({
                "sender": sender.strip(),
                "message": msg_text.strip(),
                "timestamp": _parse_datetime(ts),
                "raw": row,
            })
    return messages


def _detect_sender(row: dict) -> str:
    """从 CSV 行中识别发送者"""
    # PyWxDump 格式：IsSender 字段 + Remark 列 = 发送者名称
    is_sender = row.get("IsSender", "").strip()
    if is_sender in ("0", "1"):
        # Remark 列包含发送者名称（无论是自己还是对方）
        remark = row.get("Remark", "").strip()
        if remark:
            return remark
        # fallback: NickName
        nick = row.get("NickName", "").strip()
        if nick:
            return nick
        # fallback: Sender (wxid)
        return row.get("Sender", "").strip()

    # 通用格式
    for key in ("sender", "Sender", "from", "user", "talker", "name"):
        if key in row and row[key].strip():
            return row[key].strip()

    return ""


def _detect_message(row: dict) -> str:
    """从 CSV 行中识别消息文本"""
    text = row.get("StrContent", row.get("message", row.get("text", row.get("content", ""))))
    if not text:
        return ""

    # 过滤 XML 消息（图片/表情包/文件等元信息）
    text = text.strip()
    if text.startswith("<") and (
        "<msg>" in text or "<img " in text or "<emoji " in text
    ):
        # 尝试提取 emoji 描述或替代文本
        emoji_match = re.search(r'attachedtext=""([^"]*)""', text)
        if emoji_match:
            return emoji_match.group(1)
        # 文件消息
        if "appmsg" in text or "cdnattachurl" in text:
            title_match = re.search(r"<title>([^<]+)</title>", text)
            if title_match:
                return f"[文件] {title_match.group(1)}"
            return "[文件]"
        # 图片 / 表情包 → 跳过
        return ""

    return text


def _detect_timestamp(row: dict) -> str:
    """从 CSV 行中识别时间戳"""
    for key in ("StrTime", "CreateTime", "timestamp", "ts", "time", "date"):
        if key in row and row[key].strip():
            return row[key].strip()
    return ""


def parse_json(filepath: Path) -> list[dict]:
    """解析 JSON/JSONL 文件"""
    messages = []
    with open(filepath, encoding="utf-8") as f:
        content = f.read().strip()

    # JSONL
    if content.startswith("{"):
        for line in content.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                msg = _normalize_json_msg(obj)
                if msg:
                    messages.append(msg)
            except json.JSONDecodeError:
                continue
    else:
        # JSON 数组 / 包壳对象
        data = json.loads(content)
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            # 尝试常见的包装 key
            for key in ("messages", "data", "chat", "items", "records"):
                if key in data and isinstance(data[key], list):
                    items = data[key]
                    break
            else:
                items = []
        else:
            items = []
        for obj in items:
            msg = _normalize_json_msg(obj)
            if msg:
                messages.append(msg)

    return messages


def _normalize_json_msg(obj: dict) -> Optional[dict]:
    sender = obj.get("sender") or obj.get("from") or obj.get("user") or obj.get("talker") or ""
    if isinstance(sender, dict):
        sender = sender.get("name", str(sender))
    msg = obj.get("message") or obj.get("text") or obj.get("content") or obj.get("StrContent") or ""
    ts = obj.get("timestamp") or obj.get("ts") or obj.get("time") or obj.get("StrTime") or obj.get("CreateTime") or ""

    if not msg or not sender:
        return None

    return {
        "sender": str(sender).strip(),
        "message": str(msg).strip(),
        "timestamp": _parse_datetime(str(ts)),
        "raw": obj,
    }


def parse_txt(filepath: Path) -> list[dict]:
    """解析 TXT 格式"""
    messages = []
    with open(filepath, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = TXT_RE.match(line)
            if m:
                messages.append({
                    "sender": m.group(2).strip(),
                    "message": m.group(3).strip(),
                    "timestamp": _parse_datetime(m.group(1)),
                    "raw": {"line": line},
                })
    return messages


def parse(filepath: str | Path) -> list[dict]:
    """自动检测格式并解析聊天文件

    Returns:
        消息列表，每条消息: {sender, message, timestamp, raw}
    """
    filepath = Path(filepath)
    ext = filepath.suffix.lower()

    if ext == ".csv":
        messages = parse_csv(filepath)
    elif ext == ".json" or ext == ".jsonl":
        messages = parse_json(filepath)
    elif ext == ".txt":
        messages = parse_txt(filepath)
    else:
        raise ValueError(f"不支持的文件格式: {ext}")

    # 按时间排序
    messages.sort(key=lambda m: m["timestamp"])
    # 添加索引
    for i, m in enumerate(messages):
        m["i"] = i

    return messages


def get_participants(messages: list[dict]) -> list[str]:
    """获取聊天参与者列表"""
    seen = {}
    for m in messages:
        sender = m["sender"]
        if sender not in seen:
            seen[sender] = 0
        seen[sender] += 1
    # 按消息数降序
    return [k for k, _ in sorted(seen.items(), key=lambda x: -x[1])]


def filter_by_sender(messages: list[dict], sender: str) -> list[dict]:
    """筛选特定人的所有消息"""
    return [m for m in messages if m["sender"] == sender]
