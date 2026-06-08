# -*- coding: utf-8 -*-
"""CLI 入口"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from .parser import parse, get_participants
from .distiller import distill_both


async def cmd_distill(input_csv: str, output_dir: str | None = None):
    """蒸馏聊天记录中双方的人设"""
    print(f"📂 解析聊天文件: {input_csv}")
    messages = parse(input_csv)
    participants = get_participants(messages)

    if len(participants) < 2:
        print(f"❌ 需要至少两个参与者，检测到: {participants}")
        sys.exit(1)

    print(f"👥 参与者: {', '.join(participants[:2])}")
    user_name = participants[0]
    partner_name = participants[1]

    result = await distill_both(
        messages,
        user_name=user_name,
        partner_name=partner_name,
        output_dir=output_dir,
    )

    print("\n[OK] 蒸馏完成!")
    print(f"   {user_name}: {result['user']['output_dir']}")
    print(f"   {partner_name}: {result['partner']['output_dir']}")
    return result


def main():
    if len(sys.argv) < 2:
        print("What-If Worldlines CLI")
        print()
        print("用法:")
        print("  wiw serve                    启动本地网页（推荐入口）")
        print("  wiw distill <聊天文件.csv>   仅蒸馏聊天双方人设（不启动网页）")
        print("  wiw parse <聊天文件.csv>     仅解析聊天记录（检查格式用）")
        sys.exit(0)

    cmd = sys.argv[1]

    if cmd == "serve":
        from .server import main as serve_main
        serve_main()
    elif cmd == "distill":
        if len(sys.argv) < 3:
            print("用法: wiw distill <聊天文件.csv>")
            sys.exit(1)
        asyncio.run(cmd_distill(sys.argv[2]))
    elif cmd == "parse":
        if len(sys.argv) < 3:
            print("用法: wiw parse <聊天文件.csv>")
            sys.exit(1)
        messages = parse(sys.argv[2])
        participants = get_participants(messages)
        print(f"总消息数: {len(messages)}")
        print(f"参与者: {participants}")
        for p in participants[:2]:
            count = len([m for m in messages if m["sender"] == p])
            print(f"  {p}: {count} 条")
    else:
        print(f"未知命令: {cmd}")
        sys.exit(1)


if __name__ == "__main__":
    main()
