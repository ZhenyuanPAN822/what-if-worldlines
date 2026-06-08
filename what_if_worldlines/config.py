# -*- coding: utf-8 -*-
"""配置管理"""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

# 加载 .env
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


# LLM 配置
LLM_PROVIDER = os.getenv("WIW_LLM_PROVIDER", "deepseek")  # deepseek / openai / anthropic
LLM_MODEL = os.getenv("WIW_LLM_MODEL", "deepseek-chat")
LLM_API_KEY = os.getenv("WIW_API_KEY", os.getenv("DEEPSEEK_API_KEY", ""))
LLM_BASE_URL = os.getenv("WIW_BASE_URL", "https://api.deepseek.com")

# OpenAI 兼容配置
# 优先用 .env 的 WIW_*/DEEPSEEK 配置，避免被系统环境残留的 OPENAI_API_KEY（如某个 OpenAI key）覆盖
OPENAI_API_KEY = LLM_API_KEY or os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = LLM_BASE_URL or os.getenv("OPENAI_BASE_URL", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# 项目路径
PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

# 世界线参数
NODE_COUNT_DEFAULT = 10         # 真实主干节点数 N（神圣时间线）
FORK_COUNT_DEFAULT = 5          # 选 K 个真实节点做分叉
SOFT_DEPTH_DEFAULT = 5          # 分叉软层数（递归 A/B 的软目标层数）
SOFT_FLOAT_DEFAULT = 3          # 软层数浮动额度（硬顶 = soft_depth + soft_float）
FIXED_DEPTH_DEFAULT = 5         # 固定层数模式的层数
BRANCH_CONCURRENCY = 2          # 分叉并发度（DeepSeek 易掉线，保守取小）
MODE_DEFAULT = "confidence"     # confidence(90%软层) | fixed(固定层)
# 终止阈值按判定器「实际刻度」校准（实测：好分支 settle 在 15-25，坏分支 70-80，
# 极少到 ≤10 或 ≥90）。设 90/10 几乎不触发→全跑到底；设 75/20 才能在判定器真实
# settle 处收尾，得到 succ/fail/cutoff 均衡 + 深浅不一的树。
CONFIDENCE_THRESHOLD = 75       # cca ≥ 75 → 告吹（fail）；对应「明显没戏」的实际刻度
SUCCESS_CCA_MAX = 20            # cca ≤ 20（明显走向一起）→ 判成功
SUCCESS_MIN_LAYER = 3           # 判成功至少要到第 3 层，给一点演化铺垫
