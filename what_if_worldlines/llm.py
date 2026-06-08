# -*- coding: utf-8 -*-
"""Per-job LLM 配置工厂。

设计意图（参考 RCL pipeline.py 的 dispatch 模式，最小侵入）：
  - 所有调用点用 `LlmCfg` 替代直接读 config.py 的全局常量。
  - 没传配置时回退到 `.env`（兼容现有 CLI 行为）。
  - 仅支持 OpenAI-compat 格式（DeepSeek/OpenAI/Qwen/GLM/Moonshot 等都走这条路）。
  - Anthropic 留待后续扩展（需另一套 client 与 message 格式）。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from . import config as _cfg


@dataclass
class LlmCfg:
    api_format: str = "openai"        # 目前仅 "openai"（含 deepseek/qwen/glm 等 openai-compat）
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    timeout: float = 300.0
    max_retries: int = 2

    @classmethod
    def from_form(cls, *, api_format: str = "openai", api_key: str = "",
                  base_url: str = "", model: str = "", timeout: float = 300.0) -> "LlmCfg":
        """从 HTTP form 表单构造；空字段回退到 .env / config.py 默认值。"""
        return cls(
            api_format=api_format or "openai",
            api_key=api_key or _cfg.OPENAI_API_KEY,
            base_url=base_url or _cfg.OPENAI_BASE_URL,
            model=model or _cfg.LLM_MODEL,
            timeout=timeout,
        )

    def make_client(self) -> AsyncOpenAI:
        return AsyncOpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )

    def to_safe_dict(self) -> dict[str, Any]:
        """脱敏：不含 api_key，用于落盘 / 日志 / 前端回显。"""
        return {
            "api_format": self.api_format,
            "base_url": self.base_url,
            "model": self.model,
        }


def default_cfg() -> LlmCfg:
    """CLI / 兜底用：纯环境变量构造。"""
    return LlmCfg.from_form()
