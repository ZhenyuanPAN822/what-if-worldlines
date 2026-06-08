#!/usr/bin/env python3
"""一键启动：检查依赖 → 启动后端 → 自动打开浏览器。

直接：

    python start.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

try: sys.stdout.reconfigure(encoding="utf-8")
except Exception: pass

ROOT = Path(__file__).resolve().parent

REQUIRED = {
    "fastapi":     "fastapi",
    "uvicorn":     "uvicorn",
    "openai":      "openai>=1.30",
    "httpx":       "httpx",
    "pandas":      "pandas",
    "dotenv":      "python-dotenv",
    "dateutil":    "python-dateutil",
    "multipart":   "python-multipart",   # FastAPI 文件上传依赖
}


def check_python():
    if sys.version_info < (3, 10):
        print("[X] 需要 Python 3.10+，你当前是", sys.version.split()[0])
        sys.exit(1)
    print(f"[OK] Python {sys.version.split()[0]}")


def pip_install(pkgs):
    print(f"  正在安装：{' '.join(pkgs)} …")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--quiet", *pkgs]
    )


def check_required():
    missing = []
    for mod, pkg in REQUIRED.items():
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print(f"[!] 缺少必需依赖：{', '.join(missing)}")
        ans = input("  现在自动安装？[Y/n] ").strip().lower()
        if ans in ("", "y", "yes"):
            pip_install(missing)
        else:
            print("已取消。可手动跑：pip install -r requirements.txt")
            sys.exit(1)
    print("[OK] 必需依赖齐全")


def open_browser(url, delay=1.8):
    def _open():
        time.sleep(delay)
        webbrowser.open(url)
    import threading
    threading.Thread(target=_open, daemon=True).start()


def main():
    print("─" * 60)
    print("  金枝 · The Golden Bough — What-If Worldlines · 一键启动")
    print("─" * 60)
    check_python()
    check_required()

    host = "127.0.0.1"
    port = int(os.environ.get("WIW_PORT", "7001"))
    url  = f"http://{host}:{port}"

    print()
    print(f"启动本地网页：{url}")
    print("（浏览器会在 2 秒后自动打开；如果没打开，手动复制上面的链接到浏览器）")
    print("按 Ctrl+C 停止。")
    print("─" * 60)

    open_browser(url)
    sys.path.insert(0, str(ROOT))
    import uvicorn
    from what_if_worldlines.server import app
    try:
        uvicorn.run(app, host=host, port=port, log_level="warning")
    except KeyboardInterrupt:
        print("\n已停止。")


if __name__ == "__main__":
    main()
