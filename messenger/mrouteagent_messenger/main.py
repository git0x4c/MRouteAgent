"""文件说明：命令行入口 `mrouteagent-messenger`：run（默认，前台运行）、init（生成配置模板）、check（自检）。
时间：2026-11-23
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import logging.handlers
import signal
import sys
from pathlib import Path

from . import __version__
from .config import (CHANNEL_TYPES, ConfigError, default_config_path, load, loose_permissions, write_template)
from .runner import check, serve

log = logging.getLogger("mrouteagent_messenger")

LOG_MAX_BYTES = 5 * 1024 * 1024
LOG_BACKUPS = 5


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mrouteagent-messenger",
        description="把通讯软件（钉钉、企业微信等）的对话经接入接口接进 mrouteagent（ADR 0070）。")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", type=Path, default=None,
                        help="配置文件（默认 <MROUTEAGENT_HOME 或 ~/.mrouteagent>/messenger/config.toml）")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("run", help="前台运行（默认），Ctrl+C 停止")
    init_p = sub.add_parser("init", help="生成配置模板（已存在时不覆盖）")
    init_p.add_argument("--channel", choices=CHANNEL_TYPES, default="dingtalk",
                        help="生成哪种通道的配置模板（默认 dingtalk，模板内附带其它通道注释示例）")
    sub.add_parser("check", help="检查配置、mrouteagent 令牌和各通道凭据")
    return parser


def main(argv: list[str] | None = None) -> None:
    """解析命令行并执行；出错时以非 0 退出码结束。"""
    args = _parser().parse_args(argv)
    path = args.config or default_config_path()
    command = args.command or "run"
    if command == "init":
        sys.exit(_init(path, channel_type=args.channel))
    try:
        config = load(path)
    except ConfigError as e:
        print(f"配置有误：{e}", file=sys.stderr)
        sys.exit(2)
    if command == "check":
        sys.exit(_check(config))
    _setup_logging(config.home / "logs" / "messenger.log")
    if loose_permissions(config.path):
        log.warning("配置文件 %s 里有令牌和通道凭据，但同组或其他人也能读写，建议 chmod 600", config.path)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _raise_interrupt)
    log.info("mrouteagent-messenger %s 启动，配置 %s", __version__, config.path)
    try:
        asyncio.run(serve(config))
    except KeyboardInterrupt:
        log.info("收到停止信号，退出")
    except Exception:
        log.exception("意外退出")
        sys.exit(1)


def _init(path: Path, *, channel_type: str = "dingtalk") -> int:
    if write_template(path, channel_type=channel_type):
        hint = ("bot_id、secret" if channel_type == "wecom" else "client_id、client_secret")
        print(f"已生成配置模板 {path}（权限 600）。填好 [mrouteagent] 的 token 和通道的 {hint} 后运行"
              f" `mrouteagent-messenger check` 自检。")
        return 0
    print(f"{path} 已存在，没有改动。")
    return 0


def _check(config) -> int:
    print(f"配置 {config.path}：格式正确，{len(config.channels)} 个通道")
    if loose_permissions(config.path):
        print("⚠️ 配置文件同组或其他人也能读写，建议 chmod 600")
    lines = asyncio.run(check(config))
    for line in lines:
        print(line)
    return 0 if all(line.startswith("✅") for line in lines) else 1


def _raise_interrupt(signum, frame) -> None:  # noqa: ARG001
    """SIGTERM 按 Ctrl+C 处理，走同一条退出路径。"""
    raise KeyboardInterrupt


def _setup_logging(path: Path) -> None:
    """日志同时写终端和按大小滚动的文件。httpx 的 INFO 日志会带完整请求地址（sessionWebhook 就是凭据），压到 WARNING。"""
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    console = logging.StreamHandler(sys.stderr)
    console.setFormatter(fmt)
    root.addHandler(console)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(path, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUPS,
                                                            encoding="utf-8")
        file_handler.setFormatter(fmt)
        root.addHandler(file_handler)
    except OSError as e:
        log.warning("日志文件 %s 打不开，只输出到终端：%s", path, e)
    for name in ("httpx", "httpcore", "websockets"):
        logging.getLogger(name).setLevel(logging.WARNING)
