"""文件说明：消息服务的配置：文件位置、读取与校验、模板生成（ADR 0070「配置与文件」）。

配置放在 mrouteagent 数据目录下的 `messenger/` 子目录里（数据目录取 `MROUTEAGENT_HOME`，没设就是 `~/.mrouteagent`，
和 mrouteagent 服务的判断一致），事件编号和日志也放在配置文件所在的目录。配置里有令牌和通道凭据，
文件只该让本人读；本模块只校验、不打印这些值。
时间：2026-11-23
"""
from __future__ import annotations

import os
import re
import stat
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Union

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - 只在 3.10 上走
    import tomli as tomllib

DEFAULT_MROUTEAGENT_URL = "http://127.0.0.1:8730"
DEFAULT_WECOM_WS_URL = "wss://openws.work.weixin.qq.com"
# 和 mrouteagent 接入接口对来源的要求一致（ADR 0057）：小写字母、数字、`_`、`-`，最长 32 个字符
SOURCE_RE = re.compile(r"^[a-z0-9_-]{1,32}$")
_DINGTALK_KEYS = frozenset({"type", "source", "source_name", "client_id", "client_secret",
                            "block_users", "block_groups"})
_WECOM_KEYS = frozenset({"type", "source", "source_name", "bot_id", "secret", "ws_url",
                         "block_users", "block_groups"})
_MROUTEAGENT_KEYS = frozenset({"url", "token"})


class ConfigError(Exception):
    """配置文件缺失、格式不对或字段不合法；消息是给人看的一句话，不含任何凭据。"""


@dataclass(frozen=True)
class MRouteAgentConfig:
    """mrouteagent 服务的位置和凭据。"""

    url: str    # 服务地址，如 http://127.0.0.1:8730，不带末尾斜杠
    token: str  # 访问令牌，必须在 mrouteagent 面板里勾了「外部 API 接入」


@dataclass(frozen=True)
class DingTalkConfig:
    """一个钉钉通道：一个钉钉企业内部应用的机器人，对应 mrouteagent 里的一个来源。"""

    source: str                     # 在 mrouteagent 里的来源名，默认 dingtalk
    source_name: str                # 来源显示名，模型看到的「[钉钉·群名] 张三：」里的「钉钉」
    client_id: str                  # 应用的 AppKey，也是机器人编码 robotCode
    client_secret: str              # 应用的 AppSecret
    block_users: frozenset[str]     # 黑名单：发送人 staffId，命中的消息丢弃；默认空，即谁都放行
    block_groups: frozenset[str]    # 黑名单：群的 conversationId，命中的群消息丢弃；默认空

    type = "dingtalk"


@dataclass(frozen=True)
class WeComConfig:
    source: str
    source_name: str
    bot_id: str
    secret: str
    ws_url: str
    block_users: frozenset[str]
    block_groups: frozenset[str]

    type = "wecom"


ChannelConfig = Union[DingTalkConfig, WeComConfig]


@dataclass(frozen=True)
class Config:
    """读好的整份配置。"""

    path: Path                              # 配置文件本身
    mrouteagent: MRouteAgentConfig
    channels: tuple[ChannelConfig, ...]     # 至少一个，来源互不相同

    @property
    def home(self) -> Path:
        """事件编号、日志所在的目录：配置文件所在的目录。"""
        return self.path.parent


def data_dir() -> Path:
    """mrouteagent 的数据目录：`MROUTEAGENT_HOME`，没设就是 `~/.mrouteagent`（与 mrouteagent 服务相同）。"""
    override = os.environ.get("MROUTEAGENT_HOME")
    return Path(override) if override else Path.home() / ".mrouteagent"


def default_config_path() -> Path:
    """默认配置文件：`<数据目录>/messenger/config.toml`。"""
    return data_dir() / "messenger" / "config.toml"


def load(path: Path) -> Config:
    """读取并校验配置文件；任何问题都抛 ConfigError。"""
    path = Path(path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        raise ConfigError(f"找不到配置文件 {path}，先运行 `mrouteagent-messenger init` 生成模板") from None
    except OSError as e:
        raise ConfigError(f"读不了配置文件 {path}：{e.strerror or e}") from None
    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, tomllib.TOMLDecodeError) as e:
        raise ConfigError(f"配置文件 {path} 不是合法的 TOML：{e}") from None
    return parse(data, path)


def parse(data: dict, path: Path) -> Config:
    """把 TOML 解析出的字典校验成 Config。"""
    nl = data.get("mrouteagent")
    if not isinstance(nl, dict):
        raise ConfigError("缺少 [mrouteagent] 段")
    _unknown_keys(nl, _MROUTEAGENT_KEYS, "[mrouteagent]")
    url = _string(nl, "url", "[mrouteagent]", default=DEFAULT_MROUTEAGENT_URL).rstrip("/")
    if not url.startswith(("http://", "https://")):
        raise ConfigError("[mrouteagent] url 要以 http:// 或 https:// 开头")
    token = _string(nl, "token", "[mrouteagent]")
    if not token:
        raise ConfigError("[mrouteagent] token 没填：在 mrouteagent 面板新建一个访问令牌并勾上「外部 API 接入」")

    items = data.get("channels")
    if not isinstance(items, list) or not items:
        raise ConfigError("至少要配置一个 [[channels]]")
    channels: list[ChannelConfig] = []
    seen: set[str] = set()
    for i, item in enumerate(items, start=1):
        where = f"第 {i} 个 [[channels]]"
        if not isinstance(item, dict):
            raise ConfigError(f"{where} 不是表")
        kind = _string(item, "type", where)
        parser = _CHANNEL_PARSERS.get(kind)
        if parser is None:
            raise ConfigError(f"{where} 的 type 不支持：{kind!r}（目前支持 {', '.join(CHANNEL_TYPES)}）")
        channel = parser(item, where)
        if channel.source in seen:
            raise ConfigError(f"{where} 的 source {channel.source!r} 和前面的重复：每个通道要用不同的来源")
        seen.add(channel.source)
        channels.append(channel)
    return Config(path=path, mrouteagent=MRouteAgentConfig(url=url, token=token), channels=tuple(channels))


def _source(item: dict, where: str, default: str) -> str:
    source = _string(item, "source", where, default=default)
    if not SOURCE_RE.match(source):
        raise ConfigError(f"{where} 的 source 只能用小写字母、数字、_、-，最长 32 个字符：{source!r}")
    return source


def _dingtalk(item: dict, where: str) -> DingTalkConfig:
    """校验一个钉钉通道。拼错的键名直接报错，免得黑名单这类配置悄悄不生效。"""
    _unknown_keys(item, _DINGTALK_KEYS, where)
    source = _source(item, where, default="dingtalk")
    client_id = _string(item, "client_id", where)
    client_secret = _string(item, "client_secret", where)
    if not client_id or not client_secret:
        raise ConfigError(f"{where} 的 client_id（AppKey）和 client_secret（AppSecret）都要填")
    return DingTalkConfig(
        source=source,
        source_name=_string(item, "source_name", where, default="钉钉") or source,
        client_id=client_id,
        client_secret=client_secret,
        block_users=_id_list(item, "block_users", where),
        block_groups=_id_list(item, "block_groups", where),
    )


def _wecom(item: dict, where: str) -> WeComConfig:
    _unknown_keys(item, _WECOM_KEYS, where)
    source = _source(item, where, default="wecom")
    bot_id = _string(item, "bot_id", where)
    secret = _string(item, "secret", where)
    if not bot_id or not secret:
        raise ConfigError(f"{where} 的 bot_id 和 secret 都要填")
    ws_url = _string(item, "ws_url", where, default=DEFAULT_WECOM_WS_URL)
    if not ws_url.startswith(("ws://", "wss://")):
        raise ConfigError(f"{where} 的 ws_url 要以 wss:// 或 ws:// 开头")
    return WeComConfig(
        source=source,
        source_name=_string(item, "source_name", where, default="企业微信") or source,
        bot_id=bot_id,
        secret=secret,
        ws_url=ws_url,
        block_users=_id_list(item, "block_users", where),
        block_groups=_id_list(item, "block_groups", where),
    )


_CHANNEL_PARSERS: dict[str, Callable[[dict, str], ChannelConfig]] = {
    "dingtalk": _dingtalk,
    "wecom": _wecom,
}
CHANNEL_TYPES: tuple[str, ...] = tuple(_CHANNEL_PARSERS)


def _string(table: dict, key: str, where: str, default: str = "") -> str:
    value = table.get(key, default)
    if not isinstance(value, str):
        raise ConfigError(f"{where} 的 {key} 要是字符串")
    return value.strip()


def _id_list(table: dict, key: str, where: str) -> frozenset[str]:
    value = table.get(key, [])
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"{where} 的 {key} 要是字符串数组，如 [\"0123456789\"]")
    return frozenset(v.strip() for v in value if v.strip())


def _unknown_keys(table: dict, known: frozenset[str], where: str) -> None:
    extra = sorted(set(table) - known)
    if extra:
        raise ConfigError(f"{where} 里有不认识的键：{', '.join(extra)}")


def loose_permissions(path: Path) -> bool:
    """POSIX 上配置文件能被同组或其他人读写时返回 True（启动时据此警告）；Windows 不判断。"""
    if os.name != "posix":
        return False
    try:
        mode = path.stat().st_mode
    except OSError:
        return False
    return bool(mode & (stat.S_IRWXG | stat.S_IRWXO))


_TEMPLATE_HEADER = """\
# mrouteagent-messenger 的配置（ADR 0070）。文件里有令牌和通道凭据，只给本人读（权限 600）。

[mrouteagent]
# mrouteagent 服务地址
url = "http://127.0.0.1:8730"
# 访问令牌：mrouteagent 面板「设置 → 系统 → 访问令牌」新建一个，并勾上「外部 API 接入」；
# 还要在「设置 → 接入设置」里打开「启用接入」。
token = ""

# 一个 [[channels]] 是一个通道，目前支持 dingtalk、wecom。可以配多个，source 不能重复。
"""

_DINGTALK_SECTION = """\
[[channels]]
type = "dingtalk"
# 在 mrouteagent 里的来源名：会话标识的前缀、接入工作目录的一层。和别的接入程序接同一个 mrouteagent 时，
# 不要用同一个来源。
source = "dingtalk"
# 来源显示名：模型看到的「[钉钉·群名] 张三：」
source_name = "钉钉"
# 钉钉企业内部应用的 AppKey（也是机器人编码）和 AppSecret，机器人的消息接收模式要选 Stream
client_id = ""
client_secret = ""
# 黑名单：发送人的 staffId、群的 conversationId。不在黑名单上的都放行，
# 能找到这个机器人的范围由钉钉应用的「可见范围」决定。
block_users = []
block_groups = []
"""

_WECOM_SECTION = """\
[[channels]]
type = "wecom"
# 在 mrouteagent 里的来源名，默认 wecom
source = "wecom"
# 来源显示名：模型看到的「[企业微信·群名] userid：」
source_name = "企业微信"
# 企业微信后台创建的「智能机器人」BotID 和 Secret，接收消息方式选「长连接模式」
bot_id = ""
secret = ""
# 私有部署企业可按管理端提示覆写 ws_url；公有云默认 wss://openws.work.weixin.qq.com
# ws_url = "wss://openws.work.weixin.qq.com"
# 黑名单：发送人的 userid、群聊的 chatid。不在黑名单上的都放行，
# 能找到这个机器人的范围由企业微信智能机器人的「可见范围」决定。
block_users = []
block_groups = []
"""

_WECOM_COMMENTED = "\n".join("# " + line if line else "#" for line in _WECOM_SECTION.splitlines()) + "\n"

TEMPLATE = _TEMPLATE_HEADER + _DINGTALK_SECTION + "\n# 企业微信智能机器人（长连接模式）示例：取消下方注释即可同时启用\n" + _WECOM_COMMENTED


def render_template(channel_type: str = "dingtalk") -> str:
    if channel_type == "dingtalk":
        return TEMPLATE
    if channel_type == "wecom":
        return _TEMPLATE_HEADER + _WECOM_SECTION
    raise ConfigError(f"不支持的模板类型：{channel_type!r}（支持 {', '.join(CHANNEL_TYPES)}）")


def write_template(path: Path, *, channel_type: str = "dingtalk") -> bool:
    """在 path 写一份配置模板（权限 600）；文件已存在时不动它，返回 False。"""
    content = render_template(channel_type)
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
        f.write(content)
    return True
