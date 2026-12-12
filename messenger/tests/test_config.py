"""文件说明：配置的位置、模板、读取与校验。
时间：2026-11-23
"""
import os

import pytest

from mrouteagent_messenger import config
from mrouteagent_messenger.config import ConfigError, load, parse, write_template

GOOD = {
    "mrouteagent": {"url": "http://127.0.0.1:8730/", "token": "t"},
    "channels": [{"type": "dingtalk", "client_id": "ding1", "client_secret": "sec"}],
}


def test_default_path_follows_mrouteagent_home(monkeypatch, tmp_path):
    monkeypatch.setenv("MROUTEAGENT_HOME", str(tmp_path))
    assert config.default_config_path() == tmp_path / "messenger" / "config.toml"
    monkeypatch.delenv("MROUTEAGENT_HOME")
    assert config.default_config_path().parts[-3:] == (".mrouteagent", "messenger", "config.toml")


def test_template_is_written_once_private_and_asks_for_the_token(tmp_path):
    path = tmp_path / "messenger" / "config.toml"
    assert write_template(path) is True
    assert write_template(path) is False
    if os.name == "posix":
        assert path.stat().st_mode & 0o777 == 0o600
        assert config.loose_permissions(path) is False
        path.chmod(0o644)
        assert config.loose_permissions(path) is True
    with pytest.raises(ConfigError, match="token 没填"):
        load(path)
    text = path.read_text(encoding="utf-8").replace('token = ""', 'token = "abc"')
    text = text.replace('client_id = ""', 'client_id = "ding1"').replace('client_secret = ""', 'client_secret = "s"')
    path.write_text(text, encoding="utf-8")
    cfg = load(path)
    assert cfg.home == path.parent
    assert cfg.mrouteagent.token == "abc"
    (ch,) = cfg.channels
    assert (ch.source, ch.source_name, ch.block_users, ch.block_groups) == ("dingtalk", "钉钉", frozenset(), frozenset())


def test_defaults_and_trimming(tmp_path):
    cfg = parse({**GOOD, "channels": [{**GOOD["channels"][0], "block_users": [" 01 ", ""],
                                       "block_groups": ["cid=="]}]}, tmp_path / "c.toml")
    assert cfg.mrouteagent.url == "http://127.0.0.1:8730"
    (ch,) = cfg.channels
    assert ch.source == "dingtalk" and ch.block_users == frozenset({"01"}) and ch.block_groups == frozenset({"cid=="})


@pytest.mark.parametrize("data, message", [
    ({"channels": GOOD["channels"]}, "缺少 \\[mrouteagent\\]"),
    ({**GOOD, "mrouteagent": {"token": "t", "port": 1}}, "不认识的键：port"),
    ({**GOOD, "mrouteagent": {"url": "127.0.0.1:8730", "token": "t"}}, "http://"),
    ({**GOOD, "channels": []}, "至少要配置一个"),
    ({**GOOD, "channels": [{"type": "slack"}]}, "type 不支持"),
    ({**GOOD, "channels": [{**GOOD["channels"][0], "source": "DingTalk"}]}, "小写字母"),
    ({**GOOD, "channels": [{**GOOD["channels"][0], "block_user": ["1"]}]}, "不认识的键：block_user"),
    ({**GOOD, "channels": [{**GOOD["channels"][0], "block_users": "1"}]}, "字符串数组"),
    ({**GOOD, "channels": [{**GOOD["channels"][0], "client_secret": ""}]}, "client_secret"),
    ({**GOOD, "channels": [GOOD["channels"][0], GOOD["channels"][0]]}, "重复"),
])
def test_invalid_configs_are_rejected(tmp_path, data, message):
    with pytest.raises(ConfigError, match=message):
        parse(data, tmp_path / "c.toml")


def test_missing_and_broken_files(tmp_path):
    with pytest.raises(ConfigError, match="mrouteagent-messenger init"):
        load(tmp_path / "none.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("[mrouteagent\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="不是合法的 TOML"):
        load(bad)


WECOM_GOOD = {
    "mrouteagent": {"url": "http://127.0.0.1:8730", "token": "t"},
    "channels": [{"type": "wecom", "bot_id": "bot123", "secret": "sec456"}],
}


def test_wecom_config_defaults_and_mixed_channels(tmp_path):
    cfg = parse(WECOM_GOOD, tmp_path / "c.toml")
    (ch,) = cfg.channels
    assert isinstance(ch, config.WeComConfig)
    assert (ch.type, ch.source, ch.source_name, ch.bot_id, ch.secret, ch.ws_url) == (
        "wecom", "wecom", "企业微信", "bot123", "sec456", config.DEFAULT_WECOM_WS_URL,
    )
    assert ch.block_users == frozenset() and ch.block_groups == frozenset()

    mixed = parse({
        "mrouteagent": {"url": "http://127.0.0.1:8730", "token": "t"},
        "channels": [
            GOOD["channels"][0],
            {"type": "wecom", "source": "wecom-dev", "source_name": "企微研发",
             "bot_id": "b1", "secret": "s1", "ws_url": "wss://private.example.com/ws",
             "block_users": [" u1 "], "block_groups": [" g1 "]},
        ],
    }, tmp_path / "c.toml")
    assert len(mixed.channels) == 2
    assert isinstance(mixed.channels[0], config.DingTalkConfig)
    assert isinstance(mixed.channels[1], config.WeComConfig)
    assert mixed.channels[1].ws_url == "wss://private.example.com/ws"
    assert mixed.channels[1].block_users == frozenset({"u1"})
    assert mixed.channels[1].block_groups == frozenset({"g1"})


@pytest.mark.parametrize("data, message", [
    ({**WECOM_GOOD, "channels": [{"type": "wecom", "bot_id": "", "secret": "s"}]}, "bot_id"),
    ({**WECOM_GOOD, "channels": [{"type": "wecom", "bot_id": "b", "secret": ""}]}, "secret"),
    ({**WECOM_GOOD, "channels": [{"type": "wecom", "bot_id": "b", "secret": "s", "ws_url": "https://x"}]}, "wss://"),
    ({**WECOM_GOOD, "channels": [{"type": "wecom", "bot_id": "b", "secret": "s", "client_id": "x"}]}, "不认识的键：client_id"),
    ({**WECOM_GOOD, "channels": [
        {**GOOD["channels"][0], "source": "shared"},
        {"type": "wecom", "source": "shared", "bot_id": "b", "secret": "s"},
    ]}, "重复"),
])
def test_invalid_wecom_configs_are_rejected(tmp_path, data, message):
    with pytest.raises(ConfigError, match=message):
        parse(data, tmp_path / "c.toml")


def test_wecom_template(tmp_path):
    path = tmp_path / "wecom.toml"
    assert write_template(path, channel_type="wecom") is True
    text = path.read_text(encoding="utf-8")
    text = text.replace('token = ""', 'token = "tok"').replace('bot_id = ""', 'bot_id = "b1"').replace('secret = ""', 'secret = "s1"')
    path.write_text(text, encoding="utf-8")
    cfg = load(path)
    (ch,) = cfg.channels
    assert isinstance(ch, config.WeComConfig) and ch.source == "wecom" and ch.bot_id == "b1"
    with pytest.raises(ConfigError, match="不支持的模板类型"):
        config.render_template("slack")
