# mrouteagent-messenger

消息服务：把通讯软件里的对话经「接入」（[ADR 0057](../docs/adr/0057-接入-外部系统凭访问令牌接入会话.md)）接进 mrouteagent。在钉钉或企业微信里 @机器人 或单聊发文字，就是在和 mrouteagent 对话；mrouteagent 跑完一轮，结果发回原来的群或单聊，定时任务与值守通知也推回来。目前已支持**钉钉（Stream 模式）**和**企业微信智能机器人（WebSocket 长连接模式）**，均为主动出站长连接，不需要公网域名或中转服务。设计与取舍见 [ADR 0070](../docs/adr/0070-messenger消息服务与钉钉直连通道.md) 与 [ADR 0117](../docs/adr/0117-messenger多通道扩展与企业微信智能机器人通道.md)。

Messenger for mrouteagent: brings chat apps (DingTalk Stream and WeCom AI Bot WebSocket) into mrouteagent through its integration API without exposing any inbound HTTP port.

```mermaid
sequenceDiagram
    participant IM as 钉钉 / 企业微信
    participant M as mrouteagent-messenger
    participant N as mrouteagent
    M->>N: 订阅事件流（带最后处理的事件编号）
    M->>IM: 主动建立长连接（Stream / WebSocket）
    IM->>M: 群里 @机器人 / 单聊
    M->>N: POST /api/integrations/messages
    N-->>M: turn_started / progress / turn_finished / notice
    M->>IM: 回复与进度反馈（流式 / Webhook / 主动推送）
```

## 用法

| 在聊天软件里 | 效果 |
| --- | --- |
| 直接发文字 | 送进这段对话的 mrouteagent 会话；群里全群共用一个会话，单聊每人一个 |
| 引用一条消息再发 | 被引用的那条文字拼在前面一起送过去 |
| `/new` | 开新会话，之前的会话留在 mrouteagent 的「接入」页里 |
| `/stop` | 中断正在跑的这一轮，排队的消息一并取消 |
| `/status` | 会话、目录、模型、上下文占用、运行和排队情况 |
| `/compact [要保留什么]` | 把历史压缩成摘要 |
| `/help` | 帮助 |

- **仅收发文字**：图片、文件、语音等回复「暂不支持图片和文件，请发文字」。
- **过程反馈**：
  - 钉钉：原消息贴文字表情（🤔思考中 → ⏳N步·M工具 → 🥳完成 / ⚠️失败 / ⏹已中断 / ⚠️超限），群里首段 @ 提问的人。
  - 企业微信智能机器人：利用原生 `stream` 消息原地更新进度占位（🤔 思考中… → ⏳ 思考中…（第 N 步 · M 次工具）→ 最终回复），超时、跨重连/重启或定时任务/值守通知自动走 `aibot_send_msg` 主动推送。
- **长回复拆分**：钉钉按 6000 字符拆段、企业微信按 20480 UTF-8 字节拆段，均最多拆 3 条，超出截断并提示到面板查看完整内容。
- **没有审批与白名单**：mrouteagent 的工具不受限制。**谁能和机器人说话由钉钉应用 / 企业微信智能机器人的「可见范围」决定**，配置里只提供 `block_users` / `block_groups` 黑名单。

## 一、创建机器人

每个 messenger 独占自己的机器人。同一个机器人只能被一个程序维持长连接：不要拿别的程序正在连的那个。

### A. 钉钉机器人（`type = "dingtalk"`）

1. [钉钉开放平台](https://open-dev.dingtalk.com/) → 应用开发 → 企业内部应用 → **创建应用**。
2. 应用能力 → **添加机器人**，消息接收模式选 **Stream 模式**，发布机器人。
3. 权限管理 → 开通 `qyapi_robot_sendmsg`（企业内机器人发送消息权限）：sessionWebhook 过期后改走 OpenAPI、贴表情都要它。
4. 凭证与基础信息 → 记下 **Client ID（AppKey）** 和 **Client Secret（AppSecret）**。
5. 版本管理与发布 → **发布应用**，**可见范围只设给要用它的人**。

### B. 企业微信智能机器人（`type = "wecom"`）

1. 在企业微信管理后台或客户端创建 **智能机器人**，接入方式选择 **API 模式 → 长连接模式（WebSocket）**。
2. 记下机器人的 **BotID**（`bot_id`）和 **Secret**（`secret`）；公有云默认连接 `wss://openws.work.weixin.qq.com`，私有部署企业按管理端提示配置 `ws_url`。
3. 设置好机器人的 **可见范围**，仅向需要使用的成员开放。

## 二、mrouteagent 一侧

- 「设置 → 接入设置」打开「启用接入」，刷新页面后顶部出现「接入」页。
- 「设置 → 系统 → 访问令牌」新建一个令牌并勾上「外部 API 接入」，给 messenger 用。

## 三、安装与配置

```bash
pip install -e ./messenger                        # 在 mrouteagent 仓库根目录
mrouteagent-messenger init                        # 生成默认配置模板（含钉钉与企微注释示例）
mrouteagent-messenger init --channel wecom        # 直接生成企业微信配置模板
```

配置默认位于 `<MROUTEAGENT_HOME 或 ~/.mrouteagent>/messenger/config.toml`（Windows 为 `%USERPROFILE%\.mrouteagent\messenger\config.toml`），`--config` 可指定其它路径。同一进程可在 `config.toml` 里配置多个 `[[channels]]`（如同时跑钉钉 + 企业微信），只要每个通道的 `source` 互不重复：

| 键 | 适用 | 说明 |
| --- | --- | --- |
| `[mrouteagent] url` | 通用 | mrouteagent 地址，默认 `http://127.0.0.1:8730` |
| `[mrouteagent] token` | 通用 | 勾了「外部 API 接入」的访问令牌 |
| `[[channels]] type` | 通用 | 通道类型：`dingtalk` 或 `wecom` |
| `source` / `source_name` | 通用 | 在 mrouteagent 里的来源名和显示名（默认 `dingtalk`/`钉钉`、`wecom`/`企业微信`） |
| `block_users` / `block_groups` | 通用 | 黑名单：钉钉填 `staffId` / `conversationId`，企微填 `userid` / `chatid` |
| `client_id` / `client_secret` | `dingtalk` | 钉钉应用的 AppKey 和 AppSecret |
| `bot_id` / `secret` | `wecom` | 企业微信智能机器人的 BotID 和 Secret |
| `ws_url` | `wecom` | 可选，默认 `wss://openws.work.weixin.qq.com`（私有部署可覆写） |

文件里有令牌和凭据：只给本人读（`init` 生成的是 600，POSIX 上权限放宽时启动会警告）。同一目录下还会保存各来源的 `last_event_id.<来源>`、`progress_sent.<来源>.json` 和 `logs/messenger.log`。

```bash
mrouteagent-messenger check             # 查配置、mrouteagent 令牌与各通道凭据
mrouteagent-messenger                   # 前台运行，Ctrl+C 停止
```

> **提示（企业微信 `check`）**：企业微信智能机器人没有独立的 HTTP 鉴权接口，`check` 会建立一次短时 WebSocket 连接完成 `aibot_subscribe` 认证后立即断开。**请勿在已有同 `bot_id` 实例在线运行时执行 `check`**，否则企微服务端会向在线实例下发 `disconnected_event` 将其踢下线。

先起 mrouteagent，再起 messenger。日志里出现「钉钉 Stream 已连上」/「企业微信长连接已认证」和「mrouteagent 事件流已连上」就可以开始对话了。

## 排错

| 现象 | 看哪里 | 常见原因 |
| --- | --- | --- |
| `check` 报 mrouteagent 没有打开「接入」 | — | 「启用接入」没开（接口回 404） |
| `check` 报拒绝了接入请求 | — | 令牌不对，或没勾「外部 API 接入」（401/403） |
| `check` 报钉钉 / 企微凭据不可用 | — | AppKey/AppSecret 或 BotID/Secret 填错、应用未发布、网络不通 |
| 企微日志报 `disconnected_event` 后退出 | `messenger.log` | 同一个 `bot_id` 被另一个进程或 `check` 建立了新连接；停掉多余实例后重启即可 |
| 钉钉里发了消息，日志里没有「收到」 | 日志里有没有「钉钉 Stream 已连上」 | 机器人不是 Stream 模式；同一个机器人还被别的程序连着，消息被分给了对方 |
| 企微群里发了消息没有触发 | 日志里有没有「企业微信长连接已认证」 | 机器人未选长连接模式、未 @ 机器人，或 `block_users`/`block_groups` 命中 |
| 日志里「丢弃消息」 | 原因写在同一行 | 黑名单、外部联系人（钉钉）、平台重推 |
| 企微提示流式回复失败后改走主动发送 | `messenger.log` | 轮次超过 5 分钟流超时窗口、中途发生重连或进程重启；属于正常降级机制 |
| 回复重复发了一次 | — | 处理完、编号还没落盘就重启了；宁可重复，不丢结果 |

## 代码

- `config.py`：配置文件位置、多态通道配置读取与校验、模板生成。
- `registry.py`：通道插件注册表（按类型懒加载通道实例与自检）。
- `common.py`：跨通道共用工具（`VIA`、TTL 去重缓存、按 key 顺序锁）。
- `channel.py`：核心与通道之间的契约（`Incoming`、`Channel`、`ChannelCapabilities`）。
- `mrouteagent.py`：接入接口客户端与 SSE 事件流解析。
- `inbound.py`、`events.py`、`render.py`、`state.py`：平台无关核心：指令与入站排队、事件流消费与落盘、按字符/UTF-8 字节拆段。
- `dingtalk/`：钉钉通道（`message.py`、`api.py`、`stream.py`、`channel.py`）。
- `wecom/`：企业微信智能机器人通道（`message.py`、`ws.py`、`channel.py`）。
- `runner.py`、`main.py`：多通道装配与命令行。

开发 / Development：`pip install -e "./messenger[dev]"`，在 `messenger/` 下跑 `pytest`。`test_e2e.py` 在本进程里起一个真实的 mrouteagent（临时数据目录、假模型），验证钉钉与企业微信两条完整闭环，没装 mrouteagent 时跳过。
