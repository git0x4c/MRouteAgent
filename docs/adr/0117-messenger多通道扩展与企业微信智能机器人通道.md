# messenger 多通道抽象与企业微信智能机器人长连接通道

日期：2026-12-12 · 状态：已定

## 背景

`messenger/`（ADR 0070）在架构上已拆分出平台无关核心与平台通道，但一期仅落地了钉钉，部分扩展点仍写死在钉钉假设上：

- `config.py` 与 `runner.py` 硬编码只解析和构建 `dingtalk`，`check` 也固定调用钉钉取 `accessToken`；
- `render.py` 固定按 6000 字符拆段，未区分字符与 UTF-8 字节上限；
- `Channel.send` 未区分「回复原消息的终态」「过程占位（已排队、处理中）」与「定时任务 / 值守通知 / 拆分后续分段的主动外发」。

现需接入**企业微信智能机器人（WebSocket 长连接模式）**，同时把多通道核心抽象整理到位，便于后续继续接入微信 Agent、飞书等客户端，并保持 `mrouteagent` 服务端（ADR 0057）零改动。

## 决定

### 1. 多通道核心重构

- **通道注册表（`registry.py`）**：每个通道类型登记一个 `ChannelPlugin(type, build, check)`，按需懒加载对应子包。`runner.serve` 与 `runner.check` 全部通过注册表分发，不再直接 import 具体平台。
- **容量声明（`ChannelCapabilities`）**：在 `Channel` 上声明 `max_length`、`length_unit`（`"chars"` 或 `"utf8_bytes"`）与 `max_parts`。`render.split_reply` 同时支持字符与 UTF-8 字节安全拆段（不截断多字节字符，预留页码与截断提示字节）。
- **出站语义标记**：`Channel.send` 新增可选关键字参数 `proactive: bool = False` 与 `interim: bool = False`：
  - `interim=True`：用于 `QUEUED_TEXT`、压缩排队提示和 60 秒 `PROGRESS_TEXT`，流式通道可原地更新占位而不结束流；
  - `proactive=True`：用于定时任务、`notice` 通知以及长回复拆分后的第 2、3 段，通道直接走主动发送而非复用历史回调 `req_id`；
  - 钉钉通道保持既有行为不变（仍按 `sessionWebhook` 有效期自动降级 OpenAPI），完全向后兼容。
- **跨通道复用工具（`common.py`）**：抽取 `VIA`、`QUOTED_TEXT_LIMIT`、`DedupCache`（TTL + LRU 消息去重）与 `KeyedLocks`（按会话分片的 LRU 异步锁）。
- **通道归属隔离**：`extra` 增加 `"channel"` 字段（如 `"wecom"`）；各通道 `owns()` 校验自身归属（钉钉兼容无 `"channel"` 字段的历史记录）。
- **配置与模板**：`config.py` 改为多态 `ChannelConfig = DingTalkConfig | WeComConfig`，`mrouteagent-messenger init` 新增 `--channel dingtalk|wecom`。

### 2. 企业微信智能机器人通道（`wecom/`）

- **零公网端口，原生异步长连接**：使用 `websockets` 直接对接企业微信智能机器人长连接协议（默认 `wss://openws.work.weixin.qq.com`，支持私有部署通过 `ws_url` 覆写），不引入重型第三方 SDK，避免 ADR 0071 中同步阻塞 SDK 卡死的隐患。
- **连接与协议细节**（对齐官方 `@wecom/aibot-node-sdk` 协议）：
  - 建连发送 `aibot_subscribe`（`bot_id` + `secret`）认证，连续认证失败 5 次快速报错退出；
  - 认证后每 30 秒发送 JSON 应用层心跳 `{"cmd": "ping", "headers": {"req_id": "ping_..."}}`，连续 2 次未收到回执则主动断开重连（指数退避 1s → 30s）；
  - 收到 `aibot_event_callback` 的 `disconnected_event`（同一机器人被新实例顶掉）时停止重连并抛错退出，防止多实例互踢死循环；
  - 同一 `req_id` 的出站帧按锁串行并等待服务端回执（默认 5 秒超时）；
  - 接收帧按官方 SDK 惯例清理非法 C0 控制字符（保留 `\t`、`\n`），日志绝不打印 `secret`。
- **仅收发文字与群聊体验**：
  - 仅处理 `msgtype == "text"`，非文字消息将 `text` 置为 `None`（核心统一回复「暂不支持图片和文件，请发文字」）；
  - 群聊文本自动剥离开头单次 `@提及`（兼容普通空格与 `\u2005`），确保 `@机器人 /status` 等指令与正文干净；
  - 引用消息（`body.quote`）提取 `text`、`voice`（已转文字）和 `mixed` 中的文本片段；
  - 权限沿用 ADR 0070 约定：不设白名单，仅支持 `block_users`（`userid`）与 `block_groups`（`chatid`），可见范围由企业微信后台控制。
- **流式进度与主动推送降级**：
  - 容量声明为 `20480` UTF-8 字节、最多 3 段；
  - 正常回复优先经 `aibot_respond_msg`（`msgtype: "stream"`）更新同一 `stream_id`：`received` → `🤔 思考中…`、`progress` → `⏳ 思考中…（第 N 步 · M 次工具）`、`interim` → 排队/处理中占位、终态第 1 段以 `finish: true` 关闭流；
  - 若 `req_id` 超过 5 分钟窗口、跨重连/重启、流回复返回错误，或为定时任务 / 值守 `notice` / 拆分后的第 2、3 段，自动走 `aibot_send_msg`（群聊填 `chatid`，单聊填 `userid`）并按重试策略发送。

## 权衡

- **自检（`check`）对企微的副作用说明**：企业微信智能机器人无独立 HTTP 换 token 接口，`check` 通过短时 WS 建连 + `aibot_subscribe` 校验凭据后立即断开；若同一 `bot_id` 已有在线实例，会触发在线实例的 `disconnected_event`，因此在文档中明确提示部署前自检、避免对正在运行的同机器人重复 `check`。
- **暂不加白名单与多媒体**：先保持与钉钉一致的最小闭环（仅文字 + 黑名单），后续接入微信个人号或多媒体时再沿注册表与 `ChannelCapabilities` 扩展。
- **保留 `dingtalk-stream` 为默认依赖**：避免升级后破坏既有 `pip install -e ./messenger` 的钉钉用户；新增 `websockets>=12` 本身也是轻量依赖。
