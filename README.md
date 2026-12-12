# MRouteAgent 0.3.1

English | [简体中文](README.zh-CN.md)

A local LLM router and agent platform, with three ways in: MCP for other agents, and a chat panel or a terminal chat for you.

Over MCP, your coding agent calls `submit_tasks` with one or a batch of natural-language tasks and gets one task id per task back at once. Tasks that do not depend on each other start together, each carried out by a background agent that drives an LLM of your choice with file, shell, web and MCP tools; one `wait` call then collects every two-section result (Conclusion, Evidence). It is a replacement for spawning sub-agents: the many tool calls happen outside your agent's context, on models you choose.

In the panel, you pick a working directory and talk to the same agent directly. In chat, the agent has the very same task tools, so it can send independent legwork off in parallel and keep the judgment to itself. Tasks are listed on their own page, each with its full trace; you can also create a task there by hand. The MCP service can be switched off in the settings; chat keeps working.

The server runs on your own machine, next to the agent that calls it, so both see the same files and paths.

## What it does

- **One call, a batch in parallel.** `submit_tasks` takes a single task or an array of tasks and returns their ids immediately: a single task starts on its own, and in a batch tasks without dependencies start at the same moment, while a task with `dependsOn` starts once the tasks it names have succeeded (or ended over their limit with a conclusion), with their results in hand. `wait` waits for a whole batch, `status` checks without waiting, `cancel` stops tasks, and `generate_conclusion` explicitly generates a conclusion — conclusion, evidence and unfinished work — for a receipt that ended without a usable result (cancelled, failed, or over its limit without a conclusion); it never cancels a running task or generates a conclusion on its own. The tool descriptions and the system prompt both steer the model to split the work first and put everything independent into the same array.
- **Any OpenAI-compatible provider.** Configure several providers and models. Each model has a tier that you set.
- **Model selection.** The best tier that has an available model is used, and one model in it is picked at random. Tier 1 is tried first; models with the same tier form one tier. Later turns of a chat stay on the model the chat used last, as long as it is still available in that tier, instead of drawing again, so the prompt cache is not lost to a change of model.
- **A per-model concurrency limit.** Each model can cap how many calls run against it at once (0 means no limit). A model at its cap is left at once for a model with a free slot — nothing failed, so no cooldown; only when no model has a slot left does a call wait in place, with the task's time limit still applying.
- **Thinking strength per model.** Each model can pick a thinking-strength request field and level (such as `"reasoning_effort": "high"`, `enable_thinking` or `reasoning_budget`), sent with every call to that model. Unset means the field is not sent and the provider default applies.
- **Model selection for chat.** A session either pins a specific model (chosen in the chat header or the new-chat dialog): it is used with no automatic switching — no failover, no tier change, no escalation — and on failure the same model is retried up to **4 times total** (first call + 3 retries, controlled by new setting `pinned_model_retries`, default 3); retries wait 5, 10, 15 seconds (incremental); pinned failures do not cool the model down. Or it runs in an automatic mode (follow the system sort setting, or sort by low/high tier, usage, delivery or speed): on failure the handling depends on the error — an **HTTP 4xx/5xx** is not retried at all, that model cools down at once (default 60 min) and the task rotates to the next one; any other failure (a timeout, a network error, an empty reply, an error inside the stream) retries the same model **as many times as the new setting `auto_model_retries` says** (default 1, range 1–10, 5 s each), and only the failure after the last retry cools it down; failover picks another model, skipping cooled models and those whose context window is too small for the current context (skipped ones don't count); **failover limit** is controlled by new setting `auto_failover_models` (default 5, range 1–99, counting distinct models tried including the first); **no escalation** — at 85% context the task compacts in place using the current model; compaction failure follows normal failure path (retry once, cool on second failure, failover to continue compacting, counting toward the limit but ignoring the context-size filter); compaction success that still exceeds the threshold calls the current model directly (`just_compacted`), only a remote error counts as failure. Tasks never use the session's choice.
- **Failover.** One failed call (no first token within 60 seconds, 10 seconds of silence once output has started, a network error, a non-200 response or an empty reply) switches the task to another model with its full history. In automatic mode, a **non-200 response (4xx/5xx)** is the provider's verdict on that call: the model is not retried, it cools down at once and the task rotates. A failure without an HTTP status (no first token in time, silence in the stream, a network error, an empty reply) is retried on the same model `auto_model_retries` times (default 1), and only the failure after the last retry cools it down. The cooldown lasts `cooldown_s` (default 60 minutes). Failover candidates skip cooled models and models whose context window × threshold < current context (skipped ones don't count toward the limit). The **failover limit** is `auto_failover_models` (default 5, range 1–99, distinct models including the first).
- **Context handling.** At 85% of the context window the task **compacts in place** using the current model (no escalation). Compaction calls the model to produce a seven-section progress summary (Goal, Decisions, Progress, Blockers, Evidence, Files, To do; write none for an empty section; line numbers in Files are optional — single or range, and one file can appear more than once). If compaction fails, it follows the normal failure path: one same-model retry (5 s), cool on second failure, failover to another model to continue compacting (counts toward failover limit but ignores the context-size filter). If compaction succeeds but context still exceeds 85%, the task calls the current model directly with `just_compacted` (skipping the threshold check); only a remote error then counts as failure.
- **Tools.** `read`, `write`, `edit` and a shell tool, modelled on the [pi coding agent](https://github.com/earendil-works/pi). Long commands go to the background instead: `bash_background` starts one and returns an id at once, `bash_output` reads its new output, `bash_kill` stops it (named `powershell_*` on Windows; see [ADR 0026](docs/adr/0026-后台shell工具.md)). `web_search` and `web_fetch` are always there: with no key they use a built-in, key-free way (Bing then DuckDuckGo result pages for search, a direct download turned into Markdown for fetch), which runs no JavaScript and may be throttled; add a Tavily or Firecrawl key in the system settings for more reliable results (until one is set, the web tools card there suggests it, see [ADR 0046](docs/adr/0046-网页工具key提示移入卡片.md)) — with both, each call picks one at random and falls back to the other, then to the built-in way (see [ADR 0037](docs/adr/0037-网页工具免key默认可用.md)). Tools of other MCP servers can be added.
- **Images.** Off by default; turn on a conversation's "Images" switch (`/image on` in the terminal chat), or the task setting for AgentTasks. Then you can paste, drop or attach images to a message (shrunk in the client to at most 1200 px; text is required, at most 5 per message), images that MCP tools return (screenshots, say) are kept, and the model gets `view_image`. Tick "Takes images" on the models that can see them: a message with images is answered by those models only; later turns pick models as usual. A model that cannot see images gets a placeholder line with the image id, and `view_image` gives it the text in the image, read on this machine by OCR — install it with `pip install 'mrouteagent[ocr]'` (RapidOCR, about 120 MB). See [ADR 0053](docs/adr/0053-图片输入.md).
- **Generated images and videos.** **Settings → Generation** holds two global cards, one for images and one for videos. Each picks a protocol — OpenAI-compatible, self-hosted ComfyUI, or Comfy Router — and the other fields follow the protocol: address, key and timeout on all three; a model name plus a default size and count for OpenAI-compatible; a ComfyUI workflow graph in JSON; a `provider/model` id plus a JSON request-body template for Comfy Router. The two templates use `{{prompt}}`, `{{image}}`, and `{{duration}}` (video length in whole seconds) as placeholders. **Test connection** probes the card with one lightweight GET and an 8-second timeout; the key is never returned to the panel. In a conversation the **Generate images** / **Generate videos** switches sit under Images and are off by default; a switch appears only after its card has an address. Explicit AgentTasks get both pairs of tools by default. The model gets `generate_image` + `image_status`, or `generate_video` + `video_status`: submitting returns a `gen_<id>` at once and the status tool reports the state and the written files (`wait_s`: omit it to take the current state at once; a positive value waits, capped by the system's max command timeout; without an id it lists the session's last ten jobs). Files are written to the path the model supplies, relative to the task working directory, as ordinary files — **not attachments**; `generate_image` also takes a reference image by attachment id or local image path. Images have a 5-minute limit, videos 20 minutes, at most four jobs run at once per session, and failures are never retried. Video duration is an integer 1–20 seconds (default 5), exposed in the tool schema and recorded in the job; OpenAI requests write `seconds=str(duration)`. Comfy Router uses its queueing interface (`POST /v2/models/{provider}/{model}/requests`, `GET .../requests/{id}/status`, `GET .../requests/{id}`) with synchronous fallback. See [ADR 0091](docs/adr/0091-生成图片与视频.md).
- **Voice input.** In the panel's message editor, hold Space for half a second to talk and release to stop (up to 30 seconds; a short press is still a space). The speech is recognized on the service and the text is inserted where the caret was, to edit and send like typing; the recording itself is neither sent to the model nor kept. Recognition runs on this machine with SenseVoice-Small through `sherpa-onnx` (installed with mrouteagent); `mrouteagent serve` downloads the 239 MB model in the background on first start, or run `mrouteagent asr download`. The microphone needs the panel opened on localhost, 127.0.0.1 or HTTPS; opened by LAN IP over plain http, it works in Chrome or Edge once a browser setting is turned on, and + → Voice input shows the steps. See [ADR 0060](docs/adr/0060-语音输入.md).
- **Memory.** Storage that every session and every AgentTask shares, on by default (a conversation's "Memory" switch, `/memory on|off` in the terminal chat; the task setting for AgentTasks). One SQLite file in the data directory, `memory.db`, with one table: **memory entries** (`memories`) — a preference, convention or lesson worth keeping, with search keywords and an optional folder name; the model searches and writes them itself with `memory_search`, `write_memory` and `memory_delete` (nothing is put into the prompt), searching an FTS5 trigram index; a search word shorter than 3 characters matches the keywords only. `write_memory` creates an entry without an `id` and updates the given fields when one is passed. Hand-off material for a sub-task goes into its prompt — made as long as needed; long-lasting facts go into existing memory entries; large files go to the scratchpad, with only their absolute path and a one-line summary in the prompt. `shared.db` and `shared_sql` are gone; existing `shared.db` files must be removed by the operator, with no migration. No backup; the panel's Memory page edits memory entries. Not offered to callers over MCP. See [ADR 0054](docs/adr/0054-记忆数据库与记忆表.md).
- **Chat.** Start a session in any directory and talk to the agent over several turns; replies stream in as they are written. Each turn is a task with the same limits, queue and failover as an MCP task. A message sent while a turn is going waits for it to end; a waiting message can be taken back, or told to "cut in now", which stops the current turn and starts the message at once (see [ADR 0036](docs/adr/0036-排队的消息可以立即插话.md)). The session list's right-click menu opens a session's settings, sets its icon, or marks it "In progress", "Follow up", "Done" or "Cancelled": the mark shares one label with the last turn's result. Sending a message clears the mark, back to showing the turn running; otherwise "In progress" and "Follow up" stay through other turns such as scheduled ones ("In progress" shows as running while a turn runs), and "Done" and "Cancelled" give way when the session starts working again. Right-click a reply bubble to "Copy text" (as shown) or "Copy Markdown" (its source) (see [ADR 0056](docs/adr/0056-对话页右键菜单-会话设置标记状态与复制Markdown.md)).
- **Scheduled tasks.** Say it in conversation ("every day at 9am remind me to drink water", "in 45 minutes check whether the tests finished") and the model registers an alarm with `schedule_create` that sends a message into the same session at the scheduled time: a standard 5-field cron expression (local time), a one-shot time or a fixed interval, up to 10 per session. The message queues behind a turn in progress like one you typed yourself; the service restores schedules from its database after a restart and catches up the missed one. Create one by hand from the "+" menu under the editor; look at them and cancel them under "Activity"; see [ADR 0015](docs/adr/0015-定时任务到点往会话送一条消息.md).
- **Activity.** "Activity", left of "Settings" at the top of a conversation, puts the three things that hang on it into one list: its scheduled tasks, its running background shells and the unfinished AgentTasks its turns started; the number beside it counts the ones that are alive. Click a row for details (a background shell shows the tail of its output, read-only, so the model's own incremental query loses nothing); "Cancel" deletes the scheduled task, kills the shell's process group or cancels the AgentTask, without asking twice. The list follows the session's event stream, nothing polls; a row that ends while the dialog is open stays until it is closed, with its state changed. In the TUI: `/activity`, `/activity <number>`, `/activity cancel <number>`, and "后台活动 N" in the status bar. API: `GET /api/sessions/{id}/activity`, `GET /api/sessions/{id}/shells/{bg_id}`, `POST /api/sessions/{id}/shells/{bg_id}/kill`. See [ADR 0034](docs/adr/0034-会话的后台活动弹窗.md).
- **Terminal chat.** The same chat in the shape of pi: `mrouteagent tui` scrolls the transcript above a fixed editor, collapses each tool call into one line, lets a message sent while a turn runs cut in: the turn is stopped and the message starts at once. See [Terminal chat](#terminal-chat).
- **The same tools inside and outside, each with a switch.** The panel's **MCP service** page turns off the MCP endpoint for other agents; whether a conversation gets the task tools is up to that conversation's "Sub-agents" switch alone, not its MCP switches. The model of a chat message gets these five tools too, under the names an agent sees after connecting this service over MCP (`mcp__mrouteagent__submit_tasks`, `mcp__mrouteagent__wait`, `mcp__mrouteagent__status`, `mcp__mrouteagent__cancel`, `mcp__mrouteagent__generate_conclusion`), with the same definitions and descriptions as on the MCP endpoint. No task gets them — not the ones started by `submit_tasks`, nor the ones created in the panel — so delegation is one level deep and starts in a conversation only; a turn blocked in `wait` does not occupy a concurrency slot; and when a turn ends, the tasks it started that are still unfinished are cancelled.
- **Full trace.** Every session shows each model call, each tool call and its output, failovers, retries and compactions, live while it runs. Reopening an old session replays the history in pages, so the latest turns are never lost to the per-batch cap; see [ADR 0019](docs/adr/0019-对话历史回放按批翻页.md).
- **Usage statistics.** Every successful model call logs the model, input/output tokens and the time; the panel's **Stats** page draws the usage as charts - tokens per day (stacked input and output), model calls per day, and tokens per model - filterable by date range and model, with the exact numbers in tooltips and the per-date and per-model summary tables (the per-model one sorts when you click a column header). Both tables also count exchanges: a message a person sent in a chat that one model took from start to end and that finished or was stopped; the "most used" automatic order ranks models by them (see [ADR 0063](docs/adr/0063-按常用自动改按沟通次数.md)). The same data is served at `GET /api/stats` (also `/api/usage`) with `start`, `end`, `model` and `date` parameters. The statistics cover the sessions that exist, the recycle bin included: when a session is removed for good or expires, its usage goes with it. Every call also logs the prompt tokens the provider served from its prompt cache (cache-hit tokens): no token chart aggregates it and no model order uses it — the estimated bill prices them at the cache-hit rate — while the chat shows the conversation's cumulative **prompt cache hit rate** (hit ÷ prompt tokens, one decimal) next to the model picker, `—` when there is no data; history is rebuilt from the retained traces by the one-shot script `python -m mrouteagent.backfill` (read-only dry run unless `--write`). See [ADR 0097](docs/adr/0097-提示词命中率.md).
- **Estimated bill.** Each model carries three prices in yuan per million tokens — input (cache missed), output and cache hit — set in its dialog on the **Models** page and pre-filled from a built-in default price table that matches the model ID with regular expressions (`src/mrouteagent/model_prices.json`, maintained in the repository; US-dollar list prices converted at a fixed rate, free and local GGUF models at zero). A price change counts from that local day on and earlier days keep the price they had; usage from before a model's first price is billed at that first price. The **Stats** page shows the estimated cost in the totals, a **Daily bill** chart and an *Est. cost* column in both summary tables; `GET /api/stats` carries it as `cost` (`null` when nothing in the group has a price). Amounts are shown and typed in the currency chosen under System settings (yuan by default, or US dollars). The dollar rate is the price table's `usd_cny`, never fetched online, and is recorded by day like the prices: a release that changes it applies from that day on, and earlier days keep the rate they had. A provider named **Magpie** is taken for the [Magpie](https://github.com/yetone/magpie) gateway: its models take no price, and each call is billed at the cost Magpie's own request log (`/v1/magpie/usage/requests`) gives it, matched by the completion id and read every five minutes or when the Stats page is refreshed. It is an estimate, not the provider's invoice. See [ADR 0105](docs/adr/0105-模型价格与账单估算.md).

## Install and run

Requires Python 3.10 or later.

```bash
pip install mrouteagent      # or: uvx mrouteagent serve
pip install 'mrouteagent[ocr]'  # optional: text recognition, so models that cannot see images can read them
mrouteagent serve
```

- Panel: <http://127.0.0.1:8730/>
- MCP endpoint (streamable HTTP): `http://127.0.0.1:8730/mcp`

Options: `--port` (default 8730), `--data-dir` (default `~/.mrouteagent`, also settable with `MROUTEAGENT_HOME`) and `--host` (default `127.0.0.1`, also settable with `MROUTEAGENT_HOST`).

The first start of an install copies what your home already holds for your own coding agent into this service's system config: the skills of `~/.claude/skills` and `~/.agents/skills` into `<data dir>/skills`, and the `mcpServers` of `~/.mcp.json` and `~/.claude.json` onto the **System MCP** page. It is a one-time copy recorded in `<data dir>/seed.json` — from then on the panel is the only place this config lives, and the home is never read again. Nothing already in the system config is overwritten, and inside WSL the Windows user folders under `/mnt/<drive>/Users` count as a second source. `MROUTEAGENT_SEED_HOME=<dir>` picks the source directory yourself; delete `seed.json` to copy again. See [ADR 0022](docs/adr/0022-初始安装从主目录复制一份系统配置.md).

By default the server listens on `127.0.0.1` only, and it has no login. It does not daemonize; use your system's service manager if you want it to start on boot.

For a single Linux server, see the [Docker Compose deployment guide (Chinese)](docs/server-deployment.md).

To reach it from other machines (say, the service runs in a container or on a shared box), listen on another address: `mrouteagent serve --host 0.0.0.0`. Then anyone who can reach that address can read every session; writes and MCP still need an access token, and the model can still run any command, so put such a service in a container or VM with only the directories it should touch. Open the panel by IP address (`http://<IP>:8730/`): pages from a host name are refused, because any web page can point a name of its own at the service. See [ADR 0044](docs/adr/0044-可选监听非本机地址.md).

If the panel is served through a reverse proxy under a public name, set `MROUTEAGENT_ALLOWED_ORIGINS` to that page's **exact** browser origin (comma/semicolon separated, e.g. `https://ping-px.gd.ddnsto.com`); without it the browser's POSTs get a 403 from the origin check. Only that exact origin is trusted — every other page is still refused, and writes still need an access token. The reverse proxy must forward the browser's `Origin` header and pass the panel path to the service (for a sub-path mount, rewrite `/api` and `/assets/` in the served HTML/JS to that sub-path). Restart the service after changing the variable.

Then open the panel and:

1. Add a provider (base URL such as `https://api.example.com/v1`, plus an API key or the name of an environment variable that holds it).
2. Add at least one model with its context window in tokens. Press **Test** to check that it answers and can call tools.

If other agents on this machine already have models configured, import them instead of typing them in: press **Import models** on the providers card of the Models page, or run `mrouteagent import model` in a terminal. It reads pi, Codex, Claude Code, Qwen Code, opencode, dsh (all its profiles as one) and magpie (its upstream providers, not its gateway). It looks in this system's home; on Windows also in the running WSL distributions, and inside WSL also in the Windows user folders. Every provider is asked once for `GET {base}/models` to see whether it speaks OpenAI Chat, and each model is then importable, already there, not supported, or failed the probe. A provider at the same address with the same key is reused, models already there are skipped, nothing is overwritten; imported models land in tier 99, enabled.

```bash
mrouteagent import model                    # interactive: pick an agent, then its models
mrouteagent import model --list             # only list, write nothing
mrouteagent import model --agent pi --all   # every importable model of pi
mrouteagent import model --agent codex --model gpt-5.5 --yes
```

The command writes the database directly (`--data-dir`), so the service need not run; the panel uses `POST /api/import/models/scan` and `POST /api/import/models`, both of which need a write token. See [ADR 0072](docs/adr/0072-模型导入-从外部agent一键导入模型.md).

## Access tokens

Submitting tasks over MCP, and every write of the panel API (sending messages, creating tasks, changing settings), requires an access token:

- Header `Authorization: Bearer <token>`; `X-Api-Token: <token>` also works.
- The first token, `default`, is generated on first start and written into the token file, `<data dir>/token` (the one the desktop window and the TUI read, readable by you only); when the output is a terminal its value is printed too, and when it is a log (a service the desktop window started) only the file is named. If it is lost, `mrouteagent token --reset` replaces it and writes the new one into the token file as well. See [ADR 0065](docs/adr/0065-桌面版自动拉起已安装的服务.md).
- Token values are kept in the local database, like provider API keys, so an administrator token signed in to the panel can copy any token again from the list.
- The panel asks for an access token before it shows anything; enter one once and it is kept in the browser (**Sign out** forgets it).
- Every token has three ticks: **Administrator**, **External API** and **Terminal**, all off for a new one. Only administrator tokens see the token list under **Settings → System → Access tokens**, and generate, copy, delete and tick tokens there; every other setting stays open to any token. There may be several administrators but never none: the last one cannot be unticked or deleted. Ticking administrator ticks the terminal too, which can be unticked again. `default` is an administrator; on an upgrade from an earlier version the oldest token becomes one. See [ADR 0061](docs/adr/0061-管理员令牌与按令牌授权.md).
- Other reads of the panel API need no token: the sign-in page keeps people out of the interface, it does not protect the read endpoints from other programs on this machine. They can read, but cannot get a token that way, so they cannot write.

```bash
mrouteagent token           # list tokens (values masked)
mrouteagent token --reset   # invalidate all, print a new administrator token and write it into the token file
```

## Web terminal

A token ticked for **Terminal** gets a **Terminal** tab under **Settings** (between Skill settings and System): an interactive shell on the machine the service runs on, full-screen programs such as vim and top included. Tokens without the tick do not see the tab.

- One shell for the whole service: everyone allowed in reaches the same one, sees the same output, and types into the same input.
- The shell lives in the service: switching tabs, reloading or closing the browser leaves it running, and coming back replays the recent output. It ends only on **End**, when it exits by itself (`exit`), or when the service stops; after that, Enter or **Reopen** opens a new one. **Reopen** ends the current shell and whatever runs in it and opens a fresh one; it does not restart the service.
- The toolbar picks the shell, and switching reopens it with the chosen one: `$SHELL`, bash and sh on Linux and macOS; PowerShell, cmd, and WSL when installed, on Windows. It starts in the user's home directory.
- Copy and paste: Ctrl+C with text selected copies (without a selection it still interrupts), Ctrl+V pastes; Ctrl+Shift+C and Ctrl+Shift+V work too.
- It runs over a WebSocket (`/api/terminal`); the token goes in the first message, and the origin is checked like the panel API's. When an administrator takes the terminal from a token or deletes it, the service drops that token's connections at once; the shell keeps running.
- It is for people only: the model does not see it, and it is not part of a session's background activity. See [ADR 0062](docs/adr/0062-网页终端.md).

## Terminal chat

The chat in the shape of [pi](https://github.com/earendil-works/pi): the transcript scrolls above a fixed editor and status bar, each tool call is one expandable line, and model changes, cooldowns, retries and compactions appear as gray lines in the flow. It is a client of the running service, so start the server first, then

```bash
pip install mrouteagent-tui      # its own package (from this repo: pip install -e ./tui)

mrouteagent-tui [directory]      # a new chat session in this directory (default: here)
mrouteagent-tui --continue       # continue the most recent session of this directory
```

`mrouteagent tui` is an alias for the same thing, kept on the server's CLI.

- Enter sends, Shift+Enter breaks the line. A message sent while a turn runs cuts in: the turn is stopped and the message starts at once (messages waiting in the panel stay in line behind it); only while the context is being compacted does it wait, and start when the compaction ends. Escape stops the turn.
- Copying: drag with the mouse to select text, in the conversation or in the editor, then press Ctrl+C or right-click; `/copy` copies the last reply. Besides asking the terminal (OSC 52), the text goes straight to the system clipboard: `clip.exe` under WSL and on Windows, `pbcopy` on macOS, `wl-copy`, `xclip` or `xsel` on a Linux desktop. Ctrl+Q quits.
- `/model` lists the models and sets the session's model: `/model auto|usage|speed|high|low` picks an automatic mode (auto follows the system sort setting), `/model <number>` pins that model, and there is no `/model 0`. `/new` starts a fresh session in the same directory, `/cancel` stops the running turn, `/quit` leaves, `/help` lists them all.
- `/compact` compacts the context on request: the history the model sees is replaced by a progress summary to free up context. Text after the command tells the summary what to keep (`/compact keep the API design decisions`). It runs after a turn in progress has ended.
- `/skill-name` names a skill: start a message with `/skill-name` (a skill of the working directory, as in `/release cut 2.0`) and its `SKILL.md` is attached in full for the model to follow. The "+" menu under the editor of the panel inserts one from a list; "Compact context" is in the same menu.
- `/mcp` lists the MCP servers the service is configured with: its own task tools (with the state of the MCP endpoint and of this conversation's "Sub-agents" switch), the servers of the **System MCP** page and the project servers of the current repository's root `.mcp.json`, each with connection state and tool count; `/mcp <name or number>` lists one server's tools. Read-only: it shows the configuration of the panel's **MCP service** and **System MCP** pages.
- Writes need an access token. Pass it once with `--token <token>` (or `MROUTEAGENT_TOKEN`); it is saved in the token file, `<data dir>/token`, and read from there afterwards; the desktop window reads the same file. The service is not asked for one.
- Sessions show up in the panel under **Chat** and keep their full trace there. The panel remains the place for the task list, past traces, and all configuration.

## Desktop program

The panel in its own window, signed in with the access token from its settings file, so there is none to type. It is a window onto a running service and holds none of it: the service stays where it is (this machine, WSL, another port), and closing the window leaves it running. When the service does not answer, it runs your start command, or else starts the `mrouteagent` it finds on the PATH (on Windows, then on the PATH inside WSL), opening the window first to show what it is doing; when it finds none, it says where it looked and how to install one. See [ADR 0065](docs/adr/0065-桌面版自动拉起已安装的服务.md).

```bash
pip install ./desktop              # from this repository: the window only
mrouteagent-desktop
```

It can also be built into a single executable that needs no Python, and pointed at the service with a `desktop.json`: see [desktop/README.md](desktop/README.md).

## Connect your agent

Claude Code:

```bash
claude mcp add --transport http mrouteagent http://127.0.0.1:8730/mcp \
  --header "Authorization: Bearer <access token>"
```

Any client that takes an `mcpServers` block:

```json
{
  "mcpServers": {
    "mrouteagent": {
      "type": "http",
      "url": "http://127.0.0.1:8730/mcp",
      "headers": { "Authorization": "Bearer <access token>" }
    }
  }
}
```

## Integrations

Outside programs such as the DingTalk bot can hand the conversations on their side to mrouteagent (ADR 0057):

- Switch on **Enable integrations** under **Settings → Integration settings** (off by default) and reload: the **Integrations** page appears in the top bar. Tick **External API** for the program's token under **Settings → System → Access tokens**.
- The program posts messages to `POST /api/integrations/messages` (source, conversation key, sender, text, message id, extra fields) and reads the replies from `GET /api/integrations/events` (Server-Sent Events, numbered, replayed from the last id after a drop, kept 7 days). Four more calls start a new session, stop, compact and report the status; see ADR 0057.
- Each conversation maps to a session working under `<data dir>/integrations`, which is fixed (`<source>/<conversation>` for a group, `<source>/<sender id>/<conversation>` for a direct chat); nothing of a project is loaded there (no project MCP, project skills or project instruction file). These sessions stay out of the chat list and show read-only on the **Integrations** page; their model and switches all come from the integration settings (the new-chat dialog's switches, without images and the three project ones), from the next turn on. The page's **Prompt preview** shows what a turn is given under the settings of right now (ADR 0058).
- mrouteagent does not guard the integration's security boundary: the model's tools stay unrestricted. Admitting only the right groups and people, and running mrouteagent where it sees only what it needs, is up to the integration.

For chat platforms (DingTalk Stream and WeCom AI Bot WebSocket), `messenger/` in this repository (`mrouteagent-messenger`, ADR 0070 / ADR 0117) connects directly over outbound long connections without exposing an inbound port; its README covers bot setup, config and troubleshooting. If another program also reaches the same mrouteagent, give each its own source, and never connect one bot from two programs.

```bash
pip install -e ./messenger              # its own package
mrouteagent-messenger init              # writes <data dir>/messenger/config.toml (use --channel wecom for WeCom)
mrouteagent-messenger check             # config, the mrouteagent token, and channel credentials
mrouteagent-messenger                   # runs in the foreground
```

`scripts/dingtalk_delegate.py` is a standalone extension script for a different job: with an already logged-in `dws` command line, it turns messages left unanswered for a while into sentinel instructions and posts them to `/api/assistants/webhook`. It needs only the Python standard library; setup and usage are in `scripts/dingtalk_delegate.md`. It watches the signed-in account's own messages rather than a bot's Stream, so it does not compete with messenger for a bot connection.

## MCP tools

| Tool | Arguments | Returns |
| --- | --- | --- |
| `submit_tasks` | `tasks` (array, at most 20), `cwd` | One task id per task, in array order, immediately; it waits for nothing. |
| `wait` | `ids`, `timeout_s` (default 120, at most 600) | Every result as soon as all of these tasks have finished, or after the timeout what has finished plus the current status of the rest. |
| `status` | `ids` | The status of each task, and the result or failure reason of those that have finished. |
| `cancel` | `ids` | Stops the tasks. Files they already changed are not rolled back; tasks that depend on them are skipped. |
| `generate_conclusion` | `ids` | Explicitly generates a conclusion for receipts that ended without a usable result — cancelled, failed, or `over_limit` without a conclusion: conclusion, evidence and unfinished work. Running or queued receipts are refused with a prompt to cancel first; succeeded ones and `over_limit` ones with a conclusion already have their result and get none; it does not cancel or wait. The conclusion is written only into the result, leaving the original terminal status, failure reason and statistics unchanged; an existing generated conclusion is returned as-is. `wait` and `status` return it alongside the original status and failure reason. |

Each item of `tasks` has a `prompt` (required, a self-contained instruction), a `description` (optional short title), `dependsOn` (optional, indexes into the same array, starting at 0) and `timeout_s` (optional time limit of that task). A task's position in the array is its number within the batch. A task with dependencies starts when all of them have succeeded, and their results are appended to its instruction; if one of them fails, times out or is cancelled, the task is skipped (status `cancelled`, with the reason). An index out of range, a task depending on itself and a dependency cycle are rejected at call time, and nothing of the batch starts.

`cwd` is the caller's working directory; relative paths and commands in the tasks resolve against it. It is required over MCP; the model in a chat may leave it out and gets the directory of its session.

The number of tasks running at once is capped by the concurrency setting (4 by default); the rest wait in the queue.

Statuses are `queued` (in the queue, or waiting for the tasks it depends on), `running`, `succeeded`, `failed`, `over_limit` and `cancelled` (cancelled or skipped). A task that uses up its steps or its time is *over the limit*: once the step in progress has finished, one message is appended telling the model to stop and conclude from what it has found — the system prompt, tools and history before it are left as they were, so the provider's prompt cache still holds — and the task ends as `over_limit` with that conclusion as its result and the limit it hit as its failure reason. A task still going the longest command timeout plus 2 minutes after its time limit is stopped without a conclusion. The time limit is 30 minutes by default; a task's `timeout_s` sets it for that task. Generating a conclusion never changes the original terminal status; the panel lists and filters receipts by that status and shows a generated conclusion as the result in their details. (`over_limit` replaced `timeout`; older `timeout` rows are renamed when the database is opened.)

A succeeded task's result has two sections: **Conclusion** and **Evidence**, with no To do; write none where there is nothing to report. The information handed to the child in each task's `prompt` uses four sections: **Task and deliverable**, **Current state**, **Files and locations** and **Work requirements** (the constraints it must work under: project conventions and the commands to build, test or lint with, what not to change, the acceptance criteria). In that handover, Files and locations lists the relevant files; a line reference is optional — omit it when the whole file is relevant, or use a single line (`path:12`) or a range (`path:12-20`) — and the same file can appear more than once. A report is a different form of result, used for a receipt that ended as cancelled, failed or timed out: it has three sections, **Conclusion**, **Evidence** and **Unfinished**, written by one tool-free model call; the original terminal status is unchanged. Failed report generation is reported as such rather than as a conclusion, and the receipt can be retried.

## Sessions and modes

A session is a run of tasks in one working directory; each task sees everything before it. A chat is a session with one task per message; every task started by `submit_tasks` is a session of its own with a single task. A session runs one task at a time; a chat message sent while a turn is going waits behind it, starts by itself when that turn ends, and can be taken back until then. The panel shows chats under **Chat** and MCP tasks under **MCP tasks**; the tasks a chat started appear in the task list like any other task.

The system prompt has a shared part and a mode section, both editable in the panel along with the descriptions of the five MCP tools:

- **MCP task**: nobody is watching, so the agent never asks questions and its final message has only the two sections Conclusion / Evidence; the four sections Task and deliverable / Current state / Files and locations / Work requirements belong to the information handed to it.
- **Chat**: a person is present, so the agent may ask a short question and answers directly.

Besides the mode sections, one general editable section — **parallel tool calls** — is rendered into every turn that has tools (chat, AgentTasks, integration, watcher) and removed for compaction turns, which have none. It tells the model to send independent calls in one response and keep dependent ones in order, and to give a long command (over ~30 seconds, or a test, build or install) to a background shell while sending the other independent calls right on; those background sentences appear only in turns that actually get the background tools. It is a separate card next to the delegation section on the panel and does not depend on the "Sub-agents" switch (see [spec 0097](docs/specs/0097-子智能体提速.md)).

## Tools the model gets

| Tool | Notes |
| --- | --- |
| `read` | Lines are prefixed with their line number so evidence can be cited as `path:line`. Truncated to 2000 lines or 50KB. No image support. |
| `write` | Creates parent directories; overwrites. |
| `glob` | Finds files by name (`**/*.kt`), newest first. Skips `.git`, `node_modules` and similar. |
| `edit` | Exact text replacement, several edits per call. Each `oldText` must match exactly one region. The result names the starting line of every replaced block. |
| `bash` | Linux and macOS. On Windows it runs inside WSL and is offered only when a WSL distribution is installed. |
| `powershell` | Windows only. Uses PowerShell 7 when present, otherwise Windows PowerShell 5.1. |
| `execute_sql` | Runs SQL on a SQLite file named by path (`path`, `sql`, optional `params`). A relative path resolves against the working directory; the file must exist — it is never created, and its journal mode is left alone. Nothing is refused: any database can be opened, ATTACH and DETACH run as written. Several statements, the whole call one transaction, at most 200 rows shown per statement, 30-second time limit. |
| `bash_background`, `bash_output`, `bash_kill` (named `powershell_*` on Windows) | The background trio: start a command and get a `bg_<id>` back at once without waiting; the query tool reports the output since the last call plus the state (running / exited with its code / killed), `wait_s`: omit it to take what is there at once, a positive value waits capped by the system's max command timeout; the kill tool stops the whole process group and reports what it printed last. One set per platform, following the platform's own shell (bash on Linux/macOS, powershell on Windows — a present WSL does not add a second background set), so a dev server, a build or a long test run does not hold the turn or hit the command timeout. A background shell belongs to its session: it lives across turns in a conversation, dies when a task session's task ends, dies with a deleted session, and nothing survives a restart. At most 10 run at once per session. A non-zero exit code is reported, not an error. Conversations gate them with a session switch (a new one starts from the chat settings' "Background shell tools"), tasks with their own switch on the task settings page. See [ADR 0026](docs/adr/0026-后台shell工具.md). |
| `web_search`, `web_fetch` | Always offered. With a Tavily or Firecrawl API key they use that service; without one, a built-in way that needs no key: search reads the Bing result page, then DuckDuckGo's; fetch downloads the page (5MB at most) and converts the HTML to Markdown, keeping `<main>` when the page marks its content. No JavaScript runs and PDFs are not read; a key fixes both. |
| `mcp__mrouteagent__submit_tasks`, `mcp__mrouteagent__wait`, `mcp__mrouteagent__status`, `mcp__mrouteagent__cancel`, `mcp__mrouteagent__generate_conclusion` | The task tools of this service: the same definitions as `submit_tasks`, `wait`, `status`, `cancel` and `generate_conclusion` on the MCP endpoint, named the way a connected agent sees them; edit the descriptions on the panel's **MCP service** page. Offered to chat messages and to tasks created in the panel only; tasks started by `submit_tasks` do not have them, so delegation is one level deep. |
| `mcp__<server>__<tool>` | Tools of the servers configured on the **System MCP** page (paste a Claude Code style `mcpServers` JSON; **Edit** changes one server's name and config in place, and masked secrets in `env`/`headers` are kept unless replaced; unfolding a server's tools also shows what the server says about itself in the handshake: title, version, description and instructions), and of the project servers declared in the repository root's `.mcp.json`; on a name clash the project wins. Project servers are not managed by the panel, only loaded and refreshed. |
| `view_image` | Opens an image of the conversation by its attachment id, or a local image by path (which registers it as an attachment): a model that can see images gets the image back, any other model the text OCR finds in it on this machine (text only; needs `pip install 'mrouteagent[ocr]'`). Calls no model. Only in turns with the "Images" switch on. See [ADR 0053](docs/adr/0053-图片输入.md) and [ADR 0091](docs/adr/0091-生成图片与视频.md). |
| `generate_image`, `image_status`, `generate_video`, `video_status` | Two generation pairs: submit with `generate_image(prompt, path)` / `generate_video(prompt, path)` and get a `gen_<id>` immediately; the matching status tool reports queued / running / done / failed / lost plus the paths of the files (`wait_s`: omit it to take the current state at once, a positive value waits up to the max command timeout (600 s); no id lists the session's last ten jobs). `generate_image` also accepts `reference`: an attachment id or a local image path. Results go to the path the model gives (relative to the task working directory), overwrite an existing file with a note of its old size, and are ordinary files, not attachments. Each pair is offered only when its service card has an address and the matching switch is on — off by default in chats, on by default for AgentTasks. See [ADR 0091](docs/adr/0091-生成图片与视频.md). |
| `schedule_create`, `schedule_list`, `schedule_delete` | The scheduled-task tools: send a message into this session on a clock. Chat sessions only; the session settings' scheduled-tasks switch controls them. |
| `memory_search`, `write_memory`, `memory_delete` | The memory DB's three tools: search memory entries by keywords (any word may match, entries hitting the most words first; a word shorter than 3 characters matches the keywords only; without keywords, filter by folder name or session), create or update (`write_memory`; pass `id` to update only the given fields), delete. A new entry records the session it was written in. Only in turns with the "Memory" switch on. |

Shell output keeps the last 2000 lines or 50KB; the full output is saved to a temp file.

Two guards stop delegation from looping: a downstream server that identifies itself as `mrouteagent` is refused, and a task started by `submit_tasks` gets no task tools, so it cannot delegate further.

## Step limit

A step is one model call. When a task reaches its limit it is over the limit, the same as at its time limit: the model is told to stop and conclude from what it has found, so long investigations end with an answer instead of empty-handed. In chat the count restarts with every message.

## Project instructions

`AGENTS.md` and `CLAUDE.md` from the working directory up to the repository root are added to the prompt (about 8k tokens at most), so the agent follows the project's conventions. This is for conversations, where it can be turned off in the settings.

**Tasks load nothing from the project.** A task — submitted over MCP, started by a conversation, or created in the panel — reads neither the project's instruction files (`AGENTS.md`, `CLAUDE.md`), nor its skills (`.claude/skills`, `.agents/skills`), nor its `.mcp.json`, and there is no switch for it: what a task has to follow goes into its prompt. Of the system-level configuration (System MCP servers, system skills, the system instruction file) a task gets what **Settings → Sub-agent settings** switches on, each on its own; all three are off out of the box, so a task starts with the built-in tools and its instruction only. The switches of the conversation that started a task are not handed down.

## Skills

In a conversation, skills between the working directory and the repository root (`.claude/skills/<name>/SKILL.md`, `.agents/skills/<name>/SKILL.md`) are listed in the prompt by name and description. When the work matches a description, the model loads that skill on its own by calling the `load_skill` tool and follows what it returns; to name one yourself, start the message with `/skill-name`. Typing `/` at the start of a message also opens a skill list over the editor, in the panel and the terminal alike — what you type next filters it by name, ↑/↓ pick and Enter or Tab confirm, Esc closes; see [ADR 0090](docs/adr/0090-技能补全.md).

When to load one is a rule in the system prompt, not a line in that list: a turn that is given skills scans them **before reading code or running commands**, a request naming several stages loads each stage's skill as it begins, and loading a skill the request asked for is not counted as going beyond the request; see [ADR 0099](docs/adr/0099-技能前扫写进系统规则.md).

Skills in this service's data directory (`skills/`, imported on the **System skills** page via git / zip / a local folder) are system skills, offered in every project while the conversation's switch leaves them on; a project skill of the same name wins.

A new conversation is configured before it exists: **New chat** at the top of the sidebar and the **＋** on a folder both open a dialog first — working directory (typed, or picked in the browser), title, model, and the switches below — and the session comes into being only when you press Create. The switches start out as what the service would have chosen on its own (`GET /api/sessions/defaults?cwd=`: the chat settings' defaults, then the skill switches the folder kept); the call sends back only the ones you changed, so clicking through the dialog does not rewrite the folder.

"Settings" at the top of a conversation holds its name and, per conversation: project MCP tools on or off (servers from the repository root's `.mcp.json`), system MCP tools on or off (servers from the System MCP page), sub-agents on or off (whether this conversation can start AgentTasks: the five task tools and the parallel-AgentTasks prompt section follow this switch alone, not the MCP switches), project skills on or off, the system Skills on or off, each skill on its own, and scheduled tasks on or off (off takes the scheduled-task tools away; tasks that already exist keep firing). The skill switches are saved for the folder as well: a new conversation there starts with them, the MCP switch starts on again, and a change applies from that conversation's next message on. Tasks started by a conversation do not follow these switches: every task follows the task settings (see above).

## Security

**The model can write files and run any command without asking**, with the permissions of the user who started the server. There is no allowlist, no read-only mode and no approval step, the same as in pi. This is deliberate: see [ADR 0001](docs/adr/0001-内置工具不设权限限制.md).

What you get instead:

- Every command and every file change is recorded in the session trace in the panel.
- The system prompt tells the model to stay inside the task and hand decisions outside it back to the caller.
- The server binds to `127.0.0.1` unless told otherwise (`--host`), and rejects cross-origin requests to its API: only pages on this machine, or the panel itself opened by IP address, may call it.
- Submitting over MCP and API writes require an access token (see above). Token values are stored in plain text in the local database, like provider API keys.
- The web terminal is a shell on the service machine, open only to tokens ticked for **Terminal**; tick only the ones that need it, above all when the service listens beyond this machine.
- The model can run any command on the machine: when the service listens beyond it, put it in a container that sees only what it should.

Delegate the legwork, not the judgment. If you need isolation, run the server and your agent in a container or VM.

API keys are stored in plain text in the SQLite database under the data directory. Use the environment-variable option if you do not want them on disk.

## Defaults

All of these can be changed in the panel.

| Setting | Default |
| --- | --- |
| Tasks running at once | 8 |
| Task time limit (a task can set its own) | 30 minutes |
| Time limit per chat message (0 = none) | none |
| Step limit per task / per chat message (0 = none) | 90 / 60 |
| Command timeout | 120 s (a shell command that sets no timeout of its own is stopped; default and max: minimum 1 s, no upper limit) |
| Common modify & execute (`write`, `edit`, `bash`, `powershell`, `execute_sql`) | on (the chat default for new conversations, and the task switch) |
| Background shell tools | on (the chat default for new conversations, and the task switch) |
| Memory (the memory tools) | on (the chat default for new conversations, and the task switch) |
| Background shells running at once, per session | 10 |
| First-token timeout | 60 seconds |
| Mid-stream timeout | 20 seconds |
| Model cooldown after a failure | 60 minutes |
| Pinned model retries (0 = none, range 0–20) | 3 |
| Auto failover model limit (range 1–99) | 5 |
| Programs probed at server start (their --version goes into the prompt's Runtime line) | java, node, python, git, python3, py, rust, ssh |
| Data retention (since a session's last activity; everything but the audit archive) | 30 days |

When the service restarts, tasks that were running fail with "Interrupted by a service restart"; queued tasks run after the restart.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pip install -e ./tui    # the terminal chat is its own package
.venv/bin/python -m pytest        # server tests plus the TUI's end-to-end tests

cd tui && .venv/bin/pip install -e ".[dev]" && pytest   # the TUI's pure tests
cd ../frontend && npm install
npm run dev      # panel dev server, proxies /api to 127.0.0.1:8730
npm run build    # writes the panel into src/mrouteagent/static
npm test         # panel unit tests (node --test, no extra dependency)
```

The vocabulary used in the code and the panel is defined in [CONTEXT.md](CONTEXT.md).

## License

Licensed under the [Server Side Public License (SSPL), version 1](LICENSE): you may use, modify and redistribute it, and offer it as a service, but offering the service requires making its Service Source Code available under the same license (section 13).
