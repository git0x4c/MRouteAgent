"""Step limit, first-token vs idle timeout, glob, project instructions, shell notes."""
import asyncio
import json
import os
import random
import time

import httpx
import pytest

from conftest import FakeLLM, add_model, sse
from mrouteagent import __version__, llm
from mrouteagent.agent import Agent, project_instructions
from mrouteagent.scheduler import Scheduler
from mrouteagent.tasks import TaskManager
from mrouteagent.tools import ToolContext, ToolError, builtin_tools, search
from mrouteagent.tools.shell import shell_notes, wsl_path


@pytest.fixture(autouse=True)
def not_in_wsl(monkeypatch):
    """These tests describe a plain Linux host; the machine running them may itself be WSL."""
    from mrouteagent.tools import shell

    monkeypatch.setattr(shell, "running_in_wsl", lambda: False)


def manager(db, fake):
    return TaskManager(db, Agent(db, Scheduler(db, random.Random(0)), None, fake.client()))


def tool_round(n=0):
    return sse(tool_calls=[{"name": "bash", "arguments": {"command": f"echo {n}"}}])


# -- step limit ------------------------------------------------------------------
async def test_task_must_conclude_at_the_step_limit(db, tmp_path):
    """At the step limit the turn is over its limit (ADR 0103): one message is
    appended and nothing before it changes, so the prompt cache still holds."""
    add_model(db, "m")
    db.set_setting("max_steps_task", 3)
    fake = FakeLLM({"m": [tool_round(1), tool_round(2), tool_round(3), sse("conclusion from what I have")]})
    tm = manager(db, fake)
    await tm.start()
    receipt = tm.submit("dig forever", str(tmp_path))
    task = await tm.wait(receipt, 5)
    assert task["status"] == "over_limit" and task["result"] == "conclusion from what I have"
    assert task["error"] == "Reached the limit of 3 steps."
    assert task["rounds"] == 4  # three steps with tools, then the conclusion
    last, before = fake.requests[-1], fake.requests[-2]
    assert all("tool_choice" not in r for r in fake.requests)  # never changed for the wrap-up
    assert last["tools"] == before["tools"] and last["messages"][0] == before["messages"][0]
    assert last["messages"][:len(before["messages"])] == before["messages"]  # the history before it is untouched
    assert "limit of 3 steps" in last["messages"][-1]["content"] and last["messages"][-1]["role"] == "user"
    assert [e["data"] for e in db.list_events(receipt) if e["type"] == "over_limit"] == [{"kind": "steps", "limit": 3}]
    await tm.stop()


async def test_model_that_ignores_the_limit_still_cannot_act(db, tmp_path):
    """A wrap-up that still calls tools gets them answered as not run and is
    asked once more; calling tools again leaves the turn without a conclusion."""
    add_model(db, "m")
    db.set_setting("max_steps_task", 1)
    fake = FakeLLM({"m": [tool_round(1), sse(tool_calls=[{"name": "bash", "arguments": {"command": "touch should_not_exist"}}])]})
    tm = manager(db, fake)
    await tm.start()
    task = await tm.wait(tm.submit("x", str(tmp_path)), 5)
    assert task["status"] == "over_limit" and task["result"] is None
    assert "limit of 1 steps" in task["error"] and "did not write a conclusion" in task["error"]
    assert not (tmp_path / "should_not_exist").exists() and task["tool_calls"] == 1
    assert len(fake.requests) == 3  # the step, the wrap-up, and the one more ask
    answered = fake.requests[2]["messages"][-1]
    assert answered["role"] == "tool" and answered["content"].startswith("Not run:")
    await tm.stop()


async def test_a_wrap_up_asked_once_more_can_still_conclude(db, tmp_path):
    add_model(db, "m")
    db.set_setting("max_steps_task", 1)
    touch = sse(tool_calls=[{"name": "bash", "arguments": {"command": "touch should_not_exist"}}])
    fake = FakeLLM({"m": [tool_round(1), touch, sse("what I found")]})
    tm = manager(db, fake)
    await tm.start()
    task = await tm.wait(tm.submit("x", str(tmp_path)), 5)
    assert task["status"] == "over_limit" and task["result"] == "what I found"
    assert task["error"] == "Reached the limit of 1 steps."
    assert not (tmp_path / "should_not_exist").exists()
    await tm.stop()


async def test_text_written_next_to_refused_tools_is_kept_as_the_conclusion(db, tmp_path):
    add_model(db, "m")
    db.set_setting("max_steps_task", 1)
    talk_and_touch = sse("so far: A holds", tool_calls=[{"name": "bash", "arguments": {"command": "touch x"}}])
    touch = sse(tool_calls=[{"name": "bash", "arguments": {"command": "touch x"}}])
    fake = FakeLLM({"m": [tool_round(1), talk_and_touch, touch]})
    tm = manager(db, fake)
    await tm.start()
    task = await tm.wait(tm.submit("x", str(tmp_path)), 5)
    assert task["status"] == "over_limit" and task["result"] == "so far: A holds"
    assert task["error"] == "Reached the limit of 1 steps."
    await tm.stop()

    # The second ask fails outright (an empty reply is a failed call): the text still stands.
    db.set_setting("auto_failover_models", 1)
    fake = FakeLLM({"m": [tool_round(1), talk_and_touch, sse("")]})
    tm = manager(db, fake)
    await tm.start()
    task = await tm.wait(tm.submit("x", str(tmp_path)), 5)
    assert task["status"] == "over_limit" and task["result"] == "so far: A holds"
    assert task["error"].startswith("Reached the limit of 1 steps. The wrap-up call failed:")
    await tm.stop()


async def test_a_failed_wrap_up_is_still_over_the_limit(db, tmp_path):
    add_model(db, "m")
    db.set_setting("max_steps_task", 1)
    db.set_setting("auto_failover_models", 1)
    fake = FakeLLM({"m": [tool_round(1), httpx.Response(500, text="down")]})
    tm = manager(db, fake)
    await tm.start()
    task = await tm.wait(tm.submit("x", str(tmp_path)), 5)
    assert task["status"] == "over_limit" and task["result"] is None
    assert task["error"].startswith("Reached the limit of 1 steps. The wrap-up call failed:")
    await tm.stop()


async def test_chat_has_its_own_limit_and_counts_per_message(db, tmp_path):
    add_model(db, "m")
    db.set_setting("max_steps_task", 50)
    db.set_setting("max_steps_chat", 2)
    fake = FakeLLM({"m": [tool_round(1), tool_round(2), sse("first reply"),   # message 1: hits the chat limit
                          tool_round(3), sse("second reply")]})                # message 2: counting starts again
    tm = manager(db, fake)
    await tm.start()
    sid = tm.create_session(str(tmp_path))
    first = await tm.wait(tm.send(sid, "one"), 5)
    assert first["status"] == "over_limit" and first["result"] == "first reply"
    assert "limit of 2 steps" in fake.requests[2]["messages"][-1]["content"]
    second = await tm.wait(tm.send(sid, "two"), 5)
    assert second["status"] == "succeeded" and second["result"] == "second reply" and second["rounds"] == 2
    assert all("tool_choice" not in r for r in fake.requests)
    await tm.stop()


async def test_zero_means_no_step_limit(db, tmp_path):
    add_model(db, "m")
    db.set_setting("max_steps_task", 0)
    fake = FakeLLM({"m": [tool_round(i) for i in range(8)] + [sse("done")]})
    tm = manager(db, fake)
    await tm.start()
    task = await tm.wait(tm.submit("x", str(tmp_path)), 10)
    assert task["result"] == "done" and task["rounds"] == 9 and all("tool_choice" not in r for r in fake.requests)
    await tm.stop()


# -- first-token timeout vs idle timeout --------------------------------------------
def stream(*steps):
    """Each step is bytes to send or a number of seconds to stay silent."""
    def responder(_body):
        class S(httpx.AsyncByteStream):
            async def __aiter__(self):
                for step in steps:
                    if isinstance(step, bytes):
                        yield step
                    else:
                        await asyncio.sleep(step)
        return httpx.Response(200, stream=S())
    return responder


TOKEN = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
DONE = b"data: [DONE]\n\n"
MODEL = {"id": 1, "model": "m", "base_url": "http://fake/v1", "api_key": "k"}


async def call(responder, **kw):
    fake = FakeLLM({"m": [responder]})
    async with fake.client() as client:
        return await llm.chat(MODEL, [{"role": "user", "content": "x"}], client=client, **kw)


async def test_slow_first_token_is_fine_within_its_own_timeout():
    # 0.6s of thinking would break a 0.2s idle timeout, but the first token has its own, longer one
    resp = await call(stream(0.6, TOKEN, DONE), idle_timeout=0.2, first_token_timeout=2)
    assert resp["message"]["content"] == "hi" and resp["timing"]["ttft_ms"] >= 500


async def test_first_token_timeout_fails_the_call():
    started = time.monotonic()
    with pytest.raises(llm.LLMError, match="no first token within 0.3s"):
        await call(stream(5, TOKEN, DONE), idle_timeout=0.1, first_token_timeout=0.3)
    assert time.monotonic() - started < 1.5


async def test_silence_after_output_started_uses_the_idle_timeout():
    with pytest.raises(llm.LLMError, match="stream went silent for 0.2s"):
        await call(stream(TOKEN, 2, TOKEN, DONE), idle_timeout=0.2, first_token_timeout=5)


async def test_keepalive_lines_do_not_count_as_first_token():
    with pytest.raises(llm.LLMError, match="no first token within 0.4s"):
        await call(stream(b": ping\n\n", 0.2, b": ping\n\n", 0.2, b": ping\n\n", 0.2, TOKEN, DONE),
                   idle_timeout=5, first_token_timeout=0.4)


async def test_requests_carry_the_client_identifier():
    seen: list[str] = []

    def responder(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers.get("user-agent", ""))
        return httpx.Response(200, content=TOKEN + DONE, headers={"content-type": "text/event-stream"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(responder)) as client:
        await llm.chat(MODEL, [{"role": "user", "content": "x"}], client=client)
    # its own name and version, never the HTTP library's
    assert seen == [f"mrouteagent/{__version__}"]


# -- glob ------------------------------------------------------------------------------
@pytest.fixture
def tree(tmp_path):
    (tmp_path / "src/app").mkdir(parents=True)
    (tmp_path / "src/app/Main.kt").write_text("package app\n\nfun main() {\n    println(\"hello\")\n}\n")
    (tmp_path / "src/app/Util.kt").write_text("fun helper() = 1\n// TODO: remove helper\n")
    (tmp_path / "README.md").write_text("# Project\nSay hello to the world.\n")
    (tmp_path / "node_modules/pkg").mkdir(parents=True)
    (tmp_path / "node_modules/pkg/index.kt").write_text("fun hello() = 2\n")
    (tmp_path / "blob.bin").write_bytes(b"hello\x00world")
    return ToolContext(cwd=str(tmp_path), settings={})


async def test_glob_finds_by_name_and_skips_dependency_dirs(tree):
    assert sorted((await search.glob({"pattern": "*.kt"}, tree)).split("\n")) == ["src/app/Main.kt", "src/app/Util.kt"]
    assert await search.glob({"pattern": "src/**/Main.*"}, tree) == "src/app/Main.kt"
    assert sorted((await search.glob({"pattern": "*.{kt,md}"}, tree)).split("\n")) == ["README.md", "src/app/Main.kt", "src/app/Util.kt"]
    assert await search.glob({"pattern": "*.kt", "path": "src/app", "limit": 1}, tree) != ""
    assert await search.glob({"pattern": "*.swift"}, tree) == "No files found."
    with pytest.raises(ToolError, match="Path not found"):
        await search.glob({"pattern": "*", "path": "nope"}, tree)


async def test_glob_lists_newest_first_and_reports_truncation(tree, tmp_path):
    import os
    os.utime(tmp_path / "src/app/Util.kt", (time.time() + 100, time.time() + 100))
    out = await search.glob({"pattern": "*.kt", "limit": 1}, tree)
    assert out.startswith("src/app/Util.kt") and "Showing 1 of 2 files" in out


def test_search_tools_are_builtin():
    names = [t.name for t in builtin_tools({})]
    assert "glob" in names and "grep" in names and "read" in names


# -- project instructions ---------------------------------------------------------------
def test_project_instructions_walk_up_to_the_repo_root(tmp_path):
    repo = tmp_path / "repo"
    (repo / "pkg/sub").mkdir(parents=True)
    (repo / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("outside the repo: must not be read")
    (repo / "AGENTS.md").write_text("Run tests with make test.")
    (repo / "pkg/CLAUDE.md").write_text("pkg uses tabs.")
    text = project_instructions(str(repo / "pkg/sub"))
    assert text.index("Run tests with make test.") < text.index("pkg uses tabs.")  # outermost first
    assert "outside the repo" not in text and text.startswith("<project_instructions>")
    assert project_instructions(str(tmp_path / "repo/.git")) != "" and project_instructions("/nonexistent-dir-xyz") == ""


def test_project_instructions_are_budgeted(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("a" * 30_000)
    (tmp_path / "CLAUDE.md").write_text("second file")
    text = project_instructions(str(tmp_path))
    assert "Truncated: showing 24000 of 30000 characters" in text and "budget for project instructions is used up" in text
    assert len(text) < 26_000


async def test_instructions_reach_the_model_and_can_be_switched_off(db, tmp_path):
    """ADR 0030: both instruction files reach the model of a conversation; each
    session switch turns its own source off."""
    (tmp_path / ".git").mkdir()
    (tmp_path / "AGENTS.md").write_text("Always use ripgrep-free search.")
    from mrouteagent.agent import system_instructions_file
    import os
    os.makedirs(os.path.dirname(system_instructions_file()), exist_ok=True)
    with open(system_instructions_file(), "w", encoding="utf-8") as f:
        f.write("System-wide rule: be terse.")
    add_model(db, "m")
    fake = FakeLLM({"m": [sse("ok")]})
    tm = manager(db, fake)
    await tm.start()
    session_id = tm.create_session(str(tmp_path))
    await tm.wait(tm.send(session_id, "x"), 5)
    first = fake.requests[0]["messages"][0]["content"]
    assert "Always use ripgrep-free search." in first and "<system_instructions>" in first
    assert "only reach outside it with an absolute path" in first \
        and "Shell: bash, starting in the working directory above" in first
    # Turn both off on the session: its next turn gets neither.
    db.update_session(session_id, options='{"project_instructions": false, "system_instructions": false}')
    await tm.wait(tm.send(session_id, "x"), 5)
    without = fake.requests[1]["messages"][0]["content"]
    assert "<project_instructions>" not in without and "<system_instructions>" not in without
    await tm.stop()


class _SystemServers:
    """Stands in for the system MCP servers: one tool."""
    def tools(self):
        return [("mcp__sys__lookup", {"type": "function", "function": {
            "name": "mcp__sys__lookup", "description": "Look up.",
            "parameters": {"type": "object", "properties": {}}}}, None, "lookup")]

    async def call(self, conn, tool, arguments):
        return "looked up", False


class _ProjectServers:
    """Stands in for the project MCP pool; records who asked for a connection."""
    def __init__(self):
        self.ensured = []

    async def ensure(self, cwd):
        self.ensured.append(cwd)

    def tools_for(self, cwd):
        return [("mcp__docs__search", {"type": "function", "function": {
            "name": "mcp__docs__search", "description": "Search docs.",
            "parameters": {"type": "object", "properties": {}}}}, None, "search")]

    async def call(self, conn, tool, arguments):
        return "found", False


def _project_with_everything(tmp_path, monkeypatch):
    """A repository with project MCP, a project skill and instruction files,
    plus a system skill and a system instruction file."""
    import mrouteagent.skills as skills_mod
    from mrouteagent.agent import system_instructions_file
    monkeypatch.setattr(skills_mod, "system_skills_dir", lambda: tmp_path / "data" / "skills")
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    (repo / "AGENTS.md").write_text("Project rule: tabs only.")
    (repo / "CLAUDE.md").write_text("Project rule: no force push.")
    (repo / ".mcp.json").write_text('{"mcpServers": {"docs": {"type": "http", "url": "http://127.0.0.1:9/mcp"}}}')
    for root, name in ((repo / ".claude/skills", "proj-skill"), (repo / ".agents/skills", "proj-skill-2"),
                       (tmp_path / "data/skills", "sys-skill")):
        (root / name).mkdir(parents=True)
        (root / name / "SKILL.md").write_text(f"---\nname: {name}\ndescription: about {name}\n---\nBody.")
    os.makedirs(os.path.dirname(system_instructions_file()), exist_ok=True)
    with open(system_instructions_file(), "w", encoding="utf-8") as f:
        f.write("System-wide rule: be terse.")
    return repo


async def test_an_agent_task_loads_nothing_from_the_project(db, tmp_path, monkeypatch):
    """ADR 0035: every AgentTask — over MCP, started by a conversation, created
    in the panel — gets the same: nothing of the project, and of the system
    only what the task settings switch on (nothing, out of the box)."""
    repo = _project_with_everything(tmp_path, monkeypatch)
    add_model(db, "m")

    def model(body):
        """The conversation's model starts one AgentTask and waits for it; every other turn just answers."""
        last = body["messages"][-1]
        call = lambda name, args: sse(tool_calls=[{"name": f"mcp__mrouteagent__{name}", "arguments": args}])
        if last["role"] == "user" and last["content"] == "delegate":
            return call("submit_tasks", {"tasks": [{"prompt": "child"}]})
        if last["role"] == "tool" and "\nids: " in "\n" + last["content"]:
            return call("wait", {"ids": json.loads(next(
                l for l in last["content"].splitlines() if l.startswith("ids: "))[5:])})
        return sse("ok")

    fake = FakeLLM({"m": [model]})
    project = _ProjectServers()
    agent = Agent(db, Scheduler(db), _SystemServers(), fake.client(), project)
    tm = TaskManager(db, agent)
    await tm.start()
    await tm.wait(tm.submit("over mcp", str(repo)), 5)
    await tm.wait(tm.submit("in the panel", str(repo), "panel", source="panel"), 5)
    assert project.ensured == []  # no project connection is opened for a task
    chat = tm.create_session(str(repo))
    # a batch started by that conversation, whose switches are all on
    done = await tm.wait(tm.send(chat, "delegate"), 5)
    assert done["status"] == "succeeded", (done.get("error"), done.get("result"))
    assert db.one("SELECT t.status FROM tasks t JOIN sessions s ON t.session_id = s.id "
                  "WHERE s.source = 'subtask'")["status"] == "succeeded"
    by_task = {r["messages"][-1]["content"]: r for r in fake.requests if r["messages"][-1]["role"] == "user"}
    tasks = [by_task["over mcp"], by_task["in the panel"], by_task["child"]]
    for request in tasks:
        prompt = request["messages"][0]["content"]
        names = [t["function"]["name"] for t in request["tools"]]
        assert "<project_instructions>" not in prompt and "tabs only" not in prompt and "force push" not in prompt
        assert "<system_instructions>" not in prompt and "<skills>" not in prompt
        assert not [n for n in names if n.startswith("mcp__")] and "load_skill" not in names
    # one prompt for all three: only the working directory would differ, and
    # the session id next to it (ADR 0054)
    import re as _re
    assert len({_re.sub(r"Session ID: \S+", "", r["messages"][0]["content"]) for r in tasks}) == 1
    assert [t["function"]["name"] for t in tasks[0]["tools"]] == [t["function"]["name"] for t in tasks[2]["tools"]]
    # the conversation itself is untouched: it has all of it
    parent = by_task["delegate"]
    parent_names = [t["function"]["name"] for t in parent["tools"]]
    assert "tabs only" in parent["messages"][0]["content"] and "proj-skill" in parent["messages"][0]["content"]
    assert "mcp__docs__search" in parent_names and "mcp__sys__lookup" in parent_names
    assert project.ensured == [str(repo)]
    await tm.stop()


async def test_the_task_settings_switch_the_system_side_on(db, tmp_path, monkeypatch):
    """ADR 0035: three independent task settings, each for one system-level
    source; the project's stay out whatever they say, and the switches of the
    conversation that started an AgentTask are not handed down."""
    repo = _project_with_everything(tmp_path, monkeypatch)
    add_model(db, "m")
    fake = FakeLLM({"m": [sse("ok")]})
    agent = Agent(db, Scheduler(db), _SystemServers(), fake.client(), _ProjectServers())
    tm = TaskManager(db, agent)
    await tm.start()

    async def task():
        await tm.wait(tm.submit("x", str(repo)), 5)
        request = fake.requests[-1]
        return request["messages"][0]["content"], [t["function"]["name"] for t in request["tools"]]

    db.set_setting("task_system_mcp", True)
    prompt, names = await task()
    assert "mcp__sys__lookup" in names and "mcp__docs__search" not in names
    assert "load_skill" not in names and "<system_instructions>" not in prompt
    db.set_setting("task_system_mcp", False)
    db.set_setting("task_system_skills", True)
    prompt, names = await task()
    assert "- sys-skill: about sys-skill" in prompt and "proj-skill" not in prompt
    skill_tool = next(t for t in fake.requests[-1]["tools"] if t["function"]["name"] == "load_skill")
    assert skill_tool["function"]["parameters"]["properties"]["name"]["enum"] == ["sys-skill"]
    assert not [n for n in names if n.startswith("mcp__")] and "<system_instructions>" not in prompt
    db.set_setting("system_skills_off", ["sys-skill"])  # switched off on the System skills page
    prompt, names = await task()
    assert "<skills>" not in prompt and "load_skill" not in names
    db.set_setting("system_skills_off", [])
    db.set_setting("task_system_skills", False)
    db.set_setting("task_system_instructions", True)
    prompt, names = await task()
    assert "System-wide rule: be terse." in prompt and "<project_instructions>" not in prompt
    assert "<skills>" not in prompt and not [n for n in names if n.startswith("mcp__")]
    # a task never gets the task tools, system MCP on or not
    db.set_setting("task_system_mcp", True)
    await tm.wait(tm.submit("panel", str(repo), "panel", source="panel"), 5)
    assert "mcp__mrouteagent__submit_tasks" not in [t["function"]["name"] for t in fake.requests[-1]["tools"]]
    await tm.stop()


def test_a_task_session_stores_no_scan_of_the_project(db, tmp_path, monkeypatch):
    """ADR 0035: creating a task session reads neither the project's skills nor
    its .mcp.json; a conversation still caches both."""
    repo = _project_with_everything(tmp_path, monkeypatch)
    tm = TaskManager(db, Agent(db, Scheduler(db), None))
    for source in ("mcp", "subtask", "panel"):
        assert db.get_session(tm.create_session(str(repo), source=source))["options"] == "{}"
    cached = json.loads(db.get_session(tm.create_session(str(repo)))["options"])
    assert {s["name"] for s in cached["_skills"]} >= {"proj-skill", "sys-skill"} and "docs" in cached["_project_mcp"]


# -- shells ------------------------------------------------------------------------------
def test_shell_notes_explain_the_two_windows_shells():
    both = shell_notes("D:\\Work\\proj", ["read", "powershell", "bash"])
    assert "powershell runs natively on Windows" in both and "bash runs inside WSL" in both
    assert "/mnt/d/Work/proj" in both and "D:\\Work\\proj" in both and "take Windows paths" in both
    assert "no bash" in shell_notes("C:\\x", ["read", "powershell"])
    assert shell_notes("/home/me", ["read", "bash"]) == \
        "Shell: bash, starting in the working directory above; each call is a fresh shell, so `cd` does not carry over."
    assert wsl_path("C:\\Users\\me\\a b") == "/mnt/c/Users/me/a b"


def test_shell_notes_list_probed_versions():
    note = shell_notes("/home/me", ["read", "bash"], {"node": "22.12.0", "python3": "3.12.4"})
    assert note.startswith(
        "Shell: bash, starting in the working directory above; each call is a fresh shell, so `cd` "
        "does not carry over.\nRuntime versions: ")
    assert "node 22.12.0" in note and "python3 3.12.4" in note


def test_parse_probe_programs():
    from mrouteagent.tools.shell import parse_probe_programs

    assert parse_probe_programs("java, node ,  python\npython") == ["java", "node", "python"]
    assert parse_probe_programs("") == []
    assert parse_probe_programs(None) == []


def test_probe_versions_extracts_the_bare_version_number():
    from mrouteagent.tools import shell

    m = shell._VERSION_RE.search("git version 2.53.0 (something)\nmore")
    assert m and m.group(0) == "2.53.0"
    assert not shell._VERSION_RE.search("no version here")


async def test_probe_versions_skips_missing_programs():
    from mrouteagent.tools import shell

    missing = "no-such-command-mrouteagent-xyz"
    versions = await shell.probe_versions(["python3", missing])
    assert missing not in versions and versions.get("python3")
    assert shell.cached_versions() == versions  # the prompt reads the same result
    await shell.probe_versions([])  # an empty list clears the Runtime line
    assert shell.cached_versions() == {}


def test_windows_paths_are_mapped_when_the_service_runs_in_wsl(monkeypatch):
    from mrouteagent.tools import shell

    monkeypatch.setattr(shell, "running_in_wsl", lambda: True)
    assert shell.local_cwd("D:\\work\\proj") == "/mnt/d/work/proj"
    assert shell.local_cwd("c:/Users/me") == "/mnt/c/Users/me"
    assert shell.local_cwd("/home/me/proj") == "/home/me/proj"      # Linux paths pass through
    note = shell.shell_notes("/mnt/d/x", ["read", "bash"])
    assert "D:\\ → /mnt/d" in note and "via interop" in note  # ADR 0068
    monkeypatch.setattr(shell, "running_in_wsl", lambda: False)
    assert shell.local_cwd("D:\\work\\proj") == "D:\\work\\proj"  # elsewhere nothing is rewritten
    assert shell.shell_notes("/home/me", ["read", "bash"]) == (
        "Shell: bash, starting in the working directory above; each call is a fresh shell, so `cd` does not carry over.")


# -- skills of the working directory, and a session's switches ------------------

def _skill(root, name, description, where=".claude/skills", body="Do the thing."):
    d = root / where / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n{body}\n", encoding="utf-8")
    return d / "SKILL.md"


def test_skills_come_from_the_working_directory_up_to_the_repository_root(tmp_path, monkeypatch):
    from mrouteagent import skills

    home = tmp_path / "home"
    repo = home / "repo"
    work = repo / "pkg"
    work.mkdir(parents=True)
    (repo / ".git").mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    # system skills live in the service's own directory, not in the home one
    system_dir = tmp_path / "system"
    monkeypatch.setattr(skills, "SYSTEM_SKILLS_ROOT", str(system_dir))
    _skill(home, "personal", "a skill of the person, not of a project")  # never read
    _skill(repo, "release", "how to cut a release")
    _skill(repo, "lint", "the outer one")
    inner = _skill(work, "lint", "the inner one", where=".agents/skills")
    (work / ".claude" / "skills" / "folded").mkdir(parents=True)
    (work / ".claude" / "skills" / "folded" / "SKILL.md").write_text(
        '---\ndescription: >\n  spread over\n  two lines\nallowed-tools: [read]\n---\n', encoding="utf-8")

    found = {s["name"]: s for s in skills.discover(str(work), system=False)}
    assert sorted(found) == ["folded", "lint", "release"]  # project skills only
    assert found["lint"]["description"] == "the inner one" and found["lint"]["path"] == str(inner)
    assert found["folded"]["description"] == "spread over two lines"  # named after its directory
    # outside a repository only the directory itself counts as a project level
    loose = home / "loose" / "deep"
    loose.mkdir(parents=True)
    _skill(home / "loose", "above", "one level up, no repository")
    assert skills.discover(str(loose), system=False) == []
    # system skills come from the system directory and follow everywhere
    _skill(system_dir, "greet", "how to greet", where="")  # directly under the system root
    everything = {s["name"]: s for s in skills.discover(str(work))}
    assert sorted(everything) == ["folded", "greet", "lint", "release"]
    assert everything["greet"]["system"] is True and everything["lint"]["system"] is False
    assert skills.system_skills() == [everything["greet"]]
    assert [(s["name"], s["system"]) for s in skills.discover(str(loose))] == [("greet", True)]
    assert skills.discover(str(home), system=False) == []
    assert [s["name"] for s in skills.discover(str(home))] == ["greet"]
    # the home directory's skills are never picked up, at any level
    assert "personal" not in {s["name"] for s in skills.discover(str(work))}


def test_skills_are_listed_in_the_prompt_unless_switched_off(db, tmp_path, monkeypatch):
    from mrouteagent.agent import system_prompt

    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no system skills in the way
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    path = _skill(tmp_path, "release", "how to cut a release")
    _skill(tmp_path, "lint", "how to lint")
    prompt = system_prompt(db, "chat", str(tmp_path), ["read"])
    assert "<skills>" in prompt and "- release: how to cut a release" in prompt and "`load_skill` tool" in prompt
    assert "Do the thing." not in prompt and str(path) not in prompt  # the model loads it when it needs it
    one_off = system_prompt(db, "chat", str(tmp_path), ["read"], {"skills_off": ["release"]})
    assert "- lint: how to lint" in one_off and "release" not in one_off
    assert "<skills>" not in system_prompt(db, "chat", str(tmp_path), ["read"], {"skills": False})
    assert "<skills>" not in system_prompt(db, "chat", str(tmp_path / ".claude"), ["read"])  # none there


def test_the_rules_tell_the_model_to_scan_the_skills_before_the_work():
    from mrouteagent.defaults import DEFAULT_SYSTEM_PROMPT

    rules = DEFAULT_SYSTEM_PROMPT.split("<rules>")[1].split("</rules>")[0]
    # the scan is a rule (the skills section says the rules win), and it names the tool
    assert "scan them before you start on the work itself" in rules and "`load_skill`" in rules
    # it sits before the look-at-the-code rule it competes with, not after it
    assert (rules.index("scan them before you start")
            < rules.index("Before changing anything, look first"))
    # and it stays conditional on the turn having skills: a turn without them has no tool to call
    assert any(line.startswith("- When the turn lists skills to load") for line in rules.splitlines())


def _switches(options: dict) -> dict:
    """A session's options reduced to the switches these tests assert on:
    without the cached scan results (underscore keys) or the switches of
    other features (schedules)."""
    keep = ("project_mcp", "system_mcp", "skills", "system", "skills_off")
    return {k: options[k] for k in keep if k in options}


def test_session_switches_for_mcp_and_skills(tmp_path, monkeypatch):
    from starlette.testclient import TestClient

    from mrouteagent.app import State, create_app

    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no system skills in the way
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    _skill(tmp_path, "release", "how to cut a release")
    _skill(tmp_path, "lint", "how to lint")
    state = State(tmp_path / "panel.db")
    token = state.db.new_default_token
    with TestClient(create_app(state), headers={"Authorization": f"Bearer {token}"}) as client:
        sid = client.post("/api/sessions", json={"cwd": str(tmp_path)}).json()["id"]
        assert _switches(client.get(f"/api/sessions/{sid}").json()["options"]) == \
            {"project_mcp": True, "system_mcp": True, "skills": True, "system": True, "skills_off": []}
        info = client.get(f"/api/sessions/{sid}/info").json()
        assert "mcp__mrouteagent__submit_tasks" in info["tools"] and "- lint: how to lint" in info["system_prompt"]

        assert client.put(f"/api/sessions/{sid}", json={"system_mcp": False, "skills_off": ["lint"]}).status_code == 200
        assert [(s["name"], s["enabled"]) for s in client.get(f"/api/sessions/{sid}/skills").json()] == [
            ("lint", False), ("release", True)]
        info = client.get(f"/api/sessions/{sid}/info").json()
        # the system MCP switch takes the system servers' tools away, not the
        # task tools: those follow the sub-agents switch alone (ADR 0014,
        # revised). The project switch stays on (but the folder has no
        # .mcp.json, so no tools from it)
        assert [t for t in info["tools"] if t.startswith("mcp__")] == [
            "mcp__mrouteagent__submit_tasks", "mcp__mrouteagent__wait", "mcp__mrouteagent__status",
            "mcp__mrouteagent__cancel", "mcp__mrouteagent__generate_conclusion"]
        assert "read" in info["tools"]
        assert "- release:" in info["system_prompt"] and "- lint:" not in info["system_prompt"]
        assert "<parallel_tasks>" in info["system_prompt"]

        # one switch at a time: the others stay as they were
        client.put(f"/api/sessions/{sid}", json={"skills": False})
        assert _switches(client.get(f"/api/sessions/{sid}").json()["options"]) == \
            {"project_mcp": True, "system_mcp": False, "skills": False, "system": True, "skills_off": ["lint"]}
        assert "<skills>" not in client.get(f"/api/sessions/{sid}/info").json()["system_prompt"]

        # the next conversation in the directory starts from the system defaults
        # again (ADR 0025): the switches this conversation left with the folder
        # are kept there, but no new session reads them
        again = client.post("/api/sessions", json={"cwd": str(tmp_path)}).json()
        assert _switches(again["options"]) == \
            {"project_mcp": True, "system_mcp": True, "skills": True, "system": True, "skills_off": []}
        other = tmp_path / "other"
        other.mkdir()
        opts = client.post("/api/sessions", json={"cwd": str(other)}).json()["options"]
        assert opts["project_mcp"] is True and opts["system_mcp"] is True


def test_skill_switches_are_left_with_the_project(tmp_path, monkeypatch):
    """Session switches live on the session alone (ADR 0025): editing one
    session's switches writes nothing to the folder, and neither that session
    nor a new one in the same directory leaks them anywhere."""
    from starlette.testclient import TestClient

    from mrouteagent.app import State, create_app

    monkeypatch.setenv("HOME", str(tmp_path / "home"))  # no system skills in the way
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    _skill(tmp_path, "lint", "how to lint")
    other = tmp_path / "other"
    other.mkdir()
    state = State(tmp_path / "panel.db")
    token = state.db.new_default_token
    with TestClient(create_app(state), headers={"Authorization": f"Bearer {token}"}) as client:
        sid = client.post("/api/sessions", json={"cwd": str(tmp_path)}).json()["id"]
        client.put(f"/api/sessions/{sid}", json={"skills_off": ["lint"], "system": False})
        # the switches stay on the session; the folder gets no record at all
        assert _switches(client.get(f"/api/sessions/{sid}").json()["options"]) == \
            {"project_mcp": True, "system_mcp": True, "skills": True, "system": False, "skills_off": ["lint"]}
        assert state.db.get_project(str(tmp_path)) is None
        # a new conversation there starts from the system defaults
        assert _switches(client.post("/api/sessions", json={"cwd": str(tmp_path)}).json()["options"]) == \
            {"project_mcp": True, "system_mcp": True, "skills": True, "system": True, "skills_off": []}
        # another directory is no different
        assert _switches(client.post("/api/sessions", json={"cwd": str(other)}).json()["options"]) == \
            {"project_mcp": True, "system_mcp": True, "skills": True, "system": True, "skills_off": []}


def test_the_system_switch_removes_the_home_skills(db, tmp_path, monkeypatch):
    from mrouteagent import skills
    from mrouteagent.agent import system_prompt

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setattr(skills, "SYSTEM_SKILLS_ROOT", str(tmp_path / "system"))
    _skill(tmp_path / "system", "greet", "how to greet", where="")  # directly under the system root
    prompt = system_prompt(db, "chat", str(tmp_path), ["read"], {"system": True})
    assert "- greet: how to greet" in prompt
    # the skill tool knows it too, and so does /name in a message
    assert [s["name"] for s in skills.enabled(str(tmp_path), None)] == ["greet"]
    assert skills.attach("/greet hi", str(tmp_path))[1]

    # the session's own switch leaves the system skills out entirely
    assert "<skills>" not in system_prompt(db, "chat", str(tmp_path), ["read"], {"system": False})
    assert skills.enabled(str(tmp_path), {"system": False}) == []
    assert skills.attach("/greet hi", str(tmp_path), {"system": False})[1] == []


async def test_message_starting_with_a_skill_name_gets_the_skill_attached(db, tmp_path, monkeypatch):
    import random

    from conftest import FakeLLM, add_model, sse
    from mrouteagent import skills
    from mrouteagent.agent import Agent
    from mrouteagent.scheduler import Scheduler
    from mrouteagent.tasks import TaskManager

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / ".git").mkdir()
    _skill(tmp_path, "release", "how to cut a release", body="Tag first, then publish.")
    _skill(tmp_path, "lint", "how to lint", body="Run the linter.")
    found = skills.discover(str(tmp_path))
    names = lambda text: [s["name"] for s in skills.mentioned(text, found)]
    assert names("/release v2") == ["release"] and names("  /lint") == ["lint"]
    for other in ("/linter x", "/release/notes.md", "see /release", "/unknown x", "release"):
        assert names(other) == []  # only a whole known name at the very start

    add_model(db, "m")
    fake = FakeLLM({"m": [sse("done"), sse("ok")]})
    tm = TaskManager(db, Agent(db, Scheduler(db, random.Random(0)), None, fake.client()))
    await tm.start()
    sid = tm.create_session(str(tmp_path))
    db.update_session(sid, options='{"skills": false}')  # naming a skill works with the switch off
    first = tm.send(sid, "/release version 2")
    await tm.wait(first, 5)
    sent = fake.requests[0]["messages"][-1]["content"]
    assert sent.startswith("/release version 2") and "Tag first, then publish." in sent
    assert '<skill name="release"' in sent and "Run the linter." not in sent
    event = next(e for e in db.list_events(first) if e["type"] == "skills_attached")
    assert [s["name"] for s in event["data"]["skills"]] == ["release"]
    assert db.get_task(first)["instruction"] == "/release version 2"  # what the person typed stays as typed
    second = tm.send(sid, "thanks")  # no skill named: nothing attached, the earlier one stays in the history
    await tm.wait(second, 5)
    assert "requested_skills" not in fake.requests[1]["messages"][-1]["content"]
    assert "Tag first, then publish." in fake.requests[1]["messages"][1]["content"]
    assert not [e for e in db.list_events(second) if e["type"] == "skills_attached"]
    await tm.stop()


async def test_model_loads_a_skill_with_the_skill_tool(db, tmp_path, monkeypatch):
    import random

    from conftest import FakeLLM, add_model, sse
    from mrouteagent.agent import Agent
    from mrouteagent.scheduler import Scheduler
    from mrouteagent.tasks import TaskManager

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / ".git").mkdir()
    path = _skill(tmp_path, "release", "how to cut a release", body="Tag first, then publish.")
    _skill(tmp_path, "lint", "how to lint")
    add_model(db, "m")
    fake = FakeLLM({"m": [
        sse(tool_calls=[{"name": "load_skill", "arguments": {"name": "release"}}]),
        sse(tool_calls=[{"name": "load_skill", "arguments": {"name": "nope"}}]),
        sse("released"), sse("plain"),
    ]})
    tm = TaskManager(db, Agent(db, Scheduler(db, random.Random(0)), None, fake.client()))
    await tm.start()
    sid = tm.create_session(str(tmp_path))
    first = tm.send(sid, "please cut version 2")
    assert (await tm.wait(first, 5))["result"] == "released"
    tool = next(t for t in fake.requests[0]["tools"] if t["function"]["name"] == "load_skill")
    assert tool["function"]["parameters"]["properties"]["name"]["enum"] == ["lint", "release"]
    loaded, unknown = [e["data"] for e in db.list_events(first) if e["type"] == "tool_result"]
    assert not loaded["is_error"] and "Tag first, then publish." in loaded["output"]
    assert "description: how to cut" not in loaded["output"]  # the front matter is left out
    assert f"Base directory of this skill: {path.parent}" in loaded["output"]
    assert unknown["is_error"] and "Available skills: lint, release" in unknown["output"]
    # with the skills switched off there is no tool to call
    db.update_session(sid, options='{"skills": false}')
    await tm.wait(tm.send(sid, "again"), 5)
    assert "load_skill" not in [t["function"]["name"] for t in fake.requests[-1]["tools"]]
    await tm.stop()
