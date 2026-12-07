from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable


class ToolError(Exception):
    """A tool call that failed; the message goes back to the model as the tool result."""


@dataclass
class ToolContext:
    cwd: str
    settings: dict[str, Any]
    # The TaskManager this turn runs in, and the task row of the turn itself.
    # Only the task tools use them; the loose typing avoids a circular
    # import (the TaskManager builds on the Agent, which hands out this context).
    manager: Any = None
    task: dict = field(default_factory=dict)
    # The turn's images (attachments.TurnImages, ADR 0053): view_image reads
    # the model in use and the store from it.
    images: Any = None
    # The service's Database, for the tools that keep records of their own (a
    # generation job, ADR 0091); a context built without one has None.
    db: Any = None
    # Deferred downstream MCP tool state for this turn (populated by Agent.toolset
    # when downstream MCP tools exceed mcp_defer_threshold).
    mcp_deferred: dict[str, Any] | None = None
    # Fingerprints of files read/written in this turn (normalized path -> (mtime_ns, size, sha1))
    # to detect stale reads / concurrent overwrites before mutating files on disk.
    read_fingerprints: dict[str, tuple[int, int, str]] = field(default_factory=dict)


@dataclass
class ToolResult:
    """A tool's output that comes with images: `images` are attachment ids,
    sent with the tool result as the history's `_images` (ADR 0053). A tool
    that returns only text returns a plain string."""
    text: str
    images: list[str] = field(default_factory=list)


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    handler: Callable[[dict, ToolContext], Awaitable[str]]

    def schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
