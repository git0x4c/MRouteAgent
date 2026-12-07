"""Model selection: tiers, random choice within a tier, cooldown, and a
per-model cap on calls in flight.

How the best tier is found follows an order mode, the system settings
`model_sort_chat` / `model_sort_task`:

- "low": a smaller tier number is tried first.
- "high" (the chat default): a larger tier number is tried first.
- "usage" (ADR 0063): the model with the most exchanges is tried first - 沟通次数：
  人发出的对话消息由同一个模型接到尾、以完成或取消结束的轮数. A model with
  no exchange counts 0 and ties with the others at the bottom.
- "speed" (the task default): the model with the highest measured generation
  speed (output tokens per second) is tried first.
- "delivery" (ADR 0050, 0052): the model whose delivered turns took the least
  wall-clock time on average is tried first. A delivered turn is timed from the
  moment it started to run to its final call, and counts when it ran on a single
  model, waited for no slot and made at least one tool call; a failed call
  retried on that same model is included. A model with no delivery data -
  including one that only ever answered directly - ranks last.
- "random" (ADR 0033): every available model is one tier, so the draw is
  uniform over all of them. Tasks follow it, and so do the sentinel session and
  the integration sessions: they draw afresh every turn, never staying on the
  model of the turn before. A chat conversation never follows it: "random" for
  a conversation is a one-shot draw that pins a model (`draw`).

The tier is a number set by a person; models with the same tier form one tier.
In the usage/speed/delivery modes each model's exchange count, measured speed or
average delivery time acts as its rank instead, and models that tie form a
tier. They are added up over every session that exists, once every six hours,
and kept in between: a draw never scans the tables, and a turn or call made
since the last pass does not count yet (ADR 0038). Selection takes the
best tier that still has an available model and picks one of them at random. A chat
session that pins a model does not come here at all: the agent talks with that
model alone and only retries it.

A model may also carry a concurrency limit (0 means no limit): how many of its
calls may run at once. Selection passes over a model at its limit while some
other model has a free slot; a call that still lands on a full model is
switched away at once by the agent (no cooldown, nothing failed), and waits for
a slot only when no model has one left.
"""

from __future__ import annotations

import asyncio
import random
import time

from .db import Database

USAGE_REFRESH_S = 6 * 3600  # wall-clock hours between the full passes over the ranks (ADR 0038)


class Scheduler:
    def __init__(self, db: Database, rng: random.Random | None = None):
        self.db = db
        self.rng = rng or random.Random()
        # Calls in flight per model id, plus a "slot freed" signal per model
        # for callers waiting at a full model's concurrency limit.
        self.in_flight: dict[int, int] = {}
        self._slots: dict[int, asyncio.Event] = {}
        # Consecutive failure streak per model id for exponential cooldown backoff.
        self._consecutive_failures: dict[int, int] = {}
        # Exchange counts (ADR 0063), speeds and delivery averages per model
        # label, as of the last full pass.
        self._usage: tuple[dict[str, int], dict[str, float], dict[str, float]] | None = None
        self._usage_at = 0.0

    # -- usage and speed ranks -----------------------------------------------
    def refresh_usage(self) -> None:
        """Add the exchange counts, speeds and delivery averages up afresh, over
        the whole tables."""
        self._usage = (self.db.model_exchange_counts(), self.db.model_speeds(),
                       self.db.model_delivery_averages())
        self._usage_at = time.time()

    def _usage_ranks(self) -> tuple[dict[str, int], dict[str, float], dict[str, float]]:
        """The kept counts and speeds; added up on first use and again once
        they are six hours old, should the timed pass not have come round. The
        age is wall-clock (`time.time()`), so a suspended machine's hours count
        toward the six."""
        if self._usage is None or time.time() - self._usage_at >= USAGE_REFRESH_S:
            self.refresh_usage()
        return self._usage

    # -- concurrency cap ----------------------------------------------------
    def limit(self, model: dict) -> int:
        return max(0, int(model.get("concurrency") or 0))

    def full(self, model: dict | None) -> bool:
        if model is None:
            return False
        cap = self.limit(model)
        return cap > 0 and self.in_flight.get(model["id"], 0) >= cap

    def take(self, model: dict) -> bool:
        """Count one more call on this model; False when it is at its limit."""
        if self.full(model):
            return False
        self.in_flight[model["id"]] = self.in_flight.get(model["id"], 0) + 1
        return True

    async def wait_slot(self, model: dict) -> None:
        """Wait for a slot on a full model, then count this call on it."""
        while self.full(model):
            event = self._slots.setdefault(model["id"], asyncio.Event())
            await event.wait()
            event.clear()
        self.take(model)

    def release(self, model: dict) -> None:
        used = self.in_flight.get(model["id"], 0)
        if used <= 1:
            self.in_flight.pop(model["id"], None)
        else:
            self.in_flight[model["id"]] = used - 1
        event = self._slots.get(model["id"])
        if event is not None:
            event.set()  # wake whoever waits; they re-check against the new count

    def notify(self, model_id: int) -> None:
        """A model's cap may have changed; let waiters re-check it."""
        event = self._slots.get(model_id)
        if event is not None:
            event.set()

    # -- selection ----------------------------------------------------------
    def available(self, vision: bool = False, context_needed: int = 0,
                  exclude_ids: set[int] | None = None) -> list[dict]:
        """The models a draw may land on. `vision` keeps the vision models only:
        a turn whose message carries images uses nothing else (ADR 0053).
        `context_needed` skips models whose window cannot hold the current
        context at the compaction threshold; passing 0 leaves that check out.
        `exclude_ids` skips models already rotated away from this turn."""
        now = time.time()
        return [
            m
            for m in self.db.list_models()
            if m["enabled"] and m["provider_enabled"] and m["cooldown_until"] <= now
            and (m.get("vision") or not vision)
            and m["context_window"] >= context_needed
            and m["id"] not in (exclude_ids or ())
        ]

    def has_vision(self) -> bool:
        """Whether any enabled model takes images, cooling down or not (ADR 0053)."""
        return any(m["enabled"] and m["provider_enabled"] and m.get("vision") for m in self.db.list_models())

    def usable(self, model: dict | None) -> bool:
        if model is None:
            return False
        now = time.time()
        return model["enabled"] and model["provider_enabled"] and model["cooldown_until"] <= now

    # -- order modes --------------------------------------------------------
    # The orders a chat session (and `model_sort_chat`) may follow, and the
    # ones `model_sort_task` may: tasks add "random" (ADR 0033).
    SORT_ORDERS = ("low", "high", "usage", "delivery", "speed")
    TASK_ORDERS = ("random", *SORT_ORDERS)

    def _resolve_order(self, order: str | None) -> str:
        """The order mode a draw follows: the caller's choice when it is one of
        the known modes, else the saved setting. With nothing saved the
        built-in default of `model_sort_chat`, "high", decides."""
        if order in self.TASK_ORDERS:
            return order
        if self.db.has_setting("model_sort_chat"):
            saved = self.db.get_setting("model_sort_chat")
            if isinstance(saved, str) and saved in self.SORT_ORDERS:
                return saved
        return "high"

    def _ranks(self, candidates: list[dict], order: str) -> dict[int, float]:
        """A rank per model: its tier, or in the usage/speed/delivery modes its
        exchange count, measured speed or delivery time, looked up by the
        "provider/model" label. A model with no data ranks below every model
        that has some; in the usage mode that is simply 0 exchanges (ADR 0063)."""
        if order == "random":  # no ranking at all: everyone ties, the draw is uniform
            return {m["id"]: 0.0 for m in candidates}
        if order in ("low", "high"):
            return {m["id"]: float(m["tier"]) for m in candidates}
        if order == "usage":
            counts = self._usage_ranks()[0]
            return {m["id"]: float(counts.get(f"{m['provider_name']}/{m['model']}", 0)) for m in candidates}
        if order == "delivery":
            avgs = self._usage_ranks()[2]
            return {m["id"]: self._delivery_rank(avgs, m) for m in candidates}
        speeds = self._usage_ranks()[1]
        return {m["id"]: speeds.get(f"{m['provider_name']}/{m['model']}", -1.0) for m in candidates}

    @staticmethod
    def _delivery_rank(avgs: dict[str, float], m: dict) -> float:
        """A model's rank in the delivery order: its average milliseconds per
        delivered turn, shorter first. No delivery data ranks last, behind
        every model that has some (ADR 0052)."""
        avg = avgs.get(f"{m['provider_name']}/{m['model']}")
        return avg if avg and avg > 0 else float("inf")

    def _best_tier(self, candidates: list[dict], order: str | None = None) -> float:
        """The tier a draw is made from: the first one tried. Which rank is the
        best follows the order mode - the smallest or largest tier number, the
        most exchanges, the highest speed, or the shortest delivery time."""
        mode = self._resolve_order(order)
        ranks = self._ranks(candidates, mode)
        values = list(ranks.values())
        return min(values) if mode in ("low", "delivery") else max(values)

    def _pick_from(self, candidates: list[dict], order: str | None = None) -> dict | None:
        if not candidates:
            return None
        best = self._best_tier(candidates, order)
        mode = self._resolve_order(order)
        ranks = self._ranks(candidates, mode)
        return self.rng.choice([m for m in candidates if ranks[m["id"]] == best])

    def _free(self, models: list[dict]) -> list[dict]:
        return [m for m in models if not self.full(m)]

    def pick(self, last_id: int = 0, order: str | None = None, vision: bool = False,
             context_needed: int = 0, exclude_ids: set[int] | None = None) -> dict | None:
        """The model for a new task, or the next one after a failure.

        `last_id` is the model the chat session used last. When it is free and
        sits in the tier the draw would be made from, it is picked instead of a
        random member of that tier, so the next turn hits the same prompt cache.
        It never outranks a better tier: the order stays the user's call. The
        random order skips this: it is asked for to draw afresh every turn.
        `vision` draws from the vision models only (ADR 0053); `context_needed`
        skips models too small for the current context (ADR 0102).
        """
        available = self.available(vision, context_needed, exclude_ids)
        free = self._free(available)
        mode = self._resolve_order(order)
        if last_id and free and mode != "random":
            ranks = self._ranks(free, mode)
            best = min(ranks.values()) if mode in ("low", "delivery") else max(ranks.values())
            for m in free:
                if m["id"] == last_id and ranks[m["id"]] == best:
                    return m
        return self._pick_from(free, order) or self._pick_from(available, order)

    def draw(self) -> dict | None:
        """One model drawn uniformly from the enabled ones that are not cooling
        down — the "random" choice of a new conversation (ADR 0033), which is
        then pinned. Free slots are not looked at: a pinned model waits for one."""
        available = self.available()
        return self.rng.choice(available) if available else None

    def pick_free(self, order: str | None = None, vision: bool = False) -> dict | None:
        """The best-tier model that has a free concurrency slot, or None."""
        return self._pick_from(self._free(self.available(vision)), order)

    def pick_larger(self, context_window: int, order: str | None = None, vision: bool = False) -> dict | None:
        """A model with a larger context window than the current one (escalation)."""
        bigger = [m for m in self.available(vision) if m["context_window"] > context_window]
        return self._pick_from(self._free(bigger), order) or self._pick_from(bigger, order)

    def pick_cooling(self, order: str | None = None, vision: bool = False) -> dict | None:
        """The model to retry when none is available: the enabled one that failed
        longest ago, so repeated retries go round the models instead of hammering one."""
        enabled = [m for m in self.db.list_models() if m["enabled"] and m["provider_enabled"]
                   and (m.get("vision") or not vision)]
        mode = self._resolve_order(order)
        # The secondary key follows the order mode, so the round-robin walks the
        # models in the order they would be tried in.
        if mode == "random":
            second = lambda m: self.rng.random()
        elif mode == "usage":
            counts = self._usage_ranks()[0]
            second = lambda m: -counts.get(f"{m['provider_name']}/{m['model']}", 0)
        elif mode == "delivery":
            avgs = self._usage_ranks()[2]
            second = lambda m: self._delivery_rank(avgs, m)
        elif mode == "speed":
            speeds = self._usage_ranks()[1]
            second = lambda m: -speeds.get(f"{m['provider_name']}/{m['model']}", -1.0)
        else:
            flip = mode == "high"
            second = lambda m: -m["tier"] if flip else m["tier"]
        return min(enabled, key=lambda m: (m["cooldown_until"], second(m)), default=None)

    # -- cooldown -----------------------------------------------------------
    def record_success(self, model_id: int) -> None:
        """Reset a model's consecutive failure streak after a successful call."""
        self._consecutive_failures.pop(model_id, None)

    def cooldown_seconds(self, model_id: int, status: int | None = None,
                         retry_after: float | None = None) -> float:
        """Compute tiered cooldown duration (seconds) based on HTTP status and failure streak.

        - 400 / 422 (bad request / validation / context shape): 0s (never poison a healthy
          model globally for a single turn's bad payload).
        - 429 (rate limit): honors Retry-After header when present, else short exponential
          backoff starting at 30s (30s -> 60s -> 120s ... capped by `cooldown_s`).
        - 5xx (transient upstream error): short exponential backoff starting at 60s
          (60s -> 120s -> 240s ... capped by `cooldown_s`).
        - 401 / 403 / other 4xx / exhausted network retries: full `cooldown_s`.
        """
        if status in (400, 422):
            return 0.0
        cap = max(0.0, float(self.db.get_setting("cooldown_s")))
        streak = self._consecutive_failures.get(model_id, 0) + 1
        self._consecutive_failures[model_id] = streak
        if status == 429:
            if retry_after is not None and retry_after > 0:
                return min(cap, max(5.0, float(retry_after)))
            return min(cap, 30.0 * (2 ** (streak - 1)))
        if status is not None and 500 <= status < 600:
            return min(cap, 60.0 * (2 ** (streak - 1)))
        return cap

    def mark_failed(self, model_id: int, error: str, *, status: int | None = None,
                    retry_after: float | None = None) -> float:
        """Put a model into tiered cooldown. Returns when the cooldown ends (0 when skipped)."""
        secs = self.cooldown_seconds(model_id, status=status, retry_after=retry_after)
        if secs <= 0:
            return 0.0
        until = time.time() + secs
        self.db.execute(
            "UPDATE models SET cooldown_until = ?, last_error = ? WHERE id = ?",
            (until, error[:1000], model_id),
        )
        return until

    def clear_cooldown(self, model_id: int) -> None:
        self._consecutive_failures.pop(model_id, None)
        self.db.execute("UPDATE models SET cooldown_until = 0 WHERE id = ?", (model_id,))
