from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from typing import Callable

VIA = "mrouteagent-messenger"
QUOTED_TEXT_LIMIT = 8000


class DedupCache:
    def __init__(self, ttl: float = 600.0, max_size: int = 4096,
                 clock: Callable[[], float] = time.time):
        self._ttl = ttl
        self._max_size = max_size
        self._clock = clock
        self._seen: OrderedDict[str, float] = OrderedDict()

    def check_and_mark(self, key: str) -> bool:
        now = self._clock()
        while self._seen:
            _, ts = next(iter(self._seen.items()))
            if now - ts > self._ttl:
                self._seen.popitem(last=False)
            else:
                break
        if key in self._seen:
            self._seen.move_to_end(key)
            return True
        self._seen[key] = now
        while len(self._seen) > self._max_size:
            self._seen.popitem(last=False)
        return False


class KeyedLocks:
    def __init__(self, max_size: int = 4096):
        self._max_size = max_size
        self._locks: OrderedDict[str, asyncio.Lock] = OrderedDict()

    def get(self, key: str) -> asyncio.Lock:
        lock = self._locks.get(key)
        if lock is None:
            lock = self._locks[key] = asyncio.Lock()
        self._locks.move_to_end(key)
        while len(self._locks) > self._max_size:
            self._locks.popitem(last=False)
        return lock
