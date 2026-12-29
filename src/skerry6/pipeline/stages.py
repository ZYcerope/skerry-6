from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class StageClock:
    def __init__(self) -> None:
        self.timings_ms: dict[str, float] = {}

    @contextmanager
    def measure(self, name: str) -> Iterator[dict[str, Any]]:
        started = time.perf_counter()
        bucket: dict[str, Any] = {}
        try:
            yield bucket
        finally:
            elapsed = (time.perf_counter() - started) * 1000.0
            self.timings_ms[name] = round(elapsed, 4)

    def add(self, name: str, elapsed_ms: float) -> None:
        self.timings_ms[name] = round(elapsed_ms, 4)

    def total_ms(self) -> float:
        return round(sum(self.timings_ms.values()), 4)
