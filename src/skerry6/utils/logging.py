from __future__ import annotations

import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, TextIO

LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}


class StructuredLogger:
    def __init__(self, stream: TextIO | None = None, level: str = "info") -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.level = LEVELS.get(level.lower(), 20)

    def emit(self, level: str, event: str, **fields: Any) -> None:
        if LEVELS[level] < self.level:
            return
        record = {"level": level, "event": event, "time": round(time.time(), 6)}
        record.update(fields)
        self.stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")
        self.stream.flush()

    def debug(self, event: str, **fields: Any) -> None:
        self.emit("debug", event, **fields)

    def info(self, event: str, **fields: Any) -> None:
        self.emit("info", event, **fields)

    def warning(self, event: str, **fields: Any) -> None:
        self.emit("warning", event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self.emit("error", event, **fields)

    @contextmanager
    def stage(self, name: str, asset_id: str | None = None, trace_id: str | None = None) -> Iterator[dict[str, Any]]:
        started = time.perf_counter()
        outcome: dict[str, Any] = {"status": "ok"}
        try:
            yield outcome
        except Exception as exc:
            outcome["status"] = "error"
            outcome["error"] = type(exc).__name__
            raise
        finally:
            self.info(
                "stage",
                stage=name,
                asset_id=asset_id,
                trace_id=trace_id,
                status=outcome["status"],
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
            )
