from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterator
from typing import Any


def bounded_batches(items: Iterator[Any], batch_size: int, max_queue: int = 2) -> Iterator[list[Any]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if max_queue <= 0:
        raise ValueError("max_queue must be positive")
    queue: deque[Any] = deque()
    for item in items:
        queue.append(item)
        if len(queue) >= batch_size:
            batch: list[Any] = []
            while queue and len(batch) < batch_size:
                batch.append(queue.popleft())
            yield batch
    if queue:
        yield list(queue)


def run_bounded(items: list[Any], worker: Callable[[Any], Any], batch_size: int, max_queue: int = 2) -> list[Any]:
    results: list[Any] = []
    for batch in bounded_batches(iter(items), batch_size, max_queue):
        for item in batch:
            results.append(worker(item))
    return results


def backpressure_plan(item_count: int, batch_size: int, max_queue: int) -> dict[str, Any]:
    if item_count < 0 or batch_size <= 0 or max_queue <= 0:
        raise ValueError("invalid backpressure parameters")
    batches = (item_count + batch_size - 1) // batch_size
    in_flight = batch_size * max_queue
    return {
        "item_count": item_count,
        "batch_size": batch_size,
        "max_queue": max_queue,
        "batch_count": batches,
        "max_in_flight_items": in_flight,
        "bounded": item_count <= in_flight * max(1, batches),
    }
