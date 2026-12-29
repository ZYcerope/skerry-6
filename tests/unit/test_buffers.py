from __future__ import annotations

import threading
import time

import pytest

from skerry6.runtime.buffers import BoundedBufferPool
from skerry6.utils.errors import InputValidationError, ResourceLimitError


def test_buffer_pool_reuse_and_counters():
    pool = BoundedBufferPool(capacity=2, buffer_bytes=16, policy="reject")
    first = pool.acquire()
    second = pool.acquire()
    buffer_identity = id(first.data)
    with pytest.raises(ResourceLimitError):
        pool.acquire()
    stats = pool.stats()
    assert stats["active"] == 2
    assert stats["high_water"] == 2
    assert stats["rejected"] == 1
    assert stats["allocated_buffers"] == 2
    first.release()
    assert first.released is True
    with pytest.raises(InputValidationError):
        first.release()
    with pytest.raises(InputValidationError):
        _ = first.data
    third = pool.acquire()
    assert id(third.data) == buffer_identity
    assert pool.stats()["allocated_buffers"] == 2
    second.release()
    third.release()
    assert pool.stats()["active"] == 0
    assert pool.stats()["released"] == 3


def test_buffer_pool_context_manager_and_validation():
    pool = BoundedBufferPool(capacity=1, buffer_bytes=8)
    with pool.acquire() as lease:
        assert lease.data == bytearray(8)
    assert pool.stats()["active"] == 0
    with pytest.raises(InputValidationError):
        BoundedBufferPool(capacity=0, buffer_bytes=8)
    with pytest.raises(InputValidationError):
        BoundedBufferPool(capacity=1, buffer_bytes=0)
    with pytest.raises(InputValidationError):
        BoundedBufferPool(capacity=1, buffer_bytes=8, policy="drop")
    with pytest.raises(InputValidationError):
        BoundedBufferPool(capacity=1, buffer_bytes=8, timeout_s=-1.0)


def test_buffer_pool_block_timeout_and_wakeup():
    pool = BoundedBufferPool(capacity=1, buffer_bytes=4, policy="block", timeout_s=0.01)
    held = pool.acquire()
    with pytest.raises(ResourceLimitError):
        pool.acquire()
    assert pool.stats()["timeouts"] == 1
    blocking = BoundedBufferPool(capacity=1, buffer_bytes=4, policy="block")
    result: list[int] = []
    held_blocking = blocking.acquire()

    def worker() -> None:
        lease = blocking.acquire()
        result.append(lease.lease_id)
        lease.release()

    thread = threading.Thread(target=worker)
    thread.start()
    time.sleep(0.05)
    held_blocking.release()
    thread.join(timeout=2.0)
    assert not thread.is_alive()
    assert len(result) == 1
    assert blocking.stats()["active"] == 0
    assert blocking.stats()["timeouts"] == 0
    held.release()
