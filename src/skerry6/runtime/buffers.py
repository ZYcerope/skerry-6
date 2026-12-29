from __future__ import annotations

import threading
from typing import Any

from skerry6.utils.errors import InputValidationError, ResourceLimitError


class BufferLease:
    def __init__(self, pool: BoundedBufferPool, lease_id: int, buffer: bytearray) -> None:
        self._pool = pool
        self._lease_id = lease_id
        self._buffer = buffer
        self._released = False

    @property
    def lease_id(self) -> int:
        return self._lease_id

    @property
    def released(self) -> bool:
        return self._released

    @property
    def data(self) -> bytearray:
        if self._released:
            raise InputValidationError("buffer lease has been released", stage="buffers")
        return self._buffer

    def release(self) -> None:
        if self._released:
            raise InputValidationError("buffer lease has been released", stage="buffers")
        self._pool._release(self._lease_id)
        self._released = True

    def __enter__(self) -> BufferLease:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if not self._released:
            self.release()


class BoundedBufferPool:
    def __init__(self, capacity: int, buffer_bytes: int, *, policy: str = "block", timeout_s: float | None = None) -> None:
        if capacity < 1:
            raise InputValidationError("capacity must be at least 1", stage="buffers")
        if buffer_bytes < 1:
            raise InputValidationError("buffer_bytes must be at least 1", stage="buffers")
        if policy not in ("block", "reject"):
            raise InputValidationError("policy must be block or reject", stage="buffers")
        if timeout_s is not None and timeout_s < 0.0:
            raise InputValidationError("timeout_s must not be negative", stage="buffers")
        self.capacity = capacity
        self.buffer_bytes = buffer_bytes
        self.policy = policy
        self.timeout_s = timeout_s
        self._condition = threading.Condition()
        self._free: list[bytearray] = []
        self._leases: dict[int, bytearray] = {}
        self._next_lease_id = 1
        self._allocated = 0
        self._acquired = 0
        self._released = 0
        self._rejected = 0
        self._timeouts = 0
        self._high_water = 0

    def acquire(self) -> BufferLease:
        with self._condition:
            if len(self._leases) >= self.capacity:
                if self.policy == "reject":
                    self._rejected += 1
                    raise ResourceLimitError("buffer pool is at capacity", stage="buffers", details={"capacity": self.capacity})
                ready = self._condition.wait_for(lambda: len(self._leases) < self.capacity, timeout=self.timeout_s)
                if not ready:
                    self._timeouts += 1
                    raise ResourceLimitError("buffer pool acquire timed out", stage="buffers", details={"capacity": self.capacity, "timeout_s": self.timeout_s})
            if self._free:
                buffer = self._free.pop()
            else:
                buffer = bytearray(self.buffer_bytes)
                self._allocated += 1
            lease_id = self._next_lease_id
            self._next_lease_id += 1
            self._leases[lease_id] = buffer
            self._acquired += 1
            self._high_water = max(self._high_water, len(self._leases))
            return BufferLease(self, lease_id, buffer)

    def _release(self, lease_id: int) -> None:
        with self._condition:
            buffer = self._leases.pop(lease_id, None)
            if buffer is None:
                raise InputValidationError("buffer lease is unknown or already released", stage="buffers")
            self._free.append(buffer)
            self._released += 1
            self._condition.notify()

    def stats(self) -> dict[str, Any]:
        with self._condition:
            return {
                "capacity": self.capacity,
                "active": len(self._leases),
                "high_water": self._high_water,
                "allocated_buffers": self._allocated,
                "buffer_bytes": self.buffer_bytes,
                "acquired": self._acquired,
                "released": self._released,
                "rejected": self._rejected,
                "timeouts": self._timeouts,
                "policy": self.policy,
            }
