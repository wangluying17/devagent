"""Bounded, independent SSE subscriptions over registry snapshots."""

import asyncio
import json
from threading import Lock
from time import monotonic

from starlette.responses import StreamingResponse

from .models import TaskStatus


_TERMINAL = frozenset({
    TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED, TaskStatus.INTERRUPTED,
})


class _Lease:
    def __init__(self, owner):
        self._owner = owner
        self._released = False

    def release(self):
        with self._owner._lock:
            if not self._released:
                self._released = True
                self._owner._active -= 1


class EventStream:
    """Poll immutable snapshots without per-subscriber queues."""

    def __init__(self, registry, *, max_connections=16, heartbeat_interval=10.0,
                 poll_interval=0.1):
        self.registry = registry
        self.max_connections = max_connections
        self.heartbeat_interval = heartbeat_interval
        self.poll_interval = poll_interval
        self._lock = Lock()
        self._active = 0

    @property
    def active_connections(self):
        with self._lock:
            return self._active

    def acquire(self):
        with self._lock:
            if self._active >= self.max_connections:
                return None
            self._active += 1
            return _Lease(self)

    async def stream(self, task_id, after, lease):
        cursor = after
        next_heartbeat = monotonic() + self.heartbeat_interval
        try:
            while True:
                snapshot = self.registry.events_after(task_id, cursor)
                if snapshot is None:
                    return
                if cursor < snapshot.earliest_sequence - 1:
                    yield 'event: stream_reset\ndata: {"reason":"history_truncated"}\n\n'
                    return
                for item in snapshot.events:
                    payload = json.dumps(item.model_dump(mode="json"), ensure_ascii=True,
                                         separators=(",", ":"))
                    yield f"id: {item.sequence}\nevent: {item.event_type.value}\ndata: {payload}\n\n"
                    cursor = item.sequence
                    next_heartbeat = monotonic() + self.heartbeat_interval
                if snapshot.status in _TERMINAL and cursor >= snapshot.latest_sequence:
                    return
                now = monotonic()
                if now >= next_heartbeat:
                    yield ": heartbeat\n\n"
                    next_heartbeat = monotonic() + self.heartbeat_interval
                await asyncio.sleep(min(self.poll_interval, max(0.001, next_heartbeat - monotonic())))
        finally:
            lease.release()


class EventStreamingResponse(StreamingResponse):
    """Release the connection even if the body never starts iteration."""

    def __init__(self, content, lease):
        self.lease = lease
        super().__init__(content, media_type="text/event-stream", headers={
            "Cache-Control": "no-cache, no-store",
            "X-Accel-Buffering": "no",
        })

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self.lease.release()
