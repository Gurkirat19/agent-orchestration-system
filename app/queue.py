"""Task queue: bounded in-process asyncio queue by default.

Production mapping: Redis + Celery (see app/celery_app.py). The in-process
queue needs zero infrastructure and is what demos/tests use. It is BOUNDED:
when full, submit() raises QueueFull (API maps it to 429) instead of letting
an attacker grow memory without limit, and a failing run never kills the
worker.
"""
from __future__ import annotations

import asyncio
import os


class QueueFull(Exception):
    """Raised when the bounded queue has no room (backpressure signal)."""


class InProcessQueue:
    def __init__(self, orchestrator, maxsize: int | None = None):
        self.orchestrator = orchestrator
        self.maxsize = maxsize or int(os.getenv("QUEUE_MAX_SIZE", "50"))
        self.queue: asyncio.Queue = asyncio.Queue(maxsize=self.maxsize)
        self._worker: asyncio.Task | None = None
        self._start_lock = asyncio.Lock()
        self.submitted = 0
        self.completed = 0
        self.failed = 0

    async def start(self):
        async with self._start_lock:
            if self._worker is None or self._worker.done():
                self._worker = asyncio.create_task(self._work())

    async def _work(self):
        while True:
            kwargs = await self.queue.get()
            try:
                await asyncio.to_thread(self.orchestrator.create_run, **kwargs)
                self.completed += 1
            except Exception:  # one bad run must not kill the worker
                self.failed += 1
            finally:
                self.queue.task_done()

    async def submit(self, **kwargs) -> dict:
        await self.start()
        try:
            self.queue.put_nowait(kwargs)
        except asyncio.QueueFull:
            raise QueueFull("run queue is full; retry later") from None
        self.submitted += 1
        return {"queued": True, "position": self.queue.qsize(),
                "backend": "in-process asyncio (Redis+Celery optional)"}

    def stats(self) -> dict:
        return {"backend": "in-process asyncio", "submitted": self.submitted,
                "completed": self.completed, "failed": self.failed,
                "pending": self.queue.qsize(), "max_size": self.maxsize}
