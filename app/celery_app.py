"""Optional Redis + Celery worker. Importing this file never breaks the app:
if Celery/Redis are absent it exposes `celery_app = None` and the service
keeps using the in-process asyncio queue.

Run a real worker with:
  pip install celery redis
  REDIS_URL=redis://localhost:6379/0 celery -A app.celery_app worker --loglevel=info
"""
from __future__ import annotations

import os

try:
    from celery import Celery

    celery_app = Celery(
        "agent_orchestration",
        broker=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
        backend=os.getenv("REDIS_URL", "redis://localhost:6379/0"),
    )

    celery_app.conf.update(task_time_limit=180, task_soft_time_limit=150,
                           worker_prefetch_multiplier=1,
                           task_acks_late=True, result_expires=3600)

    @celery_app.task(name="run_orchestration")
    def run_orchestration_task(goal: str, **kwargs):
        from .orchestration import Orchestrator
        return Orchestrator().create_run(goal, **kwargs)

except Exception:  # Celery not installed — optional path only
    celery_app = None
    run_orchestration_task = None
