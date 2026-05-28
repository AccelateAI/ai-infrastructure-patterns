"""
Async job queue for LLM workloads — decouple request intake from LLM execution.

Pattern: HTTP request returns a job_id immediately. Workers pull from the queue,
call the LLM, and store results. Clients poll or receive webhook callbacks.

Use this when: LLM calls take 5–30s and you can't hold the HTTP connection open,
or when you need controlled concurrency to avoid LLM rate limits.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Awaitable


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass
class Job:
    job_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    payload: dict = field(default_factory=dict)
    status: JobStatus = JobStatus.QUEUED
    result: Any = None
    error: str | None = None


WorkerFn = Callable[[Job], Awaitable[Any]]


class AsyncJobQueue:
    """
    In-process async job queue with bounded concurrency.
    For production, replace the internal asyncio.Queue with Redis/BullMQ.
    """

    def __init__(self, worker_fn: WorkerFn, max_concurrent: int = 3) -> None:
        self._queue: asyncio.Queue[Job] = asyncio.Queue()
        self._jobs: dict[str, Job] = {}
        self._worker_fn = worker_fn
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._running = False

    async def enqueue(self, payload: dict) -> str:
        job = Job(payload=payload)
        self._jobs[job.job_id] = job
        await self._queue.put(job)
        return job.job_id

    def get_status(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    async def start(self) -> None:
        self._running = True
        while self._running:
            job = await self._queue.get()
            asyncio.create_task(self._process(job))

    async def _process(self, job: Job) -> None:
        async with self._semaphore:
            job.status = JobStatus.RUNNING
            try:
                job.result = await self._worker_fn(job)
                job.status = JobStatus.DONE
            except Exception as exc:
                job.error = str(exc)
                job.status = JobStatus.FAILED
            finally:
                self._queue.task_done()

    def stop(self) -> None:
        self._running = False
