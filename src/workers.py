"""Bound concurrent GPU subprocesses. Only the children run CUDA code."""

from __future__ import annotations

import os
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def worker_count() -> int:
    count = int(os.environ.get("VDT_WORKERS", "1"))
    if count < 1:
        raise ValueError("VDT_WORKERS must be a positive integer")
    return count


def run_jobs(items: Sequence[T], launch: Callable[[T, bool], R]) -> list[R]:
    """Keep workers busy and return results in input order.

    The boolean tells the launcher whether other jobs may be active. On child
    failure, drain the pool and retry failed jobs alone before reducing the
    concurrency of subsequent launches. This keeps recovery and changes to
    the adaptive ray-tracing batch size on the parent thread.
    """
    limit = min(worker_count(), len(items))
    if limit <= 1:
        return [launch(item, False) for item in items]

    results: dict[int, R] = {}
    cursor = 0
    pending = {}
    with ThreadPoolExecutor(max_workers=limit) as pool:
        while cursor < len(items) or pending:
            if not pending and (limit == 1 or cursor + 1 == len(items)):
                results[cursor] = launch(items[cursor], False)
                cursor += 1
                continue
            while cursor < len(items) and len(pending) < limit:
                pending[pool.submit(launch, items[cursor], True)] = cursor
                cursor += 1
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            if any(isinstance(job.exception(), subprocess.CalledProcessError) for job in done):
                done, _ = wait(pending)
                limit = max(1, limit // 2)
                print(f"[workers] Retrying failed jobs individually. Remaining limit {limit}.", flush=True)
            for job in done:
                i = pending.pop(job)
                try:
                    results[i] = job.result()
                except subprocess.CalledProcessError:
                    results[i] = launch(items[i], False)
    return [results[i] for i in range(len(items))]
