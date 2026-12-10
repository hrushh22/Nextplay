"""Run independent jobs in parallel, one process per visible GPU; sequentially on CPU or a single GPU."""

from __future__ import annotations

import multiprocessing
import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any


def visible_devices() -> list[str]:
    """Every CUDA device; without CUDA, NEXTPLAY_DEVICE if set (``mps`` on an Apple GPU), else the CPU."""
    import torch

    n = torch.cuda.device_count()
    if n == 0 and (chosen := os.environ.get("NEXTPLAY_DEVICE")):
        return [chosen]
    return [f"cuda:{i}" for i in range(n)] if n > 1 else ["cuda" if n == 1 else "cpu"]


def _chain(task: Callable[[Any, str], Any], jobs: list[Any], device: str) -> list[Any]:
    return [task(job, device) for job in jobs]


def run_jobs[J, R](task: Callable[[J, str], R], jobs: Sequence[J], devices: Sequence[str]) -> list[R]:
    """`task(job, device)` for every job, results in job order. Job i goes to device i % len(devices); with more than
    one device each device gets its own process (spawned, as CUDA needs), and its jobs run there one after another.
    `task` must be a module-level function and the jobs picklable."""
    if len(devices) <= 1 or len(jobs) <= 1:
        return [task(job, devices[0]) for job in jobs]
    shares = [list(range(d, len(jobs), len(devices))) for d in range(len(devices))]
    shares = [s for s in shares if s]
    context = multiprocessing.get_context("spawn")
    results: dict[int, R] = {}
    pools = [ProcessPoolExecutor(1, mp_context=context) for _ in shares]
    try:
        futures = [
            pool.submit(_chain, task, [jobs[i] for i in share], devices[d])
            for d, (pool, share) in enumerate(zip(pools, shares, strict=True))
        ]
        for share, future in zip(shares, futures, strict=True):
            results.update(zip(share, future.result(), strict=True))
    finally:
        for pool in pools:
            pool.shutdown()
    return [results[i] for i in range(len(jobs))]
