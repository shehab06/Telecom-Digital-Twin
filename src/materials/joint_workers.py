"""Ordered particle and validation batches, with one private scene per GPU process."""
from __future__ import annotations

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numpy as np

from src.materials.forward import EvalResult
from src.workers import worker_count


def _initialize(factory, args):
    global _evaluator
    _evaluator = factory(*args)


def _evaluate(job):
    return _run(_evaluator, job)


def _run(ev, job):
    z, profile = job
    if profile is None:
        return ev.evaluate_fit(z)
    samples, depth, seed = profile
    original = ev.rt_cfg
    try:
        ev.rt_cfg = dict(original, samples_per_tx=samples, max_depth=depth)
        return ev.evaluate_val(z, seed=seed)
    finally:
        ev.rt_cfg = original


class JointPanel:
    """Keep the GPU pool alive only while the transmitter table stays fixed."""

    def __init__(self, factory, args, groups, profiles, seeds, particles):
        self.factory, self.args = factory, args
        self.group_ids = groups
        self.profiles = [(s, d, seed) for s, d in profiles for seed in seeds]
        self.limit = min(worker_count(), max(particles, len(self.profiles)))
        self.pool = None
        self.local = None
        self.cache = {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool is not None:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.pool = None
        self.local = None

    def _map(self, jobs):
        if worker_count() == 1:
            if self.local is None:
                self.local = self.factory(*self.args)
            return [_run(self.local, job) for job in jobs]
        while True:
            if self.pool is None:
                self.pool = ProcessPoolExecutor(
                    max_workers=self.limit, mp_context=multiprocessing.get_context("spawn"),
                    initializer=_initialize, initargs=(self.factory, self.args))
            try:
                return list(self.pool.map(_evaluate, jobs))
            except (BrokenProcessPool, RuntimeError, MemoryError) as exc:
                oom = isinstance(exc, (BrokenProcessPool, MemoryError)) or any(
                    word in str(exc).lower() for word in ("out of memory", "out_of_memory", "bad_alloc"))
                if not oom or self.limit <= 1:
                    raise
                self.pool.shutdown(wait=True, cancel_futures=True)
                self.pool = None
                self.limit = max(1, self.limit // 2)
                print(f"[joint] GPU worker failed. Retrying batch with {self.limit} workers.", flush=True)

    def evaluate_batch(self, vectors):
        return self._map([(z, None) for z in vectors])

    def evaluate_fit(self, z):
        return self.evaluate_batch([z])[0]

    def evaluate_val(self, z):
        # All swarm finalists, TX proposals and cycle decisions use the same grid.
        key = tuple(z)
        if key not in self.cache:
            results = self._map([(z, profile) for profile in self.profiles])
            rows = []
            for (samples, depth, seed), r in zip(self.profiles, results):
                if not np.isfinite([r.val_j, r.hit_rate_pct]).all():
                    raise ValueError("Nonfinite joint validation result")
                rows.append(dict(samples_per_tx=samples, max_depth=depth, seed=seed, mae_db=r.val_j,
                                 hit_pct=r.hit_rate_pct, seconds=r.gpu_seconds, rays=r.forward_rays))
            score = float(np.mean([r.val_j for r in results]))
            self.cache[key] = EvalResult(loss_f=score, val_j=score,
                                         hit_rate_pct=float(np.mean([r.hit_rate_pct for r in results])),
                                         extra={"sweep": rows})
        return self.cache[key]
