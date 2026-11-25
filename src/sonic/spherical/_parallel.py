"""Run batches of spherical analyses in worker processes."""

import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

from threadpoolctl import threadpool_limits


def _run_batch(worker, batch):
    # Unpickling the worker loads its numerical libraries before we set their limits.
    with threadpool_limits(limits=1):
        return worker(batch)


def ordered_batch_results(worker, batches, n_jobs):
    """Yield results in input order, with at most two submitted batches per worker."""
    batches = iter(batches)
    pool = ProcessPoolExecutor(
        max_workers=n_jobs,
        mp_context=multiprocessing.get_context("spawn"),
    )
    pending = deque()
    try:
        while True:
            available = 2 * n_jobs - len(pending)
            for batch in islice(batches, available):
                pending.append(pool.submit(_run_batch, worker, batch))
            if not pending:
                return
            yield pending.popleft().result()
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
