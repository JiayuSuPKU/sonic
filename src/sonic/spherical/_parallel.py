"""Run batches of spherical analyses in worker processes."""

import multiprocessing
import sys
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from itertools import chain, islice

from threadpoolctl import threadpool_limits

from sonic.utils import _require_integer, resolve_parallelism


def _run_batch(worker, batch):
    # Unpickling the worker loads its numerical libraries before we set their limits.
    with threadpool_limits(limits=1):
        return worker(batch)


def ordered_batch_results(worker, batches, n_jobs):
    """Run batches in a temporary pool and yield results in input order.

    Parameters
    ----------
    worker : callable
        Function that accepts one batch. Python must be able to pickle the
        function, its input, and its result.
    batches : iterable
        Batches in the required output order.
    n_jobs : int
        Maximum number of worker processes. Use a positive integer.

    Yields
    ------
    object
        Result from ``worker(batch)`` for each input batch.

    Notes
    -----
    The pool keeps at most two pending batches per worker. Close the
    iterator to release the pool if you stop before the last result.
    """
    with closing(BatchPool()) as pool:
        yield from pool.results(worker, batches, n_jobs)


class BatchPool:
    """Keep a process pool for successive runs with the same worker count.

    Attributes
    ----------
    jobs : int
        Number of workers in the current pool. Zero means the pool is closed.
    executor : ProcessPoolExecutor or None
        Pool that runs the batches. The first call to ``results`` creates it.
    """

    def __init__(self):
        self.executor = None
        self.jobs = 0

    def results(self, worker, batches, n_jobs):
        """Run batches and yield results in input order.

        Parameters
        ----------
        worker : callable
            Function that accepts one batch. Python must be able to pickle the
            function, its input, and its result.
        batches : iterable
            Batches to process.
        n_jobs : int
            Maximum number of worker processes. A change in this count starts a new pool.

        Yields
        ------
        object
            Result from ``worker(batch)`` for each input batch.

        Notes
        -----
        The pool keeps at most two pending batches per worker. It stays open
        after the last result so the next run can use it.
        """
        if self.jobs != n_jobs:
            self.close()
            self.executor = ProcessPoolExecutor(
                max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn")
            )
            self.jobs = n_jobs
        batches = iter(batches)
        pending = deque()
        while True:
            for batch in islice(batches, 2 * n_jobs - len(pending)):
                pending.append(self.executor.submit(_run_batch, worker, batch))
            if not pending:
                return
            yield pending.popleft().result()

    def close(self):
        """Cancel queued batches, wait for running batches, and release the pool."""
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
            self.jobs = 0


# The reader pauses before growing an ordered buffer beyond an active pool's allowance.
_REPLAN = object()


def _row_buffer_bytes(size, n_cells):
    """Allow for packed row bytes, bytearray growth, and cell containers."""
    return size + (size + 7) // 8 + 192 * n_cells


class CellWorkspace:
    """Divide one memory budget between the transcript reader, results, and scoring.

    Parameters
    ----------
    budget : int
        Bytes available for this reader and its caller after earlier reservations.

    Attributes
    ----------
    decoder : int
        Bytes for decoding transcripts and converting coordinates.
    capacity : int
        Bytes left after reservations for the decoder and retained results.
    metadata : int
        Estimated bytes for the cell table, cell IDs, and origins.
    packed : int
        Latest estimate of bytes for buffered rows, cell containers, and metadata.
        This estimate includes the feature names.
    packed_limit : int
        Maximum bytes the reader can use for these data during the current run.

    See Also
    --------
    scoring_workspace : Calculate the kernel and transfer allowances per worker.

    Notes
    -----
    The decoder gets one sixteenth of the input budget, up to 128 MiB.
    The caller can then reserve space for results it keeps across batches.
    The reader and the scoring code share the remaining capacity.

    An ordered reader assembles one cell at a time. During a parallel run,
    the reader keeps at least one eighth of the remaining capacity.
    If the buffer must grow, workers finish their pending batches first.
    An unordered reader buffers all selected rows before scoring. As it
    releases cells, more memory becomes available for scoring.

    Serial scoring uses the space left by the reader. Parallel scoring divides
    that space among workers. Each worker has a limit for computation and a
    separate allowance for batch transfers. Process overhead can increase total
    memory use above the workspace estimate.
    """

    def __init__(self, budget):
        self.decoder = min(512 * 262_144, budget // 16)
        self.capacity = budget - self.decoder
        self.packed_limit = self.capacity
        self.packed = 0
        self.metadata = 0

    @property
    def available(self):
        """Return the estimated space left for scoring.

        Returns
        -------
        int
            Capacity in bytes minus the larger of the packed estimate and
            the metadata estimate.
        """
        return self.capacity - max(self.packed, self.metadata)

    def packed_bytes(self, size, n_cells, n_features):
        """Estimate reader memory for the rows currently in the buffer.

        Parameters
        ----------
        size : int
            Total bytes of packed transcript rows.
        n_cells : int
            Number of cells with rows in the buffer.
        n_features : int
            Number of names in the shared feature table.

        Returns
        -------
        int
            Estimated bytes for the rows, buffer growth, cell containers,
            feature names, and cell metadata.
        """
        return _row_buffer_bytes(size, n_cells) + self.metadata + 160 * n_features

    def reserve(self, size):
        """Set aside memory for results the caller keeps across batches.

        Parameters
        ----------
        size : int
            Bytes to subtract from the remaining capacity. The new capacity also
            sets the reader limit until the next parallel run.
        """
        self.capacity -= size
        self.packed_limit = self.capacity

    def open_cells(self, cells, *, ordered):
        """Read the first complete cell and estimate space for retained results.

        Parameters
        ----------
        cells : iterator of TranscriptCell
            Single-pass reader that uses this workspace.
        ordered : bool
            Use the value of ``cell_ordered`` from the reader.

        Returns
        -------
        cells : iterator of TranscriptCell
            Cells in input order, including the first cell if one exists.
        remaining : int
            Bytes from which the caller can reserve space for retained results.
            For ordered input, subtract cell metadata. For unordered input,
            subtract buffered rows and metadata.

        Raises
        ------
        MemoryError
            If reading the input leaves no space for scoring.
        """
        first = list(islice(cells, 1))
        if self.available <= 0:
            raise MemoryError("Transcript rows leave no scoring workspace in memory_budget_bytes.")
        remaining = self.capacity - self.metadata if ordered else self.available
        return chain(iter(first), cells), remaining

    def scoring_runs(
        self,
        cells,
        n_jobs,
        *,
        ordered,
        estimate,
        batch_size,
        min_worker_bytes=0,
        worker_workspace=None,
    ):
        """Yield cells or batches that can use the same scoring allowance.

        Parameters
        ----------
        cells : iterator of TranscriptCell
            Complete cells from ``open_cells``.
        n_jobs : int or {'auto'}
            Maximum worker count. Use ``1`` for serial scoring.
            Use ``-1`` or ``'auto'`` for automatic selection.
        ordered : bool
            Use the value of ``cell_ordered`` from the reader.
        estimate : callable
            Function that estimates input and result bytes for one cell.
        batch_size : int
            Maximum number of complete cells in one batch.
        min_worker_bytes : int, default 0
            Minimum workspace in bytes for one pool worker.
        worker_workspace : callable, optional
            Estimate the computation bytes for one cell. Automatic scheduling
            runs a cell in the caller when its worker allowance is too small.

        Yields
        ------
        tuple
            Worker count, scoring bytes per worker, and an iterator of inputs.
            One worker receives individual cells. A pool receives batches of cells.

        Raises
        ------
        MemoryError
            If the reader or a scoring batch exceeds its available memory.

        Notes
        -----
        Finish each run before requesting the next one. A cell that exceeds the
        transfer allowance can run in the caller. With unordered input, the
        scheduler checks the workspace again when the available scoring space doubles.
        """
        cells = iter(cells)
        pending = next(cells, None)

        def kernel_fits(cell, allowance):
            return (
                n_jobs not in (-1, "auto")
                or worker_workspace is None
                or worker_workspace(cell) <= allowance
            )

        def run_cells(scoring, plan):
            nonlocal pending
            while True:
                yield pending
                pending = None
                pending = next(cells, None)
                if pending is None or pending is _REPLAN:
                    return
                if (
                    (not ordered and self.available >= 2 * scoring)
                    or estimate(pending) > plan[2]
                    or not kernel_fits(pending, plan[1])
                ):
                    return

        while pending is not None:
            if pending is _REPLAN:
                pending = next(cells, None)
                continue
            available = self.available
            if available <= 0:
                raise MemoryError(
                    "Transcript rows leave no scoring workspace in memory_budget_bytes."
                )
            # Leave headroom for normal variation while the pool is running.
            # A serial kernel only needs to share space with the current reader.
            reserve = max(self.packed, self.metadata, self.capacity // 8 if ordered else 0)
            scoring = self.capacity - reserve
            plan = _cell_pool(n_jobs, scoring, pending, estimate, min_worker_bytes)
            if plan is None or not kernel_fits(pending, plan[1]):
                yield 1, available, iter((pending,))
                pending = None
                pending = next(cells, None)
                continue

            self.packed_limit = reserve
            try:
                yield scoring_inputs(
                    run_cells(scoring, plan),
                    n_jobs,
                    scoring,
                    estimate=estimate,
                    batch_size=batch_size,
                    min_worker_bytes=min_worker_bytes,
                    worker_plan=plan,
                    workspace=self,
                )
            finally:
                self.packed_limit = self.capacity


def _sized_batches(items, estimate, limit, max_items):
    """Group complete items by estimated input plus output bytes, preserving order."""
    batch = []
    size = 0
    for item in items:
        needed = estimate(item)
        if batch and size + needed > limit:
            yield batch
            batch, size = [], 0
        batch.append(item)
        size += needed
        if size >= limit or len(batch) == max_items:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def packed_cell_bytes(cell):
    """Estimate the input bytes for sending one complete cell to a worker.

    Parameters
    ----------
    cell : TranscriptCell
        Cell with packed transcript rows and feature names.

    Returns
    -------
    int
        Packed row bytes plus 72 bytes per known feature name and 512 bytes for cell metadata.
    """
    return cell._rows.nbytes + 72 * cell._name_count + 512


def _snapshot_names(batch):
    """Freeze the growing feature dictionary before sending cells to a worker."""
    last = batch[-1]
    names = last._names[: last._name_count]
    for cell in batch:
        cell._names = names
    return batch


_AUTO_WORKER_SHARE = 64 << 20


def requested_jobs(n_jobs):
    """Check the requested worker count.

    Parameters
    ----------
    n_jobs : int or {'auto'}
        Positive integer for an explicit limit. Use ``-1`` or ``'auto'`` for automatic selection.

    Returns
    -------
    int or str
        The input value after validation.

    Raises
    ------
    ValueError
        If the input is invalid.
    """
    if isinstance(n_jobs, str):
        if n_jobs != "auto":
            raise ValueError("n_jobs must be a positive integer, -1, or 'auto'")
    elif _require_integer(n_jobs, "n_jobs", -1) == 0:
        raise ValueError("n_jobs cannot be zero")
    return n_jobs


def scoring_workspace(n_jobs, budget):
    """Divide scoring memory between computation and batch transfers.

    Parameters
    ----------
    n_jobs : int or {'auto'}
        Maximum worker count. Use ``-1`` or ``'auto'`` for automatic selection.
    budget : int
        Bytes available after reservations for the reader and retained results.

    Returns
    -------
    jobs : int
        Number of workers. Automatic selection allows 64 MiB per worker when possible.
    kernel_bytes : int
        Bytes available per worker for the kernel or transform.
    batch_limit : int
        Maximum estimated input and result bytes per batch. Zero means serial scoring.

    Notes
    -----
    A single worker gets the full budget. For a pool, divide the budget equally
    among workers. One batch can use one sixteenth of a worker's share.
    Reserve six such allowances for queued batches and transfer copies.
    The rest of the share goes to the kernel or transform.

    For example, two workers with a 64 MiB scoring budget each get 32 MiB.
    Each can use 20 MiB for computation and 12 MiB for transfers.
    """
    n_jobs = requested_jobs(n_jobs)
    # Windows reserves three of its 64 wait handles for the process pool itself.
    pool_limit = 61 if sys.platform == "win32" else None
    jobs, _ = resolve_parallelism(
        n_jobs,
        backend="matrix",
        n_tasks=pool_limit,
        per_feat_bytes=min(_AUTO_WORKER_SHARE, budget),
        budget_bytes=budget,
    )
    if jobs == 1:
        return jobs, budget, 0
    share = budget // jobs
    # Two outstanding batches per worker, with room for input, output and serialization.
    batch_limit = share // 16
    return jobs, share - 6 * batch_limit, batch_limit


def _cell_pool(n_jobs, scoring, cell, estimate, minimum):
    """Choose worker and transfer allowances that fit the next complete cell."""
    if n_jobs == 1:
        return None
    jobs, kernel, limit = scoring_workspace(n_jobs, scoring)
    size = estimate(cell)
    if n_jobs in (-1, "auto") and jobs > 1 and size > limit:
        jobs, kernel, limit = scoring_workspace(max(1, scoring // (16 * size)), scoring)
    if jobs > 1 and kernel >= minimum and size <= limit:
        return jobs, kernel, limit
    return None


def scoring_inputs(
    cells,
    n_jobs,
    budget,
    *,
    estimate,
    batch_size,
    min_worker_bytes=0,
    worker_plan=None,
    workspace=None,
):
    """Choose workers and prepare complete cells for one scoring run.

    Parameters
    ----------
    cells : iterable of TranscriptCell
        Complete cells in input order.
    n_jobs : int or {'auto'}
        Maximum worker count. Use ``-1`` or ``'auto'`` for automatic selection.
    budget : int
        Bytes available for computation and batch transfers.
    estimate : callable
        Function that estimates input and result bytes for one cell.
    batch_size : int
        Maximum number of cells in one batch.
    min_worker_bytes : int, default 0
        Minimum workspace in bytes for one pool worker.
    worker_plan : tuple of int, optional
        Worker count, kernel bytes per worker, and transfer allowance per batch.
    workspace : CellWorkspace, optional
        Live reader estimate. A serial fallback can use the space left after
        reserving memory for the reader and all cells read ahead.

    Returns
    -------
    jobs : int
        Worker count for this run. One means the caller scores the cells.
    kernel_bytes : int
        Bytes per kernel or transform. A serial run accounts for extra rows
        already in memory from reading ahead.
    inputs : iterable
        Individual cells for serial scoring or batches for the pool, in input order.

    Raises
    ------
    MemoryError
        If the budget has no space for scoring, a worker, or a batch transfer.

    Notes
    -----
    The scheduler checks the first batches before it starts a pool. Automatic
    selection can reduce the worker count to fit those batches. A single batch
    runs in the caller.
    """
    automatic = n_jobs in (-1, "auto")
    if budget < 1:
        raise MemoryError("No workspace remains for scoring. Increase memory_budget_bytes.")
    jobs, kernel_bytes, batch_limit = worker_plan or scoring_workspace(n_jobs, budget)
    if jobs == 1:
        return 1, budget, cells
    # The scheduler’s batch target has a hard limit of 16 MiB.
    batches = _sized_batches(cells, estimate, min(16 << 20, batch_limit), batch_size)
    first = []
    largest = 1
    lookahead_bytes = budget // 16
    for batch in islice(batches, jobs if automatic else 2):
        first.append(batch)
        size = sum(map(estimate, batch))
        largest = max(largest, size)
        lookahead_bytes -= size
        if len(first) > 1 and lookahead_bytes < 0:
            break
    if automatic and first:
        # An automatic pool must fit the largest sampled batch. A short stream
        # also needs no more workers than it has batches.
        affordable = max(1, budget // (16 * largest))
        jobs, kernel_bytes, batch_limit = scoring_workspace(
            min(jobs, len(first), affordable), budget
        )
    if len(first) < 2 or jobs == 1:
        # Read-ahead cells now share memory with the caller's kernel. The reader
        # tracks any separate cell or partial buffer that waits for the next run.
        available = workspace.available if workspace is not None else budget
        rows = sum(cell._rows.nbytes for batch in first for cell in batch)
        held = _row_buffer_bytes(rows, sum(map(len, first)))
        return 1, available - held, chain.from_iterable(chain(iter(first), batches))
    if kernel_bytes < min_worker_bytes:
        raise MemoryError(
            f"memory_budget_bytes={budget} bytes leaves {kernel_bytes} workspace bytes per worker "
            f"with n_jobs={jobs}; each worker needs at least {min_worker_bytes:,} bytes. Use fewer workers "
            "or increase memory_budget_bytes."
        )

    def prepare(batch):
        needed = sum(map(estimate, batch))
        if needed > batch_limit:
            raise MemoryError(
                f"Cell {batch[0].cell_id!r}: batch input and results require an estimated {needed:,} bytes, "
                f"exceeding the parallel allowance of {batch_limit:,} bytes. "
                "Use fewer workers or increase memory_budget_bytes."
            )
        return _snapshot_names(batch)

    return jobs, kernel_bytes, map(prepare, chain(iter(first), batches))
