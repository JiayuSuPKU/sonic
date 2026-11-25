"""Stream fixed-count spherical localization tests across segmented cells."""

import sys
import warnings
from collections import Counter
from contextlib import closing
from functools import partial
from itertools import chain, combinations, islice, product

import numpy as np
import pandas as pd

from sonic.detectors.base import Detector
from sonic.kernels.spherical import DegenerateSupport, SphericalKernel
from sonic.spherical import iter_spatial_cells
from sonic.spherical._calibration import (
    CONCENTRATED_SITES_WARNING,
    DOMINANT_SINGLETON_WARNING,
    HIGH_VARIANCE_SHARE_WARNING,
    FixedCountSum,
)
from sonic.spherical._parallel import ordered_batch_results
from sonic.statistics import apply_bh_correction
from sonic.utils import (
    _DEFAULT_CHUNK_BUDGET,
    _iter_unique_feature_pairs,
    _parse_memory_budget,
    _require_integer,
    resolve_parallelism,
)

_AUTO_WORKER_SHARE = 64 << 20
_BATCH_BUDGET_DIVISOR = 16
_BATCH_BYTES = 4 << 20
_BATCH_CELLS = 32


def _scoring_workspace(n_jobs, budget):
    """Resolve workers, per-worker kernel bytes, and maximum packed rows per batch."""
    if isinstance(n_jobs, str):
        if n_jobs != "auto":
            raise ValueError("n_jobs must be a positive integer, -1, or 'auto'")
    elif _require_integer(n_jobs, "n_jobs", -1) == 0:
        raise ValueError("n_jobs cannot be zero")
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
    # Reserve a quarter for two queued batches per worker and their transport copies.
    batch_limit = share // _BATCH_BUDGET_DIVISOR
    kernel_bytes = share - 4 * batch_limit
    return jobs, kernel_bytes, batch_limit


def _prepare_pool_batch(batch, *, batch_limit):
    # A cell larger than the batching target always travels alone.
    cell = batch[0]
    nbytes = cell._rows.nbytes
    if nbytes > batch_limit:
        raise MemoryError(
            f"Cell {cell.cell_id!r}: {len(cell)} transcripts require {nbytes} packed "
            f"bytes, exceeding the parallel input allowance of {batch_limit} bytes. "
            "Use fewer workers or increase memory_budget_bytes."
        )
    # The reader appends to its shared dictionary as it advances. Snapshot it once
    # per batch before the executor's feeder thread starts serializing the cells.
    names = batch[-1]._names.copy()
    for cell in batch:
        cell._names = names
    return batch


def _cell_batches(cells, batch_limit):
    target = min(_BATCH_BYTES, batch_limit)
    batch = []
    size = 0
    for cell in cells:
        nbytes = cell._rows.nbytes
        if batch and size + nbytes > target:
            yield batch
            batch, size = [], 0
        batch.append(cell)
        size += nbytes
        if size >= target or len(batch) >= _BATCH_CELLS:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def _scoring_inputs(cells, workspace, budget, *, automatic):
    """Size the scoring pool against a bounded prefix of complete-cell batches."""
    jobs, kernel_bytes, batch_limit = workspace
    if jobs == 1:
        return 1, budget, cells
    batches = _cell_batches(cells, batch_limit)
    first = []
    # One input batch per worker fits in this fraction of the shared workspace.
    # Detect a lone batch even when its single cell exceeds the transport allowance.
    lookahead_bytes = budget // _BATCH_BUDGET_DIVISOR
    for batch in islice(batches, jobs if automatic else 2):
        first.append(batch)
        lookahead_bytes -= sum(cell._rows.nbytes for cell in batch)
        if len(first) > 1 and lookahead_bytes < 0:
            break
    if len(first) < 2:
        return 1, budget, chain.from_iterable(first)
    if automatic and len(first) < jobs and lookahead_bytes >= 0:
        # The stream ended early. Keep its batch boundaries and divide the budget
        # across the workers that will actually receive those batches.
        jobs, kernel_bytes, batch_limit = _scoring_workspace(len(first), budget)
    if kernel_bytes < 1 << 20:
        raise MemoryError(
            f"memory_budget_bytes={budget} bytes leaves {kernel_bytes} kernel bytes per worker "
            f"with n_jobs={jobs}; each kernel needs at least 1 MiB. Use fewer workers "
            "or increase memory_budget_bytes."
        )
    prepare = partial(_prepare_pool_batch, batch_limit=batch_limit)
    return jobs, kernel_bytes, map(prepare, chain(first, batches))


def _requested_feature_names(values):
    if isinstance(values, str):
        values = [values]
    values = list(values)
    if any(not isinstance(g, str) or not g for g in values):
        raise ValueError("Feature names must be nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate feature names")
    return values


def _feature_sums(cell, kernel, names):
    """Sum molecule feature vectors by gene within one cell.

    Each output row follows the order in ``names`` and equals ``U.T @ x``,
    where ``U`` is the kernel factor and ``x`` is the gene's binary label vector.
    Q and R reuse these sums without building the label vectors.
    """
    width = kernel._factor.shape[1]
    kernel._check_workspace("Feature-sum matrix", 8 * len(names) * width, divisor=4)
    totals = np.zeros((len(names), width), dtype=float)
    start = 0
    for coords, labels in cell.blocks():
        for i in range(0, len(labels), kernel.block_rows):
            codes = names.get_indexer(labels[i : i + kernel.block_rows])
            keep = codes >= 0
            rows = kernel._factor[start + i : start + i + len(codes)]
            np.add.at(totals, codes[keep], rows[keep])
        start += len(coords)
    return totals


def _spherical_result_frame(rows, return_pval, settings):
    frame = pd.DataFrame(rows)
    if return_pval and not frame.empty:
        frame["P_adj"] = frame.groupby("test", sort=False)["P_value"].transform(apply_bh_correction)
    frame.attrs["spherical"] = settings
    return frame


def _scorable_tests(counts, n, features, pairs, minimum, states, population, return_pval):
    """Register result rows in panel order. Only qualifying labels need kernel projections."""
    genes = counts.index[(counts >= minimum) & (counts < n)] if features is None else features
    scorable = []
    for key in chain(((gene, None) for gene in genes), pairs):
        gene, partner = key
        if key not in states:
            states[key] = FixedCountSum(
                int(partner is not None), population=population, return_pval=return_pval
            )
        a = int(counts.get(gene, 0))
        b = n - a if partner is None else int(counts.get(partner, 0))
        if a < minimum or (partner is not None and b < minimum):
            states[key].note_ineligible("below_min_gene_count")
        elif a == n:
            states[key].note_ineligible("constant_label")
        else:
            scorable.append((key, a, b))
    return scorable


class DetectorSpherical(Detector):
    """Test gene localization in segmented cells in two or three dimensions.

    Q measures the strength of one gene's spatial pattern. R measures how
    closely the patterns of two genes align. The null model assigns gene labels
    at random within each cell. It keeps molecule positions and gene counts fixed.

    Parameters
    ----------
    bandwidth : float, default 1.5
        Positive length in micrometres, shared across all cells. A larger
        value gives more weight to broad spatial patterns.
    order_weights : array-like of length 3, default (0.50, 0.35, 0.15)
        Weights for angular degrees 0, 1, and 2. These degrees detect radial,
        one-sided, and two-sided axial patterns, respectively. Use nonnegative
        weights with at least one positive value.
    quadrature_order : int or None, default None
        Number of radial frequency points for numerical integration. With
        ``None``, each cell's kernel selects the number from its largest
        distance to the origin and the bandwidth.
    memory_budget_bytes : int or str, default 2147483648 (2 GiB)
        Default scoring workspace across workers. Supply bytes or a size such as
        ``"256 MiB"`` (minimum 1 MiB).
        Also bounds the reader's buffered transcript rows. Input partitions,
        metadata, transport overhead and results contribute to total process memory.

    Notes
    -----
    Call :meth:`setup_data` with a SpatialData object or the path to its
    local Zarr store. Use :meth:`compute_qstat` for genes and
    :meth:`compute_rstat` for gene pairs. By default, each method returns
    one row per cell and test. Set ``groupby`` to a cell annotation to sum
    the scores within each group, such as a cell type.

    Use :meth:`iter_statistics` to read one result frame at a time. It uses
    one kernel per cell for all requested tests. If a kernel work array
    exceeds its allowance, ``MemoryError`` gives the cell ID and the minimum
    budget for that allocation. Spherical explanation maps are currently unimplemented.
    """

    _available_kernels = ("spherical",)
    min_cell_molecules: int = 1
    min_gene_count: int = 1

    def __init__(
        self,
        *,
        bandwidth=1.5,
        order_weights=(0.50, 0.35, 0.15),
        quadrature_order=None,
        memory_budget_bytes: int | str = _DEFAULT_CHUNK_BUDGET,
    ):
        budget = _parse_memory_budget(memory_budget_bytes, minimum_bytes=1 << 20)
        super().__init__(
            "spherical",
            bandwidth=bandwidth,
            order_weights=order_weights,
            quadrature_order=quadrature_order,
            memory_budget_bytes=budget,
        )

    def _merge_kernel_defaults(self, method, user_params):
        return user_params

    def setup_data(
        self, data, *, min_cell_molecules: int = 1, min_gene_count: int = 1, **reader_options
    ):
        """Configure the transcript reader for subsequent Q and R tests.

        Parameters
        ----------
        data : spatialdata.SpatialData, str, or pathlib.Path
            SpatialData object or path to a local SpatialData Zarr store. The
            detector reads transcripts when you request statistics.
        min_cell_molecules : int, default 1
            Positive integer. Keep cells with at least this many transcripts after reader filters.
        min_gene_count : int, default 1
            Positive integer. For a given cell, only test genes with at least this
            many transcripts after reader filters.
        **reader_options
            Keyword arguments for :func:`~sonic.spherical.data.iter_spatial_cells`.
            The options below control which transcripts and cells enter the tests.

        Other Parameters
        ----------------
        points_key : str, default "transcripts"
            Name of the transcript points element.
        table_key : str, default "cells"
            Name of the table that contains cell IDs and centroids.
        cell_key : str, optional
            Cell ID column in the points. The reader uses the instance key in
            the points metadata, or ``cell_index`` if that key is absent. IDs
            must match the same column in the cell table or its index.
        feature_key : str, optional
            Gene label column in the points. The reader uses the feature key in
            the points metadata, or ``feature_name`` if that key is absent.
        dimension : {2, 3}, default 2
            Use XY or XYZ coordinates, respectively.
        origin_kind : {"nuclear", "cell"}, default "nuclear"
            Use the nuclear centroid or the cell centroid as the origin.
        origin_columns : sequence of str, optional
            Cell-table columns for the origin in X, Y, and optionally Z order.
            Defaults are ``nucleus_centroid_x``, ``nucleus_centroid_y``, and
            in 3D, ``nucleus_centroid_z``. Cell origins use the prefix ``cell_``.
        coordinate_system : str, default "global"
            Coordinate system for transcript positions. Supply centroids in
            micrometres in this system.
        cell_ids : iterable, optional
            Restrict tests to these cell IDs. The default selects all cells.
        annotations : iterable of str, default ()
            Additional cell-table columns to read. The detector includes the
            column requested by ``groupby`` automatically.
        valid_origin_key : str, optional
            Boolean cell-table column. Skip cells with a false or missing flag.
        qv_key : str, optional
            Transcript quality column. Omit it to skip quality filtering.
        min_qv : float, default 20
            Keep transcripts with quality at or above this value when
            ``qv_key`` is set.
        cell_ordered : bool, default False
            Set to True if transcripts follow cell-table row order across all
            batches. The default buffers all selected transcript rows in memory.
        memory_budget_bytes : int or str, optional
            Optional lower limit for reader workspace within the effective call budget.
            In-memory input also needs space for one transcript partition.
        scratch_dir : str or pathlib.Path, optional
            Accepted for compatibility. The reader groups cells in memory.

        Returns
        -------
        DetectorSpherical
            This detector, ready to compute statistics.
        """
        self.min_cell_molecules, self.min_gene_count = (
            _require_integer(min_cell_molecules, "min_cell_molecules"),
            _require_integer(min_gene_count, "min_gene_count"),
        )
        self._source = data
        self._reader = dict(reader_options)
        if "cell_ids" in self._reader and self._reader["cell_ids"] is not None:
            self._reader["cell_ids"] = tuple(self._reader["cell_ids"])
        self._reader["annotations"] = tuple(self._reader.get("annotations", ()))
        self._data_ready = True
        return self

    def _require_setup(self):
        """A configured transcript reader is sufficient for a per-cell kernel."""
        if not self._data_ready:
            raise RuntimeError("Call setup_data before computing spherical statistics")

    def iter_statistics(
        self,
        *,
        features=(),
        pairs=(),
        groupby=None,
        return_pval=True,
        n_jobs: int | str = -1,
        memory_budget_bytes: int | str | None = None,
    ):
        """Yield Q and R results one cell or group at a time.

        Parameters
        ----------
        features : str, iterable of str, or None, default ()
            Genes for Q. The empty default skips Q. Use ``None`` to test
            every observed gene that passes the setup filters in each cell.
        pairs : iterable of (str, str), default ()
            Gene pairs for R. Give each pair of distinct genes once, in
            either order. The empty default skips R.
        groupby : str, optional
            Cell-table column, such as cell type. Sum scores and null moments
            within each group. By default, yield one frame per cell.
        return_pval : bool, default True
            Include ``P_value`` and ``P_adj``. Apply the Benjamini-Hochberg
            correction separately for Q and R within each cell or group.
        n_jobs : int or {"auto"}, default -1
            Number of processes for complete-cell scoring. Use a positive integer,
            -1 or "auto". Automatic selection accounts for CPUs and kernel workspace.
        memory_budget_bytes : int or str, optional
            Override the constructor workspace for this call (minimum 1 MiB).
            One worker gets the full kernel budget. Multiple workers share it
            equally and reserve a quarter of each share for input batches.

        Yields
        ------
        pandas.DataFrame
            One row per gene or pair. The ``test`` column identifies Q or R.
            ``statistic`` holds the score, and ``Feature_1`` and ``Feature_2``
            identify the genes. Only R uses ``Feature_2``. Group rows include
            ``dominant_singleton`` and ``max_variance_fraction``. See
            :ref:`spherical-calibration-diagnostics` for the warning thresholds.

        Notes
        -----
        All retained transcripts in a cell define its background. Q and R
        share one kernel per cell. Group results become available
        after the reader has processed all cells.
        """
        self._require_setup()
        budget = (
            self.kernel_params_["memory_budget_bytes"]
            if memory_budget_bytes is None
            else _parse_memory_budget(memory_budget_bytes, minimum_bytes=1 << 20)
        )
        workspace = _scoring_workspace(n_jobs, budget)
        features = None if features is None else _requested_feature_names(features)
        pairs = list(_iter_unique_feature_pairs(pairs, normalize_pair=_requested_feature_names))
        if features == [] and not pairs:
            return
        pending_warnings = (
            {"concentrated_sites": CONCENTRATED_SITES_WARNING}
            if groupby is None
            else {
                "high_variance_share_from_concentrated_cells": HIGH_VARIANCE_SHARE_WARNING,
                "dominant_singleton": DOMINANT_SINGLETON_WARNING,
            }
        )
        with closing(
            self._frames(
                features,
                pairs,
                groupby,
                return_pval,
                budget,
                workspace,
                automatic=n_jobs in (-1, "auto"),
            )
        ) as frames:
            for frame in frames:
                if return_pval and pending_warnings and not frame.empty:
                    for status in frame.status.unique():
                        message = pending_warnings.pop(status, None)
                        if message is not None:
                            warnings.warn(message, RuntimeWarning, stacklevel=2)
                yield frame

    def _frames(self, features, pairs, groupby, return_pval, budget, workspace, *, automatic):
        """Yield one frame per cell, or per annotation group when ``groupby`` is set.

        With ``return_pval=True``, apply Benjamini-Hochberg FDR correction within
        each frame, separately across genes for Q and across gene pairs for R.
        Only finite p-values enter each correction.
        """
        options = dict(self._reader)
        options["min_cell_molecules"] = self.min_cell_molecules
        reader_limit = _parse_memory_budget(
            options.get("memory_budget_bytes", budget), minimum_bytes=1 << 20
        )
        options["memory_budget_bytes"] = min(reader_limit, budget)
        if groupby is not None:
            options["annotations"] = tuple(dict.fromkeys((*options["annotations"], groupby)))
        settings = self._settings(groupby)
        grouped = {}
        group_sizes = Counter()
        with closing(iter_spatial_cells(self._source, **options)) as cells:
            jobs, kernel_bytes, inputs = _scoring_inputs(
                cells, workspace, budget, automatic=automatic
            )
            kernel_params = dict(self.kernel_params_, memory_budget_bytes=kernel_bytes)
            if jobs == 1:
                yield from self._score_cells(
                    kernel_params,
                    inputs,
                    features,
                    pairs,
                    settings,
                    return_pval,
                    grouped,
                    group_sizes,
                )
            else:
                # Ship only kernel settings and the panel. SpatialData stays in the reader.
                score = partial(_score_batch, kernel_params, features, pairs, settings, return_pval)
                with closing(ordered_batch_results(score, inputs, jobs)) as results:
                    for frames, partial_states, sizes in results:
                        yield from frames
                        group_sizes.update(sizes)
                        for group, states in partial_states.items():
                            totals = grouped.setdefault(group, {})
                            for key, state in states.items():
                                if key in totals:
                                    totals[key].merge(state)
                                else:
                                    totals[key] = state
        for group, states in grouped.items():
            if not states:
                continue
            yield _spherical_result_frame(
                self._rows(states, None, group, group_sizes[group]),
                return_pval,
                settings,
            )

    @classmethod
    def _score_cells(
        cls, kernel_params, cells, features, pairs, settings, return_pval, grouped, group_sizes
    ):
        """Stream cell frames or update group accumulators using one kernel per cell."""
        groupby = settings["groupby"]
        min_gene_count = settings["min_gene_count"]
        aggregate = groupby is not None
        for cell in cells:
            group = cell.cell_id if groupby is None else cell.annotations[groupby]
            if pd.isna(group):
                raise ValueError(f"Missing group annotation {groupby!r} for cell {cell.cell_id!r}")
            # Per-cell tests start fresh. Cells in a group share one dictionary of accumulators.
            # states[key] is a FixedCountSum for one Q or R test, keyed by (gene, None) or (gene, partner).
            states = grouped.setdefault(group, {}) if aggregate else {}
            if aggregate:
                group_sizes[group] += 1
            counts = cell.feature_counts()
            tests = _scorable_tests(
                counts, len(cell), features, pairs, min_gene_count, states, aggregate, return_pval
            )
            if not tests and (aggregate or not states):
                continue
            # Compute the cell's Q or R tests as well as useful diagnostics.
            diagnostic = cls._add_cell(kernel_params, cell, tests, states)
            if not aggregate:
                # Expand each accumulator into one row per test.
                rows = cls._rows(states, cell.cell_id, None, 1)
                for row in rows:
                    row.update(diagnostic)
                    row["n_molecules"] = len(cell)
                    row["count_1"] = int(counts.get(row["Feature_1"], 0))
                    row["count_2"] = int(counts.get(row["Feature_2"], 0))
                yield _spherical_result_frame(rows, return_pval, settings)

    def _settings(self, groupby):
        return {
            "bandwidth": self.kernel_params_["bandwidth"],
            "order_weights": tuple(self.kernel_params_["order_weights"]),
            "quadrature_order": self.kernel_params_["quadrature_order"],
            "dimension": self._reader.get("dimension", 2),
            "origin_kind": self._reader.get("origin_kind", "nuclear"),
            "min_cell_molecules": self.min_cell_molecules,
            "min_gene_count": self.min_gene_count,
            "groupby": groupby,
        }

    @staticmethod
    def _add_cell(kernel_params, cell, tests, states):
        """Add one cell's Q and R scores and fixed-count null moments to ``states``.

        The ``states`` dictionary maps ``(gene, None)`` for Q and ``(gene, partner)``
        for R to a :class:`~sonic.spherical.FixedCountSum`. Each accumulator tracks
        the test score, null moments, and cell diagnostics.
        """
        try:
            kernel = None
            if tests:
                try:
                    kernel = SphericalKernel(cell.coordinates, origin=cell.origin, **kernel_params)
                except DegenerateSupport:
                    for key, _, _ in tests:
                        states[key].note_degenerate_support()
            if kernel is not None:
                names = pd.Index(
                    list(dict.fromkeys(g for key, _, _ in tests for g in key if g is not None))
                )
                lookup = {g: i for i, g in enumerate(names)}
                sums = _feature_sums(cell, kernel, names)
                for key, a, b in tests:
                    gene, partner = key
                    other = None if partner is None else sums[lookup[partner]]
                    components = kernel._components(a, sums[lookup[gene]], b, other)
                    states[key].add(kernel, a, b, components, cell_id=cell.cell_id)
            return {
                "quadrature_order": kernel.quadrature_order if kernel is not None else None,
                "active_orders": kernel.active_orders if kernel is not None else (),
                "effective_sites": kernel.effective_sites if kernel is not None else np.nan,
            }
        except MemoryError as exc:
            raise MemoryError(f"Cell {cell.cell_id!r}: {exc}") from exc

    @staticmethod
    def _rows(states, cell, group, n_seen):
        """Return one result row per Q gene or R pair for a cell or group.

        Each row combines one accumulator's ``result()`` with the gene names, cell or group
        identifier, and number of cells seen.
        """
        return [
            dict(
                cell_id=cell,
                group=group,
                n_cells_seen=n_seen,
                test="Q" if partner is None else "R",
                Feature_1=gene,
                Feature_2=partner,
                **s.result(),
            )
            for (gene, partner), s in states.items()
        ]

    def _collect(self, test, **options):
        """Combine result frames into one Q or R DataFrame.

        Use the public column names for the requested test. If the iterator
        yields no frames, return an empty table with its columns and settings.
        """
        frames = list(self.iter_statistics(**options))
        if frames:
            out = pd.concat(frames, ignore_index=True)
        else:
            empty = FixedCountSum(
                int(test == "R"),
                population=options["groupby"] is not None,
                return_pval=options["return_pval"],
            )
            out = pd.DataFrame(
                columns=self._rows({("", "" if test == "R" else None): empty}, None, None, 0)[0]
            )
            if options["return_pval"]:
                out["P_adj"] = np.nan
            if options["groupby"] is None:
                out["quadrature_order"], out["active_orders"] = None, None
                out["effective_sites"] = np.nan
            out.attrs["spherical"] = self._settings(options["groupby"])
        out = out.rename(columns={"statistic": test})
        if test == "Q":
            out = out.drop(columns="Feature_2").rename(columns={"Feature_1": "Feature"})
        return out

    def compute_qstat(
        self,
        features=None,
        *,
        groupby=None,
        return_pval=True,
        n_jobs: int | str = -1,
        memory_budget_bytes: int | str | None = None,
    ):
        """Test each gene for spatial localization within cells.

        Parameters
        ----------
        features : str, iterable of str, or None, default None
            Genes to test. By default, test every observed gene that passes
            the setup filters in each cell.
        groupby : str, optional
            Cell-table column for grouping cells. By default, report Q for
            each cell. With a group, sum Q over eligible cells in that group.
        return_pval : bool, default True
            Include the upper-tail ``P_value`` and its Benjamini-Hochberg
            adjustment (``P_adj``) across genes within each cell or group.
        n_jobs : int or {"auto"}, default -1
            Number of processes for complete-cell scoring. Use a positive integer,
            -1 or "auto". Automatic selection accounts for CPUs and kernel workspace.
        memory_budget_bytes : int or str, optional
            Override the constructor workspace for this call (minimum 1 MiB).
            One worker gets the full kernel budget. Multiple workers share it
            equally and reserve a quarter of each share for input batches.

        Returns
        -------
        pandas.DataFrame
            One row per gene and cell or group. ``Feature`` names the gene.
            ``Q`` is its localization score. ``degree_0``, ``degree_1``, and
            ``degree_2`` give the contributions to Q. The table also includes
            the null mean, null variance, and test status.
        """
        return self._collect(
            "Q",
            features=features,
            groupby=groupby,
            return_pval=return_pval,
            n_jobs=n_jobs,
            memory_budget_bytes=memory_budget_bytes,
        )

    def compute_rstat(
        self,
        features_x=None,
        features_y=None,
        *,
        pairs=None,
        groupby=None,
        return_pval=True,
        n_jobs: int | str = -1,
        memory_budget_bytes: int | str | None = None,
    ):
        """Test whether two genes have related spatial patterns within cells.

        Parameters
        ----------
        features_x : str or iterable of str, optional
            Gene panel. Supply this panel alone to test all distinct pairs
            within it.
        features_y : str or iterable of str, optional
            Second panel. With ``features_x``, test each distinct cross-panel
            pair once. Genes can occur in both panels.
        pairs : iterable of (str, str), optional
            Explicit pairs to test. Use this option without gene panels.
            Give each pair of distinct genes once, in either order.
        groupby : str, optional
            Cell-table column for grouping cells. By default, report R for
            each cell. With a group, sum R over eligible cells in that group.
        return_pval : bool, default True
            Include the two-sided ``P_value`` and its Benjamini-Hochberg
            adjustment (``P_adj``) across pairs within each cell or group.
        n_jobs : int or {"auto"}, default -1
            Number of processes for complete-cell scoring. Use a positive integer,
            -1 or "auto". Automatic selection accounts for CPUs and kernel workspace.
        memory_budget_bytes : int or str, optional
            Override the constructor workspace for this call (minimum 1 MiB).
            One worker gets the full kernel budget. Multiple workers share it
            equally and reserve a quarter of each share for input batches.

        Returns
        -------
        pandas.DataFrame
            One row per pair and cell or group. ``Feature_1`` and ``Feature_2``
            name the genes. ``R`` is the signed score. ``excess`` measures the
            difference from its fixed-count null mean. The table also includes
            contributions by angular degree, the null variance, and test status.
        """
        if pairs is None:
            if features_x is None:
                raise ValueError("Supply pairs or features_x for spherical R")
            x = _requested_feature_names(features_x)
            if features_y is None:
                pairs = combinations(x, 2)
            else:
                pairs = (
                    pair
                    for pair in product(x, _requested_feature_names(features_y))
                    if pair[0] != pair[1]
                )
                pairs = {frozenset(p): p for p in pairs}.values()
        elif features_x is not None or features_y is not None:
            raise ValueError("Supply either pairs or feature panels")
        return self._collect(
            "R",
            pairs=pairs,
            groupby=groupby,
            return_pval=return_pval,
            n_jobs=n_jobs,
            memory_budget_bytes=memory_budget_bytes,
        )


def _score_batch(kernel_params, features, pairs, settings, return_pval, cells):
    groups, sizes = {}, Counter()
    try:
        frames = list(
            DetectorSpherical._score_cells(
                kernel_params, cells, features, pairs, settings, return_pval, groups, sizes
            )
        )
    except MemoryError as exc:
        raise MemoryError(
            f"{exc} The reported kernel allowance and minimum are per worker. "
            "Use fewer workers or increase the total memory_budget_bytes."
        ) from exc
    return frames, groups, sizes
