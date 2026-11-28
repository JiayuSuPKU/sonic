"""Stream fixed-count spherical localization tests across segmented cells."""

import warnings
from collections import Counter
from contextlib import closing
from functools import partial
from itertools import chain, combinations, islice, product
from uuid import uuid4

import numpy as np
import pandas as pd

from sonic.detectors.base import Detector
from sonic.kernels.spherical import DegenerateSupport, SphericalKernel, _basis_layout
from sonic.spherical import iter_spatial_cells
from sonic.spherical._calibration import (
    CONCENTRATED_SITES_WARNING,
    DOMINANT_SINGLETON_WARNING,
    HIGH_VARIANCE_SHARE_WARNING,
    FixedCountSum,
)
from sonic.spherical._parallel import (
    BatchPool,
    CellWorkspace,
    packed_cell_bytes,
    requested_jobs,
)
from sonic.spherical._store import _frame_bytes
from sonic.spherical.data import _DEFAULT_MIN_QV, _resolve_spatial_dimension
from sonic.statistics import apply_bh_correction
from sonic.utils import (
    _DEFAULT_CHUNK_BUDGET,
    _iter_unique_feature_pairs,
    _parse_memory_budget,
    _require_integer,
)

_BATCH_CELLS = 32


# Estimate a FixedCountSum, its dictionary entry and the resulting pandas row.
_TEST_BYTES = 4096
# Pair tuple, validation key, and space in the list and hash table.
_PAIR_BYTES = 512


def _requested_feature_names(values):
    if isinstance(values, str):
        values = [values]
    values = list(values)
    if any(not isinstance(g, str) or not g for g in values):
        raise ValueError("Feature names must be nonempty strings")
    if len(set(values)) != len(values):
        raise ValueError("Duplicate feature names")
    return values


def _requested_pairs(pairs, panels, budget):
    """Build one reusable R panel within the space left for reading and scoring."""
    limit = (budget - 1) // _PAIR_BYTES

    def check(count):
        if count > limit:
            raise MemoryError(
                f"The R pair panel exceeds the allowance of {limit:,} pairs. "
                "Select fewer pairs or increase memory_budget_bytes."
            )

    if panels is None:
        if hasattr(pairs, "__len__"):
            check(len(pairs))
        unique = _iter_unique_feature_pairs(pairs, normalize_pair=_requested_feature_names)
        result = list(islice(unique, limit + 1))
        check(len(result))
        return result

    x, y = panels
    x = _requested_feature_names(x)
    if y is None:
        check(len(x) * (len(x) - 1) // 2)
        return list(combinations(x, 2))
    y = _requested_feature_names(y)
    overlap = len(set(x).intersection(y))
    # Exclude the diagonal and count each unordered pair in the overlap once.
    check(len(x) * len(y) - overlap * (overlap + 1) // 2)
    unique = {frozenset(pair): pair for pair in product(x, y) if pair[0] != pair[1]}
    return list(unique.values())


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
    if not frame.empty:
        # Q-only results still have a nullable text column for the unused R partner.
        frame["Feature_2"] = frame["Feature_2"].astype(frame["test"].dtype)
        if return_pval:
            frame["P_adj"] = frame.groupby("test", sort=False)["P_value"].transform(
                apply_bh_correction
            )
    frame.attrs["spherical"] = settings
    return frame


class _GroupWorkspace:
    def __init__(self, available):
        self.available = available

    def reserve(self, size):
        if size > self.available:
            raise MemoryError(
                "Group accumulators exceed memory_budget_bytes. "
                "Stream per-cell results or increase the budget."
            )
        self.available -= size


def _merge_groups(grouped, partial, storage):
    for group, states in partial.items():
        if group not in grouped:
            storage.reserve(256)
        totals = grouped.setdefault(group, {})
        for key, state in states.items():
            if key in totals:
                totals[key].merge(state)
            else:
                storage.reserve(_TEST_BYTES)
                totals[key] = state


def _worker_kernel_bytes(cell, *, params, minimum, max_names):
    """Estimate the largest kernel allowance needed by this cell and test panel."""
    order, dims, _ = _basis_layout(
        cell.coordinates,
        cell.origin,
        params["bandwidth"],
        params["order_weights"],
        params["quadrature_order"],
        check_points=False,
    )
    width = order * int(dims.sum())
    names = min(cell._name_count, len(cell) // minimum)
    if max_names is not None:
        names = min(names, max_names)
    # Minimum kernel allowances for quadrature, the factor, its Gram matrix,
    # and the per-gene feature sums, respectively.
    return max(128 * width, 16 * len(cell) * width, 24 * width**2, 32 * names * width)


def _serial_kernel_budget(budget, counts, features, pairs, n, minimum, grouped):
    available = budget - 128 * len(counts)
    if not grouped:
        genes = (
            len(features)
            if features is not None
            else int(((counts >= minimum) & (counts < n)).sum())
        )
        available -= _TEST_BYTES * (genes + len(pairs))
    if available <= 0:
        raise MemoryError("Per-cell result rows exceed memory_budget_bytes.")
    return available


def _scorable_tests(
    counts, n, features, pairs, minimum, states, population, return_pval, *, storage=None
):
    """Register result rows in panel order. Only qualifying labels need kernel projections."""
    genes = counts.index[(counts >= minimum) & (counts < n)] if features is None else features
    scorable = []
    for key in chain(((gene, None) for gene in genes), pairs):
        gene, partner = key
        if key not in states:
            if storage is not None:
                storage.reserve(_TEST_BYTES)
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
        Total workspace for one call. Supply at least 1 MiB as bytes or a size
        such as ``"256 MiB"``. The reader, kernels, and results share this
        budget. Input partitions and process overhead also use memory.

    Attributes
    ----------
    dimension_ : int or None
        Coordinate dimension selected by ``setup_data``. None before setup.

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
    dimension_: int | None = None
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
        self,
        data,
        *,
        dimension="auto",
        min_cell_molecules: int = 1,
        min_gene_count: int = 1,
        **reader_options,
    ):
        """Configure the transcript reader for subsequent Q and R tests.

        Parameters
        ----------
        data : spatialdata.SpatialData, str, or pathlib.Path
            SpatialData object or path to a local SpatialData Zarr store. The
            detector reads transcript rows when you request statistics.
        dimension : {2, 3, 'auto'}, default 'auto'
            Use XYZ when the transcript axes and the selected origin both include Z.
            Otherwise use XY. Set 2 to project onto XY or 3 to require XYZ.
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
        scratch_dir : str or pathlib.Path, optional
            Accepted for compatibility. The reader groups cells in memory.

        Returns
        -------
        DetectorSpherical
            This detector, ready to compute statistics.
        """
        if "memory_budget_bytes" in reader_options:
            raise TypeError("Set memory_budget_bytes on the detector or the statistics call.")
        dimension, origin_columns = _resolve_spatial_dimension([data], dimension, reader_options)
        self.min_cell_molecules, self.min_gene_count = (
            _require_integer(min_cell_molecules, "min_cell_molecules"),
            _require_integer(min_gene_count, "min_gene_count"),
        )
        self._source = data
        self.dimension_ = dimension
        self._reader = dict(reader_options, dimension=dimension, origin_columns=origin_columns)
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
        for_aggregation: bool = False,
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
        for_aggregation : bool, default False
            Include the inputs for aggregate_statistics(). Requires per-cell
            results and p-values. Retain empty cells and preserve frame metadata
            when passing or collecting this stream. With zero retained cells,
            yield one empty frame carrying the run settings.
        n_jobs : int or {"auto"}, default -1
            Number of processes for complete-cell scoring. Use a positive integer,
            -1 or "auto". Automatic selection accounts for CPUs and kernel workspace.
        memory_budget_bytes : int or str, optional
            Workspace for this call. The default uses the detector budget.
            Supply at least 1 MiB. The reader, workers, and group results share this space.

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
        share one kernel per cell. Automatic scheduling runs a cell in the
        caller if its kernel exceeds the worker allowance. Group results become
        available after the reader has processed all cells.

        After the decoder and persistent reader data have their share, grouped tests
        reserve one third of the remainder for group totals. The R pair panel
        also counts toward the call budget. Allow extra space for frames you keep.
        """
        yield from self._statistics(
            features=features,
            pairs=pairs,
            groupby=groupby,
            return_pval=return_pval,
            for_aggregation=for_aggregation,
            n_jobs=n_jobs,
            budget=self._call_budget(memory_budget_bytes),
        )

    def _call_budget(self, override):
        if override is None:
            return self.kernel_params_["memory_budget_bytes"]
        return _parse_memory_budget(override, minimum_bytes=1 << 20)

    def _statistics(
        self,
        *,
        features=(),
        pairs=(),
        groupby=None,
        return_pval=True,
        for_aggregation=False,
        n_jobs=-1,
        budget,
        r_panels=None,
    ):
        self._require_setup()
        n_jobs = requested_jobs(n_jobs)
        if for_aggregation and (groupby is not None or not return_pval):
            raise ValueError("for_aggregation requires per-cell results with return_pval=True")
        features = None if features is None else _requested_feature_names(features)
        pairs = _requested_pairs(pairs, r_panels, budget)
        budget -= _PAIR_BYTES * len(pairs)
        if features == [] and not pairs and not for_aggregation:
            return
        pending_warnings = (
            {"concentrated_sites": CONCENTRATED_SITES_WARNING}
            if groupby is None
            else {
                "high_variance_share_from_concentrated_cells": HIGH_VARIANCE_SHARE_WARNING,
                "dominant_singleton": DOMINANT_SINGLETON_WARNING,
            }
        )
        run_id = uuid4().hex if for_aggregation else None
        settings = self._settings(None) if for_aggregation else None
        with closing(
            self._frames(
                features,
                pairs,
                groupby,
                return_pval,
                budget,
                n_jobs,
                for_aggregation=for_aggregation,
            )
        ) as frames:
            empty_run = True
            for frame in frames:
                empty_run = False
                if for_aggregation:
                    frame.attrs.update(run_id=run_id, spherical=settings)
                if return_pval and pending_warnings and not frame.empty:
                    for status in frame.status.unique():
                        message = pending_warnings.pop(status, None)
                        if message is not None:
                            warnings.warn(message, RuntimeWarning, stacklevel=2)
                yield frame
            if for_aggregation and empty_run:
                frame = pd.DataFrame()
                frame.attrs.update(run_id=run_id, spherical=settings, cell_record=None)
                yield frame

    def _frames(
        self,
        features,
        pairs,
        groupby,
        return_pval,
        budget,
        n_jobs,
        *,
        for_aggregation,
    ):
        """Yield one frame per cell, or per annotation group when ``groupby`` is set.

        With ``return_pval=True``, apply Benjamini-Hochberg FDR correction within
        each frame, separately across genes for Q and across gene pairs for R.
        Only finite p-values enter each correction.
        """
        options = dict(self._reader)
        options["min_cell_molecules"] = self.min_cell_molecules
        workspace = CellWorkspace(budget)
        options["memory_budget_bytes"] = workspace
        if groupby is not None:
            options["annotations"] = tuple(dict.fromkeys((*options["annotations"], groupby)))
        settings = self._settings(groupby)
        # When for_aggregation, the frame also records per-cell null info for later regrouping.
        if for_aggregation:
            settings["_for_aggregation"] = True
        grouped = {}
        group_sizes = Counter()

        def estimate(cell):
            genes = (
                len(features)
                if features is not None
                else min(cell._name_count, len(cell) // self.min_gene_count)
            )
            return packed_cell_bytes(cell) + _TEST_BYTES * (genes + len(pairs)) + 1024

        worker_workspace = partial(
            _worker_kernel_bytes,
            params=self.kernel_params_,
            minimum=self.min_gene_count,
            max_names=None if features is None else len(features) + 2 * len(pairs),
        )
        with (
            closing(iter_spatial_cells(self._source, **options)) as stream,
            closing(BatchPool()) as pool,
        ):
            ordered = options.get("cell_ordered", False)
            cells, available = workspace.open_cells(stream, ordered=ordered)
            group_budget = available // 3 if groupby is not None else 0
            workspace.reserve(group_budget)
            storage = _GroupWorkspace(group_budget) if groupby is not None else None
            for jobs, kernel_bytes, inputs in workspace.scoring_runs(
                cells,
                n_jobs,
                ordered=ordered,
                estimate=estimate,
                batch_size=_BATCH_CELLS,
                min_worker_bytes=1 << 20,
                worker_workspace=worker_workspace,
            ):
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
                        storage=storage,
                        serial=True,
                    )
                else:
                    # Ship only kernel settings and the panel. SpatialData stays in the reader.
                    score = partial(
                        _score_batch, kernel_params, features, pairs, settings, return_pval
                    )
                    with closing(pool.results(score, inputs, jobs)) as results:
                        for frames, partial_states, sizes in results:
                            yield from frames
                            group_sizes.update(sizes)
                            _merge_groups(grouped, partial_states, storage)
                            del frames, partial_states, sizes
        for group in group_sizes:
            states = grouped.pop(group)
            if not states:
                continue
            yield _spherical_result_frame(
                self._rows(states, None, group, group_sizes[group]),
                return_pval,
                settings,
            )

    @classmethod
    def _score_cells(
        cls,
        kernel_params,
        cells,
        features,
        pairs,
        settings,
        return_pval,
        grouped,
        group_sizes,
        *,
        storage=None,
        serial=False,
    ):
        """Stream cell frames or update group accumulators using one kernel per cell."""
        groupby = settings["groupby"]
        min_gene_count = settings["min_gene_count"]
        sum_by_group = groupby is not None
        include_regrouping_data = settings.get("_for_aggregation", False)
        for cell in cells:
            group = cell.cell_id if groupby is None else cell.annotations[groupby]
            if pd.isna(group):
                raise ValueError(f"Missing group annotation {groupby!r} for cell {cell.cell_id!r}")
            # Per-cell tests start fresh. Cells in a group share one dictionary of accumulators.
            # states[key] is a FixedCountSum for one Q or R test, keyed by (gene, None) or (gene, partner).
            if storage is not None and group not in grouped:
                storage.reserve(256)
            states = grouped.setdefault(group, {}) if sum_by_group else {}
            if sum_by_group:
                group_sizes[group] += 1
            counts = cell.feature_counts()
            params = kernel_params
            if serial:
                available = _serial_kernel_budget(
                    kernel_params["memory_budget_bytes"],
                    counts,
                    features,
                    pairs,
                    len(cell),
                    min_gene_count,
                    sum_by_group,
                )
                params = dict(kernel_params, memory_budget_bytes=available)
            tests = _scorable_tests(
                counts,
                len(cell),
                features,
                pairs,
                min_gene_count,
                states,
                sum_by_group,
                return_pval,
                storage=storage,
            )
            if not tests and (sum_by_group or not states) and not include_regrouping_data:
                continue
            # Compute the cell's Q or R tests as well as useful diagnostics.
            if tests and params["memory_budget_bytes"] < 1 << 20:
                raise MemoryError(
                    f"Cell {cell.cell_id!r}: less than 1 MiB remains for its kernel. "
                    "Use fewer workers or increase memory_budget_bytes."
                )
            diagnostic = cls._add_cell(
                params, cell, tests, states, save_shape=include_regrouping_data
            )
            if not sum_by_group:
                # Expand each accumulator into one row per test.
                yield cls._cell_frame(cell, counts, states, diagnostic, return_pval, settings)

    @classmethod
    def _cell_frame(cls, cell, counts, states, diagnostic, return_pval, settings):
        include_regrouping_data = settings.get("_for_aggregation", False)
        shape = diagnostic.pop("null_shape", None)
        rows = cls._rows(states, cell.cell_id, None, 1)
        for row in rows:
            row.update(diagnostic)
            row["n_molecules"] = len(cell)
            row["count_1"] = int(counts.get(row["Feature_1"], 0))
            row["count_2"] = int(counts.get(row["Feature_2"], 0))
            if include_regrouping_data and row["test"] == "R":
                state = states[row["Feature_1"], row["Feature_2"]]
                row["null_variance_positive"], row["null_variance_negative"] = state._gamma_moments[
                    0, 1:
                ]
        frame = _spherical_result_frame(rows, return_pval, settings)
        if include_regrouping_data:
            frame.attrs["cell_record"] = (
                cell.cell_id,
                len(cell),
                diagnostic["effective_sites"],
                shape,
                len(frame),
            )
        return frame

    def _settings(self, groupby):
        qv_key = self._reader.get("qv_key")
        return {
            "bandwidth": self.kernel_params_["bandwidth"],
            "order_weights": tuple(self.kernel_params_["order_weights"]),
            "quadrature_order": self.kernel_params_["quadrature_order"],
            "dimension": self._reader.get("dimension", 2),
            "origin_kind": self._reader.get("origin_kind", "nuclear"),
            "qv_key": qv_key,
            "min_qv": self._reader.get("min_qv", _DEFAULT_MIN_QV) if qv_key is not None else None,
            "min_cell_molecules": self.min_cell_molecules,
            "min_gene_count": self.min_gene_count,
            "groupby": groupby,
        }

    @staticmethod
    def _add_cell(kernel_params, cell, tests, states, *, save_shape=False):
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
            diagnostic = {
                "quadrature_order": kernel.quadrature_order if kernel is not None else None,
                "active_orders": kernel.active_orders if kernel is not None else (),
                "effective_sites": kernel.effective_sites if kernel is not None else np.nan,
            }
            if save_shape:
                diagnostic["null_shape"] = kernel._geometry[3] if kernel is not None else np.nan
            return diagnostic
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
        budget = self._call_budget(options.pop("memory_budget_bytes"))
        retained = budget // 4
        frames = []
        used = 0
        with closing(self._statistics(**options, budget=budget - retained)) as stream:
            for frame in stream:
                used += _frame_bytes(frame)
                if used > retained:
                    raise MemoryError(
                        "Collected statistics exceed memory_budget_bytes. "
                        "Use iter_statistics or write_per_cell_statistics to stream results."
                    )
                frames.append(frame)
        # Reader and workers have closed. The budget now also covers concatenation.
        return self._collected_frame(
            frames, test, options["return_pval"], self._settings(options["groupby"])
        )

    @classmethod
    def _collected_frame(cls, frames, test, return_pval, settings):
        """Format streamed or reconstructed results with the public Q/R schema."""
        if frames:
            out = pd.concat(frames, ignore_index=True)
        else:
            empty = FixedCountSum(
                int(test == "R"),
                population=settings["groupby"] is not None,
                return_pval=return_pval,
            )
            out = pd.DataFrame(
                columns=cls._rows({("", "" if test == "R" else None): empty}, None, None, 0)[0]
            )
            if return_pval:
                out["P_adj"] = np.nan
            if settings["groupby"] is None:
                out["quadrature_order"], out["active_orders"] = None, None
                out["effective_sites"] = np.nan
        out.attrs["spherical"] = settings
        if test is None:
            return out
        out = out.rename(columns={"statistic": test})
        if test == "Q":
            out = out.drop(columns="Feature_2").rename(columns={"Feature_1": "Feature"})
        return out

    def write_per_cell_statistics(
        self, path, *, features=(), pairs=(), n_jobs=-1, memory_budget_bytes=None
    ):
        """Score Q genes and R pairs with one kernel per cell and save the results.

        Parameters
        ----------
        path : str or pathlib.Path
            New output directory. ``cells.parquet`` records all retained cells,
            including those with zero tests. ``statistics.parquet`` contains the
            per-cell scores, p-values, and calibration inputs for regrouping.
        features : str, iterable of str, or None, default ()
            Genes for Q. Use ``None`` for all genes passing the per-cell filters.
            The empty default skips Q.
        pairs : iterable of (str, str), default ()
            Gene pairs for R. Give each pair of distinct genes once, in either
            order. The empty default skips R.
        n_jobs : int or {"auto"}, default -1
            Number of processes for scoring complete cells. Use a positive
            integer, or ``-1`` or ``"auto"`` to use the available CPUs and workspace.
        memory_budget_bytes : int or str, optional
            Workspace for this call, in bytes or as a size such as ``"2 GiB"``.
            The default uses the detector budget. The writer gets one quarter.
            Each input batch can use one third of the writer's share.

        Returns
        -------
        None

        Raises
        ------
        FileExistsError
            If the output directory or file already exists.
        RuntimeError
            If ``setup_data`` has not configured the transcript reader.

        See Also
        --------
        iter_statistics : Stream per-cell Q and R results in memory.
        aggregate_statistics : Regroup saved or streamed per-cell results.
        """
        from sonic.spherical._store import write_statistics

        budget = self._call_budget(memory_budget_bytes)
        retained = budget // 4
        with closing(
            self._statistics(
                features=features,
                pairs=pairs,
                for_aggregation=True,
                n_jobs=n_jobs,
                budget=budget - retained,
            )
        ) as frames:
            write_statistics(path, frames, batch_bytes=retained // 3)

    @classmethod
    def aggregate_statistics(cls, source, *, groupby):
        """Compute population Q and R tests from previously scored cells.

        Parameters
        ----------
        source : str, os.PathLike, or iterable of pandas.DataFrame
            Directory created by ``write_per_cell_statistics`` or frames from
            ``iter_statistics(for_aggregation=True)``.
            Pass frames from one run in their original order with metadata intact.
        groupby : pandas.Series
            Group labels indexed by unique cell ID. Supply a nonmissing label for
            every retained cell, including cells with zero tests. Extra IDs are ignored.

        Returns
        -------
        pandas.DataFrame
            One row per group and requested or observed test. ``test`` identifies
            Q or R and ``statistic`` holds the summed score. ``n_cells_seen`` counts
            all retained cells in the group and ``n_cells`` counts those eligible
            for the test. ``P_value`` is upper-tail for Q and two-sided for R.
            ``P_adj`` applies Benjamini-Hochberg separately to Q genes and R pairs
            within each group.

        Raises
        ------
        ValueError
            If the labels do not cover the retained cells, cell IDs repeat, or
            the input lacks consistent per-cell calibration data.

        See Also
        --------
        iter_statistics : Produce per-cell frames for in-memory aggregation.
        write_per_cell_statistics : Save per-cell results for later aggregation.
        """
        from sonic.spherical._store import aggregate_cells

        settings, sizes, grouped = aggregate_cells(source, groupby)
        frames = [
            _spherical_result_frame(cls._rows(states, None, group, sizes[group]), True, settings)
            for group, states in grouped.items()
            if states
        ]
        frame = cls._collected_frame(frames, None, True, settings)
        if frame.status.eq("high_variance_share_from_concentrated_cells").any():
            warnings.warn(HIGH_VARIANCE_SHARE_WARNING, RuntimeWarning, stacklevel=2)
        if frame.status.eq("dominant_singleton").any():
            warnings.warn(DOMINANT_SINGLETON_WARNING, RuntimeWarning, stacklevel=2)
        return frame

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
            Workspace for this call. The default uses the detector budget (minimum 1 MiB).
            One quarter is for collected result frames. The rest covers reading and scoring.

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
            Workspace for this call. The default uses the detector budget (minimum 1 MiB).
            One quarter is for collected result frames. The remaining space covers
            the pair panel, reading, and scoring.

        Returns
        -------
        pandas.DataFrame
            One row per pair and cell or group. ``Feature_1`` and ``Feature_2``
            name the genes. ``R`` is the signed score. ``excess`` measures the
            difference from its fixed-count null mean. The table also includes
            contributions by angular degree, the null variance, and test status.
        """
        if pairs is None and features_x is None:
            raise ValueError("Supply pairs or features_x for spherical R")
        if pairs is not None and (features_x is not None or features_y is not None):
            raise ValueError("Supply either pairs or feature panels")
        return self._collect(
            "R",
            pairs=pairs,
            r_panels=(features_x, features_y) if pairs is None else None,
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
