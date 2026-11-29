"""Sparse, additive summaries of cell spectra on a common physical grid."""

from __future__ import annotations

from contextlib import closing
from copy import copy
from dataclasses import dataclass
from functools import partial
from itertools import islice

import numpy as np
import pandas as pd

from sonic.spherical import CellSpectrum, iter_spatial_cells
from sonic.spherical._parallel import (
    BatchPool,
    CellWorkspace,
    packed_cell_bytes,
)


def _cell_spectrum(template, genes, cell):
    transform = copy(template)
    counts = cell.feature_counts()
    features = [
        gene
        for gene, count in counts.items()
        if (genes is None or gene in genes)
        and min(count, len(cell) - count) >= transform.min_label_count
    ]
    # Keep the decoded labels and feature-count table alongside the transform arrays.
    transform.memory_budget_bytes -= 8 * len(cell) + 128 * len(counts)
    if transform.memory_budget_bytes <= 0:
        raise MemoryError(f"Cell {cell.cell_id!r}: decoded labels exceed memory_budget_bytes.")
    labels = np.fromiter((cell._names[i] for i in cell._rows["gene"]), object, count=len(cell))
    spectrum = transform.transform(
        coords=cell.coordinates,
        labels=labels,
        features=features,
        origin=cell.origin,
        origin_kind=cell.origin_kind,
        cell_id=cell.cell_id,
    )
    return spectrum, cell.annotations


def _spectra_batch(transform, genes, cells):
    return [_cell_spectrum(transform, genes, cell) for cell in cells]


def spatial_records(samples, transform, sums, reader, n_jobs, batch_size, budget):
    """Yield one spectrum per complete cell and keep each source in input order.

    Parameters
    ----------
    samples : iterable of spatialdata.SpatialData or path
        Transcript sources in the order used to identify samples.
    transform : SphericalTransform
        Transform that defines the dimension and frequency grid.
    sums : ProfileSums
        Accumulator that supplies the gene panel and cell annotation names.
    reader : dict
        Options for the transcript reader.
    n_jobs : int or {'auto'}
        Maximum worker count. Use ``1`` for serial scoring.
        Use ``-1`` or ``'auto'`` for automatic selection.
    batch_size : int
        Maximum number of complete cells per worker batch.
    budget : int
        Bytes available for the current fit after accounting for any previous fit.

    Yields
    ------
    tuple
        Zero-based source index, cell spectrum, and cell annotations.

    Raises
    ------
    MemoryError
        If the retained sums, reader, or transform exceed their allowance.

    Notes
    -----
    For each source, first deduct the existing profile sums. Reserve half of the
    amount from ``CellWorkspace.open_cells`` for new sums. The reader and cell
    transforms share the remaining space.
    """
    model = copy(transform)
    panel = sums.panel
    bands = len(model.band_edges) - 1
    bytes_per_gene = 16 * sums.bins + 8 * bands + 128
    grid_bytes = (
        model.frequencies.nbytes + model.orders.nbytes + model.band_edges.nbytes + 8 * sums.bins
    )
    panel_bytes = 0 if panel is None else 128 * len(panel)

    def estimate(cell):
        genes = min(cell._name_count, len(cell) // model.min_label_count)
        if panel is not None:
            genes = min(genes, len(panel))
        return packed_cell_bytes(cell) + genes * bytes_per_gene + panel_bytes + grid_bytes + 2048

    for source, sample in enumerate(samples):
        retained = sums._storage_bytes(n_cells=sums._n_seen)
        if retained >= budget:
            raise MemoryError(
                "Retained profile sums leave no reader workspace in memory_budget_bytes."
            )
        workspace = CellWorkspace(budget - retained)
        with (
            closing(
                iter_spatial_cells(
                    sample,
                    dimension=model.dimension,
                    annotations=sums.keys,
                    **reader,
                    memory_budget_bytes=workspace,
                )
            ) as stream,
            closing(BatchPool()) as pool,
        ):
            ordered = reader.get("cell_ordered", False)
            cells, available = workspace.open_cells(stream, ordered=ordered)
            # The sums grow in the parent while workers transform new cells.
            workspace.reserve(available // 2)
            sums._budget = retained + available // 2
            for jobs, work, inputs in workspace.scoring_runs(
                cells,
                n_jobs,
                ordered=ordered,
                estimate=estimate,
                batch_size=batch_size,
            ):
                model.memory_budget_bytes = work
                if jobs == 1:
                    for cell in inputs:
                        spectrum, labels = _cell_spectrum(model, panel, cell)
                        yield source, spectrum, labels
                        del cell
                    continue

                worker = partial(_spectra_batch, model, panel)
                with closing(pool.results(worker, inputs, jobs)) as results:
                    for records in results:
                        for spectrum, labels in records:
                            yield source, spectrum, labels
                        del records


@dataclass(slots=True)
class _PowerSum:
    """Sum weighted power for one gene in one profile.

    Track the contributing cell count and the sums of weights and squared weights.
    """

    power: np.ndarray
    count: int = 0
    weight: float = 0.0
    weight_sq: float = 0.0

    def add(self, power, weight):
        self.power += power * weight
        self.count += 1
        self.weight += weight
        self.weight_sq += weight**2


class ProfileSums:
    """Sum cell power profiles on a common frequency grid.

    Parameters
    ----------
    transform : SphericalTransform
        Transform that defines the grid and the settings for the input spectra.
    gene_names : sequence or None
        Genes in output order. Use None to collect eligible genes in the order
        they first appear.
    unit_key : str
        Name of the cell annotation that identifies each unit, such as a donor.
    groupby : str or None
        Name of the cell annotation that divides each unit into groups, such as
        cell type. Each observed unit and group combination has one profile per
        gene. With None, each unit has one profile per gene.
    budget : int
        Memory limit in bytes for the estimated size of the profile fit.
    cell_weighting : {"equal", "effective_molecules"}
        Weight each eligible cell equally or by the effective molecule count for the gene.
    min_cells : int
        Minimum number of contributing cells for a reported mean.

    Attributes
    ----------
    transform : SphericalTransform
        Transform that defines the common grid and the minimum transcript count.
    keys : list of str
        Names of the annotation columns. The first is ``unit_key``. The second is
        ``groupby``, if supplied.
    panel : dict or None
        Map from each requested gene name to its output column number.
        None includes all eligible genes.
    origin_kind : {'cell', 'nuclear'} or None
        Origin used by all cell spectra. None before the first spectrum is read.
    bins : int
        Number of power values per spectrum. This is the number of frequency
        bands times the number of angular orders.
    index : pandas.DataFrame
        Unit and optional group labels, with one row per observed combination.
        Rows follow the order in which the combinations first occur in ``collect``.
    names : list
        Gene names in output column order. Available after ``collect``.
    """

    def __init__(
        self,
        transform,
        gene_names,
        unit_key,
        groupby,
        budget,
        *,
        cell_weighting="equal",
        min_cells=1,
    ):
        if cell_weighting not in ("equal", "effective_molecules"):
            raise ValueError("cell_weighting must be 'equal' or 'effective_molecules'")
        self.cell_weighting = cell_weighting
        self.min_cells = min_cells
        self.transform = transform
        self.keys = [unit_key] if groupby is None else [unit_key, groupby]
        if any(not isinstance(key, str) or not key for key in self.keys) or len(
            set(self.keys)
        ) != len(self.keys):
            raise ValueError("unit_key and groupby must be distinct, nonempty annotation names")
        if gene_names is not None and 128 * len(gene_names) >= budget:
            raise MemoryError("Gene index exceeds memory_budget_bytes for the profile fit.")
        self._gene_ids = {} if gene_names is None else {g: i for i, g in enumerate(gene_names)}
        self.panel = None if gene_names is None else self._gene_ids
        self._profile_ids = {}
        self.origin_kind = None
        self._power_shape = (len(transform.band_edges) - 1, transform.max_order + 1)
        self.bins = int(np.prod(self._power_shape))
        self._budget = budget
        self._observed_null_sums = {}
        self._noise_corrected_sums = {}
        self._n_seen = 0

    def _storage_bytes(self, n_sums=None, n_cells=0):
        if n_sums is None:
            n_sums = len(self._observed_null_sums)
        # Reserve two ordinary power vectors and a separate sum for noise-corrected power.
        needed = (24 * self.bins + 976) * n_sums + 24 * self.bins
        needed += 160 * n_cells + 256 * len(self._profile_ids) + 128 * len(self._gene_ids)
        return needed

    def _check_memory(self, n_sums, *, n_cells=0, dense_bytes=0):
        needed = self._storage_bytes(n_sums, n_cells) + dense_bytes
        if needed > self._budget:
            raise MemoryError(
                f"Spherical profile fit requires an estimated {needed:,} bytes; "
                f"memory_budget_bytes leaves {self._budget:,} for profiles."
            )

    def _check(self, s):
        t = self.transform
        if not isinstance(s, CellSpectrum):
            raise TypeError("Expected (CellSpectrum, annotations) records")
        m = s.metadata
        kind = m.get("origin_kind")
        valid_grid = (
            kind in ("nuclear", "cell")
            and self.origin_kind in (None, kind)
            and np.shape(m.get("origin")) == (t.dimension,)
            and m.get("backend") == t.backend
            and m.get("eps") == t.eps
            and m.get("angular_tolerance") == t.angular_tolerance
            and m.get("signal") == "mean_centred_binary_labels"
            and m.get("radial_measure") == "uniform_df_band_mean"
            and m.get("quadrature_order") == t.quadrature_order
            and m.get("max_order") == t.max_order
            and m.get("min_label_count", t.min_label_count) == t.min_label_count
            and np.array_equal(m.get("band_edges"), t.band_edges)
            and np.array_equal(s.frequencies, t.frequencies)
            and np.array_equal(s.orders, t.orders)
        )
        if not valid_grid:
            raise ValueError(
                "Incompatible spherical grid, backend, signal, count threshold or origin convention"
            )
        self.origin_kind = kind
        n = len(s.feature_names)
        counts = np.asarray(s.counts)
        if (
            s.power.shape != (n, *self._power_shape)
            or np.iscomplexobj(s.power)
            or counts.shape != (n,)
            or counts.dtype.kind not in "iu"
            or s.n_molecules < 1
            or (counts < 0).any()
            or counts.sum() > s.n_molecules
            or not pd.Index(s.feature_names).is_unique
            or pd.Index(s.feature_names).hasnans
            or not np.array_equal(
                s.valid, np.minimum(counts, s.n_molecules - counts) >= t.min_label_count
            )
        ):
            raise ValueError("CellSpectrum shapes, labels, counts or eligibility are inconsistent")

    def _add_feature(self, s, i, key, seen):
        """Scale and weight gene row ``i`` from one cell and add it to its profile.

        Noise-corrected power has its own sum and needs at least two gene and
        two background molecules in the cell.
        """
        k = int(s.counts[i])
        h = int(s.n_molecules) - k
        prevalence = k / s.n_molecules
        pq = prevalence * (1 - prevalence)
        weight = k * h / s.n_molecules if self.cell_weighting == "effective_molecules" else 1.0
        value = np.stack((s.power[i], s.null_power_for(i)), dtype=float).reshape(2, -1) / pq**2
        if not np.isfinite(value).all() or (value < 0).any():
            raise ValueError("Eligible spectra require finite, nonnegative powers")
        if key not in self._observed_null_sums:
            self._check_memory(len(self._observed_null_sums) + 1, n_cells=seen)
            self._observed_null_sums[key] = _PowerSum(np.zeros_like(value))
        self._observed_null_sums[key].add(value, weight)
        if min(k, h) < 2:
            return
        corrected = s.noise_corrected_power[i].ravel() / pq**2
        if not np.isfinite(corrected).all():
            raise ValueError("Eligible spectra require finite noise-corrected power")
        if key not in self._noise_corrected_sums:
            self._noise_corrected_sums[key] = _PowerSum(np.zeros(self.bins))
        self._noise_corrected_sums[key].add(corrected, weight)

    def collect(self, records):
        """Add each eligible gene's power estimates to its profile.

        For each cell, let ``p`` be the fraction of its transcripts assigned to the
        gene. Divide each power by ``(p * (1 - p))**2`` and apply the same
        cell weight to each estimate. Noise-corrected power needs two molecules on
        each side. The effective molecule count is ``k * (1 - p)`` for gene count ``k``.

        Parameters
        ----------
        records : iterable of tuples
            Each record contains a source ID, a CellSpectrum, and its cell
            annotations. Cell IDs must be unique within each source.

        Returns
        -------
        None

        Raises
        ------
        ValueError
            If cell IDs repeat within a source, spectra have incompatible settings,
            or required labels or powers are invalid.
        MemoryError
            If the estimated size of the sums exceeds the memory budget.
        """
        seen = set()
        for source, s, labels in records:
            self._check(s)
            if s.cell_id is None or pd.isna(s.cell_id) or (source, s.cell_id) in seen:
                raise ValueError(
                    "CellSpectrum needs a unique, nonmissing cell ID within each source"
                )
            seen.add((source, s.cell_id))
            self._n_seen = len(seen)
            unit = tuple(labels[key] for key in self.keys)
            if any(pd.isna(x) for x in unit):
                raise ValueError("Missing unit or group annotation")
            idx = self._profile_ids.setdefault(unit, len(self._profile_ids))
            self._check_memory(len(self._observed_null_sums), n_cells=len(seen))
            for i in np.flatnonzero(s.valid):
                gene = s.feature_names[i]
                if self.panel is not None and gene not in self.panel:
                    continue
                j = self._gene_ids.setdefault(gene, len(self._gene_ids))
                self._add_feature(s, i, (j, idx), len(seen))
        if not self._profile_ids or not self._gene_ids:
            raise ValueError("No units or features available for spectral profiling")
        self._n_seen = 0
        self.index = pd.DataFrame(list(self._profile_ids), columns=self.keys)
        self.names = list(self._gene_ids)

    def _mean_bytes_per_gene(self, representation, n_profiles=None):
        if representation not in ("observed", "excess", "noise_corrected"):
            raise ValueError("representation must be 'observed', 'excess' or 'noise_corrected'")
        # Power and null power share the same shape. Signed nulls store one scalar per entry.
        null_bytes = 8 * self.bins if representation == "observed" else 8
        if n_profiles is None:
            n_profiles = len(self._profile_ids)
        return n_profiles * (8 * self.bins + null_bytes + 9)

    def _mean_entries(self, sums, genes, units):
        # Visit whichever is smaller: the stored entries or the requested block.
        if len(sums) <= len(units) * len(genes):
            rows = (
                None if isinstance(units, range) else {unit: row for row, unit in enumerate(units)}
            )
            for (gene, unit), entry in sums.items():
                if gene in genes:
                    row = unit if rows is None else rows.get(unit)
                    if row is not None:
                        yield row, genes.index(gene), entry
        else:
            for column, gene in enumerate(genes):
                for row, unit in enumerate(units):
                    entry = sums.get((gene, unit))
                    if entry is not None:
                        yield row, column, entry

    def means(self, *, representation="observed", gene_slice=None, profile_positions=None):
        """Average the selected power estimate for each profile and gene.

        Parameters
        ----------
        representation : {"observed", "excess", "noise_corrected"}, default "observed"
            Return observed power, observed minus expected power, or power corrected
            for sampling noise in the gene and background.
        gene_slice : slice, optional
            Select genes by position in the fitted gene order. The default includes all genes.
        profile_positions : numpy.ndarray, optional
            Unique fitted row positions to return, in output order. The default includes all rows.

        Returns
        -------
        power : numpy.ndarray
            Mean power with axes (profile, selected gene, frequency feature).
        null_power : numpy.ndarray
            Mean power expected under random labeling for the same entries. The
            expectation is zero for excess and noise-corrected power.
        cell_counts : numpy.ndarray
            Number of cells contributing to each profile and gene for this estimate,
            including counts below ``min_cells``.
        presence : numpy.ndarray
            True where the minimum cell count is met. Observed profiles also need
            positive power in at least one bin. Both power arrays contain NaN for
            unsupported entries.

        Raises
        ------
        ValueError
            If the representation is unknown.
        MemoryError
            If the selected block exceeds the available memory budget.
        """
        units = range(len(self._profile_ids)) if profile_positions is None else profile_positions
        bytes_per_gene = self._mean_bytes_per_gene(representation, len(units))
        genes = range(len(self._gene_ids))
        if gene_slice is not None:
            if not isinstance(gene_slice, slice):
                raise TypeError("gene_slice must be a slice or None")
            genes = genes[gene_slice]
        self._check_memory(len(self._observed_null_sums), dense_bytes=len(genes) * bytes_per_gene)
        shape = len(units), len(genes)
        observed = representation == "observed"
        power = np.full((*shape, self.bins), np.nan)
        null_power = np.full((*shape, self.bins if observed else 1), np.nan)
        cell_counts = np.zeros(shape, dtype=np.int64)
        presence = np.zeros(shape, dtype=bool)

        sums = (
            self._noise_corrected_sums
            if representation == "noise_corrected"
            else self._observed_null_sums
        )
        for unit, col, entry in self._mean_entries(sums, genes, units):
            cell_counts[unit, col] = entry.count
            if entry.count < self.min_cells or (observed and not entry.power[0].any()):
                continue
            presence[unit, col] = True
            if observed:
                numerator, expected = entry.power
                np.divide(expected, entry.weight, out=null_power[unit, col])
            else:
                null_power[unit, col, 0] = 0.0
                numerator = (
                    entry.power
                    if representation == "noise_corrected"
                    else entry.power[0] - entry.power[1]
                )
            np.divide(numerator, entry.weight, out=power[unit, col])
        if not observed:
            null_power = np.broadcast_to(null_power, power.shape)
        return power, null_power, cell_counts, presence

    @property
    def _summary_columns(self):
        """Return the column names in summary row order.

        ``profile`` indexes the unit and optional group labels. ``gene`` identifies the gene.
        ``n_cells`` counts contributors to ``power_sum`` and ``null_power_sum``.
        ``noise_corrected_n_cells`` counts contributors to ``noise_corrected_power_sum``.
        Each power sum has one value per spectral bin.

        Effective-molecule weighting prefixes the three power sums with ``weighted_``.
        For observed and null power, ``weight_sum`` and ``weight_sq_sum`` follow ``n_cells``.
        They sum the weights and the squared weights. The corresponding corrected totals
        are ``noise_corrected_weight_sum`` and ``noise_corrected_weight_sq_sum``.
        """
        weighted = self.cell_weighting == "effective_molecules"
        prefix = "weighted_" if weighted else ""
        cols = ["profile", "gene", "n_cells"]
        if weighted:
            cols.extend(["weight_sum", "weight_sq_sum"])
        cols.extend([prefix + "power_sum", prefix + "null_power_sum"])
        cols.append("noise_corrected_n_cells")
        if weighted:
            cols.extend(["noise_corrected_weight_sum", "noise_corrected_weight_sq_sum"])
        cols.append(prefix + "noise_corrected_power_sum")
        return cols

    def summaries(self, batch_size):
        """Yield the power sums and cell counts before averaging.

        Parameters
        ----------
        batch_size : int
            Maximum number of rows in each table. Supply a positive value.

        Yields
        ------
        pandas.DataFrame
            One row per observed profile and gene. The ``profile`` column
            is a row index into ``index``.
            The ``n_cells`` column counts cells that contributed a valid spectrum
            for that gene. Effective-molecule summaries also record the sum of
            weights and the sum of squared weights. Corrected sums carry their own
            contributor counts and weights.
        """
        weighted = self.cell_weighting == "effective_molecules"

        def records():
            for key in sorted(self._observed_null_sums):
                gene, unit = key
                entry = self._observed_null_sums[key]
                row = [unit, self.names[gene], entry.count]
                if weighted:
                    row.extend([entry.weight, entry.weight_sq])
                row.extend(entry.power.copy())
                corrected = self._noise_corrected_sums.get(key)
                row.append(corrected.count if corrected else 0)
                if weighted:
                    row.extend((corrected.weight, corrected.weight_sq) if corrected else (0.0, 0.0))
                row.append(corrected.power.copy() if corrected else np.zeros(self.bins))
                yield row

        rows = records()
        columns = self._summary_columns
        while batch := list(islice(rows, batch_size)):
            yield pd.DataFrame(batch, columns=columns)
