"""Sparse, additive summaries of cell spectra on a common physical grid."""

from __future__ import annotations

from contextlib import closing
from copy import copy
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
    grid_bytes = model.frequencies.nbytes + model.orders.nbytes + model.band_edges.nbytes
    panel_bytes = 0 if panel is None else 128 * len(panel)

    def estimate(cell):
        genes = min(cell._name_count, len(cell) // model.min_label_count)
        if panel is not None:
            genes = min(genes, len(panel))
        return packed_cell_bytes(cell) + genes * bytes_per_gene + panel_bytes + grid_bytes + 2048

    for source, sample in enumerate(samples):
        retained = sums._storage_bytes(len(sums._sums), sums._n_seen)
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


class ProfileSums:
    """Sum observed and expected power across cells on the same frequency grid.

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

    def __init__(self, transform, gene_names, unit_key, groupby, budget):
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
        self._sums = {}
        self._n_seen = 0

    def _storage_bytes(self, n_sums, n_cells=0):
        # Two float64 vectors per key, plus estimated Python key/array/container overhead.
        needed = (16 * self.bins + 512) * n_sums + 16 * self.bins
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
            or np.iscomplexobj(s.null_power)
            or s.null_power.shape != s.power.shape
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

    def collect(self, records):
        """Add each eligible gene's observed and expected power to its profile.

        For each cell, let ``p`` be the fraction of its transcripts assigned to the
        gene. Divide both powers by ``(p * (1 - p))**2`` before adding them.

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
            self._check_memory(len(self._sums), n_cells=len(seen))
            for i in np.flatnonzero(s.valid):
                gene = s.feature_names[i]
                if self.panel is not None and gene not in self.panel:
                    continue
                j = self._gene_ids.setdefault(gene, len(self._gene_ids))
                k = int(s.counts[i])
                key = (j, idx)
                if key not in self._sums:
                    self._check_memory(len(self._sums) + 1, n_cells=len(seen))
                p = k / s.n_molecules
                value = np.stack((s.power[i], s.null_power[i]), dtype=float).reshape(2, -1)
                value /= (p * (1 - p)) ** 2
                if not np.isfinite(value).all() or (value < 0).any():
                    raise ValueError("Eligible spectra require finite, nonnegative powers")
                if key in self._sums:
                    # Count number of contributing cells
                    self._sums[key][0] += 1
                    # Add the scaled powers to the sums
                    self._sums[key][1] += value
                else:
                    self._sums[key] = [1, value]
        if not self._profile_ids or not self._gene_ids:
            raise ValueError("No units or features available for spectral profiling")
        self._n_seen = 0
        self.index = pd.DataFrame(list(self._profile_ids), columns=self.keys)
        self.names = list(self._gene_ids)

    def means(self, min_cells):
        """Compute mean power for each profile and gene.

        Parameters
        ----------
        min_cells : int
            Minimum number of contributing cells for a profile and gene.

        Returns
        -------
        observed : numpy.ndarray
            Mean scaled power with axes (profile, gene, frequency feature).
            Features follow frequency band, then angular order.
        expected : numpy.ndarray
            Mean scaled power under random label assignment with fixed gene
            counts. This array has the same shape as ``observed``.
        counts : numpy.ndarray
            Number of contributing cells per profile and gene.
        available : numpy.ndarray
            Boolean mask with the same shape as ``counts``. A valid profile has
            enough cells and positive observed power in at least one feature.
            Both mean arrays contain NaN for invalid profiles.

        Raises
        ------
        MemoryError
            If the estimated storage for the sums and arrays exceeds the budget.
        """
        shape = len(self._profile_ids), len(self._gene_ids)
        # Two power vectors, one int64 count, and one boolean per unit and gene.
        self._check_memory(len(self._sums), dense_bytes=shape[0] * shape[1] * (16 * self.bins + 9))
        powers = np.full((2, *shape, self.bins), np.nan)
        counts = np.zeros(shape, dtype=np.int64)
        available = np.zeros(shape, dtype=bool)
        for (gene, unit), (n, value) in self._sums.items():
            counts[unit, gene] = n
            if n >= min_cells and value[0].any():
                available[unit, gene] = True
                np.divide(value, n, out=powers[:, unit, gene])
        return powers[0], powers[1], counts, available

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
            for that gene. The two vectors hold observed and expected power sums.
        """

        def records():
            for key in sorted(self._sums):
                gene, unit = key
                n, power = self._sums[key]
                yield unit, self.names[gene], n, power[0].copy(), power[1].copy()

        rows = records()
        columns = [
            "profile",
            "gene",
            "n_cells",
            "power_sum",
            "null_power_sum",
        ]
        while batch := list(islice(rows, batch_size)):
            yield pd.DataFrame(batch, columns=columns)
