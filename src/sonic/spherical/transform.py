"""Measure the spatial pattern of transcript labels in one cell at a time.

Use ``SphericalTransform`` to set the frequency bands and the highest angular degree.
Call its ``transform`` method with transcript positions, labels, and an origin.
Read the measured power and the expected power under random labeling from the
resulting ``CellSpectrum``. Use ``iter_transform`` to apply the same settings to many cells.
"""

from __future__ import annotations

import itertools
import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import finufft
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from sonic.spherical.basis import (
    _angular_basis,
    _mode_indices,
    _radial_basis,
    _restore_signed_modes,
    iter_basis_orders,
)
from sonic.utils import _as_label_vector, _require_integer


@dataclass(frozen=True)
class CellSpectrum:
    """Store the spectrum of one cell. Use ``feature_names`` to align results across cells.

    Attributes
    ----------
    cell_id : object or None
        Cell identifier supplied to the transform. The default is None.
    feature_names : tuple
        Feature labels in output row order. An explicit feature list sets this order.
        Otherwise, the labels follow their first occurrence in the cell.
    counts : numpy.ndarray
        Integer vector with one entry per output feature. Each entry counts transcripts
        with that label. A requested feature that is absent has a count of zero.
    n_molecules : int
        Total number of input transcripts in the cell, including labels outside the
        requested features.
    valid : numpy.ndarray
        Boolean vector with one entry per output feature. An entry is true when both
        the feature count and the combined count of all other labels meet ``min_label_count``.
        The spectral arrays contain NaN for an ineligible feature.
    power : numpy.ndarray
        Measured power with shape (features, frequency bands, angular degrees).
        At each frequency, sum the squared coefficient magnitudes for one degree.
        Then average this sum over the band. Degree zero measures radial variation.
    null_power : numpy.ndarray
        Analytically expected power with the same shape and scale as power. The null model assigns
        labels at random to the observed positions and keeps the label counts fixed.
        The transform reports this expectation separately from the measured power.
    radial : numpy.ndarray
        Signed, real coefficient for degree zero, averaged over each band.
        Shape is (features, frequency bands). Computing power removes the sign.
    coefficients : numpy.ndarray or None
        Complex coefficients with shape (features, frequency points, signed modes).
        Set ``keep_coefficients=True`` to store them. The default is None. The last axis
        includes both signs of each nonzero mode.
    frequencies : numpy.ndarray
        One-dimensional array of evaluation points, in cycles per input length unit.
        Each band contributes ``quadrature_order`` points in ascending order.
    orders : numpy.ndarray
        Integer vector giving the angular degree of each signed coefficient mode.
        In 2D, modes run from ``-max_order`` to ``+max_order`` and their degrees equal the absolute mode numbers.
        In 3D, columns run by degree, then by mode number from -degree to +degree.
        The degree axis of power and null_power lists each degree once, starting at zero.
    metadata : dict
        ``origin`` gives the coordinates of the reference point in the input length unit.
        ``origin_kind`` identifies a cell or nuclear origin. ``band_edges`` gives the
        frequency limits. ``quadrature_order`` and ``max_order`` record the grid settings.
        ``backend``, ``eps``, and ``angular_tolerance`` record the method and its requested
        tolerances. ``signal`` identifies the centered binary labels. ``radial_measure``
        identifies the uniform average over each frequency band.
    """

    cell_id: object
    feature_names: tuple
    counts: np.ndarray
    n_molecules: int
    valid: np.ndarray
    power: np.ndarray
    null_power: np.ndarray
    radial: np.ndarray
    coefficients: np.ndarray | None
    frequencies: np.ndarray
    orders: np.ndarray
    metadata: dict

    def angular_gram(self):
        """Compare coefficient patterns at pairs of frequencies within each angular degree.

        Returns
        -------
        tuple of numpy.ndarray
            One real matrix per degree, starting at zero. Each matrix has shape
            (features, frequency points, frequency points). A diagonal entry gives the
            power at one frequency before band averaging. An off-diagonal entry gives
            the real part of the inner product of the mode vectors at two frequencies. It can be negative.

        Raises
        ------
        ValueError
            Run the transform with ``keep_coefficients=True`` to use this method.

        Notes
        -----
        This is conceptually similar to the power covariance across frequency bins computed in
        `Comparator.estimate_null_covariance`.
        """
        if self.coefficients is None:
            raise ValueError("angular_gram requires keep_coefficients=True during transform.")
        matrices = []
        for degree in range(int(self.orders.max()) + 1):
            coefficients = self.coefficients[:, :, self.orders == degree]
            products = np.einsum("gqm,grm->gqr", coefficients, coefficients.conj())
            matrices.append(products.real)
        return tuple(matrices)


class SphericalTransform:
    """Measure the spatial pattern of each feature around a cell or nuclear origin.

    Parameters
    ----------
    band_edges : array
        Radial frequency limits in cycles per unit of length. Start at zero or above.
        List the limits in increasing order. Use the same limits for all cells you compare.
    dimension : {2, 3}, default 3
        Use polar Fourier modes in 2D or spherical harmonics in 3D.
    max_order : int, default 4
        Highest angular degree to measure. The result gives power for each degree.
    backend : {'direct', 'nufft3'}, default 'direct'
        Use direct Bessel sums or a type-3 NUFFT followed by angular projection.
    quadrature_order : int, default 4
        Number of Gauss-Legendre points per frequency band. Increase this value
        to check the accuracy of the band average.
    min_label_count : int, default 20
        Minimum number of transcripts with the feature label. The other labels
        together must also meet this minimum.
    chunk_size : int, default 512
        Maximum number of molecules per block for direct evaluation.
        The transform can use a smaller block to fit the memory budget.
    feature_batch_size : int, default 64
        Maximum number of features to process in one batch.
    memory_budget_mb : float, default 256
        Budget in MiB for the output and temporary arrays of one active cell.
        Allow extra memory for input arrays, Python objects and pandas indexes.
        The transform estimates the workspace used by the native NUFFT library.
    eps : float, default 1e-9
        Accuracy to request from FINUFFT.
    angular_tolerance : float, default 1e-6
        Relative tolerance for NUFFT coefficients on successive angular grids.
        The transform doubles the grid resolution up to three times.
        The absolute tolerance is 1e-9.

    Attributes
    ----------
    frequencies : numpy.ndarray
        Evaluation points in cycles per unit of length. Each frequency band has
        the same number of Gauss-Legendre points.
    orders : numpy.ndarray
        Angular degree of each column in the full, signed coefficient array.

    Notes
    -----
    For each feature, let p be its fraction of the N input transcripts. Give a
    transcript weight 1 - p if it carries the feature. Give it weight -p otherwise.
    Multiply each weight by the basis value at that position. Sum these products
    and divide by N to obtain one coefficient at each frequency and mode.

    The direct method and the type-3 NUFFT use the same basis convention.
    In 2D, the basis is J_m(2*pi*f*r) exp(-i*m*theta). In 3D, it is
    j_l(2*pi*f*r) sqrt(4*pi) conj(Y_lm).

    Real transcript weights give conjugate symmetry. Compute modes with m >= 0.
    When summing squared magnitudes for power, count each positive mode twice
    and each zero mode once. Average power within each band with uniform weight
    per unit of frequency. Reconstruct the negative modes when storing coefficients.

    The fixed-count null keeps the molecule positions and label counts fixed.
    For each mode, expected power is p(1-p)/(N-1) times the variance of its basis
    values across positions, with divisor N. Sum over modes and average over the
    band to obtain the expected power for each degree.
    """

    def __init__(
        self,
        band_edges,
        *,
        dimension=3,
        max_order=4,
        backend="direct",
        quadrature_order=4,
        min_label_count=20,
        chunk_size=512,
        feature_batch_size=64,
        memory_budget_mb=256,
        eps=1e-9,
        angular_tolerance=1e-6,
    ):
        edges = np.array(band_edges, dtype=float, copy=True)
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all():
            raise ValueError("band_edges must be a finite one-dimensional array of length >= 2.")
        if edges[0] < 0 or np.any(np.diff(edges) <= 0):
            raise ValueError("band_edges must be nonnegative and strictly increasing.")
        self.dimension = _require_integer(dimension, "dimension", 2)
        if self.dimension not in (2, 3):
            raise ValueError("dimension must be 2 or 3.")
        self.max_order = _require_integer(max_order, "max_order", 0)
        if backend not in ("direct", "nufft3"):
            raise ValueError("backend must be 'direct' or 'nufft3'.")
        self.backend = backend
        self.quadrature_order = _require_integer(quadrature_order, "quadrature_order")
        self.min_label_count = _require_integer(min_label_count, "min_label_count")
        self.chunk_size = _require_integer(chunk_size, "chunk_size")
        self.feature_batch_size = _require_integer(feature_batch_size, "feature_batch_size")
        self.memory_budget_mb = float(memory_budget_mb)
        if not np.isfinite(self.memory_budget_mb) or self.memory_budget_mb <= 0:
            raise ValueError("memory_budget_mb must be finite and positive.")
        for value, name in [(eps, "eps"), (angular_tolerance, "angular_tolerance")]:
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be finite and between 0 and 1.")
        self.eps, self.angular_tolerance = float(eps), float(angular_tolerance)
        self.band_edges = edges
        # Compute the Gauss-Legendre nodes and weights for each band.
        nodes, weights = np.polynomial.legendre.leggauss(self.quadrature_order)
        self.frequencies = (edges[:-1, None] + np.diff(edges)[:, None] * (nodes + 1) / 2).ravel()
        self._weights = weights / 2
        self.orders, modes = _mode_indices(self.dimension, self.max_order)
        self._compact_degrees = self.orders[modes >= 0]
        # Each positive mode represents a pair. Each zero mode occurs only once.
        self._mode_weights = np.where(modes[modes >= 0] == 0, 1, 2)

    @property
    def _budget_bytes(self):
        """Return the memory budget for one active cell in bytes."""
        return self.memory_budget_mb * 2**20

    def _band_mean(self, values):
        """Average the frequency points in each band with Gauss-Legendre weights.

        The last input axis contains frequency points. The last output axis contains
        one mean per band. All other axes keep their order.
        """
        return np.sum(
            values.reshape(*values.shape[:-1], -1, self.quadrature_order) * self._weights, axis=-1
        )

    def _direct_coefficients(
        self, points, codes, features, compute_background_moments, budget_bytes
    ):
        """Sum the basis values at the observed positions in blocks.

        Return the sum for each selected feature divided by the total molecule count.
        Use only nonnegative modes. Set ``compute_background_moments`` to also return the
        mean basis over all positions and the mean squared basis summed by degree.
        """
        n_molecules, n_frequencies, n_modes = (
            len(points),
            len(self.frequencies),
            len(self._compact_degrees),
        )
        block_size = min(self.chunk_size, int(budget_bytes // max(64 * n_frequencies * n_modes, 1)))
        if block_size < 1:
            raise MemoryError("Direct workspace exceeds memory_budget_mb; reduce the basis.")
        feature_sums = np.zeros((len(features), n_frequencies, n_modes), dtype=complex)
        basis_sum = np.zeros((n_frequencies, n_modes), dtype=complex)
        sum_squared_basis = np.zeros((self.max_order + 1, n_frequencies))
        lookup = np.full(int(codes.max(initial=-1)) + 1, -1, dtype=int)
        lookup[features] = np.arange(len(features))
        # Evaluate the basis in blocks of molecules to limit memory use.
        for start in range(0, n_molecules, block_size):
            block = points[start : start + block_size]
            values = np.empty((len(block), n_frequencies, n_modes), dtype=complex)
            for degree, basis, radial in iter_basis_orders(
                block, self.frequencies, max_order=self.max_order, nonnegative_only=True
            ):
                mask = self._compact_degrees == degree
                values[:, :, mask] = basis
                if compute_background_moments:
                    sum_squared_basis[degree] += self._mode_weights[mask].sum() * np.sum(
                        radial**2, axis=0
                    )
            if compute_background_moments:
                basis_sum += values.sum(axis=0)
            selected = lookup[codes[start : start + block_size]]
            keep = selected >= 0
            np.add.at(feature_sums, selected[keep], values[keep])
        return feature_sums / n_molecules, basis_sum / n_molecules, sum_squared_basis / n_molecules

    def _angular_grid(self, resolution, budget_bytes):
        """Build the frequency targets and angular projection for the type-3 NUFFT.

        Place directions on a circle in 2D or a sphere in 3D. Scale these directions
        by 2*pi times each frequency to get radians per unit of length. Return the target coordinates
        and the weighted projection onto the nonnegative modes.
        """
        n_frequencies, n_modes = len(self.frequencies), len(self._compact_degrees)
        n_directions = resolution if self.dimension == 2 else 2 * resolution**2
        if 64 * n_frequencies * n_directions + 32 * n_directions * n_modes > budget_bytes:
            raise MemoryError("Angular quadrature exceeds memory_budget_mb; use direct evaluation.")
        if self.dimension == 2:
            phi = np.arange(resolution) * 2 * np.pi / resolution
            directions = np.column_stack([np.cos(phi), np.sin(phi)])
            weights = np.full(resolution, 1 / resolution)
        else:
            cosine, weights = np.polynomial.legendre.leggauss(resolution)
            phi = np.arange(2 * resolution) * np.pi / resolution
            mu, azimuth = np.meshgrid(cosine, phi, indexing="ij")
            directions = np.column_stack(
                [
                    (np.sqrt(1 - mu**2) * np.cos(azimuth)).ravel(),
                    (np.sqrt(1 - mu**2) * np.sin(azimuth)).ravel(),
                    mu.ravel(),
                ]
            )
            weights = np.repeat(weights / (4 * resolution), 2 * resolution)
        _, angular = _angular_basis(directions, self.dimension, self.max_order)
        projection = angular * weights[:, None] / (-1j) ** self._compact_degrees
        targets = 2 * np.pi * self.frequencies[:, None, None] * directions
        return targets.reshape(-1, self.dimension), projection

    def _nufft_coefficients(
        self, points, codes, features, compute_background_moments, budget_bytes
    ):
        """Compute the feature coefficients with a type-3 nonuniform Fourier transform.

        Project the result onto the nonnegative angular modes. Double the angular
        resolution until successive coefficient arrays agree within the tolerances.
        Set ``compute_background_moments`` to compute the moments for centering and null power.
        """
        n_molecules, n_frequencies = len(points), len(self.frequencies)
        radius = np.linalg.norm(points, axis=1)
        resolution = max(
            16,
            int(np.ceil(2 * np.pi * self.frequencies.max() * radius.max())) + self.max_order + 16,
        )
        span = np.ptp(points, axis=0)
        # Reserve space for FINUFFT work arrays before allocating the projection grid.
        native_bytes = 64 * float(np.prod(8 * span * self.frequencies.max() + 32))
        if native_bytes >= budget_bytes:
            raise MemoryError(
                "NUFFT space-frequency extent exceeds workspace estimate; use direct."
            )
        weights = (codes[None, :] == features[:, None]).astype(complex) / n_molecules
        if compute_background_moments:
            weights = np.concatenate(
                [np.full((1, n_molecules), 1 / n_molecules, dtype=complex), weights]
            )
        sources = [np.ascontiguousarray(x) for x in points.T]
        nufft_type3 = finufft.nufft2d3 if self.dimension == 2 else finufft.nufft3d3
        previous = None
        # One initial grid and up to three refinements at increasing resolution.
        for _ in range(4):
            targets, projection = self._angular_grid(resolution, budget_bytes - native_bytes)
            workspace = 32 * len(weights) * len(targets) + 64 * n_frequencies * len(projection)
            if workspace + native_bytes + weights.nbytes > budget_bytes:
                raise MemoryError(
                    "Batched NUFFT output exceeds workspace estimate; reduce feature_batch_size."
                )
            values = nufft_type3(
                *sources,
                weights,
                *[np.ascontiguousarray(x) for x in targets.T],
                eps=self.eps,
                isign=-1,
                nthreads=1,
            )
            current = values.reshape(len(weights), n_frequencies, len(projection)) @ projection
            if previous is not None and np.allclose(
                current, previous, rtol=self.angular_tolerance, atol=1e-9
            ):
                break
            previous = current
            resolution *= 2
        else:
            raise RuntimeError("Angular projection did not converge; use direct evaluation.")
        # The m = 0 coefficient of a real label field is real at every degree.
        zero_modes = self._mode_weights == 1
        current[..., zero_modes] = current[..., zero_modes].real
        mean_squared_basis = np.zeros((self.max_order + 1, n_frequencies))
        if compute_background_moments:
            for start in range(0, n_molecules, self.chunk_size):
                radial = _radial_basis(
                    2 * np.pi * radius[start : start + self.chunk_size, None] * self.frequencies,
                    self.dimension,
                    self.max_order,
                )
                for degree in range(self.max_order + 1):
                    mean_squared_basis[degree] += (
                        (self.orders == degree).sum()
                        * np.sum(radial[degree] ** 2, axis=0)
                        / n_molecules
                    )
        return (
            current[1:] if compute_background_moments else current,
            current[0] if compute_background_moments else None,
            mean_squared_basis,
        )

    def transform(  # noqa: C901 — input validation and backend dispatch
        self,
        coords,
        labels,
        *,
        origin,
        origin_kind,
        features=None,
        cell_id=None,
        keep_coefficients=False,
    ):
        """Compute the spectrum of one cell around a supplied origin.

        Parameters
        ----------
        coords : array-like
            Transcript coordinates with shape (molecules, dimension). Give one row
            per transcript. Use the same physical length unit for all axes.
        labels : array-like
            One feature label per coordinate row. Include all transcripts that should
            contribute to the spatial background.
        origin : array-like
            Reference point with one coordinate per axis. Use the same coordinate
            system and length unit as coords. The transform subtracts this point.
        origin_kind : {'nuclear', 'cell'}
            Identify the source of the supplied reference point.
        features : sequence or None, default None
            Unique labels to report, in the requested order. By default, report the
            observed labels in order of first occurrence.
        cell_id : object, default None
            Cell identifier to include in the result.
        keep_coefficients : bool, default False
            Set to true to store the complex coefficients at every frequency point.
            The power and radial profiles are available with either setting.

        Returns
        -------
        CellSpectrum
            One row per requested feature in each spectral array. The valid mask and
            counts identify the features that met the count threshold.

        Examples
        --------
        >>> model = SphericalTransform([0, 0.1, 0.2], dimension=2, max_order=1, min_label_count=1)
        >>> result = model.transform(
        ...     [[1, 0], [0, 1], [-1, 0], [0, -1]], ["A", "B", "A", "B"],
        ...     origin=[0, 0], origin_kind="nuclear", features=["A"], keep_coefficients=True,
        ... )
        >>> result.counts.tolist(), result.n_molecules
        ([2], 4)
        >>> result.power.shape, result.coefficients.shape
        ((1, 2, 2), (1, 8, 3))
        >>> result.orders.tolist()
        [1, 0, 1]
        """
        # Check the row count before converting coordinates or factorizing labels.
        try:
            n_molecules = len(coords)
        except TypeError as exc:
            raise ValueError("coords must have shape (molecules, dimension).") from exc
        # One float64 offset vector, one label code and one label/lookup slot per row.
        row_bytes = 8 * self.dimension + 2 * np.dtype(np.intp).itemsize
        if self.backend == "nufft3":
            # FINUFFT also needs contiguous coordinate columns and per-molecule radii.
            row_bytes += 8 * (self.dimension + 1)
        molecule_bytes = n_molecules * row_bytes
        if molecule_bytes >= self._budget_bytes:
            raise MemoryError("Per-molecule workspace exceeds memory_budget_mb.")
        if np.iscomplexobj(coords) or np.iscomplexobj(origin):
            raise ValueError("coords and origin must be real.")
        points = np.array(coords, dtype=float, copy=True)
        origin = np.asarray(origin, dtype=float)
        if points.ndim != 2 or points.shape[1] != self.dimension or not np.isfinite(points).all():
            raise ValueError("coords must be finite with shape (molecules, dimension).")
        if origin.shape != (self.dimension,) or not np.isfinite(origin).all():
            raise ValueError("origin must be a finite vector matching dimension.")
        if origin_kind not in ("nuclear", "cell"):
            raise ValueError(
                "origin_kind must be 'nuclear' or 'cell'; no molecule-centroid option."
            )
        labels = _as_label_vector(labels, "labels")
        if len(labels) != n_molecules:
            raise ValueError("labels must contain one entry per molecule.")
        # Count labels at all input positions, even when the caller requests only some features.
        # Repeated labels need a much smaller initial hash table than one slot per molecule.
        codes, observed = pd.factorize(labels, size_hint=min(n_molecules, 4096))
        del labels
        names = observed if features is None else _as_label_vector(features, "features")
        if not pd.Index(names).is_unique:
            raise ValueError("features must be unique.")
        feature_codes = pd.Index(observed).get_indexer(names)
        observed_counts = np.bincount(codes, minlength=len(observed))
        counts = np.zeros(len(names), dtype=int)
        counts[feature_codes >= 0] = observed_counts[feature_codes[feature_codes >= 0]]
        # Both the feature and the other labels together must meet the minimum count.
        # Keep the output row for an ineligible feature and leave its spectrum as NaN.
        valid = (counts >= self.min_label_count) & (n_molecules - counts >= self.min_label_count)
        n_frequencies, n_modes, n_bands = (
            len(self.frequencies),
            len(self._compact_degrees),
            len(self.band_edges) - 1,
        )
        # Reserve space for the results before choosing how many features to process at once.
        output_bytes = len(names) * (
            16 * n_bands * (self.max_order + 1)
            + 8 * n_bands
            + (16 * n_frequencies * len(self.orders) if keep_coefficients else 0)
        )
        workspace_bytes = self._budget_bytes - molecule_bytes - output_bytes
        if workspace_bytes <= 64 * n_frequencies * n_modes:
            raise MemoryError(
                "Per-molecule workspace and requested spectrum exceed memory_budget_mb; "
                "select fewer features or increase the budget."
            )
        power = np.full((len(names), n_bands, self.max_order + 1), np.nan)
        expected_power = np.full_like(power, np.nan)
        signed_radial = np.full((len(names), n_bands), np.nan)
        coefficients = (
            np.full((len(names), n_frequencies, len(self.orders)), np.nan + 0j)
            if keep_coefficients
            else None
        )
        eligible_rows = np.flatnonzero(valid)
        points -= origin
        batch_size = min(
            self.feature_batch_size,
            max(
                1, int(workspace_bytes // (64 * n_frequencies * n_modes + 32 * max(n_molecules, 1)))
            ),
        )
        basis_mean, mean_squared_basis = None, None
        # Allow space for FINUFFT and for the first refinement of its angular grid.
        if self.backend == "nufft3" and len(eligible_rows):
            resolution = max(
                16,
                int(
                    np.ceil(
                        2 * np.pi * self.frequencies.max() * np.linalg.norm(points, axis=1).max()
                    )
                )
                + self.max_order
                + 16,
            )
            angular_nodes = 2 * resolution if self.dimension == 2 else 8 * resolution**2
            native = 64 * float(np.prod(8 * np.ptp(points, axis=0) * self.frequencies.max() + 32))
            available = (
                workspace_bytes / 2
                - native
                - 64 * n_frequencies * angular_nodes
                - 32 * angular_nodes * n_modes
            )
            capacity = int(available // (32 * n_frequencies * angular_nodes + 16 * n_molecules)) - 1
            batch_size = min(batch_size, max(1, capacity))

        # Compute the coefficients of spherical basis functions for each feature in batches.
        method = self._direct_coefficients if self.backend == "direct" else self._nufft_coefficients
        with threadpool_limits(limits=1):
            for start in range(0, len(eligible_rows), batch_size):
                feature_rows = eligible_rows[start : start + batch_size]
                # All genes share the same positions, so compute their background moments once per cell.
                first_batch = start == 0
                feature_means, batch_basis_mean, batch_mean_squared_basis = method(
                    points,
                    codes,
                    feature_codes[feature_rows],
                    compute_background_moments=first_batch,
                    budget_bytes=workspace_bytes / 2,
                )
                if first_batch:
                    basis_mean, mean_squared_basis = batch_basis_mean, batch_mean_squared_basis
                # Subtract the mean coefficient expected from the feature's share of all transcripts.
                prevalence = counts[feature_rows] / n_molecules
                centred = feature_means - prevalence[:, None, None] * basis_mean
                # Keep the sign of the degree-zero coefficient before computing power.
                signed_radial[feature_rows] = self._band_mean(centred[:, :, 0].real)
                for degree in range(self.max_order + 1):
                    mask = self._compact_degrees == degree
                    weights = self._mode_weights[mask]
                    degree_coefficients = centred[:, :, mask]
                    if coefficients is not None:
                        output = np.ix_(
                            feature_rows, np.arange(n_frequencies), self.orders == degree
                        )
                        coefficients[output] = _restore_signed_modes(
                            degree_coefficients, self.dimension, degree
                        )
                    # Count each positive mode twice to include its negative partner. Count zero once.
                    power[feature_rows, :, degree] = self._band_mean(
                        (np.abs(degree_coefficients) ** 2) @ weights
                    )
                    # Use the variation across observed positions to compute expected power
                    # when labels are random and their counts stay fixed.
                    basis_variance = np.maximum(
                        mean_squared_basis[degree] - (np.abs(basis_mean[:, mask]) ** 2) @ weights,
                        0,
                    )
                    expected_power[feature_rows, :, degree] = (
                        prevalence * (1 - prevalence) / (n_molecules - 1)
                    )[:, None] * self._band_mean(basis_variance)
        return CellSpectrum(
            cell_id=cell_id,
            feature_names=tuple(names),
            counts=counts,
            n_molecules=n_molecules,
            valid=valid,
            power=power,
            null_power=expected_power,
            radial=signed_radial,
            coefficients=coefficients,
            frequencies=self.frequencies.copy(),
            orders=self.orders.copy(),
            metadata={
                "origin": origin.copy(),
                "origin_kind": origin_kind,
                "backend": self.backend,
                "band_edges": self.band_edges.copy(),
                "quadrature_order": self.quadrature_order,
                "max_order": self.max_order,
                "signal": "mean_centred_binary_labels",
                "radial_measure": "uniform_df_band_mean",
                "eps": self.eps,
                "angular_tolerance": self.angular_tolerance,
            },
        )

    def iter_transform(self, cells, *, n_jobs=1, batch_size=32):
        """Yield one CellSpectrum per cell in input order.

        Supply one dictionary of arguments for ``transform`` per cell. With ``n_jobs=1``,
        the iterator processes one cell at a time. With more workers, ``batch_size``
        defaults to 32 cells per batch. The queue holds up to two batches per worker.
        Allow memory for each active cell, worker, and queued batch.

        Parallel workers start fresh Python processes. In a script, put the parallel
        call inside an ``if __name__ == "__main__":`` guard.
        """
        n_jobs = _require_integer(n_jobs, "n_jobs")
        batch_size = _require_integer(batch_size, "batch_size")
        if n_jobs == 1:
            for cell in cells:
                yield self.transform(**cell)
            return
        source = iter(cells)
        with ProcessPoolExecutor(
            max_workers=n_jobs, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            pending = deque()
            while True:
                while len(pending) < 2 * n_jobs:
                    batch = list(itertools.islice(source, batch_size))
                    if not batch:
                        break
                    pending.append(pool.submit(_transform_batch, self, batch))
                if not pending:
                    break
                yield from pending.popleft().result()


def _transform_batch(transform, batch):
    """Transform one batch in a worker process. Return the results in input order."""
    return [transform.transform(**cell) for cell in batch]
