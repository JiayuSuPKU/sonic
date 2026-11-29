"""DF and DF-norm comparisons of per-cell spherical power profiles."""

from __future__ import annotations

import itertools
from contextlib import closing
from pathlib import Path

import numpy as np
import pandas as pd

from sonic.comparators import _inference as inf
from sonic.comparators.binning import _frequency_bin_index
from sonic.comparators.multisample import (
    _compare_profile_responses,
    _comparison_frame,
)
from sonic.utils import (
    _DEFAULT_CHUNK_BUDGET,
    _as_label_vector,
    _parse_memory_budget,
    _require_integer,
)

_DEFAULT_FREQ_EDGES = tuple(np.linspace(0.0, 0.25, 9).tolist())


class ComparatorSpherical:
    """Compare gene localization using 2D polar or 3D spherical power spectra.

    Fit the profiles with :meth:`compute_spectra`. Use :meth:`get_spectra` to
    retrieve fitted spectra. It returns observed power by default. Set
    ``representation="excess"`` or ``representation="noise_corrected"`` for a signed estimate.

    Use :meth:`test_diff_freq` to compare profiles. For example, group cells by
    donor and cell type, then compare two cell types within each donor with a paired test.

    Parameters
    ----------
    samples : SpatialData, str, pathlib.Path, or iterable of these
        Transcript datasets or paths to local SpatialData Zarr stores. Use the
        same physical length unit for all cells. Measure positions from each
        cell's nuclear centroid (default) or from its cell centroid.
    gene_names : sequence, optional
        Unique gene labels in output order. The default includes all eligible
        genes in the order they first occur. All retained transcripts contribute
        to the background.
    freq_edges : array-like, optional
        Increasing radial frequency edges in cycles per unit of length. With
        micrometre coordinates, the default gives eight equal bands from 0 to
        0.25 cycles per micrometre. An explicit None selects the same default.
        Every cell uses the same grid.
    dimension : {2, 3, 'auto'}, default 'auto'
        Use XYZ if all inputs have both XYZ transcripts and XYZ origins.
        Otherwise use XY for all inputs. Set 2 to project onto XY or 3 to
        require XYZ. A supplied transform fixes the dimension.
    max_order : int, optional
        Highest angular order. The default is 4.
    transform_backend : {'direct', 'nufft3'}, optional
        Use direct Bessel sums (default) or a type-3 NUFFT.
    quadrature_order : int, optional
        Number of integration points per frequency band. The default is 4.
    min_label_count : int, optional
        Minimum transcript count for both the gene and its complement in a
        cell. The default is 20.
    chunk_size : int, optional
        Maximum molecules per direct transform block. The default is 512.
    feature_batch_size : int, optional
        Maximum genes per transform batch. The default is 64.
    eps : float, optional
        Requested NUFFT accuracy. The default is 1e-9.
    angular_tolerance : float, optional
        Relative tolerance for NUFFT angular projection. The default is 1e-6.
    transform : SphericalTransform, optional
        Reuse a configured transform. Omit individual transform settings when
        supplying this object. Otherwise, each omitted setting uses the
        corresponding transform default, with the frequency grid given above.

    Attributes
    ----------
    dimension_ : int or None
        Coordinate dimension of the last successful fit. None before fitting.
    freq_edges : numpy.ndarray
        Radial frequency edges in cycles per unit of length, available before fitting.
    frequency_bin_intervals_ : numpy.ndarray or None
        Lower and upper frequency bounds for each fitted radial band.
    profile_index_ : pandas.DataFrame
        The index holds the fitted profile IDs. The columns hold the unit and
        optional group labels, in the order the profiles first appear.
    bin_index_ : pandas.DataFrame or None
        Row ``j`` describes ``spectra_[..., j]`` by ``frequency_low``,
        ``frequency_high``, and integer ``angular_order``. Within each
        radial band, order starts at zero (the radial component).
    spectra_ : numpy.ndarray
        Mean scaled power with axes (profile, gene, bin).
    null_spectra_ : numpy.ndarray
        Diagnostic baseline for observed power. It gives the mean expected power
        under random labeling at fixed molecule positions and gene counts.
    cell_weighting_ : str or None
        Cell weighting used by the last successful fit. None before fitting.
    cell_counts_ : numpy.ndarray
        Number of cells that contributed a valid spectrum for each profile and gene,
        including counts below ``min_cells``.
    presence_ : numpy.ndarray
        Boolean mask for profiles with enough cells and positive power in at
        least one bin. Both mean arrays contain NaN where this mask is false.
    """

    def __init__(
        self,
        samples,
        gene_names=None,
        *,
        freq_edges=_DEFAULT_FREQ_EDGES,
        dimension="auto",
        max_order=None,
        transform_backend=None,
        quadrature_order=None,
        min_label_count=None,
        chunk_size=None,
        feature_batch_size=None,
        eps=None,
        angular_tolerance=None,
        transform=None,
    ):
        from sonic.spherical import SphericalTransform

        auto = dimension is None or dimension == "auto"
        options = {
            "dimension": None if auto else dimension,
            "max_order": max_order,
            "backend": transform_backend,
            "quadrature_order": quadrature_order,
            "min_label_count": min_label_count,
            "chunk_size": chunk_size,
            "feature_batch_size": feature_batch_size,
            "eps": eps,
            "angular_tolerance": angular_tolerance,
        }
        options = {name: value for name, value in options.items() if value is not None}
        if freq_edges is None:
            freq_edges = _DEFAULT_FREQ_EDGES
        self._auto_transform_options = options if transform is None and auto else None
        if transform is None:
            transform = SphericalTransform(freq_edges, **options)
        elif not isinstance(transform, SphericalTransform):
            raise TypeError("transform must be a SphericalTransform")
        elif freq_edges is not _DEFAULT_FREQ_EDGES or options:
            raise ValueError("Pass either transform or individual transform settings")
        self.samples = (
            [samples]
            if isinstance(samples, (str, Path)) or hasattr(samples, "points")
            else list(samples)
        )
        if not self.samples:
            raise ValueError("Supply at least one sample")
        if gene_names is not None:
            gene_names = list(_as_label_vector(gene_names, "gene_names"))
            if not gene_names or not pd.Index(gene_names).is_unique:
                raise ValueError("gene_names must be nonempty and unique")
        self.transform = transform
        self.dimension_ = None
        self.cell_weighting_ = None
        self.gene_names = gene_names
        self._panel = gene_names
        self._records = None
        self._sums = None
        self.profile_index_ = self.bin_index_ = self.frequency_bin_intervals_ = None
        self.spectra_ = self.null_spectra_ = self.cell_counts_ = self.presence_ = None

    @property
    def freq_edges(self) -> np.ndarray:
        """Return a copy of the transform's radial frequency edges."""
        return self.transform.band_edges.copy()

    @classmethod
    def from_cell_spectra(cls, records, gene_names=None, *, transform):
        """Create a comparator from cell spectra already computed on the same grid.

        Parameters
        ----------
        records : iterable of (CellSpectrum, mapping)
            One record per cell, with a unique cell ID, all reported genes for
            that cell, and its unit and optional group labels. All spectra must
            use the same origin convention. A fit consumes a one-pass iterator.
        gene_names : sequence, optional
            Gene labels in output order. The default includes all eligible genes.
        transform : SphericalTransform
            Transform with the settings used to compute the input spectra.

        Returns
        -------
        ComparatorSpherical
            An unfitted comparator. Call ``compute_spectra`` to form the profiles.
        """
        if transform is None:
            raise TypeError(
                "from_cell_spectra requires the SphericalTransform used for the records"
            )
        obj = cls([records], gene_names, transform=transform)
        obj._records = records
        return obj

    def compute_spectra(
        self,
        *,
        unit_key,
        groupby=None,
        min_cells=1,
        cell_weighting="equal",
        n_jobs=1,
        batch_size=1,
        memory_budget_bytes=_DEFAULT_CHUNK_BUDGET,
        **reader,
    ):
        r"""Average scaled cell powers for each gene within each unit and group.

        Parameters
        ----------
        unit_key : str
            Cell annotation that identifies the test unit, such as a donor. The
            same unit label across datasets identifies the same unit.
        groupby : str, optional
            Cell annotation that divides each unit, such as cell type. Set both
            keys for one profile per observed donor and cell type. Omit ``groupby``
            for one profile per donor.
        min_cells : int, default 1
            Minimum number of contributing cells for a gene in a profile.
        cell_weighting : {"equal", "effective_molecules"}, default "equal"
            Give each eligible cell weight one, or weight it by ``k * (N - k) / N``
            for gene count ``k`` and total cell depth ``N``. All estimates use this
            rule for their contributing cells.
        n_jobs : int or {"auto"}, default 1
            Number of workers for transcript input. Use -1 or "auto" to select
            workers from available CPUs and workspace.
            With one worker, cells are processed in the current process.
        batch_size : int, default 1
            Number of complete cells per worker batch for transcript input.
        memory_budget_bytes : int or str, default '2 GiB'
            Workspace for the reader, workers, profile sums, and fitted arrays.
            The budget includes any previous fit until the new fit succeeds.
        **reader : dict
            Options for ``iter_spatial_cells``, such as ``origin_kind``,
            ``min_cell_molecules``, and ``cell_ordered``. For precomputed
            cell spectra, omit reader options and use the default worker settings.

        Returns
        -------
        self : ComparatorSpherical
            Fitted comparator with mean powers, cell counts, and bin labels.

        Raises
        ------
        MemoryError
            If the reader, a cell transform, or the fitted profiles exceed their allowance.

        Notes
        -----
        For one gene and bin, let :math:`P_c` be the selected per-cell power
        from :class:`~sonic.spherical.transform.SphericalTransform` and
        :math:`p_c` the gene fraction in cell :math:`c`. Divide out the squared
        abundance factor in each cell. Use the eligible cells :math:`C` to compute
        the weighted mean.

        .. math::

            \bar P = \frac{1}{\sum_{c\in C}w_c}
            \sum_{c\in C} w_c\,\frac{P_c}{[p_c(1-p_c)]^2}.

        The weights :math:`w_c` follow ``cell_weighting``. For noise-corrected
        power, each cell also needs at least two gene molecules and two
        background molecules.

        For each transcript source, account for existing sums, decoding, and
        persistent reader data first. Half of the remainder is for new sums.
        After reading, the budget covers the sums and the fitted arrays.
        """
        from sonic.spherical import SphericalTransform
        from sonic.spherical._parallel import requested_jobs
        from sonic.spherical._profiles import ProfileSums, spatial_records
        from sonic.spherical.data import _resolve_spatial_dimension

        min_cells = _require_integer(min_cells, "min_cells")
        fit_budget = budget = _parse_memory_budget(memory_budget_bytes)
        if self._sums is not None:
            # Keep a successful fit intact if the new fit fails.
            previous_fit_bytes = self._sums._storage_bytes() + self._cached_profile_bytes()
            if previous_fit_bytes >= budget:
                raise MemoryError(
                    f"The existing fit uses an estimated {previous_fit_bytes:,} bytes; "
                    f"memory_budget_bytes is {budget:,}. Use a new comparator or a larger budget."
                )
            budget -= previous_fit_bytes
        jobs = requested_jobs(n_jobs)
        batch = _require_integer(batch_size, "batch_size")
        transform = self.transform
        if self._records is None:
            if "dimension" in reader:
                raise TypeError("Set dimension in the ComparatorSpherical constructor")
            requested_dimension = (
                "auto" if self._auto_transform_options is not None else transform.dimension
            )
            # Use one dimension across sources so all cells share the same angular basis.
            dimension, reader["origin_columns"] = _resolve_spatial_dimension(
                self.samples, requested_dimension, reader
            )
            if dimension != transform.dimension:
                transform = SphericalTransform(
                    self.freq_edges, dimension=dimension, **self._auto_transform_options
                )
        sums = ProfileSums(
            transform,
            self._panel,
            unit_key,
            groupby,
            budget,
            cell_weighting=cell_weighting,
            min_cells=min_cells,
        )
        if self._records is None:
            records = spatial_records(self.samples, transform, sums, reader, jobs, batch, budget)
        else:
            if reader or jobs != 1 or batch != 1:
                raise ValueError("Reader and worker options apply only to transcript sources")
            records = (
                (0, cell_spectrum, cell_metadata) for cell_spectrum, cell_metadata in self._records
            )
        # Each eligible cell contributes one scaled spectrum per gene to its unit and group.
        with closing(records):
            sums.collect(records)
        # Reuse the reader and worker workspace for the dense mean profiles.
        sums._budget = budget
        observed_power, null_power, cell_counts, presence = sums.means()
        profile_metadata = sums.index.copy()
        edges = transform.band_edges
        intervals = np.column_stack((edges[:-1], edges[1:]))
        # The power array stores all angular orders for one radial band before the next band.
        bin_index = _frequency_bin_index(
            intervals, angular_order=np.arange(transform.max_order + 1)
        )
        self.transform, self.dimension_ = transform, transform.dimension
        self.spectra_, self.null_spectra_ = observed_power, null_power
        self.cell_counts_, self.presence_ = cell_counts, presence
        self.cell_weighting_ = sums.cell_weighting
        # Reserve the observed fit while allocating later profile blocks.
        sums._budget = fit_budget - self._cached_profile_bytes()
        self._sums = sums
        self.gene_names = sums.names
        self.frequency_bin_intervals_ = intervals
        self.profile_index_, self.bin_index_ = profile_metadata, bin_index
        return self

    def _cached_profile_bytes(self):
        arrays = (self.spectra_, self.null_spectra_, self.cell_counts_, self.presence_)
        return sum(a.nbytes for a in arrays)

    def _profile_capacity(self, representation):
        if self._sums is None:
            raise RuntimeError("Call compute_spectra() first")
        if representation == "observed":
            return len(self.gene_names)
        bytes_per_gene = self._sums._mean_bytes_per_gene(representation)
        available = self._sums._budget - self._sums._storage_bytes()
        return available // bytes_per_gene

    def _fitted_profiles(self, representation, gene_slice=None):
        """Return power, expected power, cell counts and support on the same gene axis."""
        if gene_slice is None and self._profile_capacity(representation) < len(self.gene_names):
            raise MemoryError(
                "Full signed spectra exceed memory_budget_bytes. Increase the fit budget "
                "for testing or use iter_profiles() for retrieval."
            )
        if representation == "observed":
            arrays = (self.spectra_, self.null_spectra_, self.cell_counts_, self.presence_)
            if gene_slice is None:
                return arrays
            return tuple(array[:, gene_slice] for array in arrays)
        return self._sums.means(representation=representation, gene_slice=gene_slice)

    def get_spectra(self, *, representation="observed"):
        """Return the fitted power spectrum for each unit, gene and bin.

        Parameters
        ----------
        representation : {"observed", "excess", "noise_corrected"}, default "observed"
            Observed measures how far apart the gene and background mean basis
            values are. Excess subtracts the expected power under random labeling
            at fixed counts. Noise correction subtracts the sampling noise of
            each group mean using that group's own variance. All three use the
            cell scaling and weights in :meth:`compute_spectra`.

        Returns
        -------
        numpy.ndarray
            Power with axes (profile, gene, bin). Signed estimates can be negative.
            Entries below the representation's minimum cell support contain NaN.
            Signed results allocate an output array. Use ``iter_profiles`` to
            retrieve one block at a time.

        Raises
        ------
        ValueError
            If the representation is unknown.
        RuntimeError
            If the comparator has not been fitted.
        MemoryError
            If the signed output and fitted data exceed the fit memory budget.
        """
        return self._fitted_profiles(representation)[0]

    def iter_profiles(self, *, representation="observed"):
        """Yield fitted profiles in blocks of genes.

        Parameters
        ----------
        representation : {"observed", "excess", "noise_corrected"}, default "observed"
            Power profile to retrieve. See ``get_spectra`` for definitions.

        Yields
        ------
        tuple
            Gene names, selected power, its random-label expectation, contributor
            counts and presence mask. The expectation is zero for both signed
            representations. Counts include contributors below ``min_cells``.
            Signed profiles use all supported cells, including zero-power profiles.

        Notes
        -----
        For signed profiles, the workspace covers the current block and the
        previous block while the iterator advances. Keeping additional blocks
        requires caller-owned memory.
        """
        capacity = self._profile_capacity(representation)
        if representation != "observed" and capacity < len(self.gene_names):
            # A for-loop still holds the previous block while requesting the next.
            capacity //= 2
        if capacity < 1:
            raise MemoryError(
                "Insufficient memory_budget_bytes for signed profile iteration. "
                "Multiple blocks need room for two signed gene profiles."
            )
        width = min(capacity, next(inf._iter_feature_blocks(*self.spectra_.shape)).stop)
        for start in range(0, len(self.gene_names), width):
            block = slice(start, min(start + width, len(self.gene_names)))
            yield (self.gene_names[block], *self._fitted_profiles(representation, block))

    def iter_summaries(self, *, batch_size=4096):
        """Yield cell counts and power sums before averaging.

        Parameters
        ----------
        batch_size : int, default 4096
            Maximum number of rows per table.

        Yields
        ------
        pandas.DataFrame
            One row per profile and gene with contributing cells. Use ``profile``
            to look up labels in ``profile_index_``. To combine disjoint sets of
            cells fitted with the same settings, sum each column first. For
            equal weights, divide the power sums by ``n_cells``. For effective
            molecule weights, divide ``weighted_power_sum`` and
            ``weighted_null_power_sum`` by ``weight_sum``. The effective
            number of cells is ``weight_sum**2 / weight_sq_sum``. For corrected
            profiles use the corresponding ``noise_corrected_n_cells`` or
            ``noise_corrected_weight_sum`` denominator.
        """
        if self._sums is None:
            raise RuntimeError("Call compute_spectra() first")
        yield from self._sums.summaries(_require_integer(batch_size, "batch_size"))

    def write_summaries(self, path):
        """Write cell counts, power sums, and unit and group labels to Parquet.

        Parameters
        ----------
        path : str or pathlib.Path
            Output file in an existing directory. A successful write replaces an
            existing file at this path.

        Returns
        -------
        None

        Notes
        -----
        The writer saves rows in batches. The ``sonic.spherical`` metadata records
        the grid, angular order, origin convention, scaling, cell weighting, and ``min_cells``.
        """
        from sonic.spherical._store import write_profile_summaries

        if self._sums is None:
            raise RuntimeError("Call compute_spectra() first")
        write_profile_summaries(path, self._sums)

    def test_diff_freq(
        self,
        design,
        *,
        contrast=None,
        representation="observed",
        statistic=None,
        null=None,
        n_perm=1000,
        random_state=None,
        freq_weights=None,
        max_exact_permutations=10000,
        normalize_shape=False,
        min_samples_per_group=2,
        min_resid_df=1,
        covariance=None,
        integration_tol=1e-6,
        paired=False,
    ):
        """Compare mean gene power across frequency bands and angular orders.

        Parameters
        ----------
        design : array-like, pandas.Series, pandas.DataFrame, or 2-D numpy.ndarray
            Use one-dimensional labels for two groups or a design matrix with a
            contrast for a linear model. A Series or DataFrame selects profiles
            by its index. Supply unique IDs from ``profile_index_.index`` in any
            order. An array or list uses all profiles in fit order. SONIC adds
            an intercept to a DataFrame. Include any intercept in a numeric matrix.
        contrast : str, dict, or numpy.ndarray, optional
            Required for a linear model. Specify one coefficient name, a mapping
            from coefficient names to weights, or a vector in design-column order.
            Include unit blocking terms in the design if a unit has repeated rows.
        representation : {"observed", "excess", "noise_corrected"}, default "observed"
            Select a fitted estimate. See :meth:`get_spectra` for definitions.
            Each gene uses the units and cells that support this estimate.
        statistic : {"log_l2", "log_t_cauchy", "l2", "t_cauchy"}, optional
            Observed power uses ``log_l2`` (default) or ``log_t_cauchy``.
            Signed estimates use ``l2`` (default) or ``t_cauchy`` in linear power units.
            L2 measures the weighted root mean square of the bin effects.
            The t-Cauchy test combines two-sided p-values across bins. It uses
            Welch tests for unpaired groups and linear models for other designs.
        null : {'rotation', 'plugin', 'permutation', 'analytic'}, optional
            L2 uses rotation by default. Plug-in uses residual covariance for
            each gene. Permutation shuffles exchangeable binary labels or swaps
            labels within complete pairs. The t-Cauchy test uses analytic p-values.
        n_perm : int, default 1000
            Number of random assignments for a sampled permutation test.
        random_state : int, optional
            Seed for sampled permutations.
        freq_weights : array-like, optional
            Positive, finite weights in ``bin_index_`` order. The default gives
            each bin equal weight.
        max_exact_permutations : int, default 10000
            Enumerate all assignments at or below this limit. Set to zero to
            sample assignments.
        normalize_shape : bool, default False
            For DF-norm, divide each gene's mean profile by its total power
            before taking logs. This option requires observed power.
        min_samples_per_group : int, default 2
            Minimum number of units in each binary group, or complete units
            for a paired test. Must be at least two.
        min_resid_df : int, default 1
            Minimum residual degrees of freedom for a linear fit with missing
            profiles.
        covariance : {None, 'per_gene'}, optional
            For plug-in L2, estimate residual covariance across bins for each gene.
            Set to 'per_gene' to select plug-in when ``null`` is omitted.
        integration_tol : float, default 1e-6
            Target absolute error for numerical integration of rotation p-values.
        paired : bool, default False
            Match the two binary groups by ``unit_key``. Each unit can have at
            most one profile per group. Each gene uses its complete pairs.

        Returns
        -------
        pandas.DataFrame
            One row per gene, sorted by decreasing ``Statistic``. ``Feature``
            identifies the gene. ``Estimate_per_bin`` gives the first sorted
            group's mean minus the second group's mean, or the specified contrast.
            For observed power, effects use log power or log power share (DF-norm).
            For signed spectra, effects are differences in mean scaled power.
            ``P_value`` tests the gene. ``P_adj`` applies the Benjamini-Hochberg
            adjustment across finite p-values. ``status`` identifies genes with
            limited support, a nonestimable contrast, or an undefined test.
            For t-Cauchy, use ``Best_bin`` to look up the frequency limits and
            angular order in ``bin_index_``.

            For unpaired groups, ``n_obs_A`` and ``n_obs_B`` count units with a
            usable profile for the gene. For paired groups, ``n_pairs`` counts
            units with both profiles before the minimum-pair threshold is applied.
            ``n_cells_A`` and ``n_cells_B`` sum contributing cells in each group,
            using only complete pairs in a paired test. For a GLM, ``n_obs``
            counts usable profile rows and ``n_cells`` sums their contributing cells.

        Raises
        ------
        RuntimeError
            If spectra are unavailable.
        ValueError
            If the design, selected rows, or test options are incompatible.
        MemoryError
            If the signed profiles for the selected rows and the fitted data exceed the fit memory budget.

        Notes
        -----
        For a paired test, each gene uses within-unit differences on the selected
        scale from units with both profiles.
        The unit sets the scope of the result. Independent donors support a
        comparison across donors. Blocks from one slide support a comparison
        within that slide.
        """
        from sonic.comparators import _regression as regression
        from sonic.comparators.base import _validate_design

        if self._sums is None:
            raise RuntimeError("Call compute_spectra() first")
        # Match design IDs to fitted positions so the metadata and power arrays use the same rows.
        profile_metadata = self._sums.index
        profile_positions, aligned_design = _align_profile_design(profile_metadata.index, design)
        unit_key = self._sums.keys[0]
        unit_ids = profile_metadata[unit_key].iloc[profile_positions]
        minimum_per_group = _require_integer(min_samples_per_group, "min_samples_per_group", 2)
        minimum_df = _require_integer(min_resid_df, "min_resid_df")
        group_labels, glm_design = _validate_design(aligned_design, len(unit_ids))
        observed = representation == "observed"
        statistic, null = _resolve_spherical_test(
            representation, statistic, null, covariance, normalize_shape
        )
        if observed:
            power = self.spectra_[profile_positions]
            cell_counts = self.cell_counts_[profile_positions]
            presence = self.presence_[profile_positions]
        elif isinstance(profile_positions, slice):
            power, _, cell_counts, presence = self._fitted_profiles(representation)
        else:
            power, _, cell_counts, presence = self._sums.means(
                representation=representation, profile_positions=profile_positions
            )
        test_options = {
            "gene_names": self.gene_names,
            "statistic": statistic,
            "null": null,
            "freq_weights": freq_weights,
            "normalize_shape": normalize_shape,
            "integration_tol": integration_tol,
            "allow_empty": True,
        }
        if group_labels is None or contrast is not None:
            if paired or contrast is None:
                raise ValueError(
                    "GLM comparisons need an explicit contrast; paired=True needs binary labels alone"
                )
            if null == "permutation":
                raise ValueError("Unit permutations require a binary design")
            matrix, columns = regression._build_design_matrix(glm_design, len(unit_ids))
            vector = regression._resolve_contrast(contrast, columns)
            if not unit_ids.is_unique:
                _check_unit_blocks(unit_ids, regression._decompose_glm_design(matrix, vector))
            result = _compare_unit_glm(
                power, cell_counts, presence, matrix, vector, minimum_df, test_options
            )
            result.attrs.update(design_columns=list(columns), contrast_vector=vector.tolist())
        else:
            if null == "permutation":
                n_perm = _require_integer(n_perm, "n_perm")
                max_exact_permutations = _require_integer(
                    max_exact_permutations, "max_exact_permutations", 0
                )
                random_state = int(np.random.SeedSequence(random_state).entropy)
            result = _compare_unit_groups(
                power,
                cell_counts,
                presence,
                unit_ids,
                group_labels,
                paired,
                minimum_per_group,
                minimum_df,
                test_options,
                permutation_options={
                    "n_perm": n_perm,
                    "max_exact_permutations": max_exact_permutations,
                    "random_state": random_state,
                },
            )

            if null == "permutation":
                result.attrs["random_state"] = random_state
        result.attrs.update(
            test="DF-norm" if normalize_shape else "DF",
            statistic=statistic,
            null=null,
            covariance="per_gene" if null == "plugin" else None,
            dimension=self.dimension_,
            unit_key=unit_key,
            groupby=self._sums.keys[1] if len(self._sums.keys) > 1 else None,
            paired=paired,
            aggregation="scaled_linear_power_then_log" if observed else "scaled_linear_power",
            representation=representation,
            cell_weighting=self.cell_weighting_,
            bh_scope="finite genes in this contrast",
            min_cells=self._sums.min_cells,
            bins=self.bin_index_.to_dict("records"),
        )
        return result


def _resolve_spherical_test(representation, statistic, null, covariance, normalize_shape):
    """Match the statistic and its calibration to the profile scale."""
    from sonic.comparators.multisample import (
        _resolve_profile_null,
        _validate_t_cauchy_options,
    )

    observed = representation == "observed"
    statistics = ("log_l2", "log_t_cauchy") if observed else ("l2", "t_cauchy")
    if statistic is None:
        statistic = statistics[0]
    if statistic not in statistics:
        raise ValueError(f"representation={representation!r} requires statistic in {statistics}.")
    if normalize_shape and not observed:
        raise ValueError("normalize_shape=True requires observed power.")
    null = _resolve_profile_null(null, statistic, covariance)
    if statistic in ("t_cauchy", "log_t_cauchy"):
        _validate_t_cauchy_options(null, covariance, statistic)
    else:
        inf._resolve_covariance(covariance, statistic=statistic, null=null)
        if null not in ("plugin", "rotation", "permutation") or covariance not in (
            None,
            "per_gene",
        ):
            raise ValueError("Spherical L2 supports rotation, per-gene plug-in or unit permutation")
    return statistic, null


def _align_profile_design(profile_ids, design):
    """Select fitted rows by ID and put the design in fit order for reproducible permutations."""
    if not isinstance(design, (pd.Series, pd.DataFrame)) or design.index.equals(profile_ids):
        return slice(None), design
    if len(design) == 0:
        raise ValueError("The design index must select at least one fitted profile.")
    if not design.index.is_unique:
        raise ValueError("The design index must contain unique profile IDs.")
    positions_in_design_order = profile_ids.get_indexer(design.index)
    unknown = positions_in_design_order < 0
    if unknown.any():
        raise ValueError(f"Unknown profile ID {design.index[unknown][0]!r} in the design index.")
    profile_positions = (
        slice(None)
        if len(positions_in_design_order) == len(profile_ids)
        else np.sort(positions_in_design_order)
    )
    return profile_positions, design.loc[profile_ids[profile_positions]]


def _paired_differences(mean_power, paired_rows, eligible_pairs, normalize, log_transform):
    """Subtract transformed profiles within eligible pairs, one gene block at a time."""
    group_a_rows, group_b_rows = paired_rows
    shape = (*eligible_pairs.shape, mean_power.shape[-1])
    if not eligible_pairs.any():
        return np.broadcast_to(np.nan, shape)
    differences = np.full(shape, np.nan)
    # An intercept fits the pair mean. The shared DF-norm code then checks nearly tied shares.
    pair_mean_fit = (np.ones((2, 1)), np.full((1, 2), 0.5))
    for block in inf._iter_feature_blocks(*differences.shape):
        pairs, offsets = np.nonzero(eligible_pairs[:, block])
        if not len(pairs):
            continue
        genes = block.start + offsets
        rows = np.stack((group_a_rows[pairs], group_b_rows[pairs]))
        left, right = inf._prepare_profile_block(
            mean_power[rows, genes],
            normalize,
            log_transform=log_transform,
            design_fit=pair_mean_fit,
        )
        differences[pairs, genes] = left - right
    return differences


def _paired_permutations(differences, pair_presence, weights, n_perm, limit, seed):
    """Test paired differences by flipping the signs of complete pairs per gene."""
    _, n_genes, n_bins = differences.shape
    weights = inf._resolve_freq_weights(weights, n_bins)
    statistics, p_values = np.full(n_genes, np.nan), np.full(n_genes, np.nan)
    effects = np.full((n_genes, n_bins), np.nan)
    for present, genes in inf._iter_mask_groups(pair_presence):
        pair_rows = np.flatnonzero(present)
        n_pairs = len(pair_rows)
        if n_pairs < 2:
            continue
        exact = n_pairs < limit.bit_length() and 2**n_pairs <= limit
        for block in inf._iter_feature_blocks(n_pairs, len(genes), n_bins):
            block_genes = genes[block]
            block_differences = differences[pair_rows[:, None], block_genes]
            effects[block_genes] = block_differences.mean(axis=0)
            observed = np.sqrt(np.sum(weights * effects[block_genes] ** 2, axis=-1))
            # Bound rounding in the sign averages and weighted norms at this gene's scale.
            bin_scale = np.max(np.abs(block_differences), axis=0)
            scale = np.sqrt(np.sum(weights * bin_scale**2, axis=-1))
            threshold = observed - (2 * n_pairs + 2 * n_bins) * np.finfo(float).eps * scale
            rng = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=tuple(map(int, pair_rows)))
            )
            signs = (
                itertools.product((-1, 1), repeat=n_pairs)
                if exact
                else (rng.choice((-1, 1), size=n_pairs) for _ in range(n_perm))
            )
            exceed = np.zeros(len(block_genes), dtype=int)
            for sign in signs:
                delta = np.einsum("u,ufb->fb", sign, block_differences) / n_pairs
                exceed += np.sqrt(np.sum(weights * delta**2, axis=-1)) >= threshold
            statistics[block_genes] = observed
            p_values[block_genes] = exceed / 2**n_pairs if exact else (exceed + 1) / (n_perm + 1)
    return statistics, p_values, {"Estimate_per_bin": list(effects)}


def _add_gene_support(frame, gene_names, **support):
    """Match counts to result rows by gene name and add the test status."""
    gene_positions = pd.Index(gene_names).get_indexer(frame.Feature)
    for column, values in support.items():
        frame[column] = values[gene_positions]
    frame["status"] = np.select(
        [frame.P_value.notna(), frame.Statistic.notna()],
        ["ok", "undefined_null"],
        default="insufficient_support",
    ).astype(object)
    return frame


def _check_unit_blocks(unit_ids, fit):
    """Check that nuisance terms alone can fit an offset for each repeated unit."""
    from scipy.linalg import orth

    from sonic.comparators._regression import _column_scales

    # Eliminate one coefficient under contrast @ beta = 0 to form the nuisance design.
    pivot = np.argmax(np.abs(fit.contrast))
    free = np.arange(len(fit.contrast)) != pivot
    nuisance = fit.matrix[:, free] - fit.matrix[:, [pivot]] * (
        fit.contrast[free] / fit.contrast[pivot]
    )
    basis = orth(nuisance / _column_scales(nuisance))
    tol = 8 * np.finfo(float).eps * max(nuisance.shape)
    for rows in unit_ids.groupby(unit_ids, sort=False).indices.values():
        if len(rows) < 2:
            continue
        # Project the unit's indicator onto the orthonormal nuisance basis.
        residual = basis @ basis[rows].sum(axis=0)
        residual[rows] -= 1
        if np.linalg.norm(residual) > tol * np.sqrt(len(rows)):
            raise ValueError(
                "Repeated units require unit blocking terms outside the tested contrast"
            )


def _compare_unit_glm(
    mean_power, cell_counts, presence, design_matrix, contrast_vector, minimum_df, test_options
):
    """Fit the unit contrast with the shared masked GLM."""
    from sonic.comparators import _regression as regression

    frame = _compare_profile_responses(
        mean_power,
        design=design_matrix,
        contrast=contrast_vector,
        presence=presence,
        min_resid_df=minimum_df,
        **test_options,
    )
    if "effective_rank" in frame:
        # L2 fits that allow empty results return extra diagnostics before the estimates.
        # Keep the standard flat GLM order for the observation count and residual df.
        tail = ["n_obs", "df_resid", "P_adj"]
        core = frame.columns.drop(["effective_rank", *tail])
        frame = frame[[*core, *tail]]
    frame = _add_gene_support(
        frame, test_options["gene_names"], n_cells=(cell_counts * presence).sum(0)
    )
    unsupported_rows = np.flatnonzero(frame.status == "insufficient_support")
    unsupported_gene_positions = pd.Index(test_options["gene_names"]).get_indexer(
        frame.Feature.iloc[unsupported_rows]
    )
    for present, gene_offsets in inf._iter_mask_groups(presence[:, unsupported_gene_positions]):
        if (
            present.any()
            and not regression._decompose_glm_design(
                design_matrix[present], contrast_vector
            ).estimable
        ):
            frame.loc[unsupported_rows[gene_offsets], "status"] = "nonestimable"
    return frame


def _compare_unit_groups(
    mean_power,
    cell_counts,
    presence,
    unit_ids,
    group_labels,
    paired,
    minimum,
    minimum_df,
    test_options,
    permutation_options,
):
    """Compare two groups of unit profiles for each gene.

    Parameters
    ----------
    mean_power : numpy.ndarray
        Mean cell power with axes (profile, gene, bin).
    cell_counts : numpy.ndarray
        Number of contributing cells for each profile and gene.
    presence : numpy.ndarray of bool
        True if the gene has a usable profile.
    unit_ids : pandas.Series
        Unit ID for each profile, such as a donor ID.
    group_labels : array-like
        Group label for each profile. The first sorted label is A, the second B.
    paired : bool
        If true, match A and B by unit ID. Use each unit at most once per group.
        If false, each unit must appear only once.
    minimum : int
        Minimum number of usable units per group or complete pairs per gene.
    minimum_df : int
        Minimum residual degrees of freedom for a paired fit with missing pairs.
    test_options : dict
        Gene names and test settings from ``test_diff_freq``.
    permutation_options : dict
        Number of draws, limit for exact enumeration, and random seed.

    Returns
    -------
    pandas.DataFrame
        One row per gene with the test result, status, and cell totals for A and B.
        An unpaired test counts units in each group. A paired test counts complete
        pairs before applying ``minimum`` and sums cells only from those pairs.
    """
    group_names, group_codes = np.unique(
        _as_label_vector(group_labels, "groups"), return_inverse=True
    )
    if paired:
        unit_group_rows = pd.DataFrame(
            {"unit": unit_ids.to_numpy(), "group": group_codes, "row": np.arange(len(unit_ids))}
        )
        if unit_group_rows.duplicated(["unit", "group"]).any():
            raise ValueError("Each paired unit needs at most one profile per group")
        paired_rows = unit_group_rows.pivot(index="unit", columns="group", values="row").dropna()
        if len(paired_rows) < minimum:
            raise ValueError("Too few units with both groups for a paired comparison")
        group_a_rows, group_b_rows = paired_rows[[0, 1]].to_numpy(dtype=int).T
        complete_pairs = presence[group_a_rows] & presence[group_b_rows]
        n_pairs = complete_pairs.sum(0)
        eligible_pairs = complete_pairs & (n_pairs >= minimum)
        differences = _paired_differences(
            mean_power,
            (group_a_rows, group_b_rows),
            eligible_pairs,
            test_options["normalize_shape"],
            test_options["statistic"].startswith("log_"),
        )
        frame = _compare_pairs(
            differences,
            eligible_pairs,
            minimum_df,
            test_options,
            permutation_options,
        )
        support = {
            "n_pairs": n_pairs,
            "n_cells_A": (cell_counts[group_a_rows] * complete_pairs).sum(0),
            "n_cells_B": (cell_counts[group_b_rows] * complete_pairs).sum(0),
        }
    else:
        if not unit_ids.is_unique:
            raise ValueError("Repeated units require paired=True or an explicit blocked GLM design")
        if np.bincount(group_codes).min() < minimum:
            raise ValueError("Too few independent units in one group")
        frame = _compare_profile_responses(
            mean_power,
            groups=group_codes,
            presence=presence,
            min_samples_per_group=minimum,
            **test_options,
            **permutation_options,
        )
        support = {}
        for code, arm in enumerate(("A", "B")):
            in_group = group_codes == code
            support["n_cells_" + arm] = (cell_counts[in_group] * presence[in_group]).sum(0)
    # Group sizes or complete-pair counts give the support for each gene.
    frame = frame.drop(columns=["effective_rank", "df_resid", "n_obs"], errors="ignore")
    frame = _add_gene_support(frame, test_options["gene_names"], **support)
    frame.attrs.update(group_A=group_names[0], group_B=group_names[1])
    return frame


def _compare_pairs(differences, pair_presence, minimum_df, test_options, permutation_options):
    """Test whether the mean within-unit difference is zero for each gene.

    For a permutation test, flip the sign of each pair's difference across all
    its bins together. For L2 or t-Cauchy inference without permutations, fit
    an intercept to the differences in each bin. The intercept is their mean.

    Parameters
    ----------
    differences : numpy.ndarray
        Transformed power in A minus transformed power in B, with axes (pair, gene, bin).
        For DF-norm, the input uses log power shares.
    pair_presence : numpy.ndarray of bool
        Mask with axes (pair, gene). True for complete pairs of genes that
        meet the minimum pair count.
    minimum_df : int
        Minimum residual degrees of freedom for a fit with missing pairs.
    test_options : dict
        Gene names, statistic, null method, bin weights, and integration tolerance.
    permutation_options : dict
        Number of sign draws, limit for exact enumeration, and random seed.

    Returns
    -------
    pandas.DataFrame
        One row per gene with its test statistic, p-value, BH-adjusted p-value,
        and mean difference in each bin.
    """
    null = test_options["null"]
    weights = test_options["freq_weights"]
    gene_names = test_options["gene_names"]
    if null == "permutation":
        observed, p_values, extra = _paired_permutations(
            differences,
            pair_presence,
            weights,
            permutation_options["n_perm"],
            permutation_options["max_exact_permutations"],
            permutation_options["random_state"],
        )
        return _comparison_frame(len(gene_names), gene_names, observed, p_values, extra=extra)

    # Pair differences are already on the test scale.
    return _compare_profile_responses(
        differences,
        gene_names,
        test_options["statistic"].removeprefix("log_"),
        null,
        design=np.ones((len(differences), 1)),
        contrast=np.ones(1),
        presence=pair_presence,
        freq_weights=weights,
        min_resid_df=minimum_df,
        allow_empty=True,
        integration_tol=test_options["integration_tol"],
    )
