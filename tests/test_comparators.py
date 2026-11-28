"""Tests for the public comparator classes."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pytest

# Suppress noisy ome_zarr / dask deprecation chatter during import.
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd
import shapely.geometry as sg
import spatialdata as sd
import xarray as xr
from geopandas import GeoDataFrame
from spatialdata.models import ShapesModel, TableModel

from sonic.comparators import ComparatorGrid, ComparatorIrregular
from sonic.comparators.binning import _bin_radial_spectrum
from sonic.comparators.multisample import (
    compare_glm_masked,
    compare_glm_scalar,
    compare_two_groups,
    compare_two_groups_scalar,
)
from sonic.statistics import liu_sf

# Standalone comparison helpers are the oracles for wrapper-level dispatch tests.


def _make_table_only_sdata(gene_names: list[str]) -> sd.SpatialData:
    """Create the table metadata ComparatorGrid needs when rasterization is stubbed."""

    table = ad.AnnData(X=np.zeros((1, len(gene_names)), dtype=np.float64))
    table.var_names = gene_names
    return sd.SpatialData(tables={"table": table})


def _install_grid_rasters(monkeypatch, rasters: list[np.ndarray], gene_names: list[str]):
    """Patch ComparatorGrid rasterization to return supplied in-memory arrays."""

    samples = [_make_table_only_sdata(gene_names) for _ in rasters]
    by_sample_id = {id(sample): raster for sample, raster in zip(samples, rasters, strict=True)}

    def fake_rasterize_one(self, sdata):
        return xr.DataArray(
            by_sample_id[id(sdata)], dims=("c", "y", "x"), coords={"c": self.gene_names}
        )

    monkeypatch.setattr(ComparatorGrid, "_rasterize_one", fake_rasterize_one)
    return samples


def _grid_sample_to_adata(sample: np.ndarray, gene_names, spacing=(1.0, 1.0)):
    """Convert a regular ``(gene, y, x)`` grid into AnnData with spatial coords."""

    n_genes, ny, nx = sample.shape
    X = sample.reshape(n_genes, ny * nx).T
    # Coordinates follow the same row/column ordering as the flattened expression matrix.
    yy, xx = np.meshgrid(
        np.arange(ny) * spacing[0],
        np.arange(nx) * spacing[1],
        indexing="ij",
    )
    coords = np.stack([yy.ravel(), xx.ravel()], axis=1)
    a = ad.AnnData(X=X.astype(np.float64))
    a.var_names = list(gene_names)
    a.obsm["spatial"] = coords
    return a


def _grid_samples_to_adata(samples, gene_names, spacings=None):
    """Convert multiple regular grids into AnnData samples."""

    spacings = spacings if spacings is not None else [(1.0, 1.0)] * len(samples)
    return [
        _grid_sample_to_adata(s, gene_names, spacing=spacings[i]) for i, s in enumerate(samples)
    ]


@pytest.mark.parametrize("backend", ["fft2", "rfft2", "nufft"])
def test_comparison_spectra_preserve_amplitude_across_sampling_densities(monkeypatch, backend):
    amplitudes = np.tile([0.8, 1.0, 1.2, 1.4], 2)
    groups = np.repeat([0, 1], 4)
    sizes = np.repeat([16, 32], 4)
    spacings = [(1 / n, 1 / n) for n in sizes]
    rasters = []
    for n, amplitude, group in zip(sizes, amplitudes, groups, strict=True):
        _, x = np.indices((n, n)) / n
        pattern = np.cos(2 * np.pi * 2 * x)
        rasters.append(2 + np.stack([amplitude * pattern, amplitude * 2**group * pattern]))
    names = ["unchanged", "changed"]
    if backend == "nufft":
        comparator = ComparatorIrregular(
            _grid_samples_to_adata(rasters, names, spacings),
            grid_shape=(16, 16),
            spacing=(1 / 16, 1 / 16),
            freq_edges=np.array([1.5, 2.5]),
            workers=1,
        )
    else:
        comparator = ComparatorGrid(
            _install_grid_rasters(monkeypatch, rasters, names),
            bins="bins",
            table_name="table",
            col_key="col",
            row_key="row",
            spacing=spacings,
            freq_edges=np.array([1.5, 2.5]),
            fft_solver=backend,
            workers=1,
        )
    comparator.compute_spectra(n_jobs=1, progress=False)
    # A unit cosine has two Fourier-average coefficients of magnitude 1/2;
    # this radial annulus contains twelve modes at both sampling densities.
    np.testing.assert_allclose(comparator.spectra_[:, 0, 0], amplitudes**2 / 24, rtol=1e-6)
    np.testing.assert_allclose(
        comparator.spectra_[:, 1, 0], amplitudes**2 * 4**groups / 24, rtol=1e-6
    )
    np.testing.assert_allclose(comparator.dc_, 2.0, atol=1e-12)
    result = comparator.test_diff_freq(groups).set_index("Feature")
    assert result.loc["unchanged", "P_value"] > 0.99
    assert result.loc["changed", "P_value"] < 0.01


@pytest.mark.parametrize("solver", ["fft2", "rfft2"])
def test_grid_spectrum_normalizes_by_observed_bins(solver):
    from sonic.comparators.grid import _grid_spectrum

    _, x = np.indices((16, 16))
    pattern = np.cos(2 * np.pi * 2 * x / 16)
    block = 2 + np.stack([pattern, 2 * pattern])
    block[:, 1::2, :] = np.nan
    power, dc = _grid_spectrum(block, fft_solver=solver, workers=1, return_dc=True)
    np.testing.assert_allclose(power[:, 0, 2], [0.25, 1.0], atol=1e-12)
    np.testing.assert_allclose(dc, 2.0)


def test_noiseless_nufft_sampling_difference_warns_about_transform_accuracy():
    rasters = []
    sizes = [16] * 4 + [32] * 4
    for n in sizes:
        _, x = np.indices((n, n)) / n
        rasters.append((2 + np.cos(4 * np.pi * x))[None])
    comparator = ComparatorIrregular(
        _grid_samples_to_adata(rasters, ["cosine"], [(1 / n, 1 / n) for n in sizes]),
        grid_shape=(16, 16),
        spacing=(1 / 16, 1 / 16),
        freq_edges=np.array([1.5, 2.5]),
        workers=1,
    )
    with pytest.warns(UserWarning, match="below the requested NUFFT accuracy"):
        comparator.compute_spectra(progress=False, n_jobs=1)
    np.testing.assert_allclose(comparator.spectra_, 1 / 24, rtol=1e-6)


def test_sparse_float32_nufft_centering_matches_float64():
    from scipy.sparse import csc_matrix

    rng = np.random.default_rng(166)
    values = (1e8 + 8 * rng.integers(-2, 3, size=(256, 3))).astype(np.float32)
    coords = rng.uniform(0, 8, (256, 2))
    outputs = []
    for matrix in (csc_matrix(values), values.astype(float)):
        data = ad.AnnData(matrix)
        data.obsm["spatial"] = coords
        comparator = ComparatorIrregular(
            [data], grid_shape=(8, 8), spacing=(1.0, 1.0), workers=1
        ).compute_spectra(progress=False, n_jobs=1)
        outputs.append((comparator.spectra_, comparator.dc_))
    for index in (0, 1):
        np.testing.assert_allclose(outputs[0][index], outputs[1][index], rtol=1e-8, atol=1e-8)


def _comparator_from_spectra(
    spectra: np.ndarray,
    presence: np.ndarray | None = None,
) -> ComparatorIrregular:
    """Build a comparator around synthetic spectra without running FFTs."""

    n_samples, n_genes, _ = spectra.shape
    gene_names = [f"g{i}" for i in range(n_genes)]
    zero_grids = [np.zeros((n_genes, 2, 2), dtype=float) for _ in range(n_samples)]
    cmp = ComparatorIrregular(_grid_samples_to_adata(zero_grids, gene_names), gene_names)
    cmp.spectra_ = spectra
    cmp.presence_ = presence
    return cmp


def _make_bin_sdata(
    ny: int = 16,
    nx: int = 16,
    gene_values: dict[str, np.ndarray] | None = None,
    rng_seed: int = 0,
) -> sd.SpatialData:
    """Build a minimal SpatialData with square-bin Shapes + an AnnData table.

    The bins are a regular ``ny × nx`` square grid with unit pitch;
    ``col_key`` / ``row_key`` / ``value_key`` are populated on the table's
    ``.obs``. ``gene_values`` maps gene name → ``(ny, nx)`` pattern; when None
    a pair of low-frequency sinusoids is used so :class:`ComparatorGrid`
    has non-trivial spectra to compute.
    """
    rng = np.random.default_rng(rng_seed)
    if gene_values is None:
        y, x = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        gene_values = {
            "g0": np.sin(2 * np.pi * y / ny),
            "g1": np.cos(2 * np.pi * x / nx),
            "g2": rng.standard_normal((ny, nx)),
        }
    gene_names = list(gene_values)
    n_genes = len(gene_names)
    n_bins = ny * nx

    # Per-bin square polygons (unit pitch, origin at 0, 0).
    polys, row_idx, col_idx = [], [], []
    for r in range(ny):
        for c in range(nx):
            polys.append(sg.box(c, r, c + 1, r + 1))
            row_idx.append(r)
            col_idx.append(c)
    shapes = ShapesModel.parse(
        GeoDataFrame(
            {"geometry": polys},
            index=[f"bin_{i}" for i in range(n_bins)],
        )
    )

    # Per-bin expression table.
    X = np.zeros((n_bins, n_genes), dtype=np.float64)
    for gi, g in enumerate(gene_names):
        X[:, gi] = gene_values[g].reshape(-1)
    obs = pd.DataFrame(
        {
            "row_idx": row_idx,
            "col_idx": col_idx,
            "region": pd.Categorical(["bins"] * n_bins),
            "instance_id": [f"bin_{i}" for i in range(n_bins)],
        },
        index=[f"bin_{i}" for i in range(n_bins)],
    )
    table = ad.AnnData(X=X, obs=obs)
    table.var_names = gene_names
    table = TableModel.parse(
        table,
        region="bins",
        region_key="region",
        instance_key="instance_id",
    )

    sdata = sd.SpatialData(shapes={"bins": shapes}, tables={"table": table})
    return sdata


class TestComparatorGrid:
    """Coverage for the SpatialData-backed comparator surface."""

    def _build_samples(self, n_samples: int = 4, ny: int = 16, nx: int = 16):
        """Build small SpatialData samples with one group-dependent gene."""

        samples = []
        for i in range(n_samples):
            y_stripes = np.broadcast_to(
                np.sin(2 * np.pi * np.arange(ny)[:, None] / ny),
                (ny, nx),
            )
            x_stripes = np.broadcast_to(
                np.cos(2 * np.pi * np.arange(nx)[None, :] / nx),
                (ny, nx),
            )
            gene_values = {
                "g0": y_stripes,
                "g1": x_stripes,
                "g2": (
                    np.broadcast_to(
                        np.sin(2 * np.pi * np.arange(ny)[:, None] / ny + 0.3 * i),
                        (ny, nx),
                    )
                    if i < n_samples // 2
                    else np.broadcast_to(
                        np.cos(2 * np.pi * np.arange(nx)[None, :] / nx + 0.1 * i),
                        (ny, nx),
                    )
                ),
            }
            samples.append(_make_bin_sdata(ny, nx, gene_values, rng_seed=i))
        return samples

    def test_fit_populates_core_attributes(self):
        try:
            samples = self._build_samples()
        except Exception as exc:  # pragma: no cover
            pytest.skip(f"SpatialData fixture unavailable: {exc}")

        groups = np.array([0, 0, 1, 1])
        try:
            cmp = ComparatorGrid(
                samples,
                bins="bins",
                table_name="table",
                col_key="col_idx",
                row_key="row_idx",
                n_radial_bins=6,
                fft_chunk_size=2,
            )
        except TypeError:
            pytest.skip("ComparatorGrid smoke test not runnable on this spatialdata version.")
        cmp.compute_spectra(progress=False)
        assert cmp.spectra_ is not None
        assert cmp.spectra_.shape[0] == len(samples)
        assert cmp.spectra_.shape[1] == 3  # n_genes
        assert cmp.dc_.shape == (len(samples), 3)
        assert cmp.presence_.shape == (len(samples), 3)
        # Pattern test runs without error and returns a frame with a row per gene.
        df = cmp.test_diff_freq(groups, statistic="log_t_cauchy")
        assert df.shape[0] == 3
        assert df["P_value"].between(0, 1).all()

    def test_gene_covariates_on_a_grid_with_duplicate_names(self):
        sample = _make_bin_sdata(8, 8)
        table = sample.tables["table"]
        table.var_names = ["dup", "unique", "dup"]
        table.obs["gene_copy"] = table.X[:, 1]
        cmp = ComparatorGrid(
            [sample],
            bins="bins",
            table_name="table",
            col_key="col_idx",
            row_key="row_idx",
            n_radial_bins=3,
        ).compute_spectra(progress=False)
        expected = cmp._covariate_features_from_keys(["gene_copy"])
        np.testing.assert_allclose(cmp._covariate_features_from_keys(["unique"]), expected)
        with pytest.raises(ValueError, match="Ambiguous feature names.*dup"):
            cmp.normalize_covariates(["dup"])
        with pytest.raises(ValueError, match="missing has not been found"):
            cmp.normalize_covariates(["missing"])


class TestComparatorGridFeatures:
    """ComparatorGrid feature extraction options that do not need real rasterization."""

    def test_radial_auto_chunk_with_per_sample_spacing(self, monkeypatch):
        rng = np.random.default_rng(10)
        gene_names = ["g0", "g1", "g2"]
        rasters = [
            rng.standard_normal((3, 8, 10)),
            rng.standard_normal((3, 10, 8)),
        ]
        samples = _install_grid_rasters(monkeypatch, rasters, gene_names)
        spacings = [(0.5, 0.25), (1.0, 0.75)]

        cmp = ComparatorGrid(
            samples,
            bins="bins",
            table_name="table",
            col_key="col_idx",
            row_key="row_idx",
            gene_names=gene_names,
            feature_mode="radial",
            n_radial_bins=5,
            spacing=spacings,
            fft_chunk_size="auto",
        ).compute_spectra(n_jobs=1, progress=False)

        assert cmp._grid_shapes == [(8, 10), (10, 8)]
        assert cmp._spacings == spacings
        assert 8 <= cmp._fft_chunk_size <= cmp._auto_chunk_cap
        assert cmp.freq_edges_requested_.shape == (6,)
        assert cmp.frequency_bin_counts_.shape == (2, cmp.freq_edges_requested_.size - 1)
        assert cmp.frequency_bin_intervals_.shape == (cmp.spectra_.shape[-1], 2)
        assert cmp.spectra_.shape == (2, 3, cmp.frequency_bin_intervals_.shape[0])
        assert cmp.spectra_.shape[-1] <= 5
        assert cmp.bin_index_.columns.tolist() == ["frequency_low", "frequency_high"]
        np.testing.assert_array_equal(cmp.bin_index_.to_numpy(), cmp.frequency_bin_intervals_)
        expected_f_max = min(1.0 / (2.0 * max(dy, dx)) for dy, dx in spacings)
        assert cmp.freq_edges[-1] == pytest.approx(expected_f_max * (1.0 + 1e-9))

    def test_missing_bins_are_centered_then_zero_filled(self, monkeypatch):
        gene_names = ["constant", "sparse"]
        raster = np.zeros((2, 4, 4), dtype=float)
        raster[0] = 5.0
        raster[1, 0, 1] = 2.0
        raster[:, 3, 3] = np.nan
        samples = _install_grid_rasters(monkeypatch, [raster, raster.copy()], gene_names)

        cmp = ComparatorGrid(
            samples,
            bins="bins",
            table_name="table",
            col_key="col_idx",
            row_key="row_idx",
            gene_names=gene_names,
            feature_mode="radial",
            n_radial_bins=2,
            presence_threshold=0.065,
            fft_chunk_size=1,
        ).compute_spectra(n_jobs=1, progress=False)

        np.testing.assert_allclose(cmp.dc_[:, 0], 5.0)
        np.testing.assert_allclose(cmp.spectra_[:, 0], 0.0, atol=1e-12)
        assert cmp.presence_[:, 1].all()  # 1/15 observed bins, not 1/16 bounding-box bins
        assert np.isfinite(cmp.spectra_).all()

    def test_2d_auto_chunk_with_per_sample_spacing(self, monkeypatch):
        rng = np.random.default_rng(11)
        gene_names = ["g0", "g1", "g2"]
        rasters = [
            rng.standard_normal((3, 9, 11)),
            rng.standard_normal((3, 11, 9)),
        ]
        rasters[0][:, 2, 3] = np.nan
        rasters[1][:, 4, 2] = np.nan
        samples = _install_grid_rasters(monkeypatch, rasters, gene_names)
        spacings = [(0.4, 0.5), (0.8, 0.6)]

        cmp = ComparatorGrid(
            samples,
            bins="bins",
            table_name="table",
            col_key="col_idx",
            row_key="row_idx",
            gene_names=gene_names,
            feature_mode="2d",
            n_radial_bins=4,
            n_theta_bins=8,
            spacing=spacings,
            fft_chunk_size="auto",
        ).compute_spectra(n_jobs=1, landmark_genes=["g0"], progress=False)

        assert cmp._grid_shapes == [(9, 11), (11, 9)]
        assert cmp._spacings == spacings
        assert cmp._n_theta_bins == 8
        assert 8 <= cmp._fft_chunk_size <= cmp._auto_chunk_cap
        assert cmp.rotation_angles_.shape == (2,)
        assert cmp.rotation_angles_[0] == pytest.approx(0.0)
        assert cmp.freq_edges_requested_.shape == (5,)
        assert cmp.frequency_bin_counts_.shape == (2, cmp.freq_edges_requested_.size - 1)
        assert cmp.frequency_bin_intervals_.shape[0] <= 4
        assert cmp.spectra_.shape == (2, 3, cmp.frequency_bin_intervals_.shape[0] * 8)
        assert np.isfinite(cmp.spectra_).all()

    def test_radial_and_2d_use_sample_parallel_dispatch(self, monkeypatch):
        import sonic.comparators.base as base_mod

        calls = []

        class FakeParallel:
            def __init__(self, *, n_jobs, prefer, require=None):
                self.require = require
                self.n_jobs = n_jobs
                self.prefer = prefer
                calls.append(self)

            def __call__(self, tasks):
                return [func(*args, **kwargs) for func, args, kwargs in tasks]

        monkeypatch.setattr(base_mod, "Parallel", FakeParallel)

        rng = np.random.default_rng(12)
        gene_names = ["g0", "g1"]
        rasters = [rng.standard_normal((2, 8, 8)) for _ in range(3)]
        samples = _install_grid_rasters(monkeypatch, rasters, gene_names)

        ComparatorGrid(
            samples,
            bins="bins",
            table_name="table",
            col_key="col_idx",
            row_key="row_idx",
            gene_names=gene_names,
            feature_mode="radial",
            n_radial_bins=3,
            fft_chunk_size=1,
        ).compute_spectra(n_jobs=2, progress=False)
        assert [c.n_jobs for c in calls] == [2]
        assert calls[0].prefer == "threads"

        calls.clear()
        cmp = ComparatorGrid(
            samples,
            bins="bins",
            table_name="table",
            col_key="col_idx",
            row_key="row_idx",
            gene_names=gene_names,
            feature_mode="2d",
            n_radial_bins=3,
            n_theta_bins=4,
            fft_chunk_size=1,
        ).compute_spectra(n_jobs=2, landmark_genes=["g0"], progress=False)
        assert [c.n_jobs for c in calls] == [2, 2]
        assert [c.require for c in calls] == ["sharedmem", None]
        assert all(c.prefer == "threads" for c in calls)
        assert cmp.spectra_.shape == (3, 2, 3 * 4)

    def test_subset_returns_fitted_comparator_view(self, monkeypatch):
        rng = np.random.default_rng(13)
        gene_names = ["g0", "g1"]
        rasters = [rng.standard_normal((2, 8, 8)) for _ in range(3)]
        samples = _install_grid_rasters(monkeypatch, rasters, gene_names)
        spacings = [(1.0, 1.0), (0.8, 1.0), (1.0, 0.8)]
        cmp = ComparatorGrid(
            samples,
            bins="bins",
            table_name="table",
            col_key="col_idx",
            row_key="row_idx",
            gene_names=gene_names,
            feature_mode="2d",
            n_radial_bins=3,
            n_theta_bins=4,
            spacing=spacings,
            fft_chunk_size=1,
        ).compute_spectra(n_jobs=1, landmark_genes=["g0"], progress=False)

        sub = cmp.subset([2, 0])

        assert isinstance(sub, ComparatorGrid)
        assert sub is not cmp
        pd.testing.assert_frame_equal(sub.bin_index_, cmp.bin_index_)
        assert [id(sample) for sample in sub.samples] == [
            id(cmp.samples[2]),
            id(cmp.samples[0]),
        ]
        np.testing.assert_array_equal(sub.spectra_, cmp.spectra_[[2, 0]])
        np.testing.assert_array_equal(sub.dc_, cmp.dc_[[2, 0]])
        np.testing.assert_array_equal(sub.presence_, cmp.presence_[[2, 0]])
        np.testing.assert_array_equal(sub.rotation_angles_, cmp.rotation_angles_[[2, 0]])
        assert sub._grid_shapes == [(8, 8), (8, 8)]
        assert sub._spacings == [spacings[2], spacings[0]]

        mask_sub = cmp.subset(np.array([False, True, True]))
        np.testing.assert_array_equal(mask_sub.spectra_, cmp.spectra_[[1, 2]])


class TestComparatorIrregularImport:
    """Constructor validation for the AnnData-backed comparator."""

    def test_rejects_non_anndata(self):
        with pytest.raises(TypeError, match="anndata.AnnData"):
            ComparatorIrregular([np.zeros((4, 3))])


class TestComparatorIrregularFeatures:
    """ComparatorIrregular grid/spacing/chunk behavior for radial and 2D features."""

    def test_radial_auto_chunk_with_per_sample_grid_spacing(self):
        rng = np.random.default_rng(1)
        gene_names = ["g0", "g1", "g2"]
        samples = [rng.standard_normal((3, 8, 8)) for _ in range(2)]
        adatas = _grid_samples_to_adata(samples, gene_names)
        grid_shapes = [(12, 14), (10, 16)]
        spacings = [(0.5, 0.25), (1.0, 0.75)]

        cmp = ComparatorIrregular(
            adatas,
            gene_names=gene_names,
            feature_mode="radial",
            grid_shape=grid_shapes,
            spacing=spacings,
            n_radial_bins=6,
            nufft_chunk_size="auto",
        )
        assert cmp._grid_shapes == grid_shapes
        assert cmp._spacings == spacings
        assert 8 <= cmp._nufft_chunk_size <= cmp._auto_chunk_cap

        cmp.compute_spectra(n_jobs=1, progress=False)
        assert cmp.freq_edges_requested_.shape == (7,)
        assert cmp.frequency_bin_counts_.shape == (2, cmp.freq_edges_requested_.size - 1)
        assert cmp.frequency_bin_intervals_.shape == (cmp.spectra_.shape[-1], 2)
        assert cmp.spectra_.shape == (2, 3, cmp.frequency_bin_intervals_.shape[0])
        assert cmp.spectra_.shape[-1] <= 6
        expected_f_max = min(1.0 / (2.0 * max(dy, dx)) for dy, dx in spacings)
        assert cmp.freq_edges[-1] == pytest.approx(expected_f_max * (1.0 + 1e-9))

    def test_empty_frequency_bins_are_nan_then_dropped_or_merged(self):
        rng = np.random.default_rng(11)
        gene_names = ["g0", "g1"]
        samples = [
            rng.standard_normal((2, 32, 32)),
            rng.standard_normal((2, 9, 9)),
        ]
        adatas = _grid_samples_to_adata(samples, gene_names)
        grid_shapes = [(32, 32), (9, 9)]
        spacings = [(1.0, 1.0), (1.0, 1.0)]

        fixed = ComparatorIrregular(
            adatas,
            gene_names=gene_names,
            feature_mode="radial",
            grid_shape=grid_shapes,
            spacing=spacings,
            n_radial_bins=8,
            adaptive_freq_edges=False,
        ).compute_spectra(n_jobs=1, progress=False)

        raw_small = _bin_radial_spectrum(
            np.ones((2, 9, 9), dtype=float),
            grid_shape=(9, 9),
            n_bins=8,
            fft_solver="fft2",
            spacing=(1.0, 1.0),
            edges=fixed.freq_edges,
        )
        assert np.isnan(raw_small[:, 0]).all()

        n_kept = fixed.frequency_bin_intervals_.shape[0]
        assert fixed.spectra_.shape == (2, 2, n_kept)
        assert n_kept < 8
        assert fixed.freq_edges_requested_.shape == (9,)
        assert fixed.frequency_bin_counts_.shape == (2, fixed.freq_edges_requested_.size - 1)
        assert np.any(fixed.frequency_bin_counts_ == 0)
        assert fixed.frequency_bin_intervals_.shape == (n_kept, 2)
        assert fixed.frequency_bin_intervals_[0, 0] > fixed.freq_edges_requested_[0]
        np.testing.assert_array_equal(fixed.bin_index_.to_numpy(), fixed.frequency_bin_intervals_)
        assert np.isfinite(fixed.spectra_).all()

        adaptive = ComparatorIrregular(
            adatas,
            gene_names=gene_names,
            feature_mode="radial",
            grid_shape=grid_shapes,
            spacing=spacings,
            n_radial_bins=8,
            adaptive_freq_edges=True,
        ).compute_spectra(n_jobs=1, progress=False)

        assert adaptive.spectra_.shape[-1] < 8
        assert adaptive.spectra_.shape[-1] == adaptive.freq_edges.size - 1
        np.testing.assert_array_equal(
            adaptive.bin_index_.to_numpy(),
            np.column_stack((adaptive.freq_edges[:-1], adaptive.freq_edges[1:])),
        )
        assert adaptive.freq_edges_requested_.shape == (9,)
        assert adaptive.frequency_bin_counts_.shape == (
            2,
            adaptive.freq_edges_requested_.size - 1,
        )
        assert np.any(adaptive.frequency_bin_counts_ == 0)
        assert adaptive.frequency_bin_intervals_.shape == (adaptive.spectra_.shape[-1], 2)
        np.testing.assert_allclose(
            adaptive.frequency_bin_intervals_[:, 0], adaptive.freq_edges[:-1]
        )
        np.testing.assert_allclose(adaptive.frequency_bin_intervals_[:, 1], adaptive.freq_edges[1:])

    def test_2d_empty_radial_bins_drop_entire_theta_block(self):
        rng = np.random.default_rng(12)
        gene_names = ["g0", "g1"]
        samples = [
            rng.standard_normal((2, 32, 32)),
            rng.standard_normal((2, 9, 9)),
        ]
        adatas = _grid_samples_to_adata(samples, gene_names)
        n_theta = 5

        cmp = ComparatorIrregular(
            adatas,
            gene_names=gene_names,
            feature_mode="2d",
            grid_shape=[(32, 32), (9, 9)],
            spacing=[(1.0, 1.0), (1.0, 1.0)],
            n_radial_bins=8,
            n_theta_bins=n_theta,
            adaptive_freq_edges=False,
        ).compute_spectra(n_jobs=1, landmark_genes=["g0"], progress=False)

        n_kept = cmp.frequency_bin_intervals_.shape[0]
        assert cmp.frequency_bin_counts_.shape == (2, cmp.freq_edges_requested_.size - 1)
        assert np.any(cmp.frequency_bin_counts_ == 0)
        assert n_kept < 8
        assert cmp.spectra_.shape == (2, 2, n_kept * n_theta)
        bins = cmp.bin_index_
        assert bins.columns.tolist() == [
            "frequency_low",
            "frequency_high",
            "angle_center_deg",
            "angle_width_deg",
        ]
        np.testing.assert_array_equal(
            bins[["frequency_low", "frequency_high"]],
            np.repeat(cmp.frequency_bin_intervals_, n_theta, axis=0),
        )
        np.testing.assert_allclose(bins.angle_center_deg, np.tile([0, 36, 72, 108, 144], n_kept))
        np.testing.assert_allclose(bins.angle_width_deg, 36)
        assert np.isfinite(cmp.spectra_).all()

    def test_2d_auto_chunk_with_per_sample_grid_spacing(self):
        rng = np.random.default_rng(3)
        gene_names = ["g0", "g1", "g2"]
        samples = [rng.standard_normal((3, 10, 10)) for _ in range(3)]
        adatas = _grid_samples_to_adata(samples, gene_names)
        grid_shapes = [(10, 10), (12, 10), (10, 12)]
        spacings = [(1.0, 1.0), (0.75, 1.0), (1.0, 0.75)]

        cmp = ComparatorIrregular(
            adatas,
            gene_names=gene_names,
            feature_mode="2d",
            n_radial_bins=4,
            n_theta_bins=6,
            grid_shape=grid_shapes,
            spacing=spacings,
            nufft_chunk_size="auto",
        ).compute_spectra(n_jobs=1, landmark_genes=["g0"], progress=False)

        assert cmp._grid_shapes == grid_shapes
        assert cmp._spacings == spacings
        assert cmp._n_theta_bins == 6
        assert 8 <= cmp._nufft_chunk_size <= cmp._auto_chunk_cap
        assert cmp.rotation_angles_.shape == (3,)
        assert cmp.rotation_angles_[0] == pytest.approx(0.0)
        assert cmp.spectra_.shape == (3, 3, 4 * 6)
        assert np.isfinite(cmp.spectra_).all()

        covariates = [rng.standard_normal((1, 10, 10)) for _ in range(3)]
        before_shape = cmp.spectra_.shape
        ret = cmp.normalize_covariates(covariates)
        assert ret is cmp
        assert cmp.spectra_.shape == before_shape
        assert np.isfinite(cmp.spectra_).all()

    def test_2d_uses_sample_parallel_dispatch(self, monkeypatch):
        import sonic.comparators.base as base_mod

        calls = []

        class FakeParallel:
            def __init__(self, *, n_jobs, prefer, require=None):
                self.require = require
                self.n_jobs = n_jobs
                self.prefer = prefer
                calls.append(self)

            def __call__(self, tasks):
                return [func(*args, **kwargs) for func, args, kwargs in tasks]

        monkeypatch.setattr(base_mod, "Parallel", FakeParallel)

        rng = np.random.default_rng(9)
        gene_names = ["g0", "g1"]
        samples = [rng.standard_normal((2, 8, 8)) for _ in range(3)]
        cmp = ComparatorIrregular(
            _grid_samples_to_adata(samples, gene_names),
            gene_names=gene_names,
            feature_mode="2d",
            n_radial_bins=3,
            n_theta_bins=4,
            grid_shape=(8, 8),
            spacing=(1.0, 1.0),
            nufft_chunk_size=1,
        ).compute_spectra(n_jobs=2, landmark_genes=["g0"], progress=False)

        assert [c.n_jobs for c in calls] == [2, 2]
        assert [c.require for c in calls] == ["sharedmem", None]
        assert all(c.prefer == "threads" for c in calls)
        assert cmp.spectra_.shape == (3, 2, 3 * 4)

    def test_rejects_non_positive_theta_bins(self):
        rng = np.random.default_rng(2)
        gene_names = ["g0", "g1"]
        samples = [rng.standard_normal((2, 6, 6)) for _ in range(2)]
        adatas = _grid_samples_to_adata(samples, gene_names)
        with pytest.raises(ValueError, match="n_theta_bins"):
            ComparatorIrregular(
                adatas,
                gene_names=gene_names,
                feature_mode="2d",
                n_theta_bins=0,
            )

    def test_rejects_mismatched_grid_shape_count(self):
        rng = np.random.default_rng(2)
        gene_names = ["g0", "g1"]
        samples = [rng.standard_normal((2, 6, 6)) for _ in range(2)]
        adatas = _grid_samples_to_adata(samples, gene_names)
        with pytest.raises(ValueError, match="per-sample grid_shape has 3 rows"):
            ComparatorIrregular(
                adatas,
                gene_names=gene_names,
                grid_shape=[(6, 6), (6, 6), (6, 6)],
                spacing=[(1.0, 1.0), (1.0, 1.0), (1.0, 1.0)],
            )

    @pytest.mark.parametrize("n_samples", [1, 2])
    def test_2d_selects_only_unambiguous_landmarks(self, n_samples):
        rng = np.random.default_rng(4)
        rasters = [rng.standard_normal((3, 8, 8)) for _ in range(n_samples)]
        samples = _grid_samples_to_adata(rasters, ["dup", "unique", "dup"])
        cmp = ComparatorIrregular(
            samples, feature_mode="2d", n_radial_bins=3, grid_shape=(8, 8), spacing=(1, 1)
        )
        cmp.compute_spectra(landmark_genes=["unique"], n_jobs=1, progress=False)
        assert np.all(np.isfinite(cmp.rotation_angles_))
        with pytest.raises(ValueError, match="Ambiguous feature names.*dup"):
            cmp.compute_spectra(landmark_genes=["dup"], n_jobs=1, progress=False)

    def test_2d_rejects_unknown_landmark_gene(self):
        rng = np.random.default_rng(4)
        gene_names = ["g0", "g1"]
        samples = [rng.standard_normal((2, 8, 8)) for _ in range(2)]
        adatas = _grid_samples_to_adata(samples, gene_names)
        cmp = ComparatorIrregular(
            adatas,
            gene_names=gene_names,
            feature_mode="2d",
            n_radial_bins=3,
            grid_shape=(8, 8),
            spacing=(1.0, 1.0),
            nufft_chunk_size=1,
        )
        with pytest.raises(KeyError, match="landmark_genes"):
            cmp.compute_spectra(n_jobs=1, landmark_genes=["missing"], progress=False)


class TestComparatorIrregularDesign:
    """Design validation owned by the comparator wrapper."""

    def test_rejects_non_binary_1d_design(self):
        rng = np.random.default_rng(0)
        samples = [
            _grid_sample_to_adata(
                rng.uniform(size=(5, 8, 8)),
                gene_names=[f"g{i}" for i in range(5)],
            )
            for _ in range(4)
        ]
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False)
        with pytest.raises(ValueError, match="exactly two distinct labels"):
            cmp.test_diff_freq(np.array([0, 1, 2, 2]))


class TestComparatorIrregularEffectiveRank:
    """Comparator-level accessors for effective-rank summaries."""

    def test_effective_rank_returns_per_sample_values(self):
        rng = np.random.default_rng(5)
        n_per = 3
        n_total = 2 * n_per
        adatas = [
            _grid_sample_to_adata(
                rng.uniform(size=(150, 8, 8)),
                gene_names=[f"g{j}" for j in range(150)],
            )
            for _ in range(n_total)
        ]
        cmp = ComparatorIrregular(
            adatas,
            gene_names=[f"g{j}" for j in range(150)],
            feature_mode="radial",
            n_radial_bins=12,
            presence_threshold=0.0,
        )
        cmp.compute_spectra(n_jobs=1, progress=False)
        ke_arr = cmp.effective_rank()
        assert ke_arr.shape == (n_total,)
        assert np.all(ke_arr >= 1.0 - 1e-9)
        assert np.all(ke_arr <= 12.0 + 1e-9)


class TestComparatorIrregularWorkflow:
    """End-to-end ComparatorIrregular workflows through public methods."""

    def test_radial_workflow_ranks_implanted_gene_first(self):
        rng = np.random.default_rng(3)
        n_per = 4
        ny = nx = 32
        n_genes = 10
        gene_names = [f"g{i}" for i in range(n_genes)]

        def make_sample(group: int) -> np.ndarray:
            x = rng.standard_normal((n_genes, ny, nx)) * 0.1
            if group == 1:
                yy = np.arange(ny)[:, None]
                stripes = np.broadcast_to(np.sin(2 * np.pi * yy / 16.0), (ny, nx))
                x[0] += stripes * 1.5
            return x

        samples = [make_sample(0) for _ in range(n_per)] + [make_sample(1) for _ in range(n_per)]
        groups = np.array([0] * n_per + [1] * n_per)

        cmp = (
            ComparatorIrregular(_grid_samples_to_adata(samples, gene_names), gene_names)
            .compute_spectra(progress=False)
            .normalize_background()
        )
        df = cmp.test_diff_freq(groups, statistic="log_l2", n_perm=300, random_state=0)
        assert df["Feature"].iloc[0] == "g0", f"expected g0 first, got {df.head().to_dict()}"

    def test_covariate_residualization_keeps_test_path_usable(self):
        rng = np.random.default_rng(0)
        n_per = 3
        ny = nx = 16
        gene_names = [f"g{i}" for i in range(4)]
        samples = [rng.standard_normal((4, ny, nx)) for _ in range(2 * n_per)]
        groups = np.array([0] * n_per + [1] * n_per)
        cmp = ComparatorIrregular(_grid_samples_to_adata(samples, gene_names), gene_names)
        cmp.compute_spectra(progress=False)
        covariates = [rng.standard_normal((1, *shape)) for shape in cmp._grid_shapes]
        cmp.normalize_covariates(covariates)
        df = cmp.test_diff_freq(groups, statistic="log_l2", n_perm=50, random_state=0)
        assert df.shape[0] == 4

    def test_diff_freq_requires_spectra(self):
        gene_names = ["a", "b"]
        adatas = _grid_samples_to_adata([np.zeros((2, 4, 4)), np.zeros((2, 4, 4))], gene_names)
        cmp = ComparatorIrregular(adatas, gene_names)
        with pytest.raises(RuntimeError, match=r"\.compute_spectra\(\)"):
            cmp.test_diff_freq(np.array([0, 1]))

    def test_diff_freq_glm_rejects_removed_statistic_and_permutation(self):
        gene_names = ["a", "b"]
        samples = [np.ones((2, 4, 4)) * (i + 1.0) for i in range(4)]
        cmp = ComparatorIrregular(
            _grid_samples_to_adata(samples, gene_names), gene_names
        ).compute_spectra(progress=False)
        design = pd.DataFrame({"x": np.arange(4, dtype=float)})

        with pytest.raises(ValueError, match="statistic='log_l2'"):
            cmp.test_diff_freq(design, contrast="x", statistic="welch_t_cauchy")
        with pytest.raises(NotImplementedError, match="null='plugin'"):
            cmp.test_diff_freq(design, contrast="x", null="permutation")


class TestComparatorNullCovariance:
    """Covariance diagnostics should reproduce Gaussian plug-in calibration p-values."""

    common_state_keys = {
        "beta",
        "mode",
        "masked",
        "observed",
        "sigma_log",
        "freq_weights",
        "weighted_cov",
        "eigenvalues",
        "effective_rank",
        "contrast_scale",
        "df_resid",
        "eligible",
    }

    @staticmethod
    def _assert_diag_reproduces_pvalues(
        cmp: ComparatorIrregular,
        df: pd.DataFrame,
        diag: dict[str, object],
    ) -> None:
        """Check Liu eigenvalues returned by diagnostics against reported p-values."""

        assert TestComparatorNullCovariance.common_state_keys <= set(diag)
        observed = np.asarray(diag["observed"], dtype=float)
        eigenvalues = np.asarray(diag["eigenvalues"], dtype=float)
        eligible = np.asarray(diag["eligible"], dtype=bool)
        assert observed.shape == (len(cmp.gene_names),)
        assert eligible.shape == (len(cmp.gene_names),)

        for row in df.itertuples(index=False):
            gene_idx = cmp.gene_names.index(row.Feature)
            if not np.isfinite(row.P_value):
                assert not eligible[gene_idx]
                continue

            lambs = eigenvalues if eigenvalues.ndim == 1 else eigenvalues[gene_idx]
            expected = liu_sf(np.array([row.Statistic * row.Statistic]), lambs)[0]
            assert row.P_value == pytest.approx(expected)

    def test_two_group_covariance_reproduces_plugin_pvalues(self):
        rng = np.random.default_rng(20)
        spectra = np.exp(rng.normal(size=(6, 8, 5)))
        groups = np.array([0, 0, 0, 1, 1, 1])
        weights = np.arange(1, spectra.shape[-1] + 1, dtype=float)
        cmp = _comparator_from_spectra(spectra)

        diag = cmp.estimate_null_covariance(
            groups,
            covariance="pooled",
            freq_weights=weights,
            normalize_shape=True,
        )
        df = cmp.test_diff_freq(
            groups,
            covariance="pooled",
            freq_weights=weights,
            normalize_shape=True,
        )

        assert diag["mode"] == "two_group"
        assert not diag["masked"]
        assert "estimate_per_bin" not in diag
        assert diag["sigma_log"].shape == (5, 5)
        assert diag["df_resid"] == 4
        assert {"n_obs_A", "n_obs_B"} <= set(diag)
        assert "design_columns" not in diag
        assert 1.0 <= diag["effective_rank"] <= 5.0
        self._assert_diag_reproduces_pvalues(cmp, df, diag)

    def test_glm_covariance_reproduces_plugin_pvalues(self):
        rng = np.random.default_rng(21)
        spectra = np.exp(rng.normal(size=(7, 6, 4)))
        design = pd.DataFrame({"time": np.linspace(0.0, 1.0, spectra.shape[0])})
        cmp = _comparator_from_spectra(spectra)

        diag = cmp.estimate_null_covariance(design, contrast="time", covariance="pooled")
        df = cmp.test_diff_freq(design, contrast="time", covariance="pooled")

        assert diag["mode"] == "glm"
        assert not diag["masked"]
        assert diag["df_resid"] == 5
        assert diag["design_columns"] == ["Intercept", "time"]
        assert {"contrast_vector", "beta", "n_obs"} <= set(diag)
        assert np.asarray(diag["beta"]).shape == (2, 6, 4)
        assert "n_obs_A" not in diag
        assert 1.0 <= diag["effective_rank"] <= 4.0
        self._assert_diag_reproduces_pvalues(cmp, df, diag)

    def test_masked_two_group_covariance_reproduces_plugin_pvalues(self):
        rng = np.random.default_rng(22)
        spectra = np.exp(rng.normal(size=(6, 5, 4)))
        groups = np.array([0, 0, 0, 1, 1, 1])
        presence = np.ones((6, 5), dtype=bool)
        presence[3:, 0] = False
        cmp = _comparator_from_spectra(spectra, presence=presence)

        diag = cmp.estimate_null_covariance(groups, covariance="pooled")
        df = cmp.test_diff_freq(groups, covariance="pooled")

        assert diag["mode"] == "two_group"
        assert diag["masked"]
        assert not diag["eligible"][0]
        assert diag["eigenvalues"].shape == (5, 4)
        assert {"n_obs_A", "n_obs_B"} <= set(diag)
        assert 1.0 <= diag["effective_rank"] <= 4.0
        self._assert_diag_reproduces_pvalues(cmp, df, diag)

    def test_masked_glm_covariance_reproduces_plugin_pvalues(self):
        rng = np.random.default_rng(23)
        spectra = np.exp(rng.normal(size=(6, 5, 4)))
        design = pd.DataFrame({"time": np.linspace(0.0, 1.0, spectra.shape[0])})
        presence = np.ones((6, 5), dtype=bool)
        presence[1:, 0] = False
        cmp = _comparator_from_spectra(spectra, presence=presence)

        diag = cmp.estimate_null_covariance(design, contrast="time", covariance="pooled")
        df = cmp.test_diff_freq(design, contrast="time", covariance="pooled")

        assert diag["mode"] == "glm"
        assert diag["masked"]
        assert not diag["eligible"][0]
        assert diag["eigenvalues"].shape == (5, 4)
        assert {"contrast_vector", "design_columns", "beta", "n_obs"} <= set(diag)
        beta = np.asarray(diag["beta"])
        assert beta.shape == (2, 5, 4)
        assert np.isnan(beta[:, 0, :]).all()
        assert np.isfinite(beta[:, np.asarray(diag["eligible"], dtype=bool), :]).all()
        assert "n_obs_A" not in diag
        assert 1.0 <= diag["effective_rank"] <= 4.0
        self._assert_diag_reproduces_pvalues(cmp, df, diag)

    def test_default_covariance_budget_rejects_large_panel_before_allocation(self, monkeypatch):
        from sonic.comparators import _inference

        spectra = np.broadcast_to(1.0, (6, 5000, 1080))
        cmp = _comparator_from_spectra(spectra)
        monkeypatch.setattr(
            _inference,
            "_init_per_gene_covariance",
            lambda *args: pytest.fail("Attempted to allocate the oversized covariance"),
        )
        with pytest.raises(MemoryError, match="93312000000 bytes"):
            cmp.estimate_null_covariance([0, 0, 0, 1, 1, 1])

    @pytest.mark.parametrize("covariance", ["per_gene", "pooled"])
    @pytest.mark.parametrize("masked", [False, True])
    @pytest.mark.parametrize("glm", [False, True])
    def test_covariance_budget_counts_selected_genes(self, covariance, masked, glm):
        spectra = np.random.default_rng(740).lognormal(size=(8, 4, 5))
        presence = np.ones((8, 4), dtype=bool)
        if masked:
            presence[0, 2] = False
        groups = np.repeat([0, 1], 4)
        design = np.column_stack([np.ones(8), groups]) if glm else groups
        options = {"covariance": covariance, "contrast": "x1" if glm else None}
        cmp = _comparator_from_spectra(spectra, presence)
        cols = [2, 0]
        expected = _comparator_from_spectra(spectra[:, cols], presence[:, cols])
        reference = expected.estimate_null_covariance(design, **options)
        nbytes = reference["sigma_log"].nbytes + reference["weighted_cov"].nbytes

        with pytest.raises(MemoryError, match="memory_budget_bytes"):
            cmp.estimate_null_covariance(
                design, features=["g2", "g0"], memory_budget_bytes=nbytes - 1, **options
            )
        selected = cmp.estimate_null_covariance(
            design, features=["g2", "g0"], memory_budget_bytes=f"{nbytes} B", **options
        )
        for key in ("sigma_log", "weighted_cov", "beta", "eligible"):
            np.testing.assert_allclose(selected[key], reference[key])

    @pytest.mark.parametrize("glm", [False, True], ids=["two_group", "glm"])
    def test_covariance_ignores_missing_data_in_unselected_gene(self, glm):
        spectra = np.random.default_rng(742).lognormal(size=(6, 2, 4))
        presence = np.ones((6, 2), dtype=bool)
        presence[0, 0] = False
        groups = np.repeat([0, 1], 3)
        design = np.column_stack([np.ones(6), groups]) if glm else groups
        # The masked GLM would reject this six-sample fit with four residual df.
        options = {"contrast": "x1", "min_resid_df": 5} if glm else {}
        cmp = _comparator_from_spectra(spectra, presence)
        selected = cmp.estimate_null_covariance(
            design, features="g1", covariance="pooled", **options
        )
        reference = _comparator_from_spectra(spectra[:, 1:]).estimate_null_covariance(
            design, covariance="pooled", **options
        )

        assert not selected["masked"]
        np.testing.assert_allclose(selected["sigma_log"], reference["sigma_log"])
        np.testing.assert_allclose(selected["eigenvalues"], reference["eigenvalues"])

    @pytest.mark.parametrize(
        "options",
        [
            {"null": "rotation"},
            {"covariance": "per_gene"},
            {"covariance": "pooled"},
            {"statistic": "log_t_cauchy"},
        ],
    )
    def test_complete_gene_in_mixed_glm_keeps_its_fit(self, options):
        spectra = np.random.default_rng(743).lognormal(size=(6, 2, 4))
        presence = np.ones((6, 2), bool)
        presence[0, 1] = False
        spectra[~presence] = np.nan
        design = pd.DataFrame({"group": [0, 0, 0, 1, 1, 1]})
        mixed = _comparator_from_spectra(spectra, presence)
        single = _comparator_from_spectra(spectra[:, :1])
        kwargs = {"contrast": "group", "min_resid_df": 5, **options}
        actual = mixed.test_diff_freq(design, **kwargs).set_index("Feature")
        expected = single.test_diff_freq(design, **kwargs).iloc[0]
        assert np.isfinite(expected.P_value)
        np.testing.assert_allclose(
            actual.loc["g0", ["Statistic", "P_value"]].to_numpy(float),
            [expected.Statistic, expected.P_value],
        )
        assert np.isnan(actual.loc["g1", "P_value"])
        if "covariance" in options:
            state = mixed.estimate_null_covariance(design, **kwargs)
            alone = single.estimate_null_covariance(design, **kwargs)
            np.testing.assert_array_equal(state["eligible"], [True, False])
            np.testing.assert_array_equal(state["df_resid"], [4, 3])
            np.testing.assert_allclose(
                state["sigma_log"] if options["covariance"] == "pooled" else state["sigma_log"][:1],
                alone["sigma_log"],
            )

    @pytest.mark.parametrize("statistic", ["log_l2", "log_t_cauchy"])
    def test_complete_genes_in_mixed_binary_panel(self, statistic):
        spectra = np.random.default_rng(744).lognormal(size=(10, 3, 4))
        presence = np.ones((10, 3), bool)
        presence[0, 0] = False
        groups = np.repeat([0, 1], 5)
        options = (
            {"null": "permutation", "random_state": 57, "max_exact_permutations": 0, "n_perm": 37}
            if statistic == "log_l2"
            else {"min_samples_per_group": 6}
        )

        def test(values, mask=None):
            return (
                _comparator_from_spectra(values, mask)
                .test_diff_freq(groups, statistic=statistic, **options)
                .sort_values("Feature")
            )

        expected = test(spectra[:, 1:])
        actual = test(spectra, presence)
        np.testing.assert_allclose(actual.P_value.iloc[1:], expected.P_value)
        if statistic == "log_t_cauchy":
            assert np.isnan(actual.P_value.iloc[0])

    def test_covariance_feature_names(self):
        cmp = _comparator_from_spectra(np.random.default_rng(741).lognormal(size=(8, 3, 5)))
        cmp.gene_names = ["a", "a", "b"]
        groups = np.repeat([0, 1], 4)
        selected = cmp.estimate_null_covariance(groups, features="b")
        full = cmp.estimate_null_covariance(groups)
        np.testing.assert_allclose(selected["sigma_log"], full["sigma_log"][2:])
        for names in ([], ["b", "b"], ["a"], ["missing"]):
            with pytest.raises(ValueError):
                cmp.estimate_null_covariance(groups, features=names)

    def test_covariance_requires_computed_spectra(self):
        gene_names = ["a", "b"]
        adatas = _grid_samples_to_adata([np.zeros((2, 4, 4)), np.zeros((2, 4, 4))], gene_names)
        cmp = ComparatorIrregular(adatas, gene_names)

        with pytest.raises(RuntimeError, match=r"\.compute_spectra\(\)"):
            cmp.estimate_null_covariance(np.array([0, 1]))


class TestComparatorIrregularNormalizeCovariates:
    """Comparator-level covariate normalization input modes."""

    @staticmethod
    def _build_samples(n_samples=4, n_spots=200, n_genes=4, seed=0):
        """Build AnnData samples with numeric obs, categorical obs, and genes."""

        rng = np.random.default_rng(seed)
        out = []
        for _ in range(n_samples):
            X = rng.standard_normal((n_spots, n_genes))
            a = ad.AnnData(X=X)
            a.var_names = [f"g{i}" for i in range(n_genes)]
            a.obsm["spatial"] = rng.uniform(0, 50, size=(n_spots, 2))
            a.obs["cov_a"] = rng.uniform(0.0, 1.0, size=n_spots)
            a.obs["cov_b"] = rng.uniform(0.0, 1.0, size=n_spots)
            a.obs["batch"] = pd.Categorical(["A", "B"] * (n_spots // 2))
            out.append(a)
        return out

    def test_obs_keys_residualize_spectra(self):
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False).normalize_background()
        before = cmp.spectra_.copy()
        ret = cmp.normalize_covariates(["cov_a", "cov_b"])
        assert ret is cmp
        assert not np.array_equal(cmp.spectra_, before)
        assert cmp.spectra_.shape == before.shape

    def test_missing_covariate_key_raises(self):
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False)
        with pytest.raises(KeyError, match="in neither obs.columns nor"):
            cmp.normalize_covariates(["does_not_exist"])

    def test_gene_covariates_reject_only_ambiguous_names(self):
        samples = self._build_samples(n_samples=2)
        for sample in samples:
            sample.var_names = ["dup", "unique", "dup", "other"]
            sample.obs["dup"] = sample.obs["cov_a"]
            sample.obs["gene_copy"] = sample.X[:, 1]
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False)
        actual = cmp._covariate_features_from_keys(["dup", "unique"])
        expected = cmp._covariate_features_from_keys(["cov_a", "gene_copy"])
        np.testing.assert_allclose(actual, expected)
        for sample in samples:
            del sample.obs["dup"]
        with pytest.raises(ValueError, match="Ambiguous feature names.*dup"):
            cmp.normalize_covariates(["dup"])

    def test_obs_key_takes_precedence_over_var_name(self):
        samples = self._build_samples()
        for a in samples:
            a.obs["g0"] = np.linspace(0.0, 1.0, a.n_obs)
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False).normalize_background()
        before = cmp.spectra_.copy()
        cmp.normalize_covariates(["g0"])
        assert not np.array_equal(cmp.spectra_, before)

    def test_mixed_obs_and_var_name_keys_residualize_spectra(self):
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False).normalize_background()
        before = cmp.spectra_.copy()
        cmp.normalize_covariates(["cov_a", "g0"])
        assert not np.array_equal(cmp.spectra_, before)

    def test_non_numeric_obs_key_raises(self):
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False)
        with pytest.raises(ValueError, match="cannot be cast to float"):
            cmp.normalize_covariates(["batch"])

    def test_array_covariates_still_work(self):
        rng = np.random.default_rng(1)
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False).normalize_background()
        before = cmp.spectra_.copy()
        arrays = [rng.standard_normal((1, *shape)) for shape in cmp._grid_shapes]
        cmp.normalize_covariates(arrays)
        assert not np.array_equal(cmp.spectra_, before)

    def test_array_covariates_require_supported_frequency_bins(self):
        rng = np.random.default_rng(2)
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False)
        before = cmp.spectra_.copy()
        arrays = [rng.standard_normal((1, 4, 4)) for _ in samples]
        # The first sample is valid, but a later sample has insufficient support.
        arrays[0] = rng.standard_normal((1, *cmp._grid_shapes[0]))
        with pytest.raises(ValueError, match="covariate features contain non-finite"):
            cmp.normalize_covariates(arrays)
        np.testing.assert_array_equal(cmp.spectra_, before)

    def test_rejects_empty_covariate_sequence(self):
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False)
        with pytest.raises(ValueError, match="non-empty"):
            cmp.normalize_covariates([])

    def test_rejects_mixed_key_and_array_covariates(self):
        samples = self._build_samples()
        cmp = ComparatorIrregular(samples).compute_spectra(progress=False)
        with pytest.raises(TypeError, match="Mixed str and non-str"):
            cmp.normalize_covariates(["cov_a", np.zeros((1, 8, 8))])


class TestComparatorIrregularDcAccess:
    """Comparator-level access to DC means and expression testing."""

    def test_compute_spectra_populates_dc_means(self):
        rng = np.random.default_rng(0)
        samples = [rng.standard_normal((3, 8, 10)) + s for s in range(4)]
        gene_names = ["a", "b", "c"]
        cmp = ComparatorIrregular(
            _grid_samples_to_adata(samples, gene_names), gene_names
        ).compute_spectra(progress=False)
        assert cmp.dc_ is not None
        assert cmp.dc_.shape == (4, 3)
        expected = np.array([samples[i].mean(axis=(1, 2)) for i in range(4)])
        np.testing.assert_allclose(cmp.dc_, expected, rtol=1e-12)

    def test_diff_expr_requires_spectra(self):
        gene_names = ["a", "b"]
        adatas = _grid_samples_to_adata([np.zeros((2, 4, 4)), np.zeros((2, 4, 4))], gene_names)
        cmp = ComparatorIrregular(adatas, gene_names)
        with pytest.raises(RuntimeError, match=r"\.compute_spectra\(\)"):
            cmp.test_diff_expr(np.array([0, 1]))

    def test_diff_expr_supports_glm_scalar_design(self):
        rng = np.random.default_rng(4)
        x = np.linspace(0.0, 1.0, 8)
        gene_names = ["g0", "g1", "g2"]
        samples = []
        for xi in x:
            sample = 0.05 * rng.standard_normal((3, 6, 6))
            sample[0] += 2.0 * xi
            samples.append(sample)
        cmp = ComparatorIrregular(
            _grid_samples_to_adata(samples, gene_names),
            gene_names=gene_names,
        ).compute_spectra(progress=False)

        df = cmp.test_diff_expr(pd.DataFrame({"dose": x}), contrast="dose")

        assert df.iloc[0]["Feature"] == "g0"
        assert df.iloc[0]["Estimate"] > 1.0
        assert df.iloc[0]["P_value"] < 0.01

    def test_diff_expr_log_expression_applies_to_two_group_path(self):
        gene_names = ["g0", "g1"]
        groups = np.array([0, 0, 1, 1])
        dc_values = np.array(
            [
                [1.0, 2.0],
                [1.2, 1.9],
                [2.4, 2.1],
                [2.6, 2.0],
            ]
        )
        samples = [np.array([np.full((6, 6), value) for value in row]) for row in dc_values]
        cmp = ComparatorIrregular(
            _grid_samples_to_adata(samples, gene_names),
            gene_names=gene_names,
        ).compute_spectra(progress=False)

        df = cmp.test_diff_expr(groups, log_expression=True)
        expected = compare_two_groups_scalar(
            np.log(cmp.dc_ + 1e-12),
            groups,
            gene_names=gene_names,
        )

        df = df.sort_values("Feature").reset_index(drop=True)
        expected = expected.sort_values("Feature").reset_index(drop=True)
        np.testing.assert_allclose(df["Mean_diff"], expected["Mean_diff"], rtol=1e-12)
        np.testing.assert_allclose(df["P_value"], expected["P_value"], rtol=1e-12)

    def test_diff_expr_log_expression_applies_to_glm_path(self):
        gene_names = ["g0", "g1"]
        x = np.linspace(0.0, 1.0, 6)
        dc_values = np.column_stack([np.exp(1.0 + 0.8 * x), np.exp(1.5 + 0.05 * x)])
        samples = [np.array([np.full((6, 6), value) for value in row]) for row in dc_values]
        cmp = ComparatorIrregular(
            _grid_samples_to_adata(samples, gene_names),
            gene_names=gene_names,
        ).compute_spectra(progress=False)
        design = pd.DataFrame({"dose": x})

        df = cmp.test_diff_expr(design, contrast="dose", log_expression=True)
        expected = compare_glm_scalar(
            np.log(cmp.dc_ + 1e-12),
            design,
            "dose",
            gene_names=gene_names,
        )

        df = df.sort_values("Feature").reset_index(drop=True)
        expected = expected.sort_values("Feature").reset_index(drop=True)
        np.testing.assert_allclose(df["Estimate"], expected["Estimate"], rtol=1e-12)
        np.testing.assert_allclose(df["P_value"], expected["P_value"], rtol=1e-12)


class TestComparatorIrregularDcPatternSeparation:
    """Mean shifts should affect expression tests without driving pattern tests."""

    def test_mean_shift_affects_expression_not_pattern(self):
        rng = np.random.default_rng(0)
        n_per = 5
        ny = nx = 24
        n_genes = 6
        pattern = rng.standard_normal((n_genes, ny, nx))

        samples = [pattern + 0.5 * rng.standard_normal((n_genes, ny, nx)) for _ in range(2 * n_per)]
        for i in range(n_per, 2 * n_per):
            samples[i][0] += 10.0

        groups = np.array([0] * n_per + [1] * n_per)
        gene_names = [f"g{i}" for i in range(n_genes)]
        cmp = ComparatorIrregular(
            _grid_samples_to_adata(samples, gene_names),
            gene_names=gene_names,
            n_radial_bins=8,
        ).compute_spectra(progress=False)

        de = cmp.test_diff_expr(groups)
        pattern_df = cmp.test_diff_freq(
            groups,
            null="plugin",
        )

        de_g0 = de.set_index("Feature").loc["g0"]
        pat_g0 = pattern_df.set_index("Feature").loc["g0"]
        assert de.Feature.iloc[0] == "g0"
        assert de_g0.P_value < 0.05
        assert pat_g0.P_value > 0.05


class TestComparatorIrregularNormalizeShape:
    """Comparator wrapper behavior for ``normalize_shape=True``."""

    def test_diff_freq_normalize_shape_matches_helper_and_preserves_spectra(self):
        rng = np.random.default_rng(0)
        samples = [rng.standard_normal((4, 12, 14)) for _ in range(6)]
        groups = np.array([0, 0, 0, 1, 1, 1])
        gene_names = ["g0", "g1", "g2", "g3"]
        cmp = (
            ComparatorIrregular(
                _grid_samples_to_adata(samples, gene_names), gene_names, n_radial_bins=8
            )
            .compute_spectra(progress=False)
            .normalize_background()
        )
        before = cmp.spectra_.copy()
        df_kw = cmp.test_diff_freq(groups, statistic="log_l2", null="plugin", normalize_shape=True)
        # The lower-level helper is the oracle for wrapper dispatch correctness.
        df_manual = compare_two_groups(
            cmp.spectra_,
            groups,
            gene_names=cmp.gene_names,
            statistic="log_l2",
            null="plugin",
            normalize_shape=True,
        )
        df_kw = df_kw.sort_values("Feature").reset_index(drop=True)
        df_manual = df_manual.sort_values("Feature").reset_index(drop=True)
        np.testing.assert_allclose(
            df_kw["P_value"].to_numpy(),
            df_manual["P_value"].to_numpy(),
            rtol=1e-12,
            atol=1e-15,
        )
        np.testing.assert_array_equal(cmp.spectra_, before)


class TestComparatorIrregularIncompleteData:
    """Presence masks should route comparator tests through masked statistics."""

    def test_presence_threshold_uses_masked_comparison(self):
        rng = np.random.default_rng(0)
        ny = nx = 12
        gene_names = ["g0", "g1", "g2"]
        samples = []
        coords = (
            np.stack(
                np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij"),
                axis=-1,
            )
            .reshape(-1, 2)
            .astype(float)
        )
        for _ in range(6):
            X = rng.uniform(0.1, 1.0, size=(ny * nx, 3))
            a = ad.AnnData(X=X)
            a.var_names = gene_names
            a.obsm["spatial"] = coords
            samples.append(a)
        for i in (0, 1):
            samples[i].X[:, 0] = 0.0
        groups = np.array([0, 0, 0, 1, 1, 1])
        cmp = ComparatorIrregular(
            samples,
            gene_names,
            presence_threshold=0.5,
        ).compute_spectra(progress=False)
        assert cmp.presence_.shape == (6, 3)
        assert not cmp.presence_[0, 0]
        assert not cmp.presence_[1, 0]
        assert cmp.presence_[2, 0]
        df = cmp.test_diff_freq(groups, statistic="log_l2", n_perm=20, random_state=0)
        assert {"n_obs_A", "n_obs_B"}.issubset(df.columns)

    def test_presence_threshold_uses_masked_glm_comparison(self):
        rng = np.random.default_rng(1)
        ny = nx = 12
        gene_names = ["g0", "g1", "g2"]
        coords = (
            np.stack(np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij"), axis=-1)
            .reshape(-1, 2)
            .astype(float)
        )
        samples = []
        for _ in range(6):
            X = rng.uniform(0.1, 1.0, size=(ny * nx, 3))
            a = ad.AnnData(X=X)
            a.var_names = gene_names
            a.obsm["spatial"] = coords
            samples.append(a)
        for i in (0, 1):
            samples[i].X[:, 0] = 0.0

        design = pd.DataFrame({"time": np.linspace(0.0, 1.0, 6)})
        cmp = ComparatorIrregular(
            samples,
            gene_names,
            presence_threshold=0.5,
        ).compute_spectra(progress=False)

        df = cmp.test_diff_freq(design, contrast="time", statistic="log_l2")
        expected = compare_glm_masked(
            cmp.spectra_,
            design,
            "time",
            cmp.presence_,
            gene_names=cmp.gene_names,
        )

        assert {"n_obs", "df_resid"}.issubset(df.columns)
        pd.testing.assert_frame_equal(
            df.sort_values("Feature").reset_index(drop=True),
            expected.sort_values("Feature").reset_index(drop=True),
        )


class TestComparatorIrregularApiUnification:
    """Rename guards for retired Comparator method names."""

    def test_retired_method_names_are_absent(self):
        gene_names = ["a", "b"]
        adatas = _grid_samples_to_adata([np.zeros((2, 4, 4)), np.zeros((2, 4, 4))], gene_names)
        cmp = ComparatorIrregular(adatas, gene_names)
        for old in ("test_pattern", "test_expression", "test", "normalize_shape"):
            assert not hasattr(cmp, old), f"Comparator.{old} should have been retired in the rename"


class TestComparatorCrossConsistency:
    """ComparatorGrid and ComparatorIrregular should agree on planted signal ranking."""

    def _paired_samples(self, ny: int = 16, nx: int = 16, n_per_group: int = 3, seed: int = 0):
        """Build matched grid and AnnData inputs for cross-comparator checks."""

        rng = np.random.default_rng(seed)
        grids = []
        groups = []
        y_col = np.arange(ny)[:, None]
        x_row = np.arange(nx)[None, :]
        stripes_y = np.broadcast_to(np.sin(2 * np.pi * y_col / ny), (ny, nx))
        stripes_x = np.broadcast_to(np.cos(2 * np.pi * x_row / nx), (ny, nx))
        stripes_hi = np.broadcast_to(np.sin(2 * np.pi * y_col / (ny / 2)), (ny, nx))
        for gi in range(2 * n_per_group):
            group = 0 if gi < n_per_group else 1
            g0 = stripes_y if group == 0 else stripes_hi
            g1 = rng.standard_normal((ny, nx))
            g2 = stripes_x
            grids.append(np.stack([g0, g1, g2], axis=0))
            groups.append(group)
        return grids, np.array(groups)

    def test_grid_and_irregular_rank_planted_gene_consistently(self):
        from scipy.stats import spearmanr

        grids, groups = self._paired_samples()
        gene_names = [f"g{i}" for i in range(grids[0].shape[0])]

        adatas = _grid_samples_to_adata(grids, gene_names)
        cmp_n = ComparatorIrregular(adatas, gene_names)
        cmp_n.compute_spectra(progress=False)
        df_n = cmp_n.test_diff_freq(groups, n_perm=200, random_state=0)

        try:
            samples_sd = []
            for grid_arr in grids:
                sample = _make_bin_sdata(
                    ny=grid_arr.shape[1],
                    nx=grid_arr.shape[2],
                    gene_values={g: grid_arr[i] for i, g in enumerate(gene_names)},
                )
                samples_sd.append(sample)
            cmp_g = ComparatorGrid(
                samples_sd,
                bins="bins",
                table_name="table",
                col_key="col_idx",
                row_key="row_idx",
                n_radial_bins=6,
                fft_chunk_size=2,
            )
        except Exception as exc:  # pragma: no cover — depends on spatialdata version
            pytest.skip(f"ComparatorGrid fixture unavailable: {type(exc).__name__}")
        cmp_g.compute_spectra(progress=False)
        df_g = cmp_g.test_diff_freq(groups, n_perm=200, random_state=0)

        # Normalize: both frames are indexed by/contain Feature.
        def _by_feature(df):
            return df.set_index("Feature") if "Feature" in df.columns else df

        df_n = _by_feature(df_n)
        df_g = _by_feature(df_g)

        # ``g0`` (the planted group difference) must be significant on both.
        assert df_n.loc["g0", "P_value"] < 0.2, f"NUFFT P(g0) = {df_n.loc['g0', 'P_value']:.3f}"
        assert df_g.loc["g0", "P_value"] < 0.2, f"FFT P(g0)  = {df_g.loc['g0', 'P_value']:.3f}"

        # Spearman rank-correlation on the 3-gene p-value vector.
        common = sorted(set(df_n.index) & set(df_g.index))
        p_n = df_n.loc[common, "P_value"].to_numpy()
        p_g = df_g.loc[common, "P_value"].to_numpy()
        rho, _ = spearmanr(p_n, p_g)
        assert rho >= 0.5, f"Spearman(P_nufft, P_fft) = {rho:.2f}"


@pytest.mark.parametrize("indices", [[2, 0], np.array([False, True, True])])
def test_irregular_subset_keeps_coordinate_and_scale_alignment(indices):
    rng = np.random.default_rng(2)
    scales = [0.5, 1.0, 2.0]
    samples = []
    for n, scale in zip([12, 16, 20], scales, strict=True):
        sample = ad.AnnData(rng.uniform(1, 5, (n, 2)))
        sample.obsm["spatial"] = rng.uniform(0, 3, (n, 2)) / scale
        sample.obs["covariate"] = rng.normal(size=n)
        samples.append(sample)
    kwargs = {"grid_shape": (8, 8), "spacing": (0.5, 0.5), "freq_edges": np.linspace(0, 1, 4)}
    comparator = ComparatorIrregular(samples, unit_scales=scales, **kwargs).compute_spectra(
        n_jobs=1, progress=False
    )
    before = comparator.spectra_.copy()
    sub = comparator.subset(indices)
    selected = np.arange(3)[indices]
    reference = ComparatorIrregular(
        [samples[i] for i in selected], unit_scales=[scales[i] for i in selected], **kwargs
    ).compute_spectra(n_jobs=1, progress=False)
    np.testing.assert_allclose(sub.spectra_, reference.spectra_)
    sub.compute_spectra(n_jobs=1, progress=False)
    np.testing.assert_allclose(sub.spectra_, reference.spectra_)
    sub.normalize_covariates(["covariate"])
    reference.normalize_covariates(["covariate"])
    np.testing.assert_allclose(sub.spectra_, reference.spectra_)
    np.testing.assert_array_equal(comparator.spectra_, before)


@pytest.mark.parametrize("fitted", [False, True])
def test_grid_subset_keeps_spacing_override_when_recomputed(monkeypatch, fitted):
    rng = np.random.default_rng(3)
    samples = _install_grid_rasters(
        monkeypatch, [rng.normal(size=(2, 8, 8)) for _ in range(3)], ["x", "y"]
    )
    spacing = [(1.0, 1.0), (0.8, 1.0), (1.0, 0.8)]
    kwargs = {
        "bins": "bins",
        "table_name": "table",
        "col_key": "col",
        "row_key": "row",
        "freq_edges": np.linspace(0, 0.5, 4),
    }
    comparator = ComparatorGrid(samples, spacing=spacing, **kwargs)
    if fitted:
        comparator.compute_spectra(n_jobs=1, progress=False)
    sub = comparator.subset([2, 0]).compute_spectra(n_jobs=1, progress=False)
    reference = ComparatorGrid(
        [samples[2], samples[0]], spacing=[spacing[2], spacing[0]], **kwargs
    ).compute_spectra(n_jobs=1, progress=False)
    assert sub._spacings == reference._spacings
    np.testing.assert_allclose(sub.spectra_, reference.spectra_)
    assert comparator._spacing_override == spacing


@pytest.mark.parametrize("backend", ["fft", "nufft"])
def test_comparator_rebudgets_for_actual_sample_jobs(monkeypatch, backend):
    monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 8)
    rng = np.random.default_rng(87)
    if backend == "fft":
        samples = _install_grid_rasters(
            monkeypatch,
            [rng.normal(size=(8, 8, 8)) for _ in range(2)],
            [f"g{i}" for i in range(8)],
        )
        comparator = ComparatorGrid(
            samples,
            bins="bins",
            table_name="table",
            col_key="col",
            row_key="row",
            n_radial_bins=3,
        )
        budget = 64 * 64 * 4
    else:
        samples = []
        for _ in range(2):
            sample = ad.AnnData(rng.uniform(size=(20, 8)))
            sample.obsm["spatial"] = rng.uniform(0, 8, (20, 2))
            samples.append(sample)
        comparator = ComparatorIrregular(
            samples, grid_shape=(8, 8), spacing=(1.0, 1.0), n_radial_bins=3
        )
        budget = 64 * (64 + 20) * 4
    chunk_attr = f"_{backend}_chunk_size"
    comparator.compute_spectra(
        n_jobs=2, progress=False, memory_budget_bytes=f"{budget // 1024} KiB"
    )
    parallel = comparator.spectra_.copy()
    assert getattr(comparator, chunk_attr) == 2
    assert comparator._workers == 4
    comparator.compute_spectra(n_jobs=2, progress=True, memory_budget_bytes=budget)
    assert getattr(comparator, chunk_attr) == 4
    assert comparator._workers == 4
    np.testing.assert_allclose(comparator.spectra_, parallel, rtol=1e-10)
    comparator.compute_spectra(n_jobs=2, progress=False, memory_budget_bytes=2 * budget)
    assert getattr(comparator, chunk_attr) == 4
    np.testing.assert_allclose(comparator.spectra_, parallel, rtol=1e-10)
    comparator.compute_spectra(n_jobs=2, progress=False)
    assert comparator._auto_chunk_budget_bytes == 2 * 1024**3
    assert getattr(comparator, chunk_attr) == 32

    # Only one sample job fits; spare CPUs become transform threads.
    comparator.compute_spectra(n_jobs=-1, progress=False, memory_budget_bytes=budget // 4)
    assert getattr(comparator, chunk_attr) == 1
    assert comparator._workers == 4
    np.testing.assert_allclose(comparator.spectra_, parallel, rtol=1e-10)
    with pytest.raises(ValueError, match="cannot fit one feature"):
        comparator.compute_spectra(n_jobs=2, progress=False, memory_budget_bytes=budget // 4)


def test_background_normalization_ignores_absent_genes():
    from sonic.comparators.normalization import normalize_background

    spectra = np.random.default_rng(3).lognormal(size=(3, 4, 5))
    presence = np.array([[True, True, False, False], [True] * 4, [False] * 4])
    spectra[~presence] = 0.0
    comparator = _comparator_from_spectra(spectra.copy(), presence)
    original = comparator.spectra_.copy()
    result = comparator.normalize_background()
    assert result is comparator
    for i in (0, 1):
        np.testing.assert_allclose(
            result.spectra_[i, presence[i]], normalize_background(original[i, presence[i]])
        )
    np.testing.assert_array_equal(result.spectra_[~presence], original[~presence])
    np.testing.assert_array_equal(result.presence_, presence)
    np.testing.assert_array_equal(spectra, original)


@pytest.mark.parametrize("backend", ["grid", "nufft"])
def test_2d_alignment_respects_physical_spacing(backend, monkeypatch):
    shape = (64, 64)
    spacings = [(1.0, 1.0), (2.0, 1.0)]
    yy, xx = np.indices(shape)
    rasters = [np.cos(2 * np.pi * (yy * dy + xx * dx) / 16)[None] for dy, dx in spacings]
    names = ["same_pattern"]
    frequency = np.sqrt(2) / 16
    kwargs = {
        "feature_mode": "2d",
        "spacing": spacings,
        "workers": 1,
        "freq_edges": np.array([frequency - 0.01, frequency + 0.01]),
        "n_theta_bins": 180,
    }
    if backend == "grid":
        samples = _install_grid_rasters(monkeypatch, rasters, names)
        comparator = ComparatorGrid(
            samples,
            gene_names=names,
            bins="bins",
            table_name="table",
            col_key="col",
            row_key="row",
            **kwargs,
        )
    else:
        samples = _grid_samples_to_adata(rasters, names, spacings)
        comparator = ComparatorIrregular(samples, grid_shape=shape, **kwargs)
    comparator.compute_spectra(n_jobs=1, progress=False)
    np.testing.assert_allclose(comparator.rotation_angles_, 0.0, atol=1.0)
    features = comparator.spectra_[:, 0]
    cosine = features[0] @ features[1] / np.linalg.norm(features[0]) / np.linalg.norm(features[1])
    assert cosine > 0.94
    np.testing.assert_array_equal(np.argmax(features, axis=1), 45)


@pytest.mark.parametrize("landmarks", [None, ["g0"]])
def test_nufft_2d_genes_and_covariates_use_evaluated_frequency_border(landmarks):
    rng = np.random.default_rng(37)
    coords = rng.uniform(0, 8, (41, 2))
    values = rng.lognormal(size=(41, 2))
    sample = ad.AnnData(values)
    sample.var_names = ["g0", "g1"]
    sample.obsm["spatial"] = coords
    sample.obs["cov"] = values[:, 0]
    edges = np.linspace(0, 0.5, 4)
    cmp = ComparatorIrregular(
        [sample],
        feature_mode="2d",
        grid_shape=(8, 8),
        spacing=(1.0, 1.0),
        freq_edges=edges,
        n_theta_bins=36,
        nufft_chunk_size=1,
        eps=1e-12,
        workers=1,
    ).compute_spectra(landmark_genes=landmarks, progress=False)
    modes = np.arange(-5, 5) / 8
    fy, fx = np.meshgrid(modes, modes, indexing="ij")
    transform = np.exp(-2j * np.pi * (fy[..., None] * coords[:, 0] + fx[..., None] * coords[:, 1]))
    exact = abs(transform @ (values - values.mean(axis=0))) ** 2 / len(coords) ** 2
    from tests.test_features import _polar_area_reference

    expected = np.stack(
        [
            _polar_area_reference(
                np.fft.ifftshift(exact[..., i]),
                (8, 8),
                (1.0, 1.0),
                edges,
                36,
                float(cmp.rotation_angles_[0]),
                padded=True,
            )
            for i in range(2)
        ]
    )
    np.testing.assert_allclose(cmp.spectra_[0], expected, rtol=1e-9, atol=1e-12)
    covariates = cmp._covariate_features_from_keys(["cov"])
    np.testing.assert_allclose(covariates[0][0], expected[0], rtol=1e-9, atol=1e-12)


def test_covariate_normalization_failure_preserves_all_samples(monkeypatch):
    rng = np.random.default_rng(24)
    samples = TestComparatorIrregularNormalizeCovariates._build_samples(n_samples=2)
    cmp = ComparatorIrregular(samples)
    cmp.spectra_ = rng.lognormal(size=(2, 4, 8)).astype(np.float32)
    original = cmp.spectra_.copy()
    covariates = [np.ones((10, 8)), rng.lognormal(size=(10, 8))]
    monkeypatch.setattr(cmp, "_covariate_features_from_keys", lambda keys: covariates)
    with pytest.raises(ValueError, match="no residual dimensions"):
        cmp.normalize_covariates(["cov_a"])
    np.testing.assert_array_equal(cmp.spectra_, original)
    assert cmp.spectra_.dtype == np.float32


def test_tight_nufft_tolerance_checks_native_workspace_before_transform(monkeypatch):
    monkeypatch.setattr("os.cpu_count", lambda: 2)
    rng = np.random.default_rng(27)
    shape = (512, 1024)
    sample = ad.AnnData(rng.normal(size=(4096, 1)))
    sample.obsm["spatial"] = rng.uniform((0, 0), shape, size=(4096, 2))
    options = {"grid_shape": shape, "spacing": (1.0, 1.0), "workers": 1, "n_radial_bins": 4}
    ordinary = ComparatorIrregular([sample], **options)
    precise = ComparatorIrregular([sample, sample], eps=1e-12, **options)
    old_budget = 64 * (np.prod(shape) + sample.n_obs)
    ordinary.compute_spectra(memory_budget_bytes=int(old_budget), progress=False)
    with monkeypatch.context() as m:

        def unexpected(*args, **kwargs):
            pytest.fail("started NUFFT before checking the budget")

        m.setattr("sonic.kernels.nufft.power_spectrum_2d_nufft", unexpected)
        with pytest.raises(ValueError, match="cannot fit one feature"):
            precise.compute_spectra(memory_budget_bytes=int(old_budget), progress=False)
        with pytest.raises(ValueError, match="cannot fit one feature"):
            precise.compute_spectra(memory_budget_bytes="73 MiB", n_jobs=2, progress=False)
    precise.compute_spectra(memory_budget_bytes="73 MiB", n_jobs=-1, progress=False)
    for spectrum in precise.spectra_:
        np.testing.assert_allclose(spectrum, ordinary.spectra_[0], rtol=2e-5)


@pytest.mark.parametrize("backend", ["fft", "nufft"])
def test_2d_schedule_uses_transform_workspace(backend, monkeypatch):
    import os

    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    names = ["a", "b", "c"]
    shape = (12, 14)
    values = [np.random.default_rng(i + 60).normal(size=(3, *shape)) for i in range(2)]
    edges = np.linspace(0, 0.5, 5)
    options = {
        "feature_mode": "2d",
        "spacing": (1, 1),
        "freq_edges": edges,
        "n_theta_bins": 4,
        "workers": 1,
    }
    if backend == "fft":
        comparator = ComparatorGrid(
            _install_grid_rasters(monkeypatch, values, names),
            bins="bins",
            table_name="table",
            col_key="col",
            row_key="row",
            **options,
        )
        per_feature = 64 * np.prod(shape)
    else:
        comparator = ComparatorIrregular(
            _grid_samples_to_adata(values, names), grid_shape=shape, **options
        )
        per_feature = 64 * (np.prod(np.asarray(shape) + 2) + np.prod(shape))
    from sonic.comparators.binning import _polar_reducer_workspace_bytes

    stored, peak = _polar_reducer_workspace_bytes(shape, edges=edges, spacing=(1, 1), n_theta=4)
    minimum = max(peak, stored + per_feature)
    per_job = max(peak, stored + 2 * per_feature)
    budget = int(2 * per_job)
    # This transform-only budget fits the second pass once the alignment is available.
    with pytest.raises(ValueError, match="cannot fit one feature"):
        comparator.compute_spectra(n_jobs=2, progress=False, memory_budget_bytes=budget)
    comparator.compute_spectra(n_jobs=1, progress=False)
    comparator.compute_spectra(n_jobs=2, progress=False, memory_budget_bytes=budget)
    parallel = comparator.spectra_.copy()
    assert getattr(comparator, f"_{backend}_chunk_size") == (per_job - stored) // per_feature
    comparator.compute_spectra(n_jobs=1, progress=False, memory_budget_bytes=budget)
    np.testing.assert_allclose(comparator.spectra_, parallel, atol=1e-10)
    assert getattr(comparator, f"_{backend}_chunk_size") > 2
    comparator.compute_spectra(n_jobs=-1, progress=False, memory_budget_bytes=int(minimum))
    np.testing.assert_allclose(comparator.spectra_, parallel, atol=1e-10)
    assert getattr(comparator, f"_{backend}_chunk_size") == (minimum - stored) // per_feature
    with pytest.raises(ValueError, match="cannot fit one feature"):
        comparator.compute_spectra(
            n_jobs=2, progress=False, memory_budget_bytes=int(2 * minimum - 1)
        )


@pytest.mark.parametrize("glm", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("shape_only", [False, True])
def test_per_gene_covariance_public_dispatch_and_diagnostics(glm, masked, shape_only):
    rng = np.random.default_rng(77)
    spectra = rng.lognormal(size=(8, 5, 11))
    presence = np.ones((8, 5), bool)
    if masked:
        presence[0, :2] = False
        presence[1:, -1] = False
        spectra[~presence] = np.nan
    cmp = _comparator_from_spectra(spectra, presence=presence)
    original = cmp.spectra_.copy()
    design = pd.DataFrame({"time": np.linspace(0, 1, 8)}) if glm else np.repeat([0, 1], 4)
    kwargs = {
        "normalize_shape": shape_only,
        "freq_weights": np.arange(1, 12),
    }
    if glm:
        kwargs["contrast"] = "time"
    diag = cmp.estimate_null_covariance(design, **kwargs)
    result = cmp.test_diff_freq(design, null="plugin", **kwargs)
    TestComparatorNullCovariance._assert_diag_reproduces_pvalues(cmp, result, diag)
    assert result.attrs["covariance"] == diag["covariance"] == "per_gene"
    assert diag["sigma_log"].shape == diag["weighted_cov"].shape == (5, 11, 11)
    assert diag["eigenvalues"].shape == (5, 11)
    assert diag["effective_rank"].shape == diag["roundoff"].shape == (5,)
    if masked:
        assert np.isnan(diag["sigma_log"][-1]).all()
        assert not diag["eligible"][-1]
    np.testing.assert_array_equal(cmp.spectra_, original)
    with pytest.raises(ValueError, match="covariance must be"):
        cmp.estimate_null_covariance(design, **(kwargs | {"covariance": "typo"}))


@pytest.mark.parametrize("statistic", ["log_l2", "log_t_cauchy"])
@pytest.mark.parametrize(
    "glm,masked,shape_only",
    [(False, False, False), (False, True, True), (True, False, True), (True, True, False)],
)
def test_diff_freq_dispatch_matches_standalone(statistic, glm, masked, shape_only):
    from sonic.comparators import multisample as ms

    spectra = np.random.default_rng(19).lognormal(size=(12, 4, 5))
    groups = np.repeat([0, 1], 6)
    presence = np.ones((12, 4), bool)
    if masked:
        presence[0, :2] = False
        spectra[~presence] = np.nan
    comparator = _comparator_from_spectra(spectra, presence=presence)
    design = pd.DataFrame({"age": np.arange(12.0), "batch": np.tile([0, 1], 6)}) if glm else groups
    options = {
        "statistic": statistic,
        "normalize_shape": shape_only,
        "freq_weights": np.arange(1, 6),
    }
    if statistic == "log_l2":
        options["integration_tol"] = 5e-11

    actual = comparator.test_diff_freq(design, **options, **({"contrast": "age"} if glm else {}))
    if glm:
        method = ms.compare_glm_masked if masked else ms.compare_glm
        args = [spectra, design, "age"]
    else:
        method = ms.compare_two_groups_masked if masked else ms.compare_two_groups
        args = [spectra, groups]
    if masked:
        args.append(presence)
    expected = method(*args, gene_names=comparator.gene_names, **options)
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs == expected.attrs
    if statistic == "log_l2":
        assert actual.attrs["method"] == "davies"
        assert actual.attrs["integration_tol"] == 5e-11
        assert (actual.P_value_error.dropna() <= 5e-11).all()
        assert actual.P_value_error.isna().equals(actual.P_value_method.eq("saddlepoint"))
        assert "n_rotations" not in actual.attrs
