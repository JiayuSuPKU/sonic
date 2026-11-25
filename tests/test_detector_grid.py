"""
Unit tests for DetectorGrid class.
Uses lightweight mocks for SpatialData and rasterization to avoid heavy dependencies.
"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from sonic.detectors.grid import DetectorGrid
from sonic.statistics import spatial_r_test


class MockCoord:
    def __init__(self, values):
        self.values = values


class MockDataArray:
    """Minimal xarray-like container for tests."""

    def __init__(self, data, features):
        self.data = np.asarray(data)
        self._features = np.asarray(features)
        self.coords = {"c": MockCoord(self._features)}
        self.shape = self.data.shape

    def sel(self, c):
        # Select along feature axis (axis 0)
        idx = [np.where(self._features == f)[0][0] for f in c]
        return MockDataArray(self.data[idx], self._features[idx])

    @property
    def values(self):
        return self.data


class MockVarNames:
    """Mimics AnnData's var_names interface."""

    def __init__(self, names):
        self._names = list(names)

    def to_list(self):
        return self._names


class MockTable:
    """Minimal table with AnnData-like X and feature subset support."""

    def __init__(self, X, features):
        self.X = np.asarray(X)
        self.features = list(features)
        self.var_names = MockVarNames(features)

    def __getitem__(self, keys):
        # Handle 2D indexing: table[:, features] or table[features]
        if isinstance(keys, tuple):
            # 2D indexing: keys = (row_slice, feature_names)
            row_slice, feature_keys = keys
            idx = [self.features.index(k) for k in feature_keys]
            return MockTable(self.X[row_slice, :][:, idx], feature_keys)
        else:
            # 1D indexing: keys = feature_names
            idx = [self.features.index(k) for k in keys]
            return MockTable(self.X[:, idx], keys)


class MockSpatialData:
    """Container that mimics SpatialData for the detector."""

    def __init__(self, table_name, table):
        self.tables = {table_name: table}
        self._store = {}

    def __getitem__(self, key):
        return self._store[key]

    def __setitem__(self, key, value):
        self._store[key] = value


def _patch_rasterize(mock_da):
    """Patch rasterize_table (used internally by DetectorGrid) to return `mock_da`."""
    return patch("sonic.detectors.grid.rasterize_table", return_value=mock_da, create=True)


class TestDetectorGrid(unittest.TestCase):
    def setUp(self):
        # Create small synthetic raster data: features x ny x nx
        self.features = np.array(["f1", "f2", "f3"])
        self.ny, self.nx = 2, 2
        self.raster_data = np.array(
            [
                [[1.0, 2.0], [3.0, 4.0]],  # f1
                [[0.0, 1.0], [0.0, 1.0]],  # f2
                [[2.0, 0.0], [0.0, 1.0]],  # f3
            ]
        )
        self.mock_da = MockDataArray(self.raster_data, self.features)

        # Table counts for min_count filtering (cells x features)
        self.table_X = np.array(
            [
                [10, 0, 10],
                [5, 1, 5],
                [0, 0, 0],
                [3, 0, 2],
            ]
        )
        self.table = MockTable(self.table_X, list(self.features))
        self.sdata = MockSpatialData("cells", self.table)

    def _setup(self, detector, **kwargs):
        """Helper to run setup_data with defaults for our mock sdata."""
        params = {"bins": "bins", "table_name": "cells", "col_key": "col", "row_key": "row"}
        params.update(kwargs)
        return detector.setup_data(self.sdata, **params)

    def test_compute_qstat_returns_dataframe(self):
        """DetectorGrid.compute_qstat produces a DataFrame with expected columns."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0)
            self._setup(detector)
            df = detector.compute_qstat(features=None, n_jobs=1, return_pval=True, chunk_size=2)
        # Expect all features retained
        self.assertEqual(set(df.index), set(self.features))
        # Required columns
        self.assertTrue({"Q", "P_value", "Z_score"}.issubset(df.columns))
        # Adjusted p-value column added when return_pval=True
        self.assertIn("P_adj", df.columns)

    def test_min_count_filtering(self):
        """Features below min_count are filtered out."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0)
            self._setup(detector, min_count=5)
            df = detector.compute_qstat(features=None, n_jobs=1, return_pval=False, chunk_size=2)
        # f2 should be removed due to low count
        self.assertNotIn("f2", df.index)
        self.assertIn("f1", df.index)
        self.assertIn("f3", df.index)

    def test_q_batches_share_calibration_and_report_its_corrected_variance(self):
        from sonic import statistics
        from sonic.detectors import grid

        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="car", rho=0.1)
            self._setup(detector)
        for return_pval in (True, False):
            with patch.object(
                grid, "compute_null_params", wraps=statistics.compute_null_params
            ) as prepare:
                result = detector.compute_qstat(
                    n_jobs=1, chunk_size=1, return_pval=return_pval, show_progress=False
                )
                prepare.assert_called_once_with(detector.kernel_)
            params = statistics.compute_null_params(detector.kernel_)
            values = np.moveaxis(self.raster_data, 0, -1)
            q, p = statistics.spatial_q_test(values, detector.kernel_, null_params=params)
            result = result.loc[self.features]
            np.testing.assert_allclose(result["Q"], q)
            np.testing.assert_allclose(
                result["Z_score"], (q - params["mean_Q"]) / np.sqrt(params["var_Q"])
            )
            if return_pval:
                np.testing.assert_allclose(result["P_value"], p)

    def test_kernel_reuse_same_shape(self):
        """Kernel is kept across successive compute_qstat calls once setup is done."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0)
            self._setup(detector)
            df1 = detector.compute_qstat(n_jobs=1, return_pval=False)
            kernel_ref = detector.kernel_
            df2 = detector.compute_qstat(n_jobs=1, return_pval=False)
            self.assertIs(detector.kernel_, kernel_ref)
            self.assertEqual(set(df1.index), set(df2.index))

    def test_docstring_example_init_and_workflow(self):
        """Test docstring example: detector initialization and lazy kernel."""
        detector = DetectorGrid(kernel_method="car", rho=0.8)
        self.assertEqual(detector.kernel_method_, "car")
        self.assertEqual(detector.kernel_params_["rho"], 0.8)
        self.assertIsNone(detector.kernel_)  # Lazy — only built in setup_data

    def test_docstring_example_compute_qstat_workflow(self):
        """Test docstring example: full compute_qstat workflow."""
        features = np.array(["f1", "f2", "f3"])
        ny, nx = 4, 4
        raster_data = np.random.randn(len(features), ny, nx)
        mock_da = MockDataArray(raster_data, features)

        with patch("sonic._rasterize.rasterize_table", return_value=mock_da):
            detector = DetectorGrid(kernel_method="car", rho=0.8)
            detector.setup_data(
                self.sdata,
                bins="grid",
                table_name="cells",
                col_key="col_idx",
                row_key="row_idx",
            )
            q_results = detector.compute_qstat(
                features=list(features), n_jobs=1, return_pval=True, chunk_size=10
            )

            self.assertIsInstance(q_results, pd.DataFrame)
            self.assertEqual(set(q_results.index), set(features))
            required_cols = {"Q", "Z_score", "P_value", "P_adj"}
            self.assertTrue(required_cols.issubset(q_results.columns))
            # Q values should be sorted descending
            q_vals = q_results["Q"].values
            self.assertTrue(np.all(q_vals[:-1] >= q_vals[1:]))

    def test_docstring_example_compute_rstat_symmetric(self):
        """Test docstring example: compute_rstat in symmetric (pairwise) mode."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="car", rho=0.8, workers=4)
            detector.setup_data(
                self.sdata,
                bins="grid_bins",
                table_name="cells",
                col_key="col_idx",
                row_key="row_idx",
            )
            r_results = detector.compute_rstat(
                features_x=None, features_y=None, return_pval=True, chunk_size=10
            )
            self.assertEqual(detector.kernel_params_["workers"], 4)

            self.assertIsInstance(r_results, pd.DataFrame)
            required_cols = {"Feature_1", "Feature_2", "R", "Z_score", "P_value", "P_adj"}
            self.assertTrue(required_cols.issubset(r_results.columns))

            # For 3 features symmetric: C(3,2) + 3 diagonals = 6 pairs
            self.assertEqual(len(r_results), 6)

            r_vals = np.abs(r_results["R"].values)
            self.assertTrue(np.all(r_vals[:-1] >= r_vals[1:]))

    def test_docstring_example_compute_rstat_bipartite(self):
        """Test docstring example: compute_rstat in bipartite (X vs Y) mode."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=2.0, workers=4)
            detector.setup_data(
                self.sdata,
                bins="grid_bins",
                table_name="cells",
                col_key="col_idx",
                row_key="row_idx",
            )
            features_x = ["f1", "f2"]
            features_y = ["f3"]

            r_results = detector.compute_rstat(
                features_x=features_x,
                features_y=features_y,
                return_pval=True,
                chunk_size=10,
            )
            self.assertEqual(detector.kernel_params_["workers"], 4)

            self.assertIsInstance(r_results, pd.DataFrame)
            required_cols = {"Feature_1", "Feature_2", "R", "Z_score", "P_value", "P_adj"}
            self.assertTrue(required_cols.issubset(r_results.columns))

            # Bipartite: 2 x 1 = 2 pairs
            self.assertEqual(len(r_results), 2)

            self.assertTrue(all(f1 in features_x for f1 in r_results["Feature_1"]))
            self.assertTrue(all(f2 in features_y for f2 in r_results["Feature_2"]))

    def test_compute_qstat_no_pval(self):
        """compute_qstat returns only Q and Z_score when return_pval=False."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0)
            self._setup(detector)
            df = detector.compute_qstat(features=None, n_jobs=1, return_pval=False, chunk_size=2)
            self.assertIn("Q", df.columns)
            self.assertIn("Z_score", df.columns)
            self.assertNotIn("P_value", df.columns)
            self.assertNotIn("P_adj", df.columns)

    def test_compute_rstat_symmetric_upper_triangle(self):
        """compute_rstat symmetric mode returns only upper triangular pairs."""
        features = np.array(["f1", "f2", "f3", "f4"])
        ny, nx = 3, 3
        raster_data = np.random.randn(len(features), ny, nx)
        mock_da = MockDataArray(raster_data, features)

        table_X = np.random.randint(0, 100, size=(ny * nx, len(features)))
        table = MockTable(table_X, list(features))
        sdata = MockSpatialData("cells", table)

        with patch("sonic._rasterize.rasterize_table", return_value=mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0, workers=1)
            detector.setup_data(
                sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
            )
            r_results = detector.compute_rstat(
                features_x=None, features_y=None, return_pval=True, chunk_size=10
            )

            # For 4 features symmetric: C(4,2) + 4 diagonals = 10 pairs
            self.assertEqual(len(r_results), 10)

            for _, row in r_results.iterrows():
                # Lexicographic ordering ensures upper triangle
                self.assertTrue(row["Feature_1"] <= row["Feature_2"])

    def test_parallel_qstat_single_job(self):
        """compute_qstat with n_jobs=1 produces consistent results."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0)
            self._setup(detector)
            df = detector.compute_qstat(features=None, n_jobs=1, return_pval=True, chunk_size=2)
            self.assertEqual(len(df), len(self.features))
            self.assertTrue(all(np.isfinite(df["Q"])))
            self.assertTrue(all(np.isfinite(df["Z_score"])))

    def test_parallel_qstat_multiple_jobs(self):
        """compute_qstat with n_jobs>1 produces identical results to n_jobs=1."""
        features = np.array([f"gene_{i}" for i in range(20)])
        ny, nx = 8, 8
        np.random.seed(42)
        raster_data = np.random.randn(len(features), ny, nx)
        mock_da = MockDataArray(raster_data, features)

        table_X = np.random.randint(0, 100, size=(ny * nx, len(features)))
        table = MockTable(table_X, list(features))
        sdata = MockSpatialData("cells", table)

        with patch("sonic._rasterize.rasterize_table", return_value=mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0)
            detector.setup_data(
                sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
            )

            df_serial = detector.compute_qstat(
                features=None, n_jobs=1, return_pval=True, chunk_size=5
            )

            # Parallel execution reuses the same setup (kernel stays built)
            df_parallel = detector.compute_qstat(
                features=None, n_jobs=2, return_pval=True, chunk_size=5
            )

            self.assertEqual(set(df_serial.index), set(df_parallel.index))

            df_serial = df_serial.sort_index()
            df_parallel = df_parallel.sort_index()

            np.testing.assert_allclose(df_serial["Q"].values, df_parallel["Q"].values, rtol=1e-10)
            np.testing.assert_allclose(
                df_serial["Z_score"].values, df_parallel["Z_score"].values, rtol=1e-10
            )
            np.testing.assert_allclose(
                df_serial["P_value"].values, df_parallel["P_value"].values, rtol=1e-10
            )

    def test_parallel_qstat_workers_parameter(self):
        """DetectorGrid passes `workers` to FFTKernel via kernel_params_."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0, workers=2)
            self._setup(detector)
            df = detector.compute_qstat(features=None, n_jobs=1, return_pval=True, chunk_size=2)

            self.assertIsNotNone(detector.kernel_)
            self.assertEqual(detector.kernel_params_["workers"], 2)
            self.assertEqual(len(df), len(self.features))
            self.assertTrue(all(np.isfinite(df["Q"])))

    def test_parallel_qstat_chunk_size_effect(self):
        """Different chunk_size values produce identical results."""
        features = np.array([f"gene_{i}" for i in range(12)])
        ny, nx = 6, 6
        np.random.seed(123)
        raster_data = np.random.randn(len(features), ny, nx)
        mock_da = MockDataArray(raster_data, features)

        table_X = np.random.randint(0, 100, size=(ny * nx, len(features)))
        table = MockTable(table_X, list(features))
        sdata = MockSpatialData("cells", table)

        with patch("sonic._rasterize.rasterize_table", return_value=mock_da):
            detector = DetectorGrid(kernel_method="car", rho=0.8)
            detector.setup_data(
                sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
            )

            df_small = detector.compute_qstat(
                features=None, n_jobs=1, return_pval=True, chunk_size=3
            )

            df_large = detector.compute_qstat(
                features=None, n_jobs=1, return_pval=True, chunk_size=10
            )

            df_small = df_small.sort_index()
            df_large = df_large.sort_index()

            np.testing.assert_allclose(df_small["Q"].values, df_large["Q"].values, rtol=1e-10)
            np.testing.assert_allclose(
                df_small["P_value"].values, df_large["P_value"].values, rtol=1e-10
            )

    def test_parallel_qstat_n_jobs_auto(self):
        """compute_qstat with n_jobs=-1 uses all available cores."""
        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            with patch("os.cpu_count", return_value=4):
                detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.0)
                self._setup(detector)
                df = detector.compute_qstat(
                    features=None, n_jobs=-1, return_pval=True, chunk_size=2
                )
                self.assertEqual(len(df), len(self.features))
                self.assertTrue(all(np.isfinite(df["Q"])))


class TestDetectorGridStatistic(unittest.TestCase):
    """``DetectorGrid.compute_qstat`` is ``spatial_q_test`` on the rasterized
    data with per-feature z-scoring across the grid. The identity must hold to
    float-precision (~1e-10) because both paths call the same FFTKernel on
    the same standardized inputs."""

    def setUp(self):
        features = np.array([f"g{i}" for i in range(4)])
        ny, nx = 8, 8
        rng = np.random.default_rng(0)
        self.features = features
        self.ny, self.nx = ny, nx
        # Structured first feature, noise for the rest — just so Q values
        # span a useful range for the equality comparison.
        raster = rng.standard_normal((len(features), ny, nx))
        yy = np.arange(ny)[:, None]
        raster[0] += np.sin(2 * np.pi * yy / 4.0)
        self.raster_data = raster
        self.mock_da = MockDataArray(raster, features)

        table_X = np.ones((16, len(features)), dtype=float)  # min_count passes
        self.table = MockTable(table_X, list(features))
        self.sdata = MockSpatialData("cells", self.table)

    def _setup(self, detector, **kwargs):
        params = {"bins": "bins", "table_name": "cells", "col_key": "col", "row_key": "row"}
        params.update(kwargs)
        return detector.setup_data(self.sdata, **params)

    def test_qstat_matches_raw_fftkernel_spatial_q_test(self):
        """``DetectorGrid.compute_qstat`` must equal a raw
        ``spatial_q_test(FFTKernel, z_scored_grid)`` — same FFTKernel, same
        per-feature grid z-score, so the gap is pure float-precision."""
        from sonic.statistics import spatial_q_test

        with patch("sonic._rasterize.rasterize_table", return_value=self.mock_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.5)
            self._setup(detector)
            df = detector.compute_qstat(n_jobs=1, return_pval=False, show_progress=False)

        # Reproduce the detector's internal prep:
        # - load (n_feats, ny, nx) raster, move axis to (ny, nx, n_feats),
        # - let spatial_q_test z-score per feature (is_standardized=False).
        raster_tyx = np.moveaxis(self.raster_data, 0, -1)  # (ny, nx, n_feats)
        Q_raw = np.asarray(spatial_q_test(raster_tyx, detector.kernel_, return_pval=False))
        # ``df`` is sorted by Q desc; align by feature name.
        Q_from_detector = df.loc[list(self.features), "Q"].to_numpy()
        np.testing.assert_allclose(Q_from_detector, Q_raw, rtol=1e-10, atol=1e-12)

    def test_missing_bins_match_observed_mean_imputation_for_q_and_r(self):
        """Structural NaNs become zero residuals; observed zeros remain data."""
        from sonic.statistics import spatial_q_test

        raster = self.raster_data.copy()
        raster[0, 0, 0] = 0.0  # observed biological zero, not missing
        raster[:, 2, 3] = np.nan
        missing_da = MockDataArray(raster, self.features)

        means = np.nanmean(raster, axis=(1, 2), keepdims=True)
        mean_filled = np.where(np.isnan(raster), means, raster)
        filled_da = MockDataArray(mean_filled, self.features)

        with patch("sonic._rasterize.rasterize_table", return_value=missing_da):
            detector = DetectorGrid(kernel_method="gaussian", bandwidth=1.5)
            self._setup(detector)
            df = detector.compute_qstat(n_jobs=1, return_pval=False, show_progress=False)

        expected_q = np.asarray(
            spatial_q_test(
                np.moveaxis(mean_filled, 0, -1),
                detector.kernel_,
                return_pval=False,
            )
        )
        observed_q = df.loc[list(self.features), "Q"].to_numpy()
        np.testing.assert_allclose(observed_q, expected_q, rtol=1e-10, atol=1e-12)

        missing_embeddings = detector._compute_batch_spectral_embeddings(missing_da, self.features)
        filled_embeddings = detector._compute_batch_spectral_embeddings(filled_da, self.features)
        np.testing.assert_allclose(missing_embeddings, filled_embeddings, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("solver", ["fft2", "rfft2"])
@pytest.mark.parametrize("masked", [False, True])
def test_constant_grid_features_have_no_q_or_r_signal(dtype, solver, masked):
    yy, xx = np.indices((16, 16))
    observed = (xx < 16 * 0.7) & (yy > 16 * 0.1) if masked else np.ones((16, 16), bool)
    values = np.array(
        [np.full((16, 16), c) for c in (3.3, 10000.1, 1e20)]
        + [np.random.default_rng(71).normal(size=(16, 16))],
        dtype=dtype,
    )
    values[:, ~observed] = np.nan
    original = values.copy()
    names = ["constant", "large", "huge", "signal"]
    raster = MockDataArray(values, names)
    sdata = MockSpatialData("cells", MockTable(np.ones((observed.sum(), 4)), names))
    with patch("sonic._rasterize.rasterize_table", return_value=raster):
        detector = DetectorGrid(kernel_method="car", fft_solver=solver).setup_data(
            sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
        )

    for return_pval in (True, False):
        q = detector.compute_qstat(
            n_jobs=1, workers=1, chunk_size=2, return_pval=return_pval, show_progress=False
        ).loc[names[:3]]
        np.testing.assert_array_equal(q[["Q", "Z_score"]], 0.0)
        r = detector.compute_rstat(
            names[:3],
            ["signal"],
            workers=1,
            chunk_size=2,
            return_pval=return_pval,
            show_progress=False,
        )
        np.testing.assert_array_equal(r.R, 0.0)
        if return_pval:
            np.testing.assert_array_equal(q[["P_value", "P_adj"]], 1.0)
            np.testing.assert_array_equal(r[["P_value", "P_adj"]], 1.0)
            np.testing.assert_array_equal(r.Z_score, 0.0)
    np.testing.assert_array_equal(values, original)


@pytest.mark.parametrize("shape", [(8, 8), (7, 9)])
@pytest.mark.parametrize("solver", ["fft2", "rfft2"])
@pytest.mark.parametrize("method", ["gaussian", "matern", "car", "graph_laplacian", "moran"])
def test_masked_grid_q_matches_observed_cell_operator(shape, solver, method):
    from sonic.detectors import grid
    from sonic.kernels import MatrixKernel
    from sonic.statistics import compute_null_params, spatial_q_test

    rng = np.random.default_rng(81)
    observed = rng.random(shape) > 0.55
    data = rng.normal(size=(4, *shape))
    data[0, observed] = 3.0  # Constant features remain non-significant.
    data[:, ~observed] = np.nan
    original = data.copy()
    names = ["constant", "x", "y", "z"]
    raster = MockDataArray(data, names)
    sdata = MockSpatialData("cells", MockTable(np.ones((observed.sum(), 4)), names))
    with patch("sonic._rasterize.rasterize_table", return_value=raster):
        detector = DetectorGrid(kernel_method=method, fft_solver=solver).setup_data(
            sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
        )

    # Independent dense oracle: apply the grid operator to each basis vector,
    # then restrict it to observations and retain the existing grid-Q scale.
    n = int(np.prod(shape))
    matrix = detector.kernel_.Kx(np.eye(n).reshape(*shape, n)).reshape(n, n)
    idx = np.flatnonzero(observed)
    scale = (n - 1) / (len(idx) - 1)
    reference = MatrixKernel.from_matrix(scale * matrix[np.ix_(idx, idx)])
    params = compute_null_params(
        reference, method="clt" if method == "moran" else "moments", n_probes=60
    )
    q, p = spatial_q_test(data[:, observed].T, reference, null_params=params)
    z = (q - params["mean_Q"]) / np.sqrt(params["var_Q"])
    z[0] = 0.0

    for n_jobs, return_pval in [(1, True), (2, True), (1, False)]:
        with patch.object(grid, "compute_null_params", wraps=compute_null_params) as prepare:
            result = detector.compute_qstat(
                n_jobs=n_jobs,
                workers=1,
                chunk_size=1,
                return_pval=return_pval,
                show_progress=False,
            ).loc[names]
            assert prepare.call_count == 1
        np.testing.assert_allclose(result["Q"], q, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(result["Z_score"], z, rtol=1e-10, atol=1e-10)
        if return_pval:
            np.testing.assert_allclose(result["P_value"], p, rtol=1e-9, atol=1e-10)
    np.testing.assert_array_equal(data, original)


def test_masked_grid_null_always_uses_bounded_probes(monkeypatch):
    from sonic.detectors import grid
    from sonic.kernels import FFTKernel, MatrixKernel
    from sonic.statistics import compute_null_params

    rng = np.random.default_rng(11)
    observed = rng.random((8, 9)) > 0.4
    kernel = FFTKernel(observed.shape, method="gaussian", bandwidth=1.0, fft_solver="rfft2")
    restricted = grid._OccupiedGridKernel(kernel, observed)
    matrix = restricted.Kx(np.eye(restricted.n))
    exact = compute_null_params(MatrixKernel.from_matrix(matrix), method="moments")
    # Exercise both the matrix-free fit and multiple embedded FFT chunks.
    monkeypatch.setattr(grid, "_TRACE_PROBE_BUDGET_BYTES", 64 * kernel.n * 2)
    vectors = rng.normal(size=(restricted.n, 5))
    np.testing.assert_allclose(restricted.Kx(vectors), matrix @ vectors, atol=1e-12)
    with patch("numpy.linalg.eigvalsh", side_effect=AssertionError("Unexpected dense spectrum")):
        probed = grid._grid_q_null(kernel, observed)
    assert probed["source"] == "probes"
    np.testing.assert_allclose(
        [probed["mean_Q"], probed["var_Q"]],
        [exact["mean_Q"], exact["var_Q"]],
        rtol=1e-10,
    )


def test_masked_grid_q_white_noise_false_positive_rate():
    from sonic.detectors.grid import _qstat_worker_fft
    from sonic.kernels import FFTKernel

    rng = np.random.default_rng(213)
    yy, xx = np.indices((32, 32))
    observed = abs(yy - xx) < 5
    n_trials = 5000
    data = np.full((n_trials, 32, 32), np.nan)
    data[:, observed] = rng.normal(size=(n_trials, observed.sum()))
    names = [str(i) for i in range(n_trials)]
    result = _qstat_worker_fft(
        MockDataArray(data, names),
        names,
        FFTKernel((32, 32), method="gaussian", bandwidth=2.0, workers=1),
        True,
    )
    rejection_rate = np.mean([row["P_value"] < 0.05 for row in result])
    # The old full-grid null rejects roughly 11%, despite iid Gaussian data.
    assert 0.035 < rejection_rate < 0.065


def test_masked_grid_q_rejects_mismatched_feature_masks():
    from sonic.detectors.grid import _qstat_worker_fft
    from sonic.kernels import FFTKernel

    data = np.ones((2, 4, 4))
    data[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="same observed-cell mask"):
        _qstat_worker_fft(MockDataArray(data, ["x", "y"]), ["x", "y"], FFTKernel((4, 4)), True)


@pytest.mark.parametrize("shape", [(8, 8), (7, 9)])
@pytest.mark.parametrize("solver", ["fft2", "rfft2"])
@pytest.mark.parametrize("method", ["gaussian", "car", "moran"])
@pytest.mark.parametrize("masked", [False, True])
def test_grid_detector_r_matches_standalone(shape, solver, method, masked):
    from sonic.kernels import MatrixKernel

    yy, xx = np.indices(shape)
    data = np.array(
        [
            np.cos(2 * np.pi * xx / shape[1]) + 1.5 * (-1.0) ** (xx + yy),
            np.random.default_rng(5).normal(size=shape),
        ]
    )
    observed = np.ones(shape, dtype=bool)
    if masked:
        observed = np.random.default_rng(81).random(shape) > 0.55
        data[:, ~observed] = np.nan
    original = data.copy()
    names = ["x", "y"]
    raster = MockDataArray(data, names)
    sdata = MockSpatialData("cells", MockTable(data.reshape(2, -1).T, names))
    with patch("sonic._rasterize.rasterize_table", return_value=raster):
        detector = DetectorGrid(kernel_method=method, fft_solver=solver).setup_data(
            sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
        )
    reference = detector.kernel_
    if masked:
        n = int(np.prod(shape))
        matrix = reference.Kx(np.eye(n).reshape(*shape, n)).reshape(n, n)
        idx = np.flatnonzero(observed)
        scale = (n - 1) / (len(idx) - 1)
        reference = MatrixKernel.from_matrix(scale * matrix[np.ix_(idx, idx)])
    for features_y, return_pval in ((None, True), (names, True), (names, False)):
        result = detector.compute_rstat(
            names, features_y, return_pval=return_pval, chunk_size=1, workers=1, show_progress=False
        )
        for row in result.itertuples():
            x, y = data[[names.index(row.Feature_1), names.index(row.Feature_2)]]
            r, p = spatial_r_test(
                x[observed] if masked else x, y[observed] if masked else y, reference
            )
            np.testing.assert_allclose(row.R, r, rtol=1e-10, atol=1e-12)
            if return_pval:
                if row.Feature_1 == row.Feature_2:
                    assert np.isnan([row.Z_score, row.P_value, row.P_adj]).all()
                else:
                    np.testing.assert_allclose(row.P_value, p, rtol=1e-10, atol=1e-12)
            else:
                assert "P_value" not in result
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize("chunk_size", [1, 2])
def test_grid_r_rejects_mismatched_feature_masks(chunk_size):
    data = np.random.default_rng(2).normal(size=(2, 8, 8))
    data[1, 0, 0] = np.nan
    names = ["x", "y"]
    raster = MockDataArray(data, names)
    sdata = MockSpatialData("cells", MockTable(np.ones((64, 2)), names))
    with patch("sonic._rasterize.rasterize_table", return_value=raster):
        detector = DetectorGrid(kernel_method="gaussian").setup_data(
            sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
        )
    with pytest.raises(ValueError, match="same observed-cell mask"):
        detector.compute_rstat(chunk_size=chunk_size, workers=1, show_progress=False)


@pytest.mark.parametrize("bipartite", [False, True])
def test_grid_r_self_pairs_and_kernel_scale(bipartite):
    from sonic.statistics import apply_bh_correction

    data = np.random.default_rng(140).normal(size=(4, 8, 8))
    names = ["a", "b", "c", "d"]
    sdata = MockSpatialData("cells", MockTable(data.reshape(4, -1).T, names))
    with patch("sonic._rasterize.rasterize_table", return_value=MockDataArray(data, names)):
        detector = DetectorGrid(kernel_method="gaussian").setup_data(
            sdata, bins="bins", table_name="cells", col_key="col", row_key="row"
        )
    args = {
        "features_x": names,
        "features_y": names if bipartite else None,
        "workers": 1,
        "show_progress": False,
        "chunk_size": 2,
    }
    result = detector.compute_rstat(**args).set_index(["Feature_1", "Feature_2"]).sort_index()
    self_pairs = result.index.get_level_values(0) == result.index.get_level_values(1)
    assert self_pairs.sum() == 4
    assert result.loc[self_pairs, ["Z_score", "P_value", "P_adj"]].isna().all().all()
    cross = result.loc[~self_pairs]
    np.testing.assert_array_equal(cross.P_adj, apply_bh_correction(cross.P_value))
    detector.kernel_.spectrum *= 1e-20
    scaled = detector.compute_rstat(**args).set_index(["Feature_1", "Feature_2"]).sort_index()
    np.testing.assert_allclose(scaled.R / 1e-20, result.R, rtol=1e-12)
    np.testing.assert_allclose(
        scaled[["P_value", "P_adj"]], result[["P_value", "P_adj"]], rtol=1e-12
    )


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("test", ["q", "r"])
@pytest.mark.parametrize("n_jobs", [4, "auto", -1])
def test_auto_chunk_uses_memory_override_and_resolved_jobs(monkeypatch, test, n_jobs):
    import sonic.utils as utils

    monkeypatch.setattr(utils.os, "cpu_count", lambda: 8)
    seen = []
    original = utils.auto_chunk_size
    budget = 64 * 64 * 4

    def chunk_size(kernel, n_jobs=1, **kwargs):
        result = original(kernel, n_jobs=n_jobs, **kwargs)
        seen.append((n_jobs, kwargs["budget_bytes"], result))
        return result

    monkeypatch.setattr(utils, "auto_chunk_size", chunk_size)
    names = [f"gene_{i}" for i in range(20)]
    raster = MockDataArray(np.random.default_rng(0).normal(size=(20, 8, 8)), names)
    sdata = MockSpatialData("table", MockTable(np.ones((64, 20)), names))
    detector = DetectorGrid(kernel_method="gaussian")
    with patch("sonic._rasterize.rasterize_table", return_value=raster):
        detector.setup_data(sdata, bins="bins", table_name="table", col_key="x", row_key="y")
    kwargs = {
        "workers": "auto" if test == "q" else 2,
        "show_progress": False,
        "memory_budget_bytes": budget,
    }
    if test == "q":
        result = detector.compute_qstat(n_jobs=n_jobs, **kwargs)
        assert len(result) == 20
        assert seen == [(1, budget, 4), (4, budget, 1)]
    else:
        with patch.object(
            detector,
            "_compute_batch_spectral_embeddings",
            wraps=detector._compute_batch_spectral_embeddings,
        ) as embed:
            result = detector.compute_rstat(names, n_jobs=n_jobs, **kwargs)
        assert len(result) == 210
        feature_ffts = sum(len(call.args[1]) for call in embed.call_args_list)
        if n_jobs == 4:
            assert seen == [(1, budget, 4), (4, budget, 1)]
            assert feature_ffts == 210
        else:
            assert seen == [(1, budget, 4)]
            assert feature_ffts == 60  # Five X batches, 15 triangular blocks of four genes.
        serial = detector.compute_rstat(names, n_jobs=1, **kwargs)
        keys = ["Feature_1", "Feature_2"]
        pd.testing.assert_frame_equal(
            result.set_index(keys).sort_index(), serial.set_index(keys).sort_index()
        )
    assert detector.kernel_.workers == 2
