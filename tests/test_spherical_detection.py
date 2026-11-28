"""Independent operator and fixed-count checks for the public spherical detector."""

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from scipy import sparse
from scipy.special import eval_legendre, jv, roots_legendre, spherical_jn
from spatialdata import SpatialData
from spatialdata.models import PointsModel

from sonic import Detector, DetectorSpherical, SphericalKernel, spatial_q_test, spatial_r_test
from sonic.detectors import spherical
from sonic.spherical import _parallel as spherical_parallel


def dense(x, h, q, weights=(0.5, 0.35, 0.15)):
    n, d = x.shape
    r = np.linalg.norm(x, axis=1)
    unit = np.divide(x, r[:, None], out=np.zeros_like(x), where=r[:, None] > 0)
    cosine = np.clip(unit @ unit.T, -1, 1)
    nodes, w = roots_legendre(q)
    t = 4 * (nodes + 1)
    w = w * t ** (d - 1) * np.exp(-0.5 * t**2)
    center = np.eye(n) - np.ones((n, n)) / n
    k = np.zeros((n, n))
    for degree, weight in enumerate(weights):
        if weight == 0:
            continue
        radial = (jv if d == 2 else spherical_jn)(degree, r[:, None] * t / h)
        angular = np.cos(degree * np.arccos(cosine)) if d == 2 else eval_legendre(degree, cosine)
        block = ((radial * w) @ radial.T) * angular
        k += weight * block / np.trace(center @ block @ center)
    norms = np.sqrt(np.diag(k))
    denom = norms[:, None] * norms
    k = center @ np.divide(k, denom, out=np.zeros_like(k), where=denom > 0) @ center
    return k / np.trace(k)


def make_slide(cells):
    points = []
    for i, (coords, genes, _) in enumerate(cells):
        frame = pd.DataFrame(coords, columns=list("xyz"[: coords.shape[1]]))
        frame["feature_name"], frame["cell_index"] = genes, str(i)
        points.append(frame)
    obs = pd.DataFrame(
        {"type": [g for _, _, g in cells]}, index=[str(i) for i in range(len(cells))]
    )
    for axis in "xyz":
        obs["nucleus_centroid_" + axis] = 0.0
    return SpatialData(
        points={
            "transcripts": PointsModel.parse(pd.concat(points, ignore_index=True), npartitions=2)
        },
        tables={"cells": AnnData(obs=obs)},
    )


class TestSphericalKernel:
    @pytest.mark.parametrize("dimension", [2, 3])
    def test_dense_operator_and_invariances(self, dimension):
        rng = np.random.default_rng(7531)
        x = rng.normal(size=(33, dimension)) * 3
        x[0] = 0
        settings = {"origin": np.zeros(dimension), "bandwidth": 1.5}
        kernel = SphericalKernel(x, **settings)
        expected = dense(x, 1.5, kernel.quadrature_order)
        z = rng.normal(size=(len(x), 4))
        y = rng.normal(size=z.shape)
        np.testing.assert_allclose(kernel.Kx(z), expected @ z, atol=2e-12)
        np.testing.assert_allclose(
            kernel.xtKx(sparse.csc_matrix(z)),
            np.sum(z * (expected @ z), axis=0),
            atol=2e-12,
        )
        np.testing.assert_allclose(
            kernel.xtKy(z, y), np.sum(z * (expected @ y), axis=0), atol=2e-12
        )
        np.testing.assert_allclose(
            kernel.eigenvalues(), np.linalg.eigvalsh(expected)[::-1], atol=2e-12
        )
        assert kernel.square_trace() == pytest.approx(np.sum(expected**2))
        assert kernel.trace() == pytest.approx(expected.trace())
        assert kernel.effective_sites == pytest.approx(1 / np.sum(expected.diagonal() ** 2))
        assert kernel._geometry[-1] == kernel.effective_sites
        rot = np.linalg.qr(rng.normal(size=(dimension, dimension)))[0]
        shifted = SphericalKernel(
            1000 * (x @ rot) + 3,
            origin=np.full(dimension, 3),
            bandwidth=1500,
            quadrature_order=2 * kernel.quadrature_order,
        )
        np.testing.assert_allclose(shifted.Kx(z), expected @ z, atol=2e-9)

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("weights", [(0, 1, 0), (0, 0, 1)])
    def test_angular_kernel_with_molecule_at_origin(self, dimension, weights):
        x = np.random.default_rng(51).normal(size=(32, dimension))
        x[0] = 0
        k = SphericalKernel(x, origin=x[0], bandwidth=1.5, order_weights=weights)
        expected = dense(x, 1.5, k.quadrature_order, weights)
        np.testing.assert_allclose(k.Kx(np.eye(len(x))), expected, atol=2e-12)
        assert np.isfinite(spatial_q_test(np.arange(len(x)) == 0, k)).all()

    @pytest.mark.parametrize("as_sparse", [sparse.csr_array, sparse.coo_array])
    def test_sparse_label_vectors_match_dense(self, as_sparse):
        x = np.random.default_rng(81).normal(size=(30, 2))
        k = SphericalKernel(x, origin=(0, 0), bandwidth=1.5)
        a, b = np.arange(len(x)) < 5, np.arange(len(x)) >= 24
        assert spatial_q_test(as_sparse(a), k) == pytest.approx(spatial_q_test(a, k))
        assert spatial_r_test(as_sparse(a), as_sparse(b), k) == pytest.approx(
            spatial_r_test(a, b, k)
        )

    @pytest.mark.parametrize("as_sparse", [sparse.coo_matrix, sparse.dia_matrix])
    def test_sparse_label_matrices_support_automatic_chunking(self, as_sparse):
        rng = np.random.default_rng(913)
        kernel = SphericalKernel(rng.normal(size=(48, 2)), origin=(0, 0), bandwidth=1.5)
        labels = rng.integers(3, size=(48, 33))
        x, y = labels == 1, labels == 2
        np.testing.assert_allclose(
            spatial_q_test(as_sparse(x), kernel), spatial_q_test(x, kernel, chunk_size=-1)
        )
        np.testing.assert_allclose(
            spatial_r_test(as_sparse(x), as_sparse(y), kernel),
            spatial_r_test(x, y, kernel, chunk_size=-1),
        )

    @pytest.mark.parametrize("as_csr", [sparse.csr_matrix, sparse.csr_array])
    def test_csr_conversion_is_limited_to_one_feature_chunk(self, as_csr, monkeypatch):
        rng = np.random.default_rng(408)
        kernel = SphericalKernel(rng.normal(size=(40, 2)), origin=(0, 0), bandwidth=1.5)
        labels = rng.integers(3, size=(40, 11))
        x, y = labels == 1, labels == 2
        chunk_size = 4
        to_csc = as_csr.tocsc

        def convert_chunk(matrix, *args, **kwargs):
            assert matrix.shape[1] <= chunk_size
            return to_csc(matrix, *args, **kwargs)

        monkeypatch.setattr(as_csr, "tocsc", convert_chunk)
        np.testing.assert_allclose(
            spatial_q_test(as_csr(x), kernel, chunk_size=chunk_size), spatial_q_test(x, kernel)
        )
        np.testing.assert_allclose(
            spatial_r_test(as_csr(x), as_csr(y), kernel, chunk_size=chunk_size),
            spatial_r_test(x, y, kernel),
        )

    def test_large_radial_only_kernel_fits_default_budget(self):
        n, q = 20_000, 32
        x = np.random.default_rng(102).normal(size=(n, 3))
        kernel = SphericalKernel(
            x, origin=(0, 0, 0), bandwidth=1.5, quadrature_order=q, order_weights=(1, 0, 0)
        )
        assert kernel._factor.shape == (n, q)
        assert kernel.active_orders == (0,)
        # Independent radial reference. Row normalization cancels the degree's common scale.
        nodes, weights = roots_legendre(q)
        t = 4 * (nodes + 1)
        radial = spherical_jn(0, np.outer(np.linalg.norm(x, axis=1) / 1.5, t))
        radial *= np.sqrt(weights * t**2 * np.exp(-0.5 * t**2))
        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
        radial -= radial.mean(axis=0)
        a = 100
        expected = np.sum(radial[:a].sum(axis=0) ** 2) / np.sum(radial**2)
        expected *= n * (n - 1) / (a * (n - a))
        assert spatial_q_test(np.arange(n) < a, kernel, return_pval=False) == pytest.approx(
            expected
        )
        parts = kernel._components(a, kernel._factor[:a].sum(axis=0))
        np.testing.assert_allclose(parts, [expected, 0, 0], atol=1e-10)

    def test_kernel_with_middle_degree_disabled(self):
        x = np.random.default_rng(225).normal(size=(25, 3))
        weights = (0.6, 0, 0.4)
        kernel = SphericalKernel(x, origin=(0, 0, 0), bandwidth=1.5, order_weights=weights)
        assert kernel._factor.shape[1] == 6 * kernel.quadrature_order
        np.testing.assert_allclose(
            kernel.Kx(np.eye(len(x))), dense(x, 1.5, kernel.quadrature_order, weights), atol=2e-12
        )

    def test_gram_budget_checked_only_when_needed(self):
        x = np.random.default_rng(89).normal(size=(24, 3))
        labels = np.arange(len(x)) < 6
        settings = {"origin": (0, 0, 0), "bandwidth": 1.5, "quadrature_order": 32}
        gram_bytes = (9 * 32) ** 2 * 8
        minimum = 3 * gram_bytes
        kernel = SphericalKernel(x, **settings, memory_budget_bytes=minimum - 1)
        score = spatial_q_test(labels, kernel, return_pval=False)
        with pytest.raises(MemoryError, match=f"Feature Gram matrix requires {gram_bytes} bytes"):
            spatial_q_test(labels, kernel)
        kernel = SphericalKernel(x, **settings, memory_budget_bytes=minimum)
        assert spatial_q_test(labels, kernel)[0] == pytest.approx(score)

    @pytest.mark.parametrize(
        "effective,n,flagged",
        [
            (8.0, 8, False),
            (10.0, 39, False),
            (10.0, 40, True),
            (np.nextafter(10.0, np.inf), 80, False),
            (9.0, 36, True),
            (np.nextafter(9.0, np.inf), 36, False),
        ],
    )
    def test_effective_site_concentration_cutoffs(self, effective, n, flagged):
        assert SphericalKernel._sites_are_concentrated(effective, n) is flagged

    def test_saved_kernel_rebuilds_old_site_geometry(self):
        import pickle

        x = np.random.default_rng(22).normal(size=(45, 2))
        kernel = SphericalKernel(x, origin=(0, 0), bandwidth=1.5)
        geometry = kernel._geometry
        effective = kernel.effective_sites
        old_share = np.sort(geometry[0])[-2:].sum()
        assert kernel.concentrated_sites is False
        kernel.__dict__["concentrated_sites"] = True
        kernel.__dict__["_geometry"] = (*geometry[:-1], old_share)
        kernel.__dict__["_site_geometry"] = (*geometry[:2], old_share)
        reopened = pickle.loads(pickle.dumps(kernel))
        assert reopened._geometry[-1] == reopened.effective_sites == effective
        assert reopened.concentrated_sites is False


class TestDetectorSpherical:
    def test_default_counts_include_nonempty_cells_and_require_variable_labels(self):
        xy = np.array([[0.0, 1.0], [2.0, 0.0]])
        slide = make_slide(
            [
                (xy[:1], ["A"], "t"),
                (xy, ["A", "A"], "t"),
                (xy, ["A", "B"], "t"),
            ]
        )
        det = DetectorSpherical().setup_data(slide)
        panel = {"features": None, "pairs": [("A", "B"), ("B", "absent")]}
        first, second, cell = det.iter_statistics(**panel, n_jobs=1)
        for frame in (first, second):
            assert frame.test.tolist() == ["R", "R"]
            assert frame.status.eq("below_min_gene_count").all()
        assert cell.cell_id.eq("2").all()
        assert cell.test.tolist() == ["Q", "Q", "R", "R"]
        assert cell.count_1.eq(1).all()
        (group,) = det.iter_statistics(**panel, groupby="type", n_jobs=1)
        assert group.n_cells_seen.eq(3).all()
        assert group.loc[group.Feature_2.ne("absent"), "n_cells"].eq(1).all()
        assert group.loc[group.Feature_2.eq("absent"), "n_cells"].item() == 0
        assert group.loc[group.Feature_2.eq("absent"), "status"].item() == "below_min_gene_count"

    def test_setup_count_filters_keep_cell_background_and_adjust_eligible_tests(self, monkeypatch):
        from scipy.stats import false_discovery_control

        rng = np.random.default_rng(23)
        labels = [
            ["A"] * 5 + ["B"] * 5 + ["C"] * 5 + ["D"],
            ["A"] * 7 + ["B"] * 4 + ["C"] * 5,
            [str(i) for i in range(16)],
            ["A"] * 5 + ["B"] * 5 + ["C"] * 5,
            ["A"] * 16,
        ]
        slide = make_slide(
            [
                (rng.normal(size=(len(genes), 2)), genes, "empty" if i == 4 else "t")
                for i, genes in enumerate(labels)
            ]
        )
        det = DetectorSpherical(quadrature_order=5).setup_data(slide)
        panel = {
            "features": ["C", "A", "D", "B"],
            "pairs": [("B", "A"), ("C", "A"), ("C", "D"), ("C", "B")],
        }
        reference = list(det.iter_statistics(**panel, n_jobs=1))
        det.setup_data(slide, min_cell_molecules=16, min_gene_count=np.int64(5))
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        frames = list(det.iter_statistics(**panel, n_jobs=2))
        assert [frame.cell_id.iat[0] for frame in frames] == ["0", "1", "2", "4"]
        for frame in frames:
            assert frame.Feature_1.tolist() == panel["features"] + [a for a, _ in panel["pairs"]]
            assert frame.n_molecules.eq(16).all()
        for actual, full in zip(frames[:2], reference[:2], strict=True):
            keep = full.count_1.ge(5) & (full.test.eq("Q") | full.count_2.ge(5))
            expected = full.loc[keep].reset_index(drop=True)
            expected["P_adj"] = expected.groupby("test").P_value.transform(false_discovery_control)
            pd.testing.assert_frame_equal(actual.loc[keep].reset_index(drop=True), expected)
            skipped = actual.loc[~keep]
            assert skipped.status.eq("below_min_gene_count").all()
            assert skipped[["statistic", "P_value", "P_adj"]].isna().all().all()
            pd.testing.assert_frame_equal(
                skipped[["count_1", "count_2"]], full.loc[~keep, ["count_1", "count_2"]]
            )
            assert actual.n_molecules.eq(16).all()
            assert actual.attrs["spherical"]["min_gene_count"] == 5
            assert actual.attrs["spherical"]["min_cell_molecules"] == 16
        assert frames[2].status.eq("below_min_gene_count").all()
        constant = frames[3].loc[frames[3].test.eq("Q") & frames[3].Feature_1.eq("A")].iloc[0]
        assert constant.status == "constant_label" and constant.count_1 == 16
        assert np.isnan(constant.statistic) and np.isnan(constant.P_adj)

        q = det.compute_qstat(n_jobs=1)
        assert list(zip(q.cell_id, q.Feature, strict=True)) == [
            ("0", "A"),
            ("0", "B"),
            ("0", "C"),
            ("1", "A"),
            ("1", "C"),
        ]
        grouped = det.compute_rstat(pairs=panel["pairs"], groupby="type", n_jobs=2)
        empty = grouped.loc[grouped.group.eq("empty")]
        assert len(empty) == len(panel["pairs"]) and empty.n_cells_seen.eq(1).all()
        assert empty.status.eq("below_min_gene_count").all() and empty.n_cells.eq(0).all()
        by_pair = grouped.loc[grouped.group.eq("t")].set_index(["Feature_1", "Feature_2"])
        assert by_pair.n_cells_seen.eq(3).all()
        assert by_pair.n_cells.to_dict() == {
            ("B", "A"): 1,
            ("C", "A"): 2,
            ("C", "D"): 0,
            ("C", "B"): 1,
        }
        pair_scores = [
            frame.loc[frame.Feature_1.eq("C") & frame.Feature_2.eq("A"), "statistic"].iat[0]
            for frame in frames[:2]
        ]
        assert by_pair.loc[("C", "A"), "R"] == pytest.approx(sum(pair_scores))

        # A wholly ineligible explicit panel can return counts without a kernel.
        def unexpected_kernel(*args, **kwargs):
            pytest.fail("No eligible test requires a kernel")

        monkeypatch.setattr(spherical, "SphericalKernel", unexpected_kernel)
        flagged = det.compute_qstat(["D"], groupby="type", n_jobs=1)
        assert flagged.n_cells.tolist() == [0, 0]
        assert flagged.status.eq("below_min_gene_count").all()
        pair = det.compute_rstat(pairs=[("C", "D")], n_jobs=1, return_pval=False)
        assert pair.count_2.tolist() == [1, 0, 0, 0] and pair.R.isna().all()

    def test_group_ineligible_reasons_merge_across_batches(self, monkeypatch):
        xy = np.eye(2)
        constant = (xy, ["A", "A"])
        absent = (xy, ["B", "B"])
        degenerate = (np.zeros_like(xy), ["A", "B"])
        cells = [
            (points, labels, group)
            for group, members in [
                ("constant", [absent, constant, absent]),
                ("degenerate", [constant, degenerate, absent]),
            ]
            for points, labels in members
        ]
        det = DetectorSpherical().setup_data(make_slide(cells))
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        serial = det.compute_qstat("A", groupby="type", n_jobs=1)
        parallel = det.compute_qstat("A", groupby="type", n_jobs=2)
        pd.testing.assert_frame_equal(serial, parallel)
        assert serial.status.tolist() == ["constant_label", "degenerate_support"]
        assert serial.n_cells.eq(0).all() and serial.n_cells_seen.eq(3).all()
        assert serial[["Q", "P_value", "P_adj"]].isna().all().all()

    def test_depth_and_gene_counts_follow_transcript_quality_filter(self):
        rng = np.random.default_rng(5)
        slide = make_slide(
            [
                (rng.normal(size=(10, 2)), ["A"] * 5 + ["B"] * 4 + ["low"], "t"),
                (rng.normal(size=(11, 2)), ["A"] * 5 + ["B"] * 4 + ["C", "low"], "t"),
            ]
        )
        points = slide.points["transcripts"]
        points["qv"] = 20 * (points.feature_name != "low").astype(int)
        det = DetectorSpherical().setup_data(
            slide, qv_key="qv", min_cell_molecules=10, min_gene_count=5
        )
        q = det.compute_qstat(n_jobs=1)
        assert list(zip(q.cell_id, q.Feature, q.count_1, q.n_molecules, strict=True)) == [
            ("1", "A", 5, 10)
        ]
        det.setup_data(slide)
        assert len(det.compute_qstat("B", n_jobs=1)) == 2
        for key in ("min_cell_molecules", "min_gene_count"):
            for invalid in (0, -1, 2.5, True):
                with pytest.raises(ValueError, match=key):
                    det.setup_data(slide, **{key: invalid})

    def test_automatic_default_runs_single_batch_locally(self, monkeypatch):
        from inspect import signature

        from sonic import DetectorGrid, DetectorIrregular
        from sonic.spherical import _parallel

        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 8)

        def unexpected_pool(**kwargs):
            pytest.fail("A single batch should run in the caller")

        monkeypatch.setattr(_parallel, "ProcessPoolExecutor", unexpected_pool)
        for cls in (DetectorGrid, DetectorIrregular, DetectorSpherical):
            for method in (cls.compute_qstat, cls.compute_rstat):
                assert signature(method).parameters["n_jobs"].default == -1
        det = DetectorSpherical()
        assert det.kernel_params_["memory_budget_bytes"] == 2 << 30
        assert signature(det.iter_statistics).parameters["n_jobs"].default == -1
        assert spherical_parallel.scoring_workspace(-1, 2 << 30)[0] == 8
        x = np.random.default_rng(7).normal(size=(100, 2))
        det.setup_data(make_slide([(x, ["A", "B"] * 50, "t")] * 3))
        opts = {"features": ["A"], "pairs": [("A", "B")], "groupby": "type"}
        (expected,) = det.iter_statistics(**opts, n_jobs=1)
        (actual,) = det.iter_statistics(**opts)
        pd.testing.assert_frame_equal(expected, actual)

    @pytest.mark.parametrize("groupby", [None, "type"])
    def test_complete_cell_batches_match_serial(self, tmp_path, monkeypatch, groupby):
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        rng = np.random.default_rng(1262)
        small = rng.normal(size=(37, 3))
        big = rng.normal(size=(2900, 3))
        labels = np.resize(["B", "A", "background"], len(small))
        # The middle cell crosses both reader blocks and the on-disk partition boundary.
        slide = make_slide(
            [
                (small, labels, "z"),
                (big, np.resize(["A", "C"], len(big)), "a"),
                (small, labels, "z"),
            ]
        )
        path = tmp_path / "slide.zarr"
        slide.write(path)
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        det = DetectorSpherical(quadrature_order=5).setup_data(
            path, dimension=3, cell_ordered=True, scratch_dir=scratch
        )
        kw = {"features": None, "pairs": [("A", "B"), ("C", "missing")], "groupby": groupby}
        serial = list(det.iter_statistics(**kw, n_jobs=1, memory_budget_bytes="16 MiB"))
        batches = list(det.iter_statistics(**kw, n_jobs=2, memory_budget_bytes="16 MiB"))
        for want, got in zip(serial, batches, strict=True):
            pd.testing.assert_frame_equal(want, got, rtol=1e-12, atol=1e-13)
            assert want.attrs == got.attrs
        if groupby:
            assert [f.group.iloc[0] for f in batches] == ["z", "a"]
            assert batches[0].max_variance_cell_id.dropna().unique().tolist() == ["0"]
        else:
            assert [f.cell_id.iloc[0] for f in batches] == ["0", "1", "2"]
            assert batches[1].n_molecules.eq(len(big)).all()
        assert not list(scratch.iterdir())

    def test_parallel_collection_and_early_close(self, tmp_path, monkeypatch):
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        x = np.random.default_rng(885).normal(size=(24, 2))
        data = make_slide([(x, np.resize(["Z", "A", "B"], len(x)), "t")] * 6)
        det = DetectorSpherical(quadrature_order=4).setup_data(data, scratch_dir=tmp_path)
        for method, panel in [
            (det.compute_rstat, {"pairs": [("A", "Z")]}),
            (det.compute_qstat, {"features": ["B", "absent"]}),
        ]:
            kw = {**panel, "return_pval": False, "groupby": "type"}
            pd.testing.assert_frame_equal(method(**kw), method(**kw, n_jobs=2))

        read = []
        reader = spherical.iter_spatial_cells

        def tracked_cells(*args, **kwargs):
            for cell in reader(*args, **kwargs):
                read.append(cell.cell_id)
                yield cell

        monkeypatch.setattr(spherical, "iter_spatial_cells", tracked_cells)
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        stream = det.iter_statistics(features=["A"], n_jobs=2)
        assert next(stream).cell_id.iloc[0] == "0"
        assert read == ["0", "1", "2", "3"]

        stream.close()
        assert not list(tmp_path.iterdir())

    def test_inline_batch_uses_full_workspace(self, monkeypatch):
        # At two workers, 7,000 rows exceed the transport limit, and the kernel
        # needs more than the 1.5 MiB worker share. Both fit in the 4 MiB call.
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        monkeypatch.setattr(spherical_parallel, "_AUTO_WORKER_SHARE", 2 << 20)
        x = np.random.default_rng(32).normal(size=(7000, 2))
        data = make_slide([(x, np.resize(["A", "B"], len(x)), "t")])
        det = DetectorSpherical(quadrature_order=4, memory_budget_bytes="4 MiB").setup_data(data)
        kw = {"features": ["A"], "pairs": [("A", "B")]}
        (expected,) = det.iter_statistics(**kw, n_jobs=1)
        (actual,) = det.iter_statistics(**kw)
        pd.testing.assert_frame_equal(actual, expected)

    def test_ordered_single_batch_gets_serial_workspace(self, monkeypatch):
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        x = np.random.default_rng(1).normal(size=(2800, 2))
        slide = make_slide([(x, ["A", "B"] * 1400, "t")])
        detector = DetectorSpherical(memory_budget_bytes="4 MiB", quadrature_order=16)
        detector.setup_data(slide, cell_ordered=True)
        options = {"features": "A", "return_pval": False}
        (expected,) = detector.iter_statistics(**options, n_jobs=1)
        (actual,) = detector.iter_statistics(**options, n_jobs=2)
        pd.testing.assert_frame_equal(actual, expected)

    @pytest.mark.parametrize("ordered", [False, True])
    @pytest.mark.parametrize("pending_cell", [False, True])
    def test_serial_fallback_charges_each_buffered_cell_once(
        self, ordered, pending_cell, monkeypatch
    ):
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        sizes = [80, 40] + ([4000] if pending_cell else [])
        slide = make_slide([(np.zeros((n, 2)), ["A", "B"] * (n // 2), "t") for n in sizes])
        workspace = spherical_parallel.CellWorkspace(4 << 20)
        stream = spherical.iter_spatial_cells(
            slide, cell_ordered=ordered, memory_budget_bytes=workspace
        )
        cells, _ = workspace.open_cells(stream, ordered=ordered)
        # The two small cells share one batch. A third cell, if present, waits for the next run.
        runs = workspace.scoring_runs(
            cells, 2, ordered=ordered, estimate=lambda cell: len(cell) * 512, batch_size=32
        )
        jobs, allowance, batch = next(runs)
        assert jobs == 1
        assert [cell.cell_id for cell in batch] == ["0", "1"]
        # Each XY row occupies two float64 coordinates and one int32 gene index.
        expected = workspace.capacity - workspace.packed_bytes(20 * sum(sizes), len(sizes), 2)
        assert allowance == expected
        rest = [cell.cell_id for _, _, batch in runs for cell in batch]
        assert rest == (["2"] if pending_cell else [])

    def test_metadata_budget_counts_only_selected_columns(self, tmp_path):
        x = np.random.default_rng(3).normal(size=(40, 2))
        slide = make_slide([(x, ["A", "B"] * 20, "t")])
        detector = DetectorSpherical(memory_budget_bytes="2 MiB", quadrature_order=2)
        options = {"features": "A", "n_jobs": 1, "return_pval": False}
        detector.setup_data(slide, cell_ordered=True)
        (expected,) = detector.iter_statistics(**options)
        slide.tables["cells"].obs["notes"] = ["x" * (2 << 20)]
        path = tmp_path / "slide.zarr"
        slide.write(path)
        for source in (slide, path):
            detector.setup_data(source, cell_ordered=True)
            (actual,) = detector.iter_statistics(**options)
            pd.testing.assert_frame_equal(actual, expected)
            with pytest.raises(MemoryError, match="Cell metadata"):
                next(detector.iter_statistics(**options, groupby="notes"))

    @pytest.mark.parametrize("n_jobs", [-1, "auto"])
    def test_short_run_divides_workspace_across_available_batches(self, n_jobs, monkeypatch):
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 32)
        monkeypatch.setattr(spherical_parallel, "_AUTO_WORKER_SHARE", 2 << 20)
        rng = np.random.default_rng(33)
        tiny = (rng.normal(size=(20, 2)), ["A", "B"] * 10, "t")
        large = (rng.normal(size=(7000, 2)), ["A", "B"] * 3500, "t")
        det = DetectorSpherical(quadrature_order=4, memory_budget_bytes="64 MiB").setup_data(
            make_slide([tiny] * 32 + [large]), cell_ordered=True
        )
        kw = {"features": ["A"], "pairs": [("A", "B")], "groupby": "type"}
        (expected,) = det.iter_statistics(**kw, n_jobs=1)

        # The large cell needs more than both the input and kernel shares for 32 workers.
        pool_sizes = []
        run_batches = spherical_parallel.BatchPool.results

        def tracked_pool(self, score, batches, jobs):
            pool_sizes.append(jobs)
            return run_batches(self, score, batches, jobs)

        monkeypatch.setattr(spherical_parallel.BatchPool, "results", tracked_pool)
        (actual,) = det.iter_statistics(**kw, n_jobs=n_jobs)
        assert len(pool_sizes) == 1 and 2 <= pool_sizes[0] < 32
        pd.testing.assert_frame_equal(actual, expected, rtol=1e-12, atol=1e-13)

    @pytest.mark.parametrize("jobs,dimension,order,n", [(-1, 2, 16, 4200), ("auto", 3, None, 1400)])
    def test_auto_pool_runs_kernel_heavy_cell_in_caller(
        self, jobs, dimension, order, n, monkeypatch
    ):
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        monkeypatch.setattr(spherical_parallel, "_AUTO_WORKER_SHARE", 4 << 20)
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        rng = np.random.default_rng(29)
        small = (rng.normal(size=(24, dimension)), ["A", "B"] * 12, "t")
        large = (rng.normal(size=(n, dimension)), ["A", "B"] * (n // 2), "t")
        slide = make_slide([small, small, large, small, small])
        det = DetectorSpherical(quadrature_order=order, memory_budget_bytes="16 MiB").setup_data(
            slide, cell_ordered=True
        )
        options = {"features": "A", "pairs": [("A", "B")], "return_pval": False}
        expected = list(det.iter_statistics(**options, n_jobs=1))
        local_sizes = []
        serial_budget = spherical._serial_kernel_budget

        def track(budget, counts, features, pairs, n, minimum, grouped):
            local_sizes.append(n)
            return serial_budget(budget, counts, features, pairs, n, minimum, grouped)

        monkeypatch.setattr(spherical, "_serial_kernel_budget", track)
        actual = list(det.iter_statistics(**options, n_jobs=jobs))
        assert local_sizes == [n]
        for left, right in zip(expected, actual, strict=True):
            pd.testing.assert_frame_equal(left, right, rtol=1e-12, atol=1e-13)

    def test_r_panel_budget_precedes_pair_expansion_and_reading(self, monkeypatch):
        genes = [f"g{i}" for i in range(512)]
        det = DetectorSpherical(memory_budget_bytes="16 MiB").setup_data(
            make_slide([(np.eye(2), ["A", "B"], "t")])
        )

        def unexpected(*args, **kwargs):
            pytest.fail("Expanded the pair panel or read transcripts before checking its size")

        for name in ("iter_spatial_cells", "combinations", "product"):
            monkeypatch.setattr(spherical, name, unexpected)
        for panels in [(genes,), (genes, genes[::-1])]:
            with pytest.raises(MemoryError, match="pair panel"):
                det.compute_rstat(*panels)

    def test_r_pair_iterator_stops_at_budget_and_preserves_panel_order(self):
        det = DetectorSpherical().setup_data(make_slide([(np.eye(2), ["A", "B"], "t")]))
        result = det.compute_rstat(["A", "B", "C"], ["B", "A", "D"], n_jobs=1)
        assert list(zip(result.Feature_1, result.Feature_2, strict=True)) == [
            ("B", "A"),
            ("A", "D"),
            ("B", "D"),
            ("C", "B"),
            ("C", "A"),
            ("C", "D"),
        ]

        def many_pairs():
            for i in range(10_000):
                yield ("A", f"g{i}")
            pytest.fail("Consumed the entire oversized pair iterator")

        with pytest.raises(MemoryError, match="pair panel"):
            next(det.iter_statistics(pairs=many_pairs(), memory_budget_bytes="1 MiB"))

    def test_parallel_worker_memory_error(self, tmp_path, monkeypatch):
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        x = np.random.default_rng(23).normal(size=(800, 2))
        data = make_slide([(x, np.resize(["A", "other"], len(x)), "t")] * 3)
        det = DetectorSpherical(memory_budget_bytes=4 << 20).setup_data(
            data, scratch_dir=tmp_path / "unused"
        )
        with pytest.raises(MemoryError, match="Cell '0': Feature matrix"):
            list(det.iter_statistics(features="A", n_jobs=2))
        with pytest.raises(MemoryError, match="fewer workers"):
            det.compute_qstat(["A"], n_jobs=2, memory_budget_bytes="1 MiB")
        assert not list(tmp_path.iterdir())

    def test_auto_workers_scale_to_sampled_results_and_keep_all_cells(self, monkeypatch):
        from types import SimpleNamespace

        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 8)
        cells = [SimpleNamespace(cell_id=i, _rows=np.empty(20, dtype="u1")) for i in range(5)]

        def estimate(cell):
            return 7 << 20

        jobs, available, items = spherical_parallel.scoring_inputs(
            iter(cells), "auto", 128 << 20, estimate=estimate, batch_size=1
        )
        assert jobs == 1 and available < 128 << 20
        assert [c.cell_id for c in items] == list(range(5))
        _, _, items = spherical_parallel.scoring_inputs(
            iter(cells), 2, 128 << 20, estimate=estimate, batch_size=1
        )
        with pytest.raises(MemoryError, match="parallel allowance"):
            next(items)

    def test_spherical_workspace_limits(self, monkeypatch):
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 8)
        for value in ["auto", -1]:
            assert spherical_parallel.scoring_workspace(value, 64 << 20) == (1, 64 << 20, 0)
            assert spherical_parallel.scoring_workspace(value, 128 << 20) == (2, 40 << 20, 4 << 20)
        assert spherical_parallel.scoring_workspace(np.int64(15), 512 << 20)[0] == 8
        for invalid in [0, -2, True, 1.2, "2", "all"]:
            with pytest.raises(ValueError, match="n_jobs"):
                spherical_parallel.scoring_workspace(invalid, 64 << 20)
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 128)
        monkeypatch.setattr("sonic.spherical._parallel.sys.platform", "win32")
        assert spherical_parallel.scoring_workspace(100, 128 << 20)[0] == 61

    @pytest.mark.parametrize("n_jobs", [1, 2])
    @pytest.mark.parametrize("test", ["Q", "R"])
    def test_call_budget_overrides_constructor(self, test, n_jobs, tmp_path, monkeypatch):
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        x = np.random.default_rng(27).normal(size=(800, 2))
        data = make_slide([(x, np.resize(["A", "B"], len(x)), "t")])
        det = DetectorSpherical(memory_budget_bytes="1 MiB").setup_data(
            data, cell_ordered=True, scratch_dir=tmp_path / "unused"
        )
        compute = det.compute_qstat if test == "Q" else det.compute_rstat
        panel = ["A"] if test == "Q" else ["A", "B"]
        reference = compute(panel, memory_budget_bytes=8 << 20)
        actual = compute(panel, memory_budget_bytes="8 mib", n_jobs=n_jobs)
        pd.testing.assert_frame_equal(actual, reference)
        with pytest.raises(MemoryError, match="Cell '0'"):
            compute(panel)
        with pytest.raises(ValueError, match="memory_budget_bytes"):
            compute(panel, memory_budget_bytes=0)
        assert not list(tmp_path.iterdir())

    def test_budget_size_units_and_minimum(self):
        det = DetectorSpherical(memory_budget_bytes="1.5 MB").setup_data(
            make_slide([(np.eye(2), ["A", "B"], "t")])
        )
        assert det.kernel_params_["memory_budget_bytes"] == 1_500_000
        args = {"coords": [[0, 0], [1, 0]], "origin": [0, 0], "bandwidth": 1}
        assert (
            SphericalKernel(**args, memory_budget_bytes="1.5 MB").memory_budget_bytes == 1_500_000
        )
        for invalid in ("1 MB", "8 megas"):
            with pytest.raises(ValueError, match="memory_budget_bytes"):
                SphericalKernel(**args, memory_budget_bytes=invalid)
            with pytest.raises(ValueError, match="memory_budget_bytes"):
                DetectorSpherical(memory_budget_bytes=invalid)
            with pytest.raises(ValueError, match="memory_budget_bytes"):
                next(det.iter_statistics(features=["A"], memory_budget_bytes=invalid))

    def test_call_budget_bounds_unordered_reader(self):
        x = np.random.default_rng(412).normal(size=(27000, 2))
        data = make_slide([(x, np.resize(["A", "B"], len(x)), "t")] * 2)
        det = DetectorSpherical(
            order_weights=(1, 0, 0), quadrature_order=1, memory_budget_bytes=8 << 20
        ).setup_data(data)
        with pytest.raises(MemoryError, match="buffering transcript rows"):
            det.compute_qstat(["A"], memory_budget_bytes=1 << 20)
        baseline = det.compute_qstat(["A"], return_pval=False)
        det.setup_data(data, cell_ordered=True)
        ordered = det.compute_qstat(["A"], return_pval=False, memory_budget_bytes=4 << 20)
        pd.testing.assert_frame_equal(ordered, baseline)
        with pytest.raises(TypeError, match="on the detector or the statistics call"):
            det.setup_data(data, memory_budget_bytes="1024 KiB")

    @pytest.mark.parametrize("ordered", [False, True])
    def test_serial_budget_tracks_live_rows_in_either_cell_order(self, ordered, monkeypatch):
        rng = np.random.default_rng(67)
        cells = [(rng.normal(size=(n, 2)), np.resize(["A", "B"], n), "t") for n in (13_000, 16_000)]
        budgets = []
        serial_budget = spherical._serial_kernel_budget

        def measured(budget, *args):
            budgets.append(budget)
            return serial_budget(budget, *args)

        monkeypatch.setattr(spherical, "_serial_kernel_budget", measured)
        results = []
        for order in (cells, cells[::-1]):
            det = DetectorSpherical(
                memory_budget_bytes="2 MiB", order_weights=(1, 0, 0), quadrature_order=2
            ).setup_data(make_slide(order), cell_ordered=ordered)
            results.append(
                [
                    frame.statistic.item()
                    for frame in det.iter_statistics(features="A", n_jobs=1, return_pval=False)
                ]
            )
        np.testing.assert_allclose(results[0], results[1][::-1])
        if ordered:
            # The larger cell gets less kernel space whichever cell comes first.
            assert budgets[0] > budgets[1] and budgets[2] < budgets[3]
        else:
            # The reader releases each completed cell from the unordered buffer.
            assert budgets[0] < budgets[1] and budgets[2] < budgets[3]

    @pytest.mark.parametrize("ordered", [False, True])
    @pytest.mark.parametrize("groupby", [None, "type"])
    def test_pool_drains_for_large_cell_and_resumes_in_order(self, ordered, groupby, monkeypatch):
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        rng = np.random.default_rng(810)
        small = (rng.normal(size=(40, 2)), ["A", "B"] * 20, "t")
        large = (rng.normal(size=(60_000, 2)), ["A", "B"] * 30_000, "t")
        det = DetectorSpherical(
            memory_budget_bytes="8 MiB", order_weights=(1, 0, 0), quadrature_order=2
        ).setup_data(make_slide([small] * 6 + [large] + [small] * 6), cell_ordered=ordered)
        options = {"features": ["A"], "pairs": [("A", "B")], "return_pval": False}
        options["groupby"] = groupby
        expected = list(det.iter_statistics(**options, n_jobs=1))
        pools = []
        pool_results = spherical_parallel.BatchPool.results

        def tracked(self, *args):
            yield from pool_results(self, *args)
            pools.append(self.executor)

        monkeypatch.setattr(spherical_parallel.BatchPool, "results", tracked)
        actual = list(det.iter_statistics(**options, n_jobs=2))
        assert len(pools) >= 2 and all(pool is pools[0] for pool in pools)
        for serial, parallel in zip(expected, actual, strict=True):
            pd.testing.assert_frame_equal(serial, parallel, rtol=1e-12, atol=1e-13)

    def test_stream_fits_when_collected_table_or_groups_do_not(self):
        rng = np.random.default_rng(882)
        x = rng.normal(size=(40, 2))
        slide = make_slide([(x, ["A", "B"] * 20, f"type{i}") for i in range(120)])
        det = DetectorSpherical(quadrature_order=2).setup_data(slide, cell_ordered=True)
        options = {"features": ["A", "B"], "n_jobs": 1, "memory_budget_bytes": "2 MiB"}
        assert sum(len(f) for f in det.iter_statistics(**options)) == 240
        with pytest.raises(MemoryError, match="Collected statistics"):
            det.compute_qstat(**options)
        with pytest.raises(MemoryError, match="Group accumulators"):
            list(det.iter_statistics(groupby="type", **options))

    def test_oversized_parallel_cell_still_must_fit_serial_kernel(self, monkeypatch):
        monkeypatch.setattr("sonic.utils.os.cpu_count", lambda: 2)
        x = np.random.default_rng(27).normal(size=(7000, 2))
        data = make_slide([(x, np.resize(["A", "B"], len(x)), "t")] * 2)
        det = DetectorSpherical().setup_data(data, cell_ordered=True)
        with pytest.raises(MemoryError, match="Cell .*Feature matrix requires"):
            det.compute_qstat(["A"], n_jobs=2, memory_budget_bytes=6 << 20)

    @pytest.mark.parametrize(
        ("pairs", "message"),
        [
            ([("A", "A")], "Duplicate feature names"),
            ([("A", "B"), ("B", "A")], "Duplicate or reversed"),
            ([("A", 1)], "nonempty strings"),
        ],
    )
    def test_invalid_spherical_pairs(self, pairs, message):
        detector = DetectorSpherical(bandwidth=1.5).setup_data(
            make_slide([(np.eye(2), ["A", "B"], "t")])
        )
        with pytest.raises(ValueError, match=message):
            detector.compute_rstat(pairs=pairs)

    def test_explanation_maps_report_unimplemented_after_setup(self):
        coords = np.arange(12).reshape(6, 2)
        detector = DetectorSpherical().setup_data(make_slide([(coords, ["A", "B"] * 3, "T")]))
        for explain, features in [
            (detector.explain_qstat, ("A",)),
            (detector.explain_rstat, ("A", "B")),
        ]:
            with pytest.raises(NotImplementedError, match="DetectorSpherical.*explanation maps"):
                explain(*features)

    def test_data_api_aggregation_and_low_level_agreement(self, tmp_path):
        rng = np.random.default_rng(554)
        x = rng.normal(size=(110, 2))
        genes = np.array(["A"] * 20 + ["B"] * 30 + ["background"] * 60)
        data = make_slide([(x, genes, "t"), (x * 1.3, genes, "t"), (x, genes, "u")])
        path = tmp_path / "slide.zarr"
        data.write(path)
        det = Detector(path, backend="spherical").setup_data(path, cell_ordered=True)
        cell = det.compute_rstat(pairs=[("A", "B")])
        assert cell.attrs["spherical"]["bandwidth"] == 1.5
        grouped = det.compute_rstat(["A", "B"], groupby="type")
        t = grouped.set_index("group").loc["t"]
        assert t.n_cells == t.n_cells_seen == 2
        for name in ("R", "excess", "null_mean", "null_variance", "degree_2"):
            assert t[name] == pytest.approx(cell.iloc[:2][name].sum())
        assert 1 < t.effective_cells <= 2 and 0.5 <= t.max_variance_fraction < 1
        ref = cell.iloc[:2]
        idx = ref.null_variance.idxmax()
        assert t.max_variance_cell_id == ref.loc[idx, "cell_id"]
        assert t.max_variance_cell_n_molecules == len(x)
        assert pd.isna(t.max_concentrated_variance_cell_id)
        assert np.isnan(t.max_concentrated_variance_fraction)
        assert t.n_concentrated_cells == 0 and t.concentrated_variance_fraction == 0
        assert t.max_variance_cell_effective_sites == pytest.approx(ref.loc[idx, "effective_sites"])
        assert t.max_variance_fraction == pytest.approx(ref.null_variance.max() / t.null_variance)
        k = SphericalKernel(x, origin=[0, 0], bandwidth=1.5)
        q, p = spatial_q_test(
            sparse.csc_matrix(np.stack([genes == "A", genes == "B"], axis=1)),
            k,
            chunk_size=1,
        )
        qframe = det.compute_qstat(["A", "B", "absent"])
        assert qframe.Feature.tolist() == ["A", "B", "absent"] * 3
        assert qframe.attrs["spherical"]["min_cell_molecules"] == 1
        assert qframe.attrs["spherical"]["min_gene_count"] == 1
        np.testing.assert_allclose(q, qframe.Q[:2])
        np.testing.assert_allclose(p, qframe.P_value[:2])
        rr, rp = spatial_r_test(genes == "A", genes == "B", k)
        assert (rr, rp) == pytest.approx((cell.R[0], cell.P_value[0]))
        absent = qframe.loc[qframe.Feature.eq("absent")]
        assert absent.status.eq("below_min_gene_count").all() and absent.P_value.isna().all()
        assert absent.n_molecules.tolist() == [len(x)] * 3
        assert "P_value" not in det.compute_qstat(["A"], return_pval=False)
        assert list(det.compute_qstat([], groupby="type").Q) == []
        with pytest.raises(ValueError, match="binary"):
            spatial_q_test(np.linspace(0, 1, len(x)), k)
        with pytest.raises(ValueError, match="disjoint"):
            spatial_r_test(genes == "A", genes == "A", k)
        with pytest.raises(ValueError, match="original binary"):
            spatial_q_test(genes == "A", k, is_standardized=True)

    def test_group_variance_handles_constant_and_missing_labels(self):
        small = (np.eye(2), ["A", "B"], "mixed")
        rng = np.random.default_rng(31)
        large = (rng.normal(size=(40, 2)), ["A"] * 8 + ["B"] * 9 + ["other"] * 23, "mixed")
        det = DetectorSpherical(bandwidth=1.5).setup_data(
            make_slide([small, large, (*small[:2], "constant")])
        )
        cells = det.compute_qstat("A", return_pval=False).set_index("cell_id")
        groups = det.compute_qstat(["A", "absent"], groupby="type", return_pval=False)
        q = groups[groups.Feature == "A"].set_index("group")
        assert cells.loc["0", "effective_sites"] == pytest.approx(2)
        assert q.loc["mixed", "Q"] == pytest.approx(cells.loc[["0", "1"], "Q"].sum())
        assert q.loc["mixed", "null_variance"] == pytest.approx(cells.loc["1", "null_variance"])
        assert q.loc["mixed", "max_variance_fraction"] == pytest.approx(1)
        assert q.loc["constant", "null_variance"] == pytest.approx(0)
        assert np.isnan(q.loc["constant", "max_variance_fraction"])
        assert (
            groups.loc[groups.Feature.eq("absent"), "status"].tolist()
            == ["below_min_gene_count"] * 2
        )

    def test_single_cell_and_population_use_distinct_concentration_warnings(self):
        rng = np.random.default_rng(423)
        x = 1 + rng.normal(0, 0.002, (80, 2))
        x[:2] += [[16, 0], [-16, 0]]
        kernel = SphericalKernel(x, origin=(0, 0), bandwidth=1.5)
        assert kernel.concentrated_sites is True
        genes = np.array(["A"] * 2 + ["B"] * 76 + ["C", "other"])
        a, b, c = genes == "A", genes == "B", genes == "C"

        with pytest.warns(RuntimeWarning, match="Concentrated molecule sites") as caught:
            _, p_q = spatial_q_test(np.column_stack([a, b]), kernel)
        assert len(caught) == 1
        with pytest.warns(RuntimeWarning, match="Concentrated molecule sites"):
            _, p_r = spatial_r_test(a, b, kernel)
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            spatial_q_test(a, kernel, return_pval=False)
            spatial_r_test(a, b, kernel, return_pval=False)
            _, exact = spatial_q_test(c, kernel)
            _, exact_r = spatial_r_test(c, ~c, kernel)
        assert np.isfinite([*p_q, p_r, exact, exact_r]).all()

        det = DetectorSpherical(bandwidth=1.5).setup_data(make_slide([(x, genes, "t")]))
        for options, flag, message in [
            ({}, "concentrated_sites", "Concentrated molecule sites"),
            (
                {"groupby": "type"},
                "high_variance_share_from_concentrated_cells",
                "Cells with concentrated molecule sites",
            ),
        ]:
            with pytest.warns(RuntimeWarning, match=message) as caught:
                rows = next(det.iter_statistics(features=["A", "C"], pairs=[("A", "B")], **options))
            assert len(caught) == 1
            assert rows.status.tolist() == [flag, "ok", flag]
            assert rows.calibration.tolist() == ["analytical", "exact", "analytical"]
            np.testing.assert_allclose(rows.P_value, [p_q[0], exact, p_r])

    @pytest.mark.parametrize("sites", [1, 2, 4])
    def test_dominant_cell_warns_and_keeps_group_pvalue(self, sites):
        rng = np.random.default_rng(54932)
        n = 80
        x = 1 + rng.normal(0, 0.002, (n, 2))
        x[:sites] += np.array([[16, 0], [-16, 0], [0, 16], [0, -16]])[:sites]
        genes = ["A"] * 2 + ["B"] * (n - 4) + ["other"] * 2
        group = [(x, genes, "t")] + [
            (rng.normal(size=(n, 2)), ["A"] * 8 + ["B"] * 9 + ["other"] * 63, "t")
            for _ in range(11)
        ]
        det = DetectorSpherical(bandwidth=1.5).setup_data(make_slide(group))
        with pytest.warns(RuntimeWarning, match="Cells with concentrated molecule sites") as caught:
            rows = next(det.iter_statistics(features=["A"], pairs=[("A", "B")], groupby="type"))
        assert len(caught) == 1
        assert (rows.calibration == "analytical").all() and (
            rows.status == "high_variance_share_from_concentrated_cells"
        ).all()
        assert rows.P_value.between(0, 1).all() and rows.P_adj.between(0, 1).all()
        assert (rows.n_concentrated_cells == 1).all() and (
            rows.n_variable_cells == len(group)
        ).all()
        np.testing.assert_allclose(rows.concentrated_variance_fraction, rows.max_variance_fraction)
        assert (rows.max_variance_cell_id == "0").all()
        assert (rows.max_variance_fraction > 0.25).all()
        assert (rows.max_concentrated_variance_cell_id == rows.max_variance_cell_id).all()
        np.testing.assert_allclose(
            rows.max_concentrated_variance_fraction, rows.max_variance_fraction
        )

    def test_collective_concentration_warns_for_balanced_cells(self):
        rng = np.random.default_rng(224)
        cells = []
        for _ in range(2):
            x = 1 + rng.normal(0, 0.002, (80, 2))
            x[0, 0] += 16
            cells.append((x, ["A", "other"] + ["B"] * 78, "type"))
        det = DetectorSpherical(bandwidth=1.5).setup_data(make_slide(cells))
        with pytest.warns(RuntimeWarning, match="Cells with concentrated molecule sites"):
            row = det.compute_rstat(pairs=[("A", "B")], groupby="type").iloc[0]
        assert row.n_variable_cells == row.n_concentrated_cells == 2
        assert row.max_variance_fraction < 2 / 3
        assert row.concentrated_variance_fraction == pytest.approx(1.0)
        assert (
            row.status == "high_variance_share_from_concentrated_cells"
            and np.isfinite(row.P_value)
            and np.isfinite(row.P_adj)
        )

    def test_detector_factor_limit_and_retry(self, tmp_path):
        rng = np.random.default_rng(227)
        x = rng.normal(size=(1400, 3))
        genes = ["rare"] + ["other"] * 7 + ["bg"] * 1392
        data = make_slide([(x, genes, "t"), (np.ones((6, 3)), ["rare"] * 2 + ["other"] * 4, "t")])

        def detect(budget):
            det = DetectorSpherical(bandwidth=1.5, memory_budget_bytes=budget).setup_data(
                data, dimension=3, scratch_dir=tmp_path
            )
            return det.compute_rstat(pairs=[("rare", "other")])

        # At 32 nodes the 3D factor has 288 columns and gets half the budget.
        factor_bytes = len(x) * 288 * 8
        minimum = 2 * factor_bytes
        with pytest.raises(
            MemoryError, match=f"Cell '0': Feature matrix requires {factor_bytes} bytes"
        ) as error:
            detect(minimum - 1)
        assert f"memory_budget_bytes to at least {minimum} bytes" in str(error.value)
        assert not list(tmp_path.iterdir())

        exact = detect(2 * minimum)
        large = detect(64 << 20)
        np.testing.assert_allclose(exact.P_value, large.P_value, equal_nan=True)
        assert exact.status.tolist() == ["sparse", "degenerate_support"]
        assert not list(tmp_path.iterdir())

    def test_grouped_detector_feature_sums_limit(self):
        x = np.random.default_rng(50).normal(size=(1200, 2))
        genes = [f"g{i}" for i in range(len(x))]
        data = make_slide([(x, genes, "t")])
        det = DetectorSpherical(quadrature_order=128, memory_budget_bytes="32 MiB").setup_data(data)
        sum_bytes = len(genes) * 5 * 128 * 8
        with pytest.raises(
            MemoryError, match=f"Cell '0': Feature-sum matrix requires {sum_bytes} bytes"
        ):
            det.compute_qstat(groupby="type", return_pval=False)
        assert np.isfinite(det.compute_qstat(["g0"], groupby="type", return_pval=False).Q.iloc[0])


class TestPerCellStatistics:
    @pytest.mark.parametrize(
        "features,pairs,n_jobs",
        [
            (None, (), 1),
            ((), [("A", "B"), ("A", "absent"), ("B", "C")], 1),
            (["A", "B", "absent"], [("B", "A"), ("A", "C"), ("C", "absent")], 2),
        ],
    )
    def test_stream_and_store_match_joint_grouped_detector(
        self, tmp_path, monkeypatch, features, pairs, n_jobs
    ):
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)
        monkeypatch.setattr("sonic.spherical._store._BATCH_ROWS", 3)
        rng = np.random.default_rng(116)
        mixed = rng.normal(size=(80, 2))
        spike = 1 + rng.normal(0, 0.002, size=(80, 2))
        spike[0] += 16
        cells = [
            (mixed, ["A"] * 21 + ["B"] * 59, "t"),
            (spike, ["B"] * 79 + ["A"], "u"),
            (spike, ["B"] * 79 + ["A"], "t"),
            (spike, ["B"] * 79 + ["A"], "t"),
            (mixed, ["A"] * 80, "t"),  # no qualifying Q test
            (np.zeros((8, 2)), ["A", "B"] * 4, "t"),  # degenerate support
            (np.eye(2), ["A", "B"], "v"),  # constant null
            (
                np.vstack((mixed[:25] - 4, mixed[:25] - 4, mixed[:30] + 4)),
                ["A"] * 25 + ["B"] * 25 + ["C"] * 30,
                "t",
            ),  # positive R for A/B
            (mixed[:1], ["A"], "w"),  # below the cell minimum
        ]
        slide = make_slide(cells)
        detector = DetectorSpherical().setup_data(slide, min_cell_molecules=2)
        store = tmp_path / "saved"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            options = {"features": features, "pairs": pairs, "n_jobs": n_jobs}
            detector.write_per_cell_statistics(store, **options)
            stream = list(detector.iter_statistics(**options, for_aggregation=True))
            cell_scores = pd.concat(detector.iter_statistics(**options), ignore_index=True)
        saved = pd.read_parquet(store / "statistics.parquet")
        ordinary = [c for c in saved if c in cell_scores]
        pd.testing.assert_frame_equal(saved[ordinary], cell_scores[ordinary], check_exact=False)
        if pairs:
            signed = saved.loc[
                (saved.test == "R")
                & saved.Feature_1.isin(["A", "B"])
                & saved.Feature_2.isin(["A", "B"]),
                "statistic",
            ]
            assert signed.min() < 0 < signed.max()
        roster = pd.read_parquet(store / "cells.parquet")
        assert list(roster.cell_id) == [str(i) for i in range(8)]
        assert roster.loc[4, "n_rows"] == (0 if features is None else len(features)) + len(pairs)

        for labels in ([c[2] for c in cells], ["all"] * len(cells)):
            slide.tables["cells"].obs["regroup"] = labels
            annot = slide.tables["cells"].obs["regroup"].iloc[::-1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                expected = pd.concat(
                    detector.iter_statistics(
                        features=features, pairs=pairs, groupby="regroup", n_jobs=1
                    ),
                    ignore_index=True,
                )
                with monkeypatch.context() as m:
                    m.setattr(
                        spherical, "SphericalKernel", lambda *a, **kw: pytest.fail("rebuilt kernel")
                    )
                    m.setattr(
                        spherical,
                        "iter_spatial_cells",
                        lambda *a, **kw: pytest.fail("read transcripts"),
                    )
                    for source in (store, iter(stream)):
                        actual = DetectorSpherical.aggregate_statistics(source, groupby=annot)
                        pd.testing.assert_frame_equal(expected, actual, rtol=2e-12, atol=1e-14)
                        assert expected.attrs == actual.attrs
                    if pairs and labels[1] == "u":
                        exact = actual.query("group == 'u' and test == 'R' and n_cells == 1")
                        assert "exact" in exact.calibration.values

        with pytest.raises(ValueError, match="Missing group"):
            DetectorSpherical.aggregate_statistics(store, groupby=annot.drop("4"))
        with pytest.raises(ValueError, match="unique"):
            DetectorSpherical.aggregate_statistics(store, groupby=pd.concat([annot, annot]))
        with pytest.raises(ValueError, match="Duplicate cell ID"):
            detector.aggregate_statistics([stream[0], stream[0]], groupby=annot)
        with pytest.raises(ValueError, match="different detector runs"):
            detector.aggregate_statistics(
                [stream[0], next(detector.iter_statistics(**options, for_aggregation=True))],
                groupby=annot,
            )
        with pytest.raises(ValueError, match="intact per-cell frames"):
            detector.aggregate_statistics([cell_scores], groupby=annot)
        with pytest.raises(FileExistsError):
            detector.write_per_cell_statistics(store)

    @pytest.mark.parametrize("options", [{"groupby": "type"}, {"return_pval": False}])
    def test_require_per_cell_calibration(self, options):
        slide = make_slide([(np.eye(2), ["A", "B"], "t")])
        det = DetectorSpherical().setup_data(slide)
        with pytest.raises(ValueError, match="for_aggregation requires"):
            list(det.iter_statistics(features=None, for_aggregation=True, **options))

    def test_numeric_cell_ids_round_trip_under_partition_like_path(self, tmp_path):
        coords = np.random.default_rng(83).normal(size=(12, 2))
        slide = make_slide([(coords, ["A", "B"] * 6, "t")])
        points = slide.points["transcripts"]
        points["cell_index"] = points["cell_index"].astype("int32")
        obs = slide.tables["cells"].obs
        obs["cell_index"] = np.array([0], dtype=np.int32)
        det = DetectorSpherical().setup_data(slide)
        store = tmp_path / "cell_id=abc" / "saved"
        det.write_per_cell_statistics(store, features=None, n_jobs=1)
        by_type = det.aggregate_statistics(store, groupby=obs.set_index("cell_index")["type"])
        expected = pd.concat(
            det.iter_statistics(features=None, groupby="type", n_jobs=1), ignore_index=True
        )
        assert expected.max_variance_cell_id.dtype == np.int32
        pd.testing.assert_frame_equal(by_type, expected)

    @pytest.mark.parametrize(
        "options,expected_key,expected_cutoff,expected_count",
        [
            ({}, None, None, 12),
            ({"min_qv": 30}, None, None, 12),
            ({"qv_key": "quality"}, "quality", 20, 9),
            ({"qv_key": "quality", "min_qv": 30}, "quality", 30, 6),
        ],
    )
    def test_saved_transcript_quality_filter(
        self, tmp_path, options, expected_key, expected_cutoff, expected_count
    ):
        coords = np.random.default_rng(84).normal(size=(12, 2))
        slide = make_slide([(coords, ["A", "B", "C", "D"] * 3, "t")])
        points = slide.points["transcripts"]
        points["quality"] = points.feature_name.map(
            {"A": 30, "B": 30, "C": 20, "D": 10}, meta=("quality", "int64")
        )
        det = DetectorSpherical().setup_data(slide, **options)
        store = tmp_path / "saved"
        det.write_per_cell_statistics(store, features="A", n_jobs=1)
        grouped = det.aggregate_statistics(store, groupby=slide.tables["cells"].obs["type"])
        settings = grouped.attrs["spherical"]
        assert (settings["qv_key"], settings["min_qv"]) == (expected_key, expected_cutoff)
        assert grouped.n_molecules.to_list() == [expected_count]

    def test_empty_saved_q_and_failed_write(self, tmp_path):
        slide = make_slide([(np.eye(2), ["A", "B"], "t")])
        det = DetectorSpherical().setup_data(slide, min_cell_molecules=3)
        labels = slide.tables["cells"].obs["type"]
        for i, features in enumerate((None, [])):
            if i:
                det.setup_data(slide)
            path = tmp_path / str(i)
            det.write_per_cell_statistics(path, features=features)
            result = det.aggregate_statistics(path, groupby=labels)
            streamed = det.aggregate_statistics(
                det.iter_statistics(features=features, for_aggregation=True), groupby=labels
            )
            pd.testing.assert_frame_equal(result, streamed)
            assert result.attrs == streamed.attrs
            assert result.empty and {"test", "Feature_1", "Feature_2", "statistic", "P_adj"} <= set(
                result
            )
            assert len(pd.read_parquet(path / "cells.parquet")) == i
        (tmp_path / "0" / "statistics.parquet").replace(tmp_path / "1" / "statistics.parquet")
        with pytest.raises(ValueError, match="matching SONIC per-cell statistics tables"):
            det.aggregate_statistics(tmp_path / "1", groupby=labels)
        det.setup_data(slide, annotations=["missing"])
        with pytest.raises(ValueError, match="missing columns"):
            det.write_per_cell_statistics(tmp_path / "failed")
        assert not (tmp_path / "failed").exists()


class TestFixedCountCalibration:
    @pytest.mark.parametrize("d", [2, 3])
    def test_exhaustive_moments_and_exact_tails(self, d):
        n = 7
        x = np.random.default_rng(879).normal(size=(n, d))
        genes = np.array(["A", "B", "C", "C", "D", "D", "D"])
        det = DetectorSpherical(bandwidth=1.5).setup_data(
            make_slide([(x, genes, "one")]), dimension=d
        )
        q, r = next(
            det.iter_statistics(features=["A", "C"], pairs=[("A", "B"), ("C", "D")])
        ).groupby("test")
        k = dense(x, 1.5, 32)

        def v(a):
            return a * (n - a) / (n * (n - 1))

        for test, rows in (q, r):
            for _, row in rows.iterrows():
                a, b = int(row.count_1), int(row.count_2)
                ref = []
                for left in combinations(range(n), a):
                    if test == "Q":
                        ref.append(k[np.ix_(left, left)].sum() / v(a))
                    else:
                        for right in combinations(sorted(set(range(n)) - set(left)), b):
                            ref.append(k[np.ix_(left, right)].sum() / np.sqrt(v(a) * v(b)))
                ref = np.array(ref)
                assert ref.mean() == pytest.approx(row.null_mean, abs=2e-12)
                assert ref.var() == pytest.approx(row.null_variance, abs=2e-12)
                assert row.statistic == pytest.approx(sum(row[f"degree_{i}"] for i in range(3)))
                if test == "Q" and a == 1:
                    assert row.P_value == pytest.approx((ref >= row.statistic - 1e-12).mean())
                    assert row.calibration == "exact"
                elif test == "R" and a == b == 1:
                    # These seven sites have broad spatial support despite the small cell size.
                    assert row.effective_sites > n / 4
                    assert row.status == "sparse" and np.isfinite(row.P_value)

    @pytest.mark.parametrize("perturbation", [0.0, 1e-6])
    def test_nearly_tied_singleton_scores(self, perturbation):
        n = 64
        angle = np.arange(n) * (2 * np.pi / n)
        x = np.column_stack([np.cos(angle), np.sin(angle)])
        x[0] *= 1 + perturbation
        k = SphericalKernel(x, origin=(0, 0), bandwidth=1.5)
        # Enumerate all placements using scores alone, independently of calibration.
        q = spatial_q_test(np.eye(n), k, return_pval=False)
        a = np.arange(n) == q.argmax()
        genes = np.where(a, "A", "B")
        det = DetectorSpherical().setup_data(make_slide([(x, genes, "t")]))
        target = q.max() - 1
        for test, group in (("Q", None), ("R", "type")):
            if test == "Q":
                row = det.compute_qstat("A", groupby=group).iloc[0]
                expected = (q >= q.max() - 1e-12).mean()
            else:
                row = det.compute_rstat(pairs=[("B", "A")], groupby=group).iloc[0]
                expected = (abs(q - 1) >= abs(target) - 1e-12).mean()
            assert row.P_value == pytest.approx(expected)
            if perturbation:
                assert 0 < expected < 1 and 0 < row.null_variance < 1e-13
                assert row.null_variance == pytest.approx(q.var(), rel=1e-6, abs=0)
                assert row.calibration == "exact"
            else:
                assert row.null_variance == 0 and row.calibration == "constant"

    def test_noncomplementary_singletons_use_sparse_r_calibration(self):
        n = 30
        angle = 2 * np.pi * np.arange(n) / n
        coords = np.column_stack([np.cos(angle), np.sin(angle)])
        genes = ["A", "B"] + ["background"] * (n - 2)
        det = DetectorSpherical(bandwidth=1.5).setup_data(make_slide([(coords, genes, "t")]))
        rows = det.compute_rstat(pairs=[("A", "B"), ("A", "background"), ("background", "B")])
        assert (rows.calibration == "analytical").all()
        assert (rows.status == "sparse").all()
        assert rows.P_value.between(0, 1).all()

    @pytest.mark.parametrize("d", [2, 3])
    def test_complementary_singleton_and_constant_null(self, d):
        x = np.random.default_rng(117).normal(size=(12, d))
        k = SphericalKernel(x, origin=np.zeros(d), bandwidth=1.5)
        a = np.arange(len(x)) == 2
        q, pq = spatial_q_test(a, k)
        qc, pc = spatial_q_test(~a, k)
        r, pr = spatial_r_test(a, ~a, k)
        scores = len(a) * np.diag(dense(x, 1.5, k.quadrature_order))
        assert (qc, pc) == pytest.approx((q, pq))
        assert r == pytest.approx(-q)
        assert pr == pytest.approx((abs(scores - 1) >= abs(q - 1) - 1e-12).mean())
        k = SphericalKernel(x[:2], origin=np.zeros(d), bandwidth=1.5)
        assert spatial_q_test(np.array([0, 1]), k) == pytest.approx((1.0, 1.0))

    def test_concentration_status_takes_priority_over_dominant_singleton(self):
        rng = np.random.default_rng(422)
        x = 1 + rng.normal(0, 0.002, (80, 2))
        x[0, 0] += 16
        cells = [
            (x, ["A"] + ["other"] * 79, "t"),
            (rng.normal(size=(80, 2)), ["A"] * 8 + ["other"] * 72, "t"),
        ]
        det = DetectorSpherical(bandwidth=1.5).setup_data(make_slide(cells))
        with pytest.warns(RuntimeWarning, match="Cells with concentrated molecule sites"):
            row = det.compute_qstat(["A"], groupby="type").iloc[0]
        assert (
            row.status == "high_variance_share_from_concentrated_cells"
            and row.dominant_singleton
            and row.calibration == "analytical"
            and np.isfinite(row.P_value)
        )

    def test_fixed_count_calibration_detects_weak_localization_and_keeps_null_rate(self):
        rng = np.random.default_rng(34781)
        x = rng.normal(size=(100, 2)) * 2
        k = SphericalKernel(x, origin=[0, 0], bandwidth=1.5)
        radial = -np.linalg.norm(x, axis=1)
        radial = (radial - radial.mean()) / radial.std()
        rates = []
        for beta in (0.0, 0.4):
            race = rng.gumbel(size=(len(x), 2048)) + beta * radial[:, None]
            labels = race >= np.partition(race, -10, axis=0)[-10]
            _, p = spatial_q_test(labels, k, chunk_size=128)
            rates.append((p <= 0.05).mean())
        assert 0.03 < rates[0] < 0.07 and rates[1] > rates[0] + 0.025

    @pytest.mark.parametrize("test", [0, 1])
    @pytest.mark.parametrize("pattern", ["ordinary", "singleton", "tie"])
    def test_fixed_count_merge_matches_ordered_cells(self, test, pattern):
        from sonic.spherical._calibration import FixedCountSum

        rng = np.random.default_rng(438)
        normal = rng.normal(size=(80, 2))
        isolated = 1 + rng.normal(0, 0.002, size=(80, 2))
        isolated[0, 0] += 16
        ordinary = SphericalKernel(normal, origin=(0, 0), bandwidth=1.5)
        spike = SphericalKernel(isolated, origin=(0, 0), bandwidth=1.5)
        cells = [
            ordinary,
            spike if pattern != "ordinary" else ordinary,
            spike if pattern == "tie" else ordinary,
        ]

        def batch(indices):
            summary = FixedCountSum(test, population=True, return_pval=True)
            for i in indices:
                kernel = cells[i]
                a = 1 if kernel is spike else 9
                # Complementary labels have an exact singleton law for both tests.
                b = kernel.n - a
                left = kernel._factor[:a].sum(axis=0)
                right = kernel._factor[a:].sum(axis=0)
                parts = (
                    kernel._components(a, left, b, right) if test else kernel._components(a, left)
                )
                summary.add(kernel, a, b, parts, cell_id=i)
            return summary

        expected = batch(range(3)).result()
        assert expected["calibration"] == "analytical"
        assert expected["max_variance_cell_id"] == (0 if pattern == "ordinary" else 1)
        for split in range(4):
            first, second = batch(range(split)), batch(range(split, 3))
            first.merge(second)
            pd.testing.assert_series_equal(pd.Series(first.result()), pd.Series(expected))

    @pytest.mark.parametrize("order", [(0, 1, 2), (2, 0, 1), (0, 2, 1)])
    def test_concentrated_cell_rank_is_independent_of_overall_rank(self, order):
        from sonic.spherical._calibration import FixedCountSum

        rng = np.random.default_rng(453)
        ordinary = SphericalKernel(rng.normal(size=(80, 2)), origin=(0, 0), bandwidth=1.5)
        coords = 1 + 0.002 * rng.normal(size=(80, 2))
        coords[:2] += [[16, 0], [-16, 0]]
        concentrated = SphericalKernel(coords, origin=(0, 0), bandwidth=1.5)

        def batch(indices):
            group = FixedCountSum(0, population=True, return_pval=True)
            for idx in indices:
                kernel, a = (ordinary, 2) if idx == 2 else (concentrated, 40)
                score = kernel._components(a, kernel._factor[:a].sum(axis=0))
                group.add(kernel, a, 80 - a, score, cell_id=idx)
            return group

        pair = batch([0, 2]).result()
        assert 0.25 < pair["concentrated_variance_fraction"] < 2 / 3
        assert pair["status"] == "ok"
        row = batch(order).result()
        assert row["status"] == "high_variance_share_from_concentrated_cells" and np.isfinite(
            row["P_value"]
        )
        assert row["max_variance_cell_id"] == 2
        assert row["max_concentrated_variance_cell_id"] == 0
        assert row["n_concentrated_cells"] == 2 and row["n_variable_cells"] == 3
        assert row["concentrated_variance_fraction"] == pytest.approx(
            2 * row["max_concentrated_variance_fraction"]
        )
        assert row["max_concentrated_variance_fraction"] == pytest.approx(
            batch([0]).result()["null_variance"] / row["null_variance"]
        )
        for split in range(4):
            first = batch(order[:split])
            first.merge(batch(order[split:]))
            pd.testing.assert_series_equal(pd.Series(first.result()), pd.Series(row))

    @pytest.mark.parametrize("m, cutoff", [(2, 2 / 3), (3, 0.5), (6, 2 / 7), (7, 0.25), (12, 0.25)])
    def test_variance_share_cutoff(self, m, cutoff):
        from sonic.spherical._calibration import _large_variance_share

        assert not _large_variance_share(cutoff, m)
        assert not _large_variance_share(np.nextafter(cutoff, 1), m)
        assert _large_variance_share(cutoff + 1e-8, m)

    @pytest.mark.parametrize("n_jobs", [1, 2])
    def test_grouped_singleton_uses_analytical_tail_and_size_aware_flag(self, n_jobs, monkeypatch):
        monkeypatch.setattr(spherical, "_BATCH_CELLS", 1)

        from sonic.spherical._calibration import cell_model, signed_tail

        n = 64
        x = np.random.default_rng(97).normal(size=(n, 2))
        angles = 2 * np.pi * np.arange(n) / n
        angles[0] += 0.01
        ring = np.column_stack((np.cos(angles), np.sin(angles)))
        genes = ["A"] + ["B"] * (n - 1)
        cells = [(x, genes, "single"), (x, genes, "balanced"), (x, genes, "balanced")]
        for group in ("high1", "high2"):
            cells.extend([(ring, genes, group), (x, genes, group)])
        detector = DetectorSpherical().setup_data(make_slide(cells))
        options = {"features": ["A"], "pairs": [("A", "B")], "groupby": "type"}
        with pytest.warns(RuntimeWarning, match="singleton label") as caught:
            rows = pd.concat(detector.iter_statistics(**options, n_jobs=n_jobs)).set_index("group")
        assert len(caught) == 1
        assert rows.loc["single"].calibration.eq("exact").all()
        assert not rows.loc["single"].dominant_singleton.any()
        assert rows.loc["balanced"].calibration.eq("analytical").all()
        assert rows.loc["balanced"].status.eq("ok").all()
        np.testing.assert_allclose(rows.loc["balanced"].max_variance_fraction, 0.5)
        assert not rows.loc["balanced"].dominant_singleton.any()
        assert rows.loc["high1"].max_variance_fraction.gt(2 / 3).all()
        assert rows.loc["high1"].dominant_singleton.all()
        assert rows.loc["high1"].status.eq("dominant_singleton").all()
        assert rows.loc["high1"].calibration.eq("analytical").all()

        moments = np.zeros((2, 3))
        for coords in (ring, x):
            kernel = SphericalKernel(coords, origin=(0, 0), bandwidth=1.5)
            _, d, f, shape, _ = kernel._geometry
            moments += cell_model(n, 1, n - 1, d, f, shape, kernel._singleton_variance)[1]
        for row in rows.loc["high1"].itertuples():
            tail = signed_tail(moments, int(row.test == "R"))
            if row.test == "Q":
                expected = tail(row.excess)[0]
            else:
                expected = tail(abs(row.excess))[0] + tail(-abs(row.excess))[1]
            assert row.P_value == pytest.approx(expected)
            assert row.P_adj == pytest.approx(expected)

        scores = pd.concat(
            detector.iter_statistics(**options, return_pval=False, n_jobs=n_jobs)
        ).set_index("group")
        np.testing.assert_array_equal(scores.dominant_singleton, rows.dominant_singleton)

    def test_fixed_count_merge_checks_settings_before_updating(self):
        from sonic.spherical._calibration import FixedCountSum

        acc = FixedCountSum(0, population=True, return_pval=False)
        acc.note_degenerate_support()
        empty = FixedCountSum(0, population=True, return_pval=False)
        empty.merge(acc)
        assert empty.result()["status"] == "degenerate_support"
        for settings in [(1, True, False), (0, False, False), (0, True, True)]:
            test, population, return_pval = settings
            other = FixedCountSum(test, population=population, return_pval=return_pval)
            with pytest.raises(ValueError, match="settings"):
                acc.merge(other)
        with pytest.raises(ValueError, match="itself"):
            acc.merge(acc)
        assert acc.result()["n_cells"] == 0

    def test_fixed_count_checkpoint_round_trip(self):
        import pickle

        from sonic.spherical._calibration import FixedCountSum

        rng = np.random.default_rng(54)
        coords = 1 + 0.002 * rng.normal(size=(80, 2))
        coords[:2] += [[16, 0], [-16, 0]]
        kernel = SphericalKernel(coords, origin=(0, 0), bandwidth=1.5)
        group = FixedCountSum(0, population=True, return_pval=True)
        parts = kernel._components(2, kernel._factor[:2].sum(axis=0))
        for cell_id in (0, 1):
            group.add(kernel, 2, 78, parts, cell_id=cell_id)
        row = group.result()
        pd.testing.assert_series_equal(
            pd.Series(pickle.loads(pickle.dumps(group)).result()), pd.Series(row)
        )

    def test_fixed_count_checkpoint_requires_every_initialized_attribute(self):
        import pickle

        from sonic.spherical._calibration import FixedCountSum

        for field in vars(FixedCountSum(0, population=True, return_pval=True)):
            summary = FixedCountSum(0, population=True, return_pval=True)
            delattr(summary, field)
            with pytest.raises(ValueError, match=rf"missing required attributes {field}\."):
                pickle.loads(pickle.dumps(summary))

    @pytest.mark.parametrize("legacy", ["grouped", "maxima_only", "missing_total", "unknown_count"])
    def test_fixed_count_rejects_stale_checkpoints(self, legacy):
        import pickle

        from sonic.spherical._calibration import FixedCountSum

        summary = FixedCountSum(0, population=True, return_pval=True)
        state = vars(summary)
        if legacy == "grouped":
            state.clear()
            state.update(grouped=True, test=0, return_pval=True)
        elif legacy == "maxima_only":
            del state["_max_concentrated_cell_id"]
            state["_max_other_concentrated_variance"] = 0.0
        elif legacy == "missing_total":
            del state["_concentrated_variance"]
        else:
            # An earlier reader could re-save an incomplete count as NaN.
            state["_n_concentrated_cells"] = np.nan
        with pytest.raises(
            ValueError, match=r"Stale FixedCountSum checkpoint.*Recompute this batch"
        ):
            pickle.loads(pickle.dumps(summary))
