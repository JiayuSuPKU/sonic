"""Tests for spherical cell data, harmonic bases, and transforms."""

import itertools
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from anndata import AnnData
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation
from scipy.special import jv, spherical_jn
from spatialdata import SpatialData
from spatialdata.models import PointsModel
from spatialdata.transformations import Scale
from threadpoolctl import threadpool_info

from sonic.spherical import CellSpectrum, SphericalTransform, iter_basis_orders, iter_spatial_cells
from sonic.spherical._parallel import ordered_batch_results
from sonic.spherical.basis import sph_harm_y


def _worker_thread_counts(_batch):
    return {pool["filepath"]: pool["num_threads"] for pool in threadpool_info()}


def test_spawned_batch_limits_native_threads(monkeypatch):
    # A spawned process imports this test module when it unpickles the first batch.
    for variable in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
    ):
        monkeypatch.setenv(variable, "4")
    (counts,) = ordered_batch_results(_worker_thread_counts, [None], n_jobs=2)
    if not counts:
        pytest.skip("No native thread pools visible to threadpoolctl")
    assert set(counts.values()) == {1}, counts


def cell(dimension=3, n=120, seed=3):
    rng = np.random.default_rng(seed)
    points = rng.normal(size=(n, dimension))
    labels = np.tile(["a", "b", "c"], (n + 2) // 3)[:n]
    return {
        "coords": points,
        "labels": labels,
        "origin": np.zeros(dimension),
        "origin_kind": "nuclear",
    }


def transform(dimension=3, **kwargs):
    return SphericalTransform(
        [0, 0.08, 0.2],
        dimension=dimension,
        max_order=2,
        quadrature_order=3,
        min_label_count=1,
        **kwargs,
    )


def explicit_coefficients(points, labels, frequencies, dimension, max_order):
    r = np.linalg.norm(points, axis=1)
    theta = np.arctan2(points[:, 1], points[:, 0])
    signal = (labels == "a").astype(float)
    signal -= signal.mean()
    result = []
    if dimension == 2:
        for m in range(-max_order, max_order + 1):
            phi = jv(m, 2 * np.pi * r[:, None] * frequencies) * np.exp(-1j * m * theta[:, None])
            result.append(signal @ phi / len(points))
    else:
        colatitude = np.arccos(points[:, 2] / r)
        for ell in range(max_order + 1):
            for m in range(-ell, ell + 1):
                phi = (
                    spherical_jn(ell, 2 * np.pi * r[:, None] * frequencies)
                    * np.sqrt(4 * np.pi)
                    * sph_harm_y(ell, m, colatitude, theta).conj()[:, None]
                )
                result.append(signal @ phi / len(points))
    return np.column_stack(result)


class TestSpatialDataReader:
    @pytest.fixture
    def slide(self):
        frame = pd.DataFrame(
            {
                "x": [1.0, 2, 3, 4, 5, 6],
                "y": [2.0, 1, 1, 1, 2, 1],
                "z": np.arange(6.0),
                "cell_id": ["a", "b", "a", "b", "a", "b"],
                "gene": ["A", "A", "B", "B", "A", "A"],
                "qv": [30, 30, 30, 30, 2, 30],
            }
        )
        points = PointsModel.parse(
            frame,
            feature_key="gene",
            instance_key="cell_id",
            npartitions=3,
            transformations={"global": Scale([2, 3, 4], axes=("x", "y", "z"))},
        )
        table = AnnData(
            obs=pd.DataFrame(
                {
                    "cx": [1.0, 2],
                    "cy": [1.0, 2],
                    "cz": [0.0, 1.0],
                    "type": ["p", "q"],
                    "cell_id": ["a", "b"],
                },
                index=["row1", "row2"],
            )
        )
        return SpatialData(points={"transcripts": points}, tables={"cells": table})

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("backed", [False, True])
    def test_cross_partition_cell(self, slide, dimension, backed, tmp_path):
        source = slide
        if backed:
            source = tmp_path / "s.zarr"
            slide.write(source)
        cells = list(
            iter_spatial_cells(
                source,
                annotations=["type"],
                dimension=dimension,
                origin_columns=["cx", "cy", "cz"][:dimension],
                qv_key="qv",
            )
        )
        assert [len(c) for c in cells] == [2, 3] and cells[0].annotations == {"type": "p"}
        data = cells[0].transform_input()
        xyz = np.array([[2.0, 6, 0], [6, 3, 8]])[:, :dimension]
        np.testing.assert_allclose(data["coords"], xyz)
        assert data["labels"].tolist() == ["A", "B"]
        model = SphericalTransform(
            [0, 0.1, 0.2], dimension=dimension, max_order=1, min_label_count=1
        )
        measured = model.transform(**data)
        manual = model.transform(
            xyz, ["A", "B"], origin=[1.0, 1.0, 0.0][:dimension], origin_kind="nuclear"
        )
        np.testing.assert_allclose(measured.power, manual.power)

    @pytest.mark.parametrize("backed", [False, True])
    def test_selected_cell_and_qv_across_partitions(self, slide, backed, tmp_path):
        source = slide
        if backed:
            source = tmp_path / "s.zarr"
            slide.write(source)
        (cell,) = iter_spatial_cells(
            source, cell_ids=["a"], origin_columns=["cx", "cy"], qv_key="qv"
        )
        assert cell.cell_id == "a"
        assert cell.transform_input()["labels"].tolist() == ["A", "B"]

    @pytest.mark.parametrize(
        "budget, expected_rows", [("32 MiB", 65_536), ("128 MiB", 262_144), ("2 GiB", 262_144)]
    )
    def test_reader_decode_batch_limit(self, slide, budget, expected_rows):
        with patch("sonic.spherical.data._iter_transcript_frames", return_value=()) as read:
            list(iter_spatial_cells(slide, origin_columns=["cx", "cy"], memory_budget_bytes=budget))
        assert read.call_args.kwargs["batch_rows"] == expected_rows

    @pytest.mark.parametrize("backed", [False, True])
    def test_min_cell_molecules_after_quality_and_assembly(self, slide, backed, tmp_path):
        slide.tables["cells"].obs.loc["row1", "cx"] = np.nan
        source = slide
        if backed:
            source = tmp_path / "s.zarr"
            slide.write(source)
        # Cell a has two quality-passing transcripts and a missing centroid; b has three.
        (cell,) = iter_spatial_cells(
            source, origin_columns=["cx", "cy"], qv_key="qv", min_cell_molecules=3
        )
        assert cell.cell_id == "b" and cell.feature_counts().to_dict() == {"A": 2, "B": 1}
        with pytest.raises(ValueError, match="Invalid origin for cell a"):
            list(
                iter_spatial_cells(
                    source, origin_columns=["cx", "cy"], qv_key="qv", min_cell_molecules=2
                )
            )

    @pytest.mark.parametrize("invalid", [0, -1, 2.5, True])
    def test_invalid_min_cell_molecules(self, slide, invalid):
        with pytest.raises(ValueError, match="min_cell_molecules"):
            next(iter_spatial_cells(slide, min_cell_molecules=invalid))

    def test_cell_spanning_reader_blocks_stays_in_memory(self, tmp_path):
        n = 4100
        points = PointsModel.parse(
            pd.DataFrame(
                {
                    "x": np.arange(n, dtype=float),
                    "y": np.zeros(n),
                    "gene": np.where(np.arange(n) % 2, "A", "B"),
                    "cell_id": "c",
                }
            ),
            npartitions=4,
        )
        s = SpatialData(
            points={"transcripts": points},
            tables={"cells": AnnData(obs=pd.DataFrame({"cx": [0.0], "cy": [0.0]}, index=["c"]))},
        )
        for cell in iter_spatial_cells(
            s,
            cell_key="cell_id",
            feature_key="gene",
            origin_columns=["cx", "cy"],
            memory_budget_bytes="1 MiB",
            scratch_dir=tmp_path / "unused",
        ):
            with pytest.raises(MemoryError):
                cell.transform_input()
            chunks = list(cell.blocks())
            assert max(len(x) for x, _ in chunks) <= 2048
            np.testing.assert_array_equal(
                np.concatenate([x[:, 0] for x, _ in chunks]), np.arange(n)
            )
        assert not list(tmp_path.iterdir())

    def test_reader_budget_for_ordered_and_unordered_cells(self):
        from sonic.spherical.data import _group_cell_rows

        rows = [(0, b"abc"), (0, b"de"), (1, b"fgh")]
        keys = ["a", "b"]
        assert list(_group_cell_rows(rows, keys, True, 5)) == [(0, b"abcde"), (1, b"fgh")]
        with pytest.raises(MemoryError, match="Cell 'a'.*5 bytes"):
            list(_group_cell_rows(rows, keys, True, 4))
        with pytest.raises(MemoryError, match="Cell 'b'.*8 bytes"):
            list(_group_cell_rows(rows, keys, False, 7))
        assert list(_group_cell_rows(rows, keys, False, 8)) == [(0, b"abcde"), (1, b"fgh")]

    @pytest.mark.parametrize("backed", [False, True])
    def test_explicit_columns_override_point_metadata(self, slide, backed, tmp_path):
        frame = pd.DataFrame(
            {
                "x": [0.0, 1.0],
                "y": [0.0, 0.0],
                "gene": ["A", "B"],
                "cell_id": ["a", "b"],
                "feature_name": ["X", "Y"],
                "cell_index": ["row2", "row1"],
            }
        )
        slide.points["transcripts"] = PointsModel.parse(
            frame, feature_key="gene", instance_key="cell_id"
        )
        source = slide
        if backed:
            source = tmp_path / "s.zarr"
            slide.write(source)
        cells = iter_spatial_cells(
            source, cell_key="cell_index", feature_key="feature_name", origin_columns=["cx", "cy"]
        )
        assert {cell.cell_id: cell.feature_counts().to_dict() for cell in cells} == {
            "row1": {"Y": 1},
            "row2": {"X": 1},
        }

    def test_no_implicit_z_and_unordered_fast_path(self, slide):
        with pytest.raises(ValueError, match="missing columns"):
            list(
                iter_spatial_cells(
                    slide,
                    dimension=3,
                    origin_columns=["cx", "cy", "nucleus_centroid_z"],
                    cell_key="cell_id",
                )
            )
        with pytest.raises(ValueError, match="out of order"):
            list(
                iter_spatial_cells(
                    slide,
                    cell_key="cell_id",
                    feature_key="gene",
                    origin_columns=["cx", "cy"],
                    cell_ordered=True,
                )
            )


class TestSphericalBasis:
    @pytest.mark.parametrize("dimension", [2, 3])
    def test_basis_blocks_at_zero_and_radial_norm(self, dimension):
        points = np.eye(dimension)
        points[0] = 0
        frequencies = [0, 0.125]
        blocks = list(iter_basis_orders(points, frequencies, max_order=2))
        assert [degree for degree, _, _ in blocks] == [0, 1, 2]
        for degree, values, radial in blocks:
            modes = (1 if degree == 0 else 2) if dimension == 2 else 2 * degree + 1
            assert values.shape == (len(points), len(frequencies), modes)
            assert_allclose(values[0], float(degree == 0), atol=1e-15)
            assert_allclose(np.sum(np.abs(values) ** 2, axis=-1), modes * radial**2, atol=1e-15)

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_nonnegative_basis_matches_signed_modes(self, dimension):
        points = np.random.default_rng(213).normal(size=(13, dimension))
        frequencies = [0, 0.19, 0.41]
        compact = iter_basis_orders(points, frequencies, max_order=4, nonnegative_only=True)
        full = iter_basis_orders(points, frequencies, max_order=4)
        for (degree, values, radial), (_, signed, full_radial) in zip(compact, full, strict=True):
            modes = np.arange(degree + 1) if dimension == 3 else np.array([degree])
            assert values.shape == (len(points), len(frequencies), len(modes))
            assert_allclose(radial, full_radial)
            assert_allclose(signed[..., -len(modes) :], values)
            positive = modes > 0
            negative = values[..., positive].conj() * (-1.0) ** modes[positive]
            assert_allclose(signed[..., : positive.sum()], negative[..., ::-1])


class TestSphericalTransform:
    @pytest.mark.parametrize("dimension", [2, 3])
    def test_direct_matches_binary_sum_and_batching(self, dimension):
        data = cell(dimension)
        model = transform(dimension, chunk_size=13, feature_batch_size=1)
        result = model.transform(**data, features=["a", "b", "missing"], keep_coefficients=True)
        assert isinstance(result, CellSpectrum)
        expected = explicit_coefficients(
            data["coords"], data["labels"], model.frequencies, dimension, 2
        )
        assert_allclose(result.coefficients[0], expected, atol=2e-16)
        _, weights = np.polynomial.legendre.leggauss(model.quadrature_order)
        for degree in range(model.max_order + 1):
            signed_power = np.sum(np.abs(expected[:, result.orders == degree]) ** 2, axis=-1)
            expected_bands = signed_power.reshape(-1, model.quadrature_order) @ (weights / 2)
            assert_allclose(result.power[0, :, degree], expected_bands, atol=1e-16)
        other = transform(dimension).transform(
            **data, features=result.feature_names, keep_coefficients=True
        )
        assert_allclose(result.power, other.power, atol=2e-16)
        assert_allclose(result.null_power, other.null_power, atol=2e-16)
        assert result.counts.tolist() == [40, 40, 0]
        assert result.valid.tolist() == [True, True, False]
        assert np.isnan(result.power[-1]).all()

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_type3_matches_direct(self, dimension):
        data = cell(dimension)
        direct = transform(dimension).transform(**data, keep_coefficients=True)
        accelerated = transform(dimension, backend="nufft3").transform(
            **data, keep_coefficients=True
        )
        assert_allclose(accelerated.coefficients, direct.coefficients, atol=1e-9, rtol=1e-6)
        assert_allclose(accelerated.power, direct.power, atol=1e-10, rtol=1e-6)
        assert_allclose(accelerated.null_power, direct.null_power, atol=1e-10, rtol=1e-6)

    def test_type3_memory_limited_chunks_and_selected_radial_rows(self):
        from sonic.spherical.basis import _radial_basis

        data = cell(2, n=4808)
        data["labels"] = ["a"] * 20 + ["b"] * 12 + ["background"] * 4776
        options = {"dimension": 2, "max_order": 3, "min_label_count": 5, "backend": "nufft3"}
        edges = np.linspace(0, 0.3, 7)
        reference = SphericalTransform(edges, **options).transform(**data, features=["a", "b"])
        model = SphericalTransform(
            edges, feature_batch_size=1, memory_budget_bytes="2 MiB", **options
        )
        with patch("sonic.spherical.transform._radial_basis", wraps=_radial_basis) as radial:
            result = model.transform(**data, features=["a", "b"])
        assert sum(len(call.args[0]) for call in radial.call_args_list) == len(data["labels"]) + 12
        for field in ("power", "null_power", "noise_corrected_power"):
            assert_allclose(getattr(result, field), getattr(reference, field), atol=1e-12)

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_translation_rotation_origin_and_gram(self, dimension):
        data = cell(dimension)
        model = transform(dimension)
        reference = model.transform(**data, keep_coefficients=True)
        shift = np.arange(dimension) + 7.3
        moved = model.transform(
            **{**data, "coords": data["coords"] + shift, "origin": shift}, keep_coefficients=True
        )
        assert_allclose(moved.coefficients, reference.coefficients, atol=2e-15)
        rotation = (
            Rotation.from_rotvec([0.3, -0.7, 1.1]).as_matrix()
            if dimension == 3
            else np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
        )
        rotated = model.transform(
            **{**data, "coords": data["coords"] @ rotation.T}, keep_coefficients=True
        )
        assert_allclose(rotated.power, reference.power, atol=2e-15)
        assert_allclose(rotated.radial, reference.radial, atol=2e-15)
        assert_allclose(rotated.null_power, reference.null_power, atol=2e-15)
        for a, b in zip(rotated.angular_gram(), reference.angular_gram(), strict=True):
            assert_allclose(a, b, atol=2e-15)
        changed = model.transform(**{**data, "origin": shift})
        assert not np.allclose(changed.power, reference.power)

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_exact_fixed_count_label_null(self, dimension):
        data = cell(dimension, n=6)
        model = transform(dimension)
        powers = []
        for selected in itertools.combinations(range(6), 2):
            labels = np.full(6, "b")
            labels[list(selected)] = "a"
            result = model.transform(**{**data, "labels": labels}, features=["a"])
            powers.append(result.power)
        assert_allclose(np.mean(powers, axis=0), result.null_power, atol=3e-17, rtol=1e-12)
        # Same positions, different counts, including an unobserved requested gene.
        result = model.transform(
            **{**data, "labels": list("abbccc")}, features=["c", "a", "missing", "b"]
        )
        p = np.array([3, 1, 0, 2]) / 6
        ratios = p * (1 - p) / ((2 / 6) * (1 - 2 / 6))
        ratios[2] = np.nan
        reference = ratios[:, None, None] * np.mean(powers, axis=0)
        assert_allclose(result.null_power, reference, atol=3e-17, rtol=1e-12)
        for rows in [1, slice(None, None, -1), [3, 0, 2], result.valid, []]:
            assert_allclose(result.null_power_for(rows), reference[rows], atol=3e-17, rtol=1e-12)
        assert result.null_basis_variance.shape == result.power.shape[1:]
        assert result.null_basis_variance.nbytes * len(p) == result.power.nbytes
        assert "null_power" not in vars(result)

    def test_complementary_labels_have_identical_power_opposite_coefficients(self):
        data = cell(2)
        data["labels"] = np.where(np.arange(120) < 31, "a", "b")
        result = transform(2).transform(**data, keep_coefficients=True)
        assert_allclose(result.coefficients[0], -result.coefficients[1], atol=2e-16)
        assert_allclose(result.power[0], result.power[1], atol=2e-16)
        assert_allclose(result.null_power[0], result.null_power[1], atol=2e-16)

    def test_no_signal_empty_single_label_and_coincident_points(self):
        model = transform(2)
        empty = model.transform(
            np.empty((0, 2)), [], origin=[0, 0], origin_kind="cell", features=["a"]
        )
        assert not empty.valid.any()
        assert np.isnan(empty.power).all()
        for size in (0, 1):
            for features in ([], ["a"]):
                record = model.transform(
                    np.zeros((size, 2)),
                    ["a"] * size,
                    origin=[0, 0],
                    origin_kind="cell",
                    features=features,
                )
                assert (
                    record.noise_corrected_power.shape
                    == record.null_power.shape
                    == record.power.shape
                )
                assert np.isnan(record.noise_corrected_power).all()
                assert np.isnan(record.null_power).all()
        result = model.transform(np.ones((8, 2)), ["a"] * 8, origin=[0, 0], origin_kind="cell")
        assert not result.valid.any()
        result = model.transform(np.ones((8, 2)), ["a", "b"] * 4, origin=[0, 0], origin_kind="cell")
        assert_allclose(result.power, 0, atol=1e-30)
        assert_allclose(result.null_power, 0, atol=1e-16)

    @pytest.mark.parametrize(
        "options",
        [
            {"dimension": 4},
            {"max_order": -1},
            {"backend": "fft"},
            {"chunk_size": 0},
            {"feature_batch_size": True},
            {"quadrature_order": 0},
            {"min_label_count": 0},
            {"memory_budget_bytes": np.inf},
            {"memory_budget_bytes": "0.5 B"},
            {"eps": 0},
        ],
    )
    def test_invalid_configuration(self, options):
        with pytest.raises(ValueError):
            SphericalTransform([0, 0.2], **options)

    @pytest.mark.parametrize("edges", [[0, 0], [-1, 1], [0, np.nan], [[0, 1]], [1]])
    def test_invalid_band_edges(self, edges):
        with pytest.raises(ValueError):
            SphericalTransform(edges)

    @pytest.mark.parametrize(
        "change",
        [
            {"origin_kind": "molecule"},
            {"origin": [0]},
            {"origin": [np.nan, 0]},
            {"labels": ["a"]},
            {"features": ["a", "a"]},
            {"coords": [[np.inf, 0]]},
        ],
    )
    def test_invalid_cell(self, change):
        with pytest.raises(ValueError):
            transform(2).transform(**{**cell(2), **change})

    @pytest.mark.parametrize("backend", ["direct", "nufft3"])
    def test_per_molecule_budget_checked_before_factorization(self, backend, monkeypatch):
        data = cell(2, n=100_000)
        monkeypatch.setattr(pd, "factorize", lambda *a, **kw: pytest.fail("allocated label codes"))
        with pytest.raises(MemoryError, match="Per-molecule"):
            transform(2, backend=backend, memory_budget_bytes="1 MiB").transform(**data)

    def test_transform_budget_units(self):
        assert transform(2).memory_budget_bytes == 256 << 20
        model = transform(2, memory_budget_bytes="1.5 MB")
        assert model.memory_budget_bytes == 1_500_000
        with pytest.raises(TypeError, match="unexpected keyword argument 'memory_budget_mb'"):
            transform(2, memory_budget_mb=1.5)

    def test_memory_guards_and_streaming(self):
        with pytest.raises(MemoryError):
            transform(3, memory_budget_bytes="1 KiB").transform(**cell(3))
        data = cell(3)
        data["coords"] *= 100
        with pytest.raises(MemoryError):
            transform(3, backend="nufft3", memory_budget_bytes="2 MiB").transform(**data)
        consumed = []

        def source():
            for i in range(100):
                consumed.append(i)
                yield {**cell(2, seed=i), "cell_id": i}

        for n_jobs, expected_cells in [(1, 1), (2, 8)]:
            consumed.clear()
            result = transform(2).iter_transform(source(), n_jobs=n_jobs, batch_size=2)
            assert next(result).cell_id == 0
            result.close()
            assert consumed == list(range(expected_cells))

    def test_parallel_matches_serial(self):
        model = transform(2)
        cells = [{**cell(2, n=30, seed=i), "cell_id": i} for i in range(5)]
        serial = list(model.iter_transform(iter(cells)))
        parallel = list(model.iter_transform(iter(cells), n_jobs=2, batch_size=2))
        assert [x.cell_id for x in parallel] == list(range(5))
        for a, b in zip(serial, parallel, strict=True):
            assert_allclose(a.power, b.power, atol=1e-16)

    def test_nufft_feature_batches_fit_budget(self):
        rng = np.random.default_rng(20)
        coords = rng.normal(size=(1200, 2)) * 0.1
        labels = np.arange(1200) % 40
        options = {"dimension": 2, "max_order": 2, "min_label_count": 1, "quadrature_order": 2}
        direct = SphericalTransform([0, 0.1, 0.2], **options).transform(
            coords, labels, origin=[0, 0], origin_kind="cell"
        )
        nufft = SphericalTransform(
            [0, 0.1, 0.2], backend="nufft3", memory_budget_bytes="2 MiB", **options
        ).transform(coords, labels, origin=[0, 0], origin_kind="cell")
        assert_allclose(nufft.power, direct.power, atol=1e-10, rtol=1e-6)
