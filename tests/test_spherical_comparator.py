"""Spherical spectral profiles, replicate aggregation, and DF/DF-norm inference."""

import itertools
import json
from dataclasses import replace
from inspect import signature
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from sonic import Comparator, ComparatorSpherical, DetectorSpherical
from sonic.comparators.multisample import compare_glm_masked, compare_two_groups_masked
from sonic.spherical import SphericalTransform


def _make_cell_spectra(dimension=2):
    transform = SphericalTransform(
        [0, 0.1, 0.3], dimension=dimension, max_order=1, min_label_count=1
    )
    rng = np.random.default_rng(62)
    records = []
    for unit in range(8):
        for state in ("B", "A"):
            for count in (2, 5, 5):
                labels = ["g"] * count + ["bg"] * (16 - count)
                s = transform.transform(
                    rng.normal(size=(16, dimension)),
                    labels,
                    origin=np.zeros(dimension),
                    origin_kind="nuclear",
                    cell_id=len(records),
                    features=["g"],
                )
                records.append((s, {"unit": unit, "state": state}))
    return transform, records


def _fit_comparator(*, states=False):
    model, records = _make_cell_spectra()
    return ComparatorSpherical.from_cell_spectra(
        records, ["g", "absent"], transform=model
    ).compute_spectra(unit_key="unit", groupby="state" if states else None)


def _dimension_slide(point_dim, nuclear_dim):
    from anndata import AnnData
    from spatialdata import SpatialData
    from spatialdata.models import PointsModel

    coords = np.random.default_rng(901).normal(size=(18, point_dim))
    frame = pd.DataFrame(coords, columns=list("xyz"[:point_dim]))
    frame["cell_id"], frame["gene"] = "c", ["g", "bg"] * 9
    points = PointsModel.parse(frame, feature_key="gene", instance_key="cell_id")
    obs = pd.DataFrame({"unit": ["donor"]}, index=["c"])
    for axis in "xyz"[:nuclear_dim]:
        obs[f"nucleus_centroid_{axis}"] = 0.25
    for axis in "xyz":
        obs[f"cell_centroid_{axis}"] = 0.0
    return SpatialData(points={"rna": points}, tables={"segments": AnnData(obs=obs)})


class TestInputsAndGeometry:
    @pytest.mark.parametrize("source", ["slide.zarr", Path("slide.zarr")])
    def test_factory_accepts_single_zarr_path(self, source):
        cmp = Comparator(source, backend="spherical")
        assert cmp.samples == [source]

    def test_constructor_defaults_and_transform_options(self, tmp_path):
        source = tmp_path / "slide.zarr"
        grid = tuple(np.linspace(0, 0.25, 9).tolist())
        assert signature(ComparatorSpherical).parameters["freq_edges"].default == grid
        default = ComparatorSpherical(source)
        np.testing.assert_array_equal(default.freq_edges, grid)
        np.testing.assert_array_equal(ComparatorSpherical(source, freq_edges=None).freq_edges, grid)
        assert default.dimension_ is None
        assert SphericalTransform(grid).dimension == 2
        assert default.transform.max_order == 4
        assert default.transform.min_label_count == 20
        assert default.transform.backend == "direct"

        settings = {
            "dimension": 2,
            "max_order": 0,
            "quadrature_order": 3,
            "min_label_count": 2,
            "chunk_size": 32,
            "feature_batch_size": 8,
            "eps": 1e-7,
            "angular_tolerance": 1e-5,
        }
        cmp = ComparatorSpherical(
            source,
            freq_edges=[0, 0.2, 0.3],
            transform_backend="nufft3",
            **settings,
        )
        np.testing.assert_array_equal(cmp.freq_edges, [0, 0.2, 0.3])
        assert cmp.transform.backend == "nufft3"
        for name, value in settings.items():
            assert getattr(cmp.transform, name) == value
        assert ComparatorSpherical(source, transform=cmp.transform).transform is cmp.transform

    def test_transform_construction_rejects_conflicts_and_invalid_settings(self, tmp_path):
        source = tmp_path / "slide.zarr"
        model = SphericalTransform([0, 0.2])
        for settings in ({"max_order": 0}, {"dimension": 3}, {"freq_edges": [0, 0.2]}):
            with pytest.raises(ValueError, match="either transform or"):
                ComparatorSpherical(source, transform=model, **settings)
        with pytest.raises(ValueError, match="increasing"):
            ComparatorSpherical(source, freq_edges=[0.2, 0.1])
        with pytest.raises(TypeError, match="SphericalTransform"):
            ComparatorSpherical.from_cell_spectra([], transform=None)

    @pytest.mark.parametrize("backed", [False, True], ids=["memory-settings", "zarr-transform"])
    @pytest.mark.parametrize("cell_weighting", ["equal", "effective_molecules"])
    def test_transcript_factory_keeps_all_background(self, backed, cell_weighting, tmp_path):
        from anndata import AnnData
        from spatialdata import SpatialData
        from spatialdata.models import PointsModel

        frame = pd.DataFrame(
            {
                "x": [1.0, 2.0, 3.0, 4.0],
                "y": [4.0, 1.0, 0.0, 2.0],
                "cell_id": ["a", "b", "a", "b"],
                "gene": ["g", "bg", "bg", "bg"],
            }
        )
        points = PointsModel.parse(frame, feature_key="gene", instance_key="cell_id", npartitions=2)
        obs = pd.DataFrame(
            {"unit": [1, 2], "nucleus_centroid_x": [0.0, 0.0], "nucleus_centroid_y": [0.0, 0.0]},
            index=["a", "b"],
        )
        slide = SpatialData(points={"transcripts": points}, tables={"cells": AnnData(obs=obs)})
        source = slide
        if backed:
            source = tmp_path / "s.zarr"
            slide.write(source)
        settings = {"dimension": 2, "max_order": 1, "min_label_count": 1}
        t = SphericalTransform(np.linspace(0, 0.25, 9), **settings)
        options = {"transform": t} if backed else {"transform_backend": "direct", **settings}
        cmp = Comparator(
            [source], backend="spherical", gene_names=["g"], **options
        ).compute_spectra(unit_key="unit", n_jobs=2 if backed else 1, cell_weighting=cell_weighting)
        assert cmp.cell_weighting_ == cell_weighting
        assert isinstance(cmp, ComparatorSpherical)
        manual = t.transform(
            frame.loc[[0, 2], ["x", "y"]].values,
            ["g", "bg"],
            origin=[0, 0],
            origin_kind="nuclear",
            features=["g"],
        )
        np.testing.assert_allclose(cmp.spectra_[0, 0], manual.power.ravel() / 0.25**2)
        assert not cmp.presence_[1, 0]

    @pytest.mark.parametrize("point_dim,origin_dim", [(2, 2), (2, 3), (3, 2), (3, 3)])
    @pytest.mark.parametrize("backed", [False, True])
    def test_auto_geometry_matches_explicit_detector_and_comparator(
        self, point_dim, origin_dim, backed, tmp_path
    ):
        source = _dimension_slide(point_dim, origin_dim)
        if backed:
            path = tmp_path / "slide.zarr"
            source.write(path)
            source = path
        reader = {"points_key": "rna", "table_key": "segments"}
        expected = min(point_dim, origin_dim)
        detector = DetectorSpherical().setup_data(source, **reader)
        auto = detector.compute_qstat(["g"], n_jobs=1)
        assert detector.dimension_ == auto.attrs["spherical"]["dimension"] == expected
        explicit = DetectorSpherical().setup_data(source, dimension=expected, **reader)
        pd.testing.assert_frame_equal(auto, explicit.compute_qstat(["g"], n_jobs=1))

        cmp = ComparatorSpherical(source, min_label_count=2, max_order=1)
        cmp.compute_spectra(unit_key="unit", **reader)
        assert cmp.dimension_ == cmp.transform.dimension == expected
        explicit = ComparatorSpherical(source, dimension=expected, min_label_count=2, max_order=1)
        explicit.compute_spectra(unit_key="unit", **reader)
        np.testing.assert_allclose(cmp.spectra_, explicit.spectra_)

        if expected == 2:
            with pytest.raises(ValueError, match="Missing spatial axes|missing columns"):
                detector.setup_data(source, dimension=3, **reader)
            assert detector.dimension_ == 2
            model = SphericalTransform([0, 0.1], dimension=3)
            with pytest.raises(ValueError, match="Missing spatial axes|missing columns"):
                ComparatorSpherical(source, transform=model).compute_spectra(
                    unit_key="unit", **reader
                )

    def test_mixed_slides_refit_with_selected_origins(self):
        sources = [_dimension_slide(3, 3), _dimension_slide(3, 2)]
        reader = {"points_key": "rna", "table_key": "segments"}
        cmp = ComparatorSpherical(sources, min_label_count=2)
        cmp.compute_spectra(unit_key="unit", origin_kind="cell", **reader)
        assert cmp.dimension_ == 3
        cmp.compute_spectra(unit_key="unit", **reader)
        assert cmp.dimension_ == cmp.transform.dimension == 2
        xy = ComparatorSpherical(sources, dimension=2, min_label_count=2)
        xy.compute_spectra(unit_key="unit", **reader)
        np.testing.assert_allclose(cmp.spectra_, xy.spectra_)
        custom = [f"cell_centroid_{axis}" for axis in "xyz"]
        cmp.compute_spectra(unit_key="unit", origin_columns=custom, **reader)
        assert cmp.dimension_ == 3
        cmp.compute_spectra(unit_key="unit", origin_columns=custom[:2], **reader)
        assert cmp.dimension_ == 2
        previous = cmp.spectra_
        sources[0].tables["segments"].obs["cell_centroid_z"] = np.nan
        with pytest.raises(ValueError, match="Invalid origin"):
            cmp.compute_spectra(unit_key="unit", origin_kind="cell", **reader)
        assert cmp.dimension_ == cmp.transform.dimension == 2 and cmp.spectra_ is previous


class TestProfileAggregation:
    @pytest.mark.parametrize("dimension", [2, 3])
    def test_equal_cell_means_and_sparse_export(self, dimension, tmp_path):
        t, records = _make_cell_spectra(dimension)
        cmp = ComparatorSpherical.from_cell_spectra(records, ["absent", "g"], transform=t)
        assert cmp.bin_index_ is None and cmp.frequency_bin_intervals_ is None
        edges = cmp.freq_edges
        np.testing.assert_array_equal(edges, [0, 0.1, 0.3])
        edges[1] = 0.2
        np.testing.assert_array_equal(cmp.freq_edges, t.band_edges)
        assert t.band_edges[1] == 0.1
        cmp.compute_spectra(unit_key="unit", groupby="state")
        names, power, null, count, mask = next(cmp.iter_profiles())
        assert names == ["absent", "g"] and np.isnan(power[:, 0]).all() and (mask[:, 1]).all()
        assert np.all(count[:, 1] == 3)
        for observed, field in [(power, "power"), (null, "null_power")]:
            raw = []
            for s, _ in records[:3]:
                p = s.counts[0] / s.n_molecules
                raw.append(getattr(s, field).ravel() / (p * (1 - p)) ** 2)
            np.testing.assert_allclose(observed[0, 1], np.mean(raw, axis=0))
        np.testing.assert_array_equal(cmp.frequency_bin_intervals_, [[0, 0.1], [0.1, 0.3]])
        pd.testing.assert_frame_equal(
            cmp.bin_index_,
            pd.DataFrame(
                {
                    "frequency_low": [0.0, 0.0, 0.1, 0.1],
                    "frequency_high": [0.1, 0.1, 0.3, 0.3],
                    "angular_order": [0, 1, 0, 1],
                }
            ),
        )
        assert len(cmp.bin_index_) == power.shape[-1]
        assert cmp.dimension_ == dimension
        out = tmp_path / "sums.parquet"
        cmp.write_summaries(out)
        table = pq.read_table(out)
        assert table.column_names == [
            "unit_labels",
            "gene",
            "n_cells",
            "power_sum",
            "null_power_sum",
            "noise_corrected_n_cells",
            "noise_corrected_power_sum",
        ]
        assert table.num_rows == 16 and table["n_cells"].to_numpy().sum() == len(records)
        assert table["unit_labels"][0].as_py() == {"unit": 0, "state": "B"}
        np.testing.assert_allclose(table["power_sum"][0].as_py(), power[0, 1] * 3)
        np.testing.assert_allclose(table["null_power_sum"][0].as_py(), null[0, 1] * 3)
        meta = json.loads(table.schema.metadata[b"sonic.spherical"])
        assert meta["band_edges"] == [0, 0.1, 0.3]
        assert "count_breaks" not in meta and "depth_breaks" not in meta
        assert cmp.profile_index_["state"].tolist() == ["B", "A"] * 8

    @pytest.mark.parametrize("dimension", [2, 3])
    def test_effective_molecule_means_and_additive_export(self, dimension, tmp_path):
        model, records = _make_cell_spectra(dimension)
        cmp = ComparatorSpherical.from_cell_spectra(records[:6], transform=model)
        options = {"unit_key": "unit", "cell_weighting": "effective_molecules"}
        cmp.compute_spectra(**options)
        weights, scaled = [], []
        for cell, _ in records[:6]:
            k, n = int(cell.counts[0]), cell.n_molecules
            weights.append(1 / (1 / k + 1 / (n - k)))
            p = k / n
            scaled.append(
                np.stack(
                    [
                        cell.power.ravel(),
                        cell.null_power.ravel(),
                        cell.noise_corrected_power.ravel(),
                    ]
                )
                / (p * (1 - p)) ** 2
            )
        means = np.average(scaled, axis=0, weights=weights)
        np.testing.assert_allclose(cmp.spectra_[0, 0], means[0])
        np.testing.assert_allclose(cmp.null_spectra_[0, 0], means[1])
        np.testing.assert_allclose(
            cmp.get_spectra(representation="noise_corrected")[0, 0], means[2]
        )
        assert cmp.cell_weighting_ == "effective_molecules"
        assert cmp.cell_counts_[0, 0] == 6
        cmp.compute_spectra(**options, groupby="state", min_cells=4)
        assert not cmp.presence_.any()
        out = tmp_path / "weighted.parquet"
        cmp.write_summaries(out)
        table = pq.read_table(out)
        metadata = json.loads(table.schema.metadata[b"sonic.spherical"])
        assert metadata["cell_weighting"] == options["cell_weighting"]
        assert metadata["min_cells"] == 4
        rows = table.to_pandas()
        assert rows.n_cells.sum() == 6
        np.testing.assert_allclose(rows.weight_sum.sum(), sum(weights))
        np.testing.assert_allclose(rows.weight_sq_sum.sum(), np.dot(weights, weights))
        np.testing.assert_allclose(rows.noise_corrected_weight_sum, rows.weight_sum)
        np.testing.assert_allclose(rows.noise_corrected_weight_sq_sum, rows.weight_sq_sum)
        for name, denom, target in zip(
            [
                "weighted_power_sum",
                "weighted_null_power_sum",
                "weighted_noise_corrected_power_sum",
            ],
            ["weight_sum", "weight_sum", "noise_corrected_weight_sum"],
            means,
            strict=True,
        ):
            np.testing.assert_allclose(np.stack(rows[name]).sum(axis=0) / rows[denom].sum(), target)
        with pytest.raises(ValueError, match="cell_weighting"):
            cmp.compute_spectra(unit_key="unit", cell_weighting="depth")

    @pytest.mark.parametrize("dimension", [2, 3])
    @pytest.mark.parametrize("backend", ["direct", "nufft3"])
    def test_noise_corrected_matches_distinct_molecule_products(self, dimension, backend):
        from sonic.spherical.basis import iter_basis_orders

        xyz = np.random.default_rng(32).normal(size=(9, dimension))
        xyz[1] = xyz[0]  # Two different molecules can occupy the same site.
        labels = np.array(["a"] * 3 + ["b"] * 2 + ["c"] * 3 + ["s"])
        model = SphericalTransform(
            [0, 0.08, 0.23],
            dimension=dimension,
            max_order=2,
            backend=backend,
            min_label_count=1,
            feature_batch_size=1,
            chunk_size=2,
        )
        spec = model.transform(
            xyz,
            labels,
            features=["s", "b", "a", "x"],
            cell_id=1,
            origin=np.zeros(dimension),
            origin_kind="nuclear",
        )
        cmp = ComparatorSpherical.from_cell_spectra(
            [(spec, {"unit": 0})], gene_names=spec.feature_names, transform=model
        ).compute_spectra(unit_key="unit")
        corrected = cmp.get_spectra(representation="noise_corrected")[0]
        assert np.isnan(corrected[[0, 3]]).all()
        for degree, basis, _ in iter_basis_orders(xyz, model.frequencies, max_order=2):
            # The diagonal indexes molecules, not distinct spatial sites.
            gram = np.einsum("ifm,jfm->ijf", basis, basis.conj()).real
            for row, gene in [(1, "b"), (2, "a")]:
                target = labels == gene
                gg = target[:, None] & target[None, :]
                bb = ~target[:, None] & ~target[None, :]
                np.fill_diagonal(gg, False)
                np.fill_diagonal(bb, False)
                cross = target[:, None] & ~target[None, :]
                expected = gram[gg].mean(0) + gram[bb].mean(0) - 2 * gram[cross].mean(0)
                np.testing.assert_allclose(
                    corrected[row, degree::3], model._band_mean(expected), atol=1e-9, rtol=2e-6
                )

    @pytest.mark.parametrize("weighting", ["equal", "effective_molecules"])
    def test_signed_support_regroup_and_zero_power(self, weighting, tmp_path):
        model = SphericalTransform([0, 0.2], min_label_count=1, max_order=1)
        records = []
        labels = ["g", "b"]
        positions = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        for cid, k in enumerate([1, 2, 2, 1]):
            xy = positions.copy()
            if cid == 2:
                xy *= 2
            spectrum = model.transform(
                xy,
                [labels[0]] * k + [labels[1]] * (4 - k),
                features=["g"],
                origin=[0, 0],
                origin_kind="nuclear",
                cell_id=cid,
            )
            if k == 1:
                assert np.isnan(spectrum.noise_corrected_power).all()
                assert np.isfinite(spectrum.null_power).all()
            records.append((spectrum, {"unit": 0, "half": cid // 2, "id": cid}))
        cmp = ComparatorSpherical.from_cell_spectra(records, transform=model)
        options = {"unit_key": "unit", "cell_weighting": weighting}
        with pytest.raises(RuntimeError, match="compute_spectra"):
            cmp.get_spectra()
        cmp.compute_spectra(**options)
        assert cmp.get_spectra() is cmp.spectra_
        np.testing.assert_allclose(
            cmp.get_spectra(representation="excess"), cmp.spectra_ - cmp.null_spectra_
        )
        rep = "noise_corrected"
        expected = cmp.get_spectra(representation=rep)[0, 0]
        _, actual, null, count, mask = next(cmp.iter_profiles(representation=rep))
        np.testing.assert_array_equal(actual[0, 0], expected)
        assert count.item() == 2 and mask.item() and np.all(null == 0)
        assert np.all(expected < 0)
        cmp.compute_spectra(**options, groupby="half", min_cells=2)
        assert np.isnan(cmp.get_spectra(representation=rep)).all()
        assert np.all(cmp.cell_counts_ == 2)
        filename = tmp_path / "sums.parquet"
        cmp.write_summaries(filename)
        rows = pq.read_table(filename).to_pandas()
        denom = "noise_corrected_n_cells" if weighting == "equal" else "noise_corrected_weight_sum"
        col = ("" if weighting == "equal" else "weighted_") + "noise_corrected_power_sum"
        assert rows.noise_corrected_n_cells.tolist() == [1, 1]
        np.testing.assert_allclose(np.stack(rows[col]).sum(0) / rows[denom].sum(), expected)
        cmp.compute_spectra(**options, groupby="id")
        _, excess, _, n, valid = next(cmp.iter_profiles(representation="excess"))
        assert np.all(n == 1) and valid.all() and np.all(excess[1, 0] < 0)
        _, _, _, n, valid = next(cmp.iter_profiles(representation=rep))
        assert n.ravel().tolist() == [0, 1, 1, 0]
        np.testing.assert_array_equal(n.astype(bool), valid)
        cmp.write_summaries(filename)
        table = pq.read_table(filename)
        cutoff = json.loads(table.schema.metadata[b"sonic.spherical"])["min_cells"]
        np.testing.assert_array_equal(
            table["noise_corrected_n_cells"].to_numpy() >= cutoff, valid.ravel()
        )
        with pytest.raises(ValueError, match="representation"):
            cmp.get_spectra(representation="signed")

    def test_precomputed_requires_corrected_power_and_uses_row_nulls(self, monkeypatch):
        model, records = _make_cell_spectra()
        first, _ = records[0]
        for bad in (None, first.power[0], first.power.astype(complex)):
            with pytest.raises(ValueError, match="noise_corrected_power"):
                replace(first, noise_corrected_power=bad)
        with pytest.raises(ValueError, match="null_basis_variance"):
            replace(first, null_basis_variance=first.power)

        def dense_null_requested(cell):
            pytest.fail("Fit requested a dense per-cell null")

        monkeypatch.setattr(type(first), "null_power", property(dense_null_requested))
        cmp = ComparatorSpherical.from_cell_spectra(records, transform=model).compute_spectra(
            unit_key="unit"
        )
        assert np.isfinite(cmp.null_spectra_).all()
        assert np.isfinite(cmp.get_spectra(representation="noise_corrected")).all()

    def test_regrouped_and_replicated_cells_preserve_unit_means(self):
        t, records = _make_cell_spectra()
        original = ComparatorSpherical.from_cell_spectra(records, transform=t).compute_spectra(
            unit_key="unit"
        )
        meta = ComparatorSpherical.from_cell_spectra(records, transform=t).compute_spectra(
            unit_key="unit", groupby="state"
        )
        sums = pd.concat(meta.iter_summaries(batch_size=3)).join(meta.profile_index_, on="profile")
        for unit, frame in sums.groupby("unit"):
            np.testing.assert_allclose(
                np.stack(frame.power_sum).sum(axis=0) / frame.n_cells.sum(),
                original.spectra_[unit, 0],
            )
        twice = [(replace(s, cell_id=cell_id), a) for cell_id, (s, a) in enumerate(records * 2)]
        doubled = ComparatorSpherical.from_cell_spectra(twice, transform=t).compute_spectra(
            unit_key="unit"
        )
        np.testing.assert_allclose(original.spectra_, doubled.spectra_)
        np.testing.assert_array_equal(doubled.cell_counts_, 2 * original.cell_counts_)

    def test_incompatible_origin_duplicate_and_min_cells(self):
        t, records = _make_cell_spectra()
        c = ComparatorSpherical.from_cell_spectra(records, transform=t)
        c.compute_spectra(unit_key="unit", min_cells=7)
        assert np.all(c.cell_counts_ == 6)
        assert not c.presence_.any()
        s, meta = records[0]
        records.append(
            (replace(s, cell_id=1000, metadata={**s.metadata, "origin_kind": "cell"}), meta)
        )
        with pytest.raises(ValueError, match="origin"):
            c.compute_spectra(unit_key="unit")
        records[-1] = records[0]
        with pytest.raises(ValueError, match="unique"):
            c.compute_spectra(unit_key="unit")
        assert not c.presence_.any()

    @pytest.mark.parametrize("bad", [-1.0, complex(1, 1), np.inf])
    def test_invalid_cell_power_rejected(self, bad):
        model, records = _make_cell_spectra()
        cell, meta = records[0]
        record = replace(cell, power=np.full(cell.power.shape, bad))
        cmp = ComparatorSpherical.from_cell_spectra([(record, meta)], transform=model)
        with pytest.raises(ValueError, match="shapes|powers"):
            cmp.compute_spectra(unit_key="unit")


class TestMemoryBudget:
    def test_call_budget_overrides_supplied_transform_without_mutating_it(self):
        slide = _dimension_slide(2, 2)
        model = SphericalTransform(
            [0, 0.1, 0.2], max_order=1, min_label_count=1, memory_budget_bytes="1 KiB"
        )
        cmp = ComparatorSpherical(slide, transform=model)
        options = {"unit_key": "unit", "points_key": "rna", "table_key": "segments"}
        cmp.compute_spectra(**options, memory_budget_bytes="2 MiB", n_jobs="auto")
        assert cmp.transform is model and model.memory_budget_bytes == 1024
        fitted = cmp.spectra_
        with pytest.raises(MemoryError, match="memory_budget_bytes"):
            cmp.compute_spectra(**options, memory_budget_bytes="1 KiB")
        assert cmp.spectra_ is fitted
        with pytest.raises(TypeError, match="transform_memory_budget_bytes"):
            ComparatorSpherical(slide, transform_memory_budget_bytes=1024)

    def test_precomputed_dense_arrays_checked_after_sparse_collection(self):
        model, records = _make_cell_spectra()
        panel = ["g"] + [f"absent{i}" for i in range(499)]
        cmp = ComparatorSpherical.from_cell_spectra(records[:1], panel, transform=model)
        with pytest.raises(MemoryError, match="estimated .* bytes.*memory_budget_bytes"):
            cmp.compute_spectra(unit_key="unit", memory_budget_bytes="80 KiB")
        assert cmp.spectra_ is None
        assert cmp.compute_spectra(
            unit_key="unit", memory_budget_bytes="128 KiB"
        ).spectra_.shape == (
            1,
            500,
            4,
        )

    @pytest.mark.parametrize("representation", ["observed", "excess", "noise_corrected"])
    def test_profile_means_selects_genes_in_slice_order(self, representation):
        model, records = _make_cell_spectra()
        records = [
            (replace(s, feature_names=("h",)) if i % 2 else s, meta)
            for i, (s, meta) in enumerate(records)
        ]
        cmp = ComparatorSpherical.from_cell_spectra(
            records, ["g", "absent", "h"], transform=model
        ).compute_spectra(unit_key="unit")
        _, *full = next(cmp.iter_profiles(representation=representation))
        for block in (slice(2, 3), slice(None, None, -1), slice(None, None, 2), slice(5, 8)):
            result = cmp._sums.means(representation=representation, gene_slice=block)
            for actual, expected in zip(result, full, strict=True):
                np.testing.assert_array_equal(actual, expected[:, block])

    def test_signed_retrieval_fits_in_gene_blocks(self):
        model, records = _make_cell_spectra()
        panel = ["g"] + [f"absent{i}" for i in range(499)]
        cmp = ComparatorSpherical.from_cell_spectra(records[:1], panel, transform=model)
        cmp.compute_spectra(unit_key="unit", memory_budget_bytes="110 KiB")
        available = cmp._sums._budget - cmp._sums._storage_bytes()
        for representation in ("excess", "noise_corrected"):
            with pytest.raises(MemoryError, match="iter_profiles"):
                cmp.get_spectra(representation=representation)
            with pytest.raises(MemoryError, match="memory_budget_bytes"):
                cmp._sums.means(representation=representation)
            seen = 0
            previous_bytes = 0
            for names, power, null, count, mask in cmp.iter_profiles(representation=representation):
                # The signed null broadcasts one stored float per profile and gene.
                block_bytes = power.nbytes + null[..., :1].nbytes + count.nbytes + mask.nbytes
                assert previous_bytes + block_bytes <= available
                previous_bytes = block_bytes
                assert names == panel[seen : seen + len(names)]
                assert len(names) < len(panel) and count.sum() == int(seen == 0)
                assert np.isfinite(power).all(axis=-1).sum() == mask.sum()
                assert np.all(null[mask] == 0)
                seen += len(names)
            assert seen == len(panel)

    def test_profile_memory_guard_and_cached_arrays(self):
        model, records = _make_cell_spectra()
        panel = ["g"] + [f"absent{i}" for i in range(499)]
        cmp = ComparatorSpherical.from_cell_spectra(records[:1], panel, transform=model)
        cmp.compute_spectra(unit_key="unit")
        spectra, presence = cmp.spectra_, cmp.presence_
        assert spectra.shape == (1, 500, 4)
        for budget in (64800, "80 KiB"):
            with pytest.raises(MemoryError, match="estimated .* bytes.*memory_budget_bytes"):
                cmp.compute_spectra(unit_key="unit", memory_budget_bytes=budget)
            assert cmp.spectra_ is spectra and cmp.presence_ is presence
        _, powers, null, count, mask = next(cmp.iter_profiles())
        for view, fitted in zip(
            (powers, null, count, mask),
            (spectra, cmp.null_spectra_, cmp.cell_counts_, presence),
            strict=True,
        ):
            assert np.shares_memory(view, fitted)


class TestComparisonDesign:
    def test_condition_confounded_with_donor_cannot_use_regions_as_replicates(self):
        cmp = _fit_comparator(states=True)
        donor = cmp.profile_index_.unit
        condition = donor[donor.isin([0, 1])].rename("condition")
        with pytest.raises(ValueError, match="blocking terms"):
            cmp.test_diff_freq(condition.to_frame(), contrast="condition")

    def test_blocked_time_contrast_matches_flat_with_a_large_time_origin(self):
        cmp = _fit_comparator(states=True)
        idx = cmp.profile_index_
        elapsed = 2 * idx.unit + (idx.state == "B") * np.arange(1, len(idx) + 1)
        design = pd.DataFrame({"donor": idx.unit.astype(str), "time": 1_700_000_000 + elapsed})
        options = {"contrast": "time", "statistic": "log_t_cauchy"}
        flat = compare_glm_masked(
            cmp.spectra_, design, presence=cmp.presence_, gene_names=cmp.gene_names, **options
        ).set_index("Feature")
        shifted = cmp.test_diff_freq(design, **options).set_index("Feature")
        centered = cmp.test_diff_freq(design.assign(time=elapsed), **options).set_index("Feature")
        np.testing.assert_allclose(
            shifted.loc["g", "Estimate_per_bin"], flat.loc["g", "Estimate_per_bin"]
        )
        assert shifted.loc["g", "P_value"] == pytest.approx(flat.loc["g", "P_value"])
        assert shifted.loc["g", "P_value"] == pytest.approx(centered.loc["g", "P_value"], rel=1e-6)

    @pytest.mark.parametrize("glm", [False, True])
    def test_indexed_design_matches_fit_on_selected_donors(self, glm):
        model, records = _make_cell_spectra()
        donors = {0, 2, 3, 5, 6, 7}
        selected_records = [(s, meta) for s, meta in records if meta["unit"] in donors]

        def fit(data):
            return ComparatorSpherical.from_cell_spectra(data, transform=model).compute_spectra(
                unit_key="unit"
            )

        full, selected = fit(records), fit(selected_records)

        def design(index):
            condition = (index.unit % 2).rename("condition")
            return condition.to_frame() if glm else condition

        options = (
            {"contrast": "condition", "null": "plugin"}
            if glm
            else {
                "null": "permutation",
                "max_exact_permutations": 0,
                "n_perm": 19,
                "random_state": 7,
            }
        )
        expected = selected.test_diff_freq(design(selected.profile_index_), **options)
        rows = full.profile_index_.loc[full.profile_index_.unit.isin(donors)]
        actual = full.test_diff_freq(design(rows).sample(frac=1, random_state=12), **options)
        pd.testing.assert_frame_equal(actual, expected)
        assert actual.attrs == expected.attrs

        ordered = design(full.profile_index_)
        pd.testing.assert_frame_equal(
            full.test_diff_freq(ordered.iloc[::-1], **options),
            full.test_diff_freq(ordered, **options),
        )

    def test_design_requires_unique_fitted_ids_or_full_positional_input(self):
        cmp = _fit_comparator()
        labels = cmp.profile_index_.unit % 2
        with pytest.raises(ValueError, match="unique profile IDs"):
            cmp.test_diff_freq(labels.iloc[[0, 1, 1, 2]])
        with pytest.raises(ValueError, match="Unknown profile ID"):
            cmp.test_diff_freq(labels.rename(index={0: -1}).to_frame(), contrast="unit")
        with pytest.raises(ValueError, match="at least one fitted profile"):
            cmp.test_diff_freq(labels.iloc[:0])
        with pytest.raises(ValueError, match="design length"):
            cmp.test_diff_freq(labels.to_list()[:-1])
        with pytest.raises(ValueError, match="design ndarray"):
            cmp.test_diff_freq(np.ones((len(labels) - 1, 2)), contrast=np.array([0, 1]))
        assert "subset" not in signature(cmp.test_diff_freq).parameters

    def test_repeated_units_and_signed_glm(self):
        cmp = _fit_comparator(states=True)
        idx = cmp.profile_index_
        with pytest.raises(ValueError, match="Repeated units"):
            cmp.test_diff_freq(idx.state)
        with pytest.raises(ValueError, match="per-gene"):
            cmp.test_diff_freq(idx.state, paired=True, null="plugin", covariance="pooled")
        col = idx.unit.to_numpy()
        with pytest.raises(ValueError, match="blocking terms"):
            cmp.test_diff_freq(
                np.c_[np.ones(len(col)), col], contrast=np.array([0, 1]), null="plugin"
            )
        groups = (idx.state == "B").astype(float)
        matrix = np.c_[np.eye(8)[col], groups]
        contrast = np.eye(matrix.shape[1])[-1]
        blocked = cmp.test_diff_freq(matrix, contrast=contrast, null="plugin")
        expected = compare_glm_masked(
            cmp.spectra_, matrix, contrast, cmp.presence_, gene_names=cmp.gene_names, null="plugin"
        ).set_index("Feature")
        for key in ("Statistic", "P_value", "P_adj", "Estimate_per_bin"):
            np.testing.assert_allclose(
                np.stack(blocked.set_index("Feature").loc[expected.index, key]),
                np.stack(expected[key]),
            )
        assert blocked.attrs["contrast_vector"] == contrast.tolist()
        # Recode donor 0 and the group effect. Their sum still spans the donor indicator.
        recoded = matrix.copy()
        recoded[:, 0] = matrix[:, 0] + groups
        recoded[:, -1] = matrix[:, 0] - groups
        combined = cmp.test_diff_freq(
            recoded, contrast=np.eye(matrix.shape[1])[0] - contrast, null="plugin"
        )
        np.testing.assert_allclose(combined.P_value, blocked.P_value, equal_nan=True)
        np.testing.assert_allclose(
            combined.set_index("Feature").loc["g", "Estimate_per_bin"],
            expected.loc["g", "Estimate_per_bin"],
        )
        confounded = cmp.test_diff_freq(
            np.c_[matrix, groups], contrast=np.r_[contrast, 0], null="plugin"
        )
        assert confounded.set_index("Feature").loc["g", "status"] == "nonestimable"


class TestBinaryAndGLMComparisons:
    @pytest.mark.parametrize(
        ("glm", "normalize_shape", "kwargs"),
        [
            pytest.param(False, False, {"statistic": "log_t_cauchy"}, id="binary-t-cauchy-DF"),
            pytest.param(
                False,
                True,
                {"null": "plugin", "covariance": "per_gene"},
                id="binary-plugin-DF-norm",
            ),
            pytest.param(False, False, {"null": "rotation"}, id="binary-rotation-DF"),
            pytest.param(True, True, {"statistic": "log_t_cauchy"}, id="glm-t-cauchy-DF-norm"),
            pytest.param(
                True, False, {"null": "plugin", "covariance": "per_gene"}, id="glm-plugin-DF"
            ),
            pytest.param(True, True, {"null": "rotation"}, id="glm-rotation-DF-norm"),
        ],
    )
    def test_flat_parity_and_missing_genes(self, glm, normalize_shape, kwargs):
        cmp = _fit_comparator()
        y = cmp.spectra_
        groups = np.repeat([0, 1], 4)
        weights = [1, 2, 4, 8]
        if glm:
            design = np.c_[np.ones(8), groups, np.arange(8)]
            args = {"contrast": np.array([0, 1, 0])}
            flat = compare_glm_masked(
                y,
                design,
                args["contrast"],
                cmp.presence_,
                gene_names=cmp.gene_names,
                freq_weights=weights,
                normalize_shape=normalize_shape,
                **kwargs,
            )
        else:
            design = groups
            args = {}
            flat = compare_two_groups_masked(
                y,
                groups,
                cmp.presence_,
                gene_names=cmp.gene_names,
                freq_weights=weights,
                normalize_shape=normalize_shape,
                **kwargs,
            )
        result = cmp.test_diff_freq(
            design, freq_weights=weights, normalize_shape=normalize_shape, **kwargs, **args
        ).set_index("Feature")
        expected = flat.set_index("Feature")
        np.testing.assert_allclose(
            result.loc["g", "Estimate_per_bin"], expected.loc["g", "Estimate_per_bin"], atol=2e-13
        )
        np.testing.assert_allclose(
            result.loc["g", ["Statistic", "P_value"]].astype(float),
            expected.loc["g", ["Statistic", "P_value"]].astype(float),
            rtol=1e-8,
        )
        cell_columns = ["n_cells"] if glm else ["n_cells_A", "n_cells_B"]
        assert result.columns.tolist() == [*expected.columns, *cell_columns, "status"]
        pd.testing.assert_frame_equal(result[expected.columns], expected)
        assert result.loc["absent", "status"] == "insufficient_support"
        assert result.loc["g", cell_columns].tolist() == ([48] if glm else [24, 24])

    @pytest.mark.parametrize("null", ["plugin", "rotation"])
    @pytest.mark.parametrize("glm", [False, True])
    def test_all_profiles_below_minimum_retain_gene_rows(self, glm, null):
        model, records = _make_cell_spectra()
        cmp = ComparatorSpherical.from_cell_spectra(records, ["g", "absent"], transform=model)
        cmp.compute_spectra(unit_key="unit", min_cells=100)
        groups = np.repeat([0, 1], 4)
        design = np.c_[np.ones(8), groups] if glm else groups
        contrast = np.array([0, 1]) if glm else None
        result = cmp.test_diff_freq(design, contrast=contrast, null=null)
        assert result.Feature.tolist() == ["g", "absent"]
        assert result.status.eq("insufficient_support").all()
        assert result[["Statistic", "P_value", "P_adj"]].isna().all().all()
        count_columns = (
            ["n_obs", "n_cells"] if glm else ["n_obs_A", "n_obs_B", "n_cells_A", "n_cells_B"]
        )
        assert result[count_columns].eq(0).all().all()

    @pytest.mark.parametrize("limit", [0, 1000])
    def test_shared_permutations_match_flat_with_missing_genes(self, limit, monkeypatch):
        from sonic.comparators import _inference as inf

        model, records = _make_cell_spectra()
        records = [
            (replace(s, feature_names=("h" if i % 7 == 0 else "g",)), labels)
            for i, (s, labels) in enumerate(records)
        ]
        cmp = ComparatorSpherical.from_cell_spectra(records, ["h", "g", "missing"], transform=model)
        cmp.compute_spectra(unit_key="unit")
        groups = np.array(["B", "A"] * 4)
        opts = {
            "null": "permutation",
            "random_state": 42,
            "max_exact_permutations": limit,
            "n_perm": 31,
            "normalize_shape": True,
        }
        flat = compare_two_groups_masked(
            cmp.spectra_, groups, cmp.presence_, gene_names=cmp.gene_names, **opts
        ).set_index("Feature")
        monkeypatch.setattr(inf, "_COMPARISON_WORKSPACE_BYTES", 1)
        out = cmp.test_diff_freq(groups, **opts).set_index("Feature").loc[flat.index]
        assert out.columns.tolist() == [*flat.columns, "n_cells_A", "n_cells_B", "status"]
        pd.testing.assert_frame_equal(out[flat.columns], flat)
        for arm in ("A", "B"):
            mask = cmp.presence_[groups == arm]
            counts = cmp.cell_counts_[groups == arm]
            by_gene = pd.DataFrame(
                {"units": mask.sum(0), "cells": (counts * mask).sum(0)}, index=cmp.gene_names
            ).loc[out.index]
            np.testing.assert_array_equal(out["n_obs_" + arm], by_gene.units)
            np.testing.assert_array_equal(out["n_cells_" + arm], by_gene.cells)


class TestPairedComparisons:
    @pytest.mark.parametrize("options", [{"null": "rotation"}, {"statistic": "log_t_cauchy"}])
    def test_proportional_profiles_have_zero_paired_shape_effect(self, options):
        cmp = _fit_comparator(states=True)
        labels = cmp.profile_index_.state
        # Exactly representable powers. Summing before dividing can give different shares.
        profile = np.array([1 + 2.0**-51, 0.5, 0.5, 0.5])
        cmp.spectra_[labels == "A", 0] = profile
        cmp.spectra_[labels == "B", 0] = 3 * profile
        row = (
            cmp.test_diff_freq(labels, paired=True, normalize_shape=True, **options)
            .set_index("Feature")
            .loc["g"]
        )
        np.testing.assert_array_equal(row.Estimate_per_bin, np.zeros(4))
        assert row.Statistic == 0 and row.P_value == 1

    def test_exact_sign_flips_resolve_small_positive_differences(self):
        cmp = _fit_comparator(states=True)
        labels = cmp.profile_index_.state
        cmp.spectra_[labels == "B", 0] = 1.0
        cmp.spectra_[labels == "A", 0] = 1.0 + np.arange(1, 9)[:, None] * 2.0**-50
        row = (
            cmp.test_diff_freq(labels, paired=True, null="permutation")
            .set_index("Feature")
            .loc["g"]
        )
        # With strictly positive differences, only all-plus and all-minus reach the maximum.
        assert row.Statistic > 0
        assert row.P_value == 2 / 2**row.n_pairs

    @pytest.mark.parametrize(
        ("normalize_shape", "options"),
        [
            pytest.param(True, {"statistic": "log_t_cauchy"}, id="t-cauchy-DF-norm"),
            pytest.param(False, {"null": "plugin"}, id="plugin-DF"),
            pytest.param(True, {"null": "rotation"}, id="rotation-DF-norm"),
            pytest.param(False, {"null": "permutation"}, id="exact-sign-flips-DF"),
            pytest.param(
                True,
                {
                    "null": "permutation",
                    "n_perm": 22,
                    "max_exact_permutations": 0,
                    "random_state": 42,
                },
                id="sampled-sign-flips-DF-norm",
            ),
        ],
    )
    def test_matched_pairs_use_signed_unit_log_differences(self, normalize_shape, options):
        cmp = _fit_comparator(states=True)
        idx = cmp.profile_index_
        take = idx.unit.ne(3) | idx.state.eq("A")
        out = cmp.test_diff_freq(
            idx.loc[take, "state"].sample(frac=1, random_state=4),
            paired=True,
            normalize_shape=normalize_shape,
            **options,
        ).set_index("Feature")
        power = cmp.spectra_[:, 0]
        if normalize_shape:
            power = power / power.sum(axis=-1, keepdims=True)
        logs = np.log(power)
        matched = idx.unit.ne(3)
        d = logs[idx.state.eq("A") & matched] - logs[idx.state.eq("B") & matched]
        np.testing.assert_allclose(out.loc["g", "Estimate_per_bin"], d.mean(0), atol=1e-13)
        assert out.columns[-4:].tolist() == ["n_pairs", "n_cells_A", "n_cells_B", "status"]
        assert out.loc["g", ["n_pairs", "n_cells_A", "n_cells_B"]].tolist() == [7, 21, 21]
        assert out.loc["g", "status"] == "ok"
        assert out.loc["absent", "n_pairs"] == 0
        assert {
            "n_obs",
            "df_resid",
            "effective_rank",
            "n_units_A",
            "n_units_B",
            "n_units_missing",
        }.isdisjoint(out.columns)
        if options.get("statistic") == "log_t_cauchy":
            from sonic.comparators.multisample import _run_t_cauchy_test

            _, ref, _ = _run_t_cauchy_test(
                d[:, None], design=np.ones((7, 1)), contrast=np.ones(1), log_transform=False
            )
            np.testing.assert_allclose(out.loc["g", "P_value"], ref[0])
        if options.get("null") == "permutation":
            n_pairs = len(d)
            if options.get("max_exact_permutations") == 0:
                # All seven rows in the matched design contribute to this gene's RNG stream.
                seed = np.random.SeedSequence(
                    options["random_state"], spawn_key=tuple(range(n_pairs))
                )
                rng = np.random.default_rng(seed)
                signs = rng.choice([-1, 1], size=(options["n_perm"], n_pairs))
                correction = 1
            else:
                signs = np.array(list(itertools.product([-1, 1], repeat=n_pairs)))
                correction = 0
            null_norms = np.linalg.norm(signs @ d, axis=1)
            observed_norm = np.linalg.norm(d.sum(axis=0))
            exceedances = np.count_nonzero(null_norms >= observed_norm * (1 - 1e-12))
            expected_p = (exceedances + correction) / (len(signs) + correction)
            assert out.loc["g", "P_value"] == pytest.approx(expected_p)

    @pytest.mark.parametrize("include_supported", [False, True])
    def test_paired_support_is_reported_before_minimum_pairs(self, monkeypatch, include_supported):
        from sonic.comparators import spherical

        model, records = _make_cell_spectra()
        # Only unit 0 has g in both groups, with one A cell and three B cells.
        records = [
            (
                s
                if (labels["state"] == "B" and s.counts[0] == 5)
                or (labels["unit"] == 0 and s.counts[0] == 2)
                else replace(s, feature_names=("other",)),
                labels,
            )
            for s, labels in records
        ]
        genes = ["g", "other"] if include_supported else ["g"]
        cmp = ComparatorSpherical.from_cell_spectra(records, genes, transform=model)
        cmp.compute_spectra(unit_key="unit", groupby="state")
        compare_pairs = spherical._compare_pairs

        def check_inputs(differences, mask, *args):
            assert not mask[:, 0].any() and np.isnan(differences[:, 0]).all()
            if not include_supported:
                assert np.shares_memory(differences[0], differences[-1])
            return compare_pairs(differences, mask, *args)

        monkeypatch.setattr(spherical, "_compare_pairs", check_inputs)
        table = cmp.test_diff_freq(cmp.profile_index_.state, paired=True, null="plugin").set_index(
            "Feature"
        )
        row = table.loc["g"]
        assert (row.n_pairs, row.n_cells_A, row.n_cells_B) == (1, 1, 3)
        assert row.status == "insufficient_support" and np.isnan(row.P_value)
        if include_supported:
            assert table.loc["other", "n_pairs"] == 7 and table.loc["other", "status"] == "ok"


class TestSignedComparisons:
    @pytest.mark.parametrize("representation", ["excess", "noise_corrected"])
    @pytest.mark.parametrize("glm", [False, True])
    @pytest.mark.parametrize(
        "statistic,null", [("l2", "rotation"), ("l2", "plugin"), ("t_cauchy", "analytic")]
    )
    def test_matches_shared_linear_inference(self, representation, glm, statistic, null):
        from sonic.comparators import _inference as inf
        from sonic.comparators.multisample import _run_t_cauchy_test

        cmp = _fit_comparator()
        labels = np.repeat([0, 1], 4)
        _, power, _, counts, presence = next(cmp.iter_profiles(representation=representation))
        assert (power[:, 0] < 0).any()
        weights = [1, 2, 3, 4]
        matrix = np.column_stack([np.ones(8), labels, np.arange(8)])
        contrast = np.array([0, 1, 0])
        design = {"design": matrix, "contrast": contrast} if glm else {"groups": labels}
        engine = {"presence": presence, "log_transform": False, "freq_weights": weights, **design}
        if statistic == "t_cauchy":
            stats, pvals, extra = _run_t_cauchy_test(power, **engine)
        else:
            stats, pvals, extra, _ = inf._run_l2_test(power, null=null, allow_empty=True, **engine)
        result = cmp.test_diff_freq(
            matrix if glm else labels,
            contrast=contrast if glm else None,
            representation=representation,
            statistic=statistic,
            null=null,
            freq_weights=weights,
            covariance="per_gene" if null == "plugin" else None,
        ).set_index("Feature")
        np.testing.assert_allclose(result.Statistic, stats)
        np.testing.assert_allclose(result.P_value, pvals)
        np.testing.assert_allclose(
            result.loc["g", "Estimate_per_bin"], extra["Estimate_per_bin"][0]
        )
        if not glm:
            np.testing.assert_allclose(
                result.loc["g", "Estimate_per_bin"], power[:4, 0].mean(0) - power[4:, 0].mean(0)
            )
        assert (
            result.attrs["representation"] == representation
            and result.attrs["statistic"] == statistic
        )
        assert result.loc["absent", "status"] == "insufficient_support"
        np.testing.assert_array_equal(
            result["n_cells" if glm else "n_cells_A"], counts.sum(0) if glm else counts[:4].sum(0)
        )

    @pytest.mark.parametrize("statistic,null", [("l2", "permutation"), ("t_cauchy", "analytic")])
    def test_paired_mask_uses_actual_contributors(self, statistic, null):
        from scipy.stats import ttest_1samp

        model, records = _make_cell_spectra()
        single = model.transform(
            np.arange(32).reshape(16, 2),
            ["g"] + ["b"] * 15,
            features=["g"],
            origin=[0, 0],
            origin_kind="nuclear",
        )
        records = [
            (replace(single, cell_id=s.cell_id) if m["unit"] == 0 and m["state"] == "A" else s, m)
            for s, m in records
        ]
        cmp = ComparatorSpherical.from_cell_spectra(
            records, ["g"], transform=model
        ).compute_spectra(unit_key="unit", groupby="state")
        labels = cmp.profile_index_.state
        for rep, pairs in [("excess", 8), ("noise_corrected", 7)]:
            row = cmp.test_diff_freq(
                labels, representation=rep, paired=True, statistic=statistic, null=null
            ).iloc[0]
            assert (row.n_pairs, row.n_cells_A, row.n_cells_B) == (pairs, 3 * pairs, 3 * pairs)
            power = cmp.get_spectra(representation=rep)[:, 0]
            diff = power[labels == "A"] - power[labels == "B"]
            diff = diff[np.isfinite(diff).all(axis=1)]
            np.testing.assert_allclose(row.Estimate_per_bin, diff.mean(0))
            if statistic == "l2":
                signs = np.array(list(itertools.product([-1, 1], repeat=pairs)))
                norms = np.linalg.norm(signs @ diff, axis=1)
                tail = np.mean(norms >= np.linalg.norm(diff.sum(0)) * (1 - 1e-12))
                assert row.P_value == pytest.approx(tail)
            else:
                t = ttest_1samp(diff, 0, axis=0)
                np.testing.assert_allclose(row.T_per_bin, t.statistic)
                np.testing.assert_allclose(row.P_value_per_bin, t.pvalue)

    @pytest.mark.parametrize("representation", ["excess", "noise_corrected"])
    @pytest.mark.parametrize("panel", [["g"], ["g", "missing1", "missing2", "missing3"]])
    def test_signed_contrast_budgets_only_selected_profiles(self, representation, panel):
        model, cells = _make_cell_spectra()
        records = [
            (s, {"tile": m["unit"] // 2, "type": f"{m['state']}{m['unit'] % 2}"}) for s, m in cells
        ]
        selected_types = ("A0", "B1")

        def fit(records):
            return ComparatorSpherical.from_cell_spectra(
                records, panel, transform=model
            ).compute_spectra(unit_key="tile", groupby="type")

        cmp = fit(records)
        reference = fit([(s, m) for s, m in records if m["type"] in selected_types])
        labels = cmp.profile_index_["type"]
        selected = labels[labels.isin(selected_types)].iloc[::-1]
        full_bytes = cmp._sums._mean_bytes_per_gene(representation) * len(panel)
        cmp._sums._budget = cmp._sums._storage_bytes() + full_bytes * len(selected) // len(labels)
        options = {"paired": True, "representation": representation}
        with pytest.raises(MemoryError):
            cmp.get_spectra(representation=representation)
        result = cmp.test_diff_freq(selected, **options)
        expected = reference.test_diff_freq(reference.profile_index_["type"], **options)
        pd.testing.assert_frame_equal(result, expected)
        assert result.set_index("Feature").at["g", "n_pairs"] == 4

    @pytest.mark.parametrize("representation", ["excess", "noise_corrected"])
    def test_full_signed_panel_required_for_df(self, representation):
        cmp = _fit_comparator()
        labels = cmp.profile_index_.unit % 2
        cmp._sums._budget = cmp._sums._storage_bytes() + cmp._sums._mean_bytes_per_gene(
            representation
        )
        with pytest.raises(MemoryError, match="Full signed spectra"):
            cmp.test_diff_freq(labels, representation=representation)
        with pytest.raises(MemoryError, match="Full signed spectra"):
            cmp.get_spectra(representation=representation)
        with pytest.raises(MemoryError, match="two signed gene profiles"):
            next(cmp.iter_profiles(representation=representation))
        assert cmp.test_diff_freq(labels).set_index("Feature").at["g", "status"] == "ok"

    def test_signed_permutations_with_missing_genes_match_shared_engine(self, monkeypatch):
        from sonic.comparators import _inference as inf
        from sonic.statistics import apply_bh_correction

        model, records = _make_cell_spectra()
        names = ["g", "h", "j", "absent"]
        records = [
            (replace(s, feature_names=(names[i % 3] if m["unit"] != i % 3 else "g",)), m)
            for i, (s, m) in enumerate(records)
        ]
        cmp = ComparatorSpherical.from_cell_spectra(
            records, names, transform=model
        ).compute_spectra(unit_key="unit")
        groups = cmp.profile_index_.unit.to_numpy() % 2
        _, power, _, _, presence = next(cmp.iter_profiles(representation="noise_corrected"))
        opts = {
            "null": "permutation",
            "max_exact_permutations": 0,
            "n_perm": 31,
            "random_state": 50,
        }
        _, pvals, _, _ = inf._run_l2_test(
            power, groups=groups, presence=presence, log_transform=False, **opts
        )
        monkeypatch.setattr(inf, "_COMPARISON_WORKSPACE_BYTES", 1)
        result = (
            cmp.test_diff_freq(groups, representation="noise_corrected", **opts)
            .set_index("Feature")
            .reindex(names)
        )
        np.testing.assert_allclose(result.P_value, pvals)
        np.testing.assert_allclose(result.P_adj, apply_bh_correction(pvals))

    def test_validate_signed_options_and_default(self):
        cmp = _fit_comparator()
        labels = cmp.profile_index_.unit % 2
        for rep in ("excess", "noise_corrected"):
            assert cmp.test_diff_freq(labels, representation=rep).attrs["statistic"] == "l2"
            for opts, message in [
                ({"normalize_shape": True}, "observed"),
                ({"statistic": "log_t_cauchy"}, "statistic"),
                ({"statistic": "t_cauchy", "null": "permutation"}, "analytic"),
                ({"covariance": "pooled"}, "per-gene"),
            ]:
                with pytest.raises(ValueError, match=message):
                    cmp.test_diff_freq(labels, representation=rep, **opts)
        with pytest.raises(ValueError, match="representation"):
            cmp.test_diff_freq(labels, representation="unknown")
        with pytest.raises(ValueError, match="statistic"):
            cmp.test_diff_freq(labels, statistic="l2")

    @pytest.mark.parametrize("representation", ["excess", "noise_corrected"])
    def test_zero_signed_spectrum_keeps_supported_units(self, representation):
        model = SphericalTransform([0, 0.2], max_order=1, min_label_count=2)
        cell = model.transform(
            np.zeros((4, 2)),
            ["g", "g", "b", "b"],
            origin=[0, 0],
            origin_kind="nuclear",
            features=["g"],
        )
        records = [(replace(cell, cell_id=i), {"unit": i}) for i in range(6)]
        cmp = ComparatorSpherical.from_cell_spectra(records, transform=model).compute_spectra(
            unit_key="unit"
        )
        assert not cmp.presence_.any()
        row = cmp.test_diff_freq([0, 0, 0, 1, 1, 1], representation=representation).iloc[0]
        assert row.n_obs_A == row.n_obs_B == 3
        assert row.Statistic == 0 and row.P_value == 1
        np.testing.assert_array_equal(row.Estimate_per_bin, np.zeros(2))
