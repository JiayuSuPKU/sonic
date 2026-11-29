"""Read and write spherical detector statistics and additive profile summaries."""

import json
import os
from collections import Counter
from contextlib import ExitStack, closing
from itertools import chain
from os import PathLike
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from sonic.kernels.spherical import SphericalKernel
from sonic.spherical._calibration import FixedCountSum

_CELL_FIELDS = [
    ("n_molecules", pa.int64()),
    ("effective_sites", pa.float64()),
    ("null_shape", pa.float64()),
    ("n_rows", pa.int64()),
]
_SCORE_FIELDS = [
    ("test", pa.string()),
    ("Feature_1", pa.string()),
    ("Feature_2", pa.string()),
    ("count_1", pa.int64()),
    ("count_2", pa.int64()),
    ("n_cells", pa.int64()),
    ("statistic", pa.float64()),
    ("degree_0", pa.float64()),
    ("degree_1", pa.float64()),
    ("degree_2", pa.float64()),
    ("null_mean", pa.float64()),
    ("null_variance", pa.float64()),
    ("null_variance_positive", pa.float64()),
    ("null_variance_negative", pa.float64()),
    ("excess", pa.float64()),
    ("status", pa.string()),
    ("calibration", pa.string()),
    ("P_value", pa.float64()),
    ("P_adj", pa.float64()),
]
_FORMAT = b"sonic.per_cell_statistics.v1"
_BATCH_ROWS = 65_536


def _cell_record(frame):
    if (
        not isinstance(frame, pd.DataFrame)
        or not {"cell_record", "run_id", "spherical"} <= frame.attrs.keys()
    ):
        raise ValueError("Use intact per-cell frames from iter_statistics(for_aggregation=True)")
    record = frame.attrs["cell_record"]
    if len(frame) != (record[-1] if record is not None else 0):
        raise ValueError("Cell roster and statistic row counts disagree")
    return record


def _frame_bytes(frame):
    return int(frame.memory_usage(index=True, deep=True).sum()) + 1024 + 128 * len(frame.columns)


def _frame_batches(frames, batch_bytes=None):
    """Collect complete cells up to a bounded number of rows or roster entries."""
    cells, scores = [], []
    run_id = None
    total = used = 0
    limit = float("inf") if batch_bytes is None else batch_bytes

    def batch():
        roster = pd.DataFrame.from_records(
            cells, columns=["cell_id", *(k for k, _ in _CELL_FIELDS)]
        )
        rows = pd.concat(scores, ignore_index=True) if scores else pd.DataFrame()
        return run_id, settings, roster, (rows,)

    for frame in frames:
        record = _cell_record(frame)
        if run_id is None:
            run_id = frame.attrs["run_id"]
            settings = frame.attrs["spherical"]
        elif frame.attrs["run_id"] != run_id or frame.attrs["spherical"] != settings:
            raise ValueError("Per-cell frames come from different detector runs")
        size = _frame_bytes(frame) if batch_bytes is not None else 0
        if size > limit:
            raise MemoryError(
                "One cell result exceeds the writer allowance. "
                "Increase memory_budget_bytes or select fewer tests."
            )
        full = used + size > limit
        if cells and (full or total >= _BATCH_ROWS or len(cells) >= 1024):
            yield batch()
            cells.clear()
            scores.clear()
            total = used = 0
        used += size
        if record is not None:
            cells.append(record)
        if not frame.empty:
            scores.append(frame)
            total += len(frame)
    if run_id is None:
        raise ValueError("Expected frames from iter_statistics(for_aggregation=True)")
    yield batch()


def write_statistics(path, frames, *, batch_bytes=None):
    """Write the retained cell roster and its per-cell Q and R results to Parquet.

    Parameters
    ----------
    path : str or pathlib.Path
        New directory for ``cells.parquet`` and ``statistics.parquet``.
        The directory is published after both files are complete.
    frames : iterable of pandas.DataFrame
        Frames from one ``DetectorSpherical.iter_statistics(for_aggregation=True)``
        run, in cell order. Keep each frame's metadata and empty-cell entries.
    batch_bytes : int, optional
        Estimated space for one batch of input frames. The detector reserves
        additional space for concatenation and Arrow conversion.

    Returns
    -------
    None

    Raises
    ------
    FileExistsError
        If the destination already exists.
    ValueError
        If the input lacks aggregation metadata, mixes runs, or contains a
        different number of statistic rows than its cell records specify.
    """
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    batches = _frame_batches(frames, batch_bytes)
    first = next(batches)
    run_id, settings, roster = first[:3]
    id_type = pa.array(roster.cell_id).type if len(roster) else pa.string()
    meta = {
        b"format": _FORMAT,
        b"run_id": run_id.encode(),
        b"spherical": json.dumps(settings, default=lambda v: v.item()).encode(),
    }

    def schema(fields):
        return pa.schema([("cell_id", id_type), *fields], metadata=meta)

    cell_schema, score_schema = schema(_CELL_FIELDS), schema(_SCORE_FIELDS)
    all_batches = chain((first,), batches)
    del first
    with TemporaryDirectory(dir=path.parent) as tmp:
        stage = Path(tmp) / "results"
        stage.mkdir()
        with (
            pq.ParquetWriter(stage / "cells.parquet", cell_schema, compression="zstd") as cw,
            pq.ParquetWriter(stage / "statistics.parquet", score_schema, compression="zstd") as sw,
        ):
            for _, _, cells, blocks in all_batches:
                cw.write_table(
                    pa.Table.from_pandas(cells, schema=cell_schema, preserve_index=False)
                )
                for rows in blocks:
                    if not rows.empty:
                        rows = rows.reindex(columns=score_schema.names)
                        rows.attrs.clear()
                        sw.write_table(
                            pa.Table.from_pandas(rows, schema=score_schema, preserve_index=False)
                        )
        stage.rename(path)


def _stored_batches(path):
    """Stream the per-cell score columns needed for grouped Q and R tests."""
    roster = pq.read_table(path / "cells.parquet", partitioning=None)
    with pq.ParquetFile(path / "statistics.parquet") as scores:
        meta, other = roster.schema.metadata or {}, scores.schema_arrow.metadata or {}
        if (
            meta.get(b"format") != _FORMAT
            or not meta.get(b"run_id")
            or any(meta.get(k) != other.get(k) for k in (b"format", b"run_id", b"spherical"))
        ):
            raise ValueError("Expected matching SONIC per-cell statistics tables")
        cells = roster.to_pandas()
        if cells.n_rows.sum() != scores.metadata.num_rows:
            raise ValueError("Cell roster and statistic row counts disagree")
        settings = json.loads(meta[b"spherical"])
        settings["order_weights"] = tuple(settings["order_weights"])
        columns = [
            "cell_id",
            "test",
            "Feature_1",
            "Feature_2",
            "count_1",
            "count_2",
            "n_cells",
            "degree_0",
            "degree_1",
            "degree_2",
            "null_mean",
            "null_variance",
            "null_variance_positive",
            "null_variance_negative",
            "status",
            "calibration",
            "P_value",
        ]
        batches = scores.iter_batches(columns=columns, batch_size=_BATCH_ROWS)
        yield meta[b"run_id"], settings, cells, (batch.to_pandas() for batch in batches)


def _add_rows(frame, positions, cell_ids, depths, effective, shapes, concentrated, states):
    """Replay each test through the live accumulator using its original null components."""
    degrees = frame[["degree_0", "degree_1", "degree_2"]].to_numpy()
    is_r = frame.test.eq("R").to_numpy()
    # R is the difference of two gamma components. Retain both variances exactly,
    # including when a singleton and its complement give a zero positive component.
    variances = np.zeros((len(frame), 3))
    variances[~is_r, 0] = frame.null_variance.to_numpy()[~is_r]
    if is_r.any():
        variances[is_r, 1:] = frame.loc[is_r, ["null_variance_positive", "null_variance_negative"]]
    thirds = 2 * variances**1.5 / np.sqrt(shapes[positions, None])
    moments = np.empty((2, 3))
    for i, row in enumerate(frame.itertuples(index=False)):
        pos = positions[i]
        key = (row.Feature_1, row.Feature_2 if is_r[i] else None)
        group = states[pos]
        if key not in group:
            group[key] = FixedCountSum(int(is_r[i]), population=True, return_pval=True)
        state = group[key]
        if not row.n_cells:
            state.note_ineligible(row.status)
            continue
        moments[0], moments[1] = variances[i], thirds[i]
        state._add_summary(
            depths[pos],
            row.count_1,
            row.count_2 if is_r[i] else depths[pos] - row.count_1,
            degrees[i],
            row.null_mean,
            moments,
            effective[pos],
            concentrated[pos],
            cell_ids[pos],
            row.P_value if row.calibration == "exact" else None,
        )


def aggregate_cells(source, labels):
    """Sum per-cell Q and R scores and their fixed-count null moments by group.

    Parameters
    ----------
    source : str, os.PathLike, or iterable of pandas.DataFrame
        Directory created by ``write_statistics`` or
        intact frames from ``DetectorSpherical.iter_statistics(for_aggregation=True)``
        in their original cell order.
    labels : pandas.Series
        Group labels indexed by unique cell ID. Each retained cell requires a
        nonmissing label. Extra IDs are ignored.

    Returns
    -------
    settings : dict
        Detector settings with ``groupby`` set to the series name or ``"group"``.
    sizes : collections.Counter
        Retained cell count per group, including cells with zero tested genes
        or pairs.
    groups : dict
        Accumulators by group and test. Within each group, ``(gene, None)``
        identifies Q and ``(gene_a, gene_b)`` identifies R. Each value is a
        ``FixedCountSum`` used to compute population statistics and p-values.

    Raises
    ------
    ValueError
        If cell IDs repeat, labels are missing, or the results and cell roster
        disagree about the run, row counts, or cell order.
    """
    if not isinstance(labels, pd.Series) or not labels.index.is_unique:
        raise ValueError("groupby must be a pandas Series indexed by unique cell IDs")
    if isinstance(source, (str, PathLike)):
        batches = _stored_batches(Path(source))
    else:
        batches = _frame_batches(source)
    sizes, groups, seen = Counter(), {}, set()
    with closing(batches):
        for _, run_settings, cells, blocks in batches:
            settings = dict(
                run_settings, groupby=labels.name if labels.name is not None else "group"
            )
            cell_ids = cells.cell_id.to_numpy()
            if not cells.cell_id.is_unique or not seen.isdisjoint(cell_ids):
                raise ValueError("Duplicate cell ID in per-cell statistics")
            seen.update(cell_ids)
            annotations = labels.reindex(cell_ids)
            if annotations.isna().any():
                missing = annotations[annotations.isna()].index[0]
                raise ValueError(f"Missing group annotation for retained cell {missing!r}")
            sizes.update(annotations)
            states = [groups.setdefault(label, {}) for label in annotations.array]
            depths = cells.n_molecules.to_numpy()
            effective = cells.effective_sites.to_numpy()
            shapes = cells.null_shape.to_numpy()
            concentrated = [
                SphericalKernel._sites_are_concentrated(e, n)
                for e, n in zip(effective, depths, strict=True)
            ]
            ends = cells.n_rows.cumsum().to_numpy()
            offset = 0
            for frame in blocks:
                if frame.empty:
                    continue
                positions = np.searchsorted(
                    ends, np.arange(offset, offset + len(frame)), side="right"
                )
                if positions[-1] >= len(cells) or not np.array_equal(
                    cell_ids[positions], frame.cell_id
                ):
                    raise ValueError(
                        "Statistics are out of order or belong to a different cell roster"
                    )
                _add_rows(
                    frame, positions, cell_ids, depths, effective, shapes, concentrated, states
                )
                offset += len(frame)
            if offset != cells.n_rows.sum():
                raise ValueError("Cell roster and statistic row counts disagree")
    return settings, sizes, groups


def write_profile_summaries(path, sums):
    """Write the cell counts and scaled power sums to a Parquet file.

    Each row identifies a unit, its optional group, and a gene. It contains
    the contributing cell count and the observed and expected power sums.
    Noise-corrected power has its own sum and contributor count. File metadata
    records the spectral grid, origin convention, scaling, cell weighting, and
    minimum number of contributing cells.

    Parameters
    ----------
    path : str or pathlib.Path
        Output file in an existing directory. A successful write replaces
        any existing file at this path.
    sums : ProfileSums
        Profile sums populated by ``collect``. The writer saves the sums
        before averaging.

    Returns
    -------
    None
    """
    path = Path(path)
    gene_type = pa.array(sums.names).type
    labels = pa.Table.from_pandas(sums.index, preserve_index=False)
    layout = {
        "band_edges": sums.transform.band_edges.tolist(),
        "max_order": sums.transform.max_order,
        "dimension": sums.transform.dimension,
        "quadrature_order": sums.transform.quadrature_order,
        "min_label_count": sums.transform.min_label_count,
        "min_cells": sums.min_cells,
        "origin_kind": sums.origin_kind,
        "keys": sums.keys,
        "scaling": "power / (p * (1-p))**2",
        "cell_weighting": sums.cell_weighting,
    }
    power_type = pa.list_(pa.float64(), sums.bins)
    aggregation_fields = []
    for name in sums._summary_columns[3:]:
        if name.endswith("power_sum"):
            dtype = power_type
        elif name == "noise_corrected_n_cells":
            dtype = pa.int64()
        else:
            dtype = pa.float64()
        aggregation_fields.append((name, dtype))
    schema = pa.schema(
        [
            ("unit_labels", pa.struct(list(labels.schema))),
            ("gene", gene_type),
            ("n_cells", pa.int64()),
            *aggregation_fields,
        ],
        metadata={b"sonic.spherical": json.dumps(layout).encode()},
    )
    with ExitStack() as stack:
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temp = Path(tmp.name)
        stack.callback(temp.unlink, missing_ok=True)
        with pq.ParquetWriter(temp, schema) as writer:
            for frame in sums.summaries(4096):
                lookup = labels.take(pa.array(frame.pop("profile"))).combine_chunks()
                units = pa.StructArray.from_arrays(
                    [c.chunk(0) for c in lookup.columns], names=sums.keys
                )
                writer.write_table(
                    pa.Table.from_arrays(
                        [
                            units,
                            *[pa.array(frame[k], type=schema.field(k).type) for k in frame],
                        ],
                        schema=schema,
                    )
                )
        os.replace(temp, path)
