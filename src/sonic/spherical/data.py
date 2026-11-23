"""Stream complete segmented cells from SpatialData transcript points."""

from __future__ import annotations

import itertools
import sqlite3
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class TranscriptCell:
    """Hold the transcripts and origin for one segmented cell.

    Read the transcripts before you request the next cell from the iterator.
    The reader can store a large cell in a temporary file. It closes that file
    when you request the next cell or close the iterator. To keep coordinates
    for later use, copy the rows you need.

    Attributes
    ----------
    cell_id : object
        Cell identifier from the cell table. The reader uses this value to match
        transcript rows to the cell.
    origin : numpy.ndarray
        Reference point for this cell. It contains two or three coordinates in
        micrometres, in the same coordinate system as the transcripts.
    origin_kind : str
        Source of the reference point. Use ``"nuclear"`` for the nucleus or
        ``"cell"`` for the whole cell.
    annotations : dict
        Values from the requested cell table columns, keyed by column name.
        For example, ``annotations["cell_type"]`` contains the cell type if requested.
    _rows : numpy.ndarray
        Private storage with one row per transcript. The ``xyz`` field holds its
        coordinates. The ``gene`` field holds an integer index into ``_names``.
        The reader can map these rows to a temporary file for a large cell.
    _names : list
        Private list of feature names shared across cells from this reader.
        Each integer code in ``_rows["gene"]`` selects one name from this list.
    _block_rows : int
        Maximum number of transcript rows that ``blocks()`` yields at one time.
    """

    cell_id: object
    origin: np.ndarray
    origin_kind: str
    annotations: dict
    _rows: np.ndarray
    _names: list
    _block_rows: int

    def __len__(self):
        return len(self._rows)

    @property
    def coordinates(self):
        """Return a view of the transcript coordinates in micrometres."""
        return self._rows["xyz"]

    def feature_counts(self):
        """Count the transcripts for each feature in this cell."""
        codes, counts = np.unique(self._rows["gene"], return_counts=True)
        return pd.Series(counts, index=[self._names[i] for i in codes], dtype=int)

    def blocks(self):
        """Yield coordinates and feature labels for one block of transcripts at a time."""
        for start in range(0, len(self), self._block_rows):
            rows = self._rows[start : start + self._block_rows]
            yield (
                rows["xyz"],
                np.fromiter((self._names[k] for k in rows["gene"]), dtype=object, count=len(rows)),
            )

    def transform_input(self):
        """Return the transform arguments for a cell that fits in one transcript block."""
        if len(self) > self._block_rows:
            raise MemoryError("Use cell.blocks() for this cell or increase memory_budget_bytes")
        coords, labels = next(self.blocks())
        return {
            "cell_id": self.cell_id,
            "coords": coords,
            "labels": labels,
            "origin": self.origin,
            "origin_kind": self.origin_kind,
        }


def _iter_transcript_frames(source, points, points_key, columns, batch_rows, selected, cell_key):
    """Read transcript rows in batches from a Zarr store or a SpatialData object."""
    if isinstance(source, (str, Path)):
        import pyarrow.dataset as ds
        from dask.utils import natural_sort_key

        layout = Path(source) / "points" / points_key / "points.parquet"
        dataset = ds.dataset(layout, format="parquet")

        predicate = None if selected is None else ds.field(cell_key).isin(list(selected))
        fragments = dataset.get_fragments(filter=predicate)
        # Dask numbers the partitions. Read part.9 before part.10.
        for fragment in sorted(fragments, key=lambda fragment: natural_sort_key(fragment.path)):
            batches = fragment.scanner(
                columns=columns,
                filter=predicate,
                batch_size=batch_rows,
                use_threads=False,
                batch_readahead=0,
                fragment_readahead=0,
            ).to_batches()
            for batch in batches:
                if batch.num_rows:
                    yield batch.to_pandas()
    else:
        # Dask loads one full partition before the reader can split it into batches.
        for partition in points[columns].to_delayed():
            frame = partition.compute(scheduler="synchronous")
            for start in range(0, len(frame), batch_rows):
                yield frame.iloc[start : start + batch_rows]


def _iter_cell_fragments(  # noqa: C901
    frames,
    cell_ids,
    affine,
    axes,
    feature_key,
    cell_key,
    qv_key,
    min_qv,
    dtype,
    feature_names,
    selected,
):
    """Convert coordinates and encode feature labels. Yield one cell fragment at a time."""
    feature_codes = {}
    for frame in frames:
        if selected is not None:
            frame = frame[frame[cell_key].isin(selected)]
        if qv_key is not None:
            frame = frame[frame[qv_key] >= min_qv]
        if frame.empty:
            continue
        cell_indices = cell_ids.get_indexer(frame[cell_key])
        if (cell_indices < 0).any():
            raise ValueError(
                "Unknown cell ID in transcript points; filter unassigned points explicitly"
            )
        local_codes, batch_features = pd.factorize(frame[feature_key], sort=False)
        if (local_codes < 0).any():
            raise ValueError("Missing transcript feature")
        global_codes = np.empty(len(batch_features), dtype=np.int32)
        for local_code, feature in enumerate(batch_features):
            if feature not in feature_codes:
                feature_codes[feature] = len(feature_names)
                feature_names.append(feature)
            global_codes[local_code] = feature_codes[feature]
        xyz = frame[list(axes)].to_numpy(dtype=float)
        xyz = xyz @ affine[:-1, :-1].T + affine[:-1, -1]
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite molecule coordinates")
        row_order = np.argsort(cell_indices, kind="stable")
        cell_indices = cell_indices[row_order]
        data = np.empty(len(frame), dtype=dtype)
        data["xyz"] = xyz[row_order, : dtype["xyz"].shape[0]]
        data["gene"] = global_codes[local_codes[row_order]]
        cell_offsets = np.r_[0, np.flatnonzero(np.diff(cell_indices)) + 1, len(cell_indices)]
        for start, stop in zip(cell_offsets[:-1], cell_offsets[1:], strict=True):
            yield int(cell_indices[start]), data[start:stop].tobytes()


def _sort_fragments_on_disk(fragments, root, budget):
    """Sort fragments by cell on disk. Keep the input order within each cell."""
    connection = sqlite3.connect(root / "cells.sqlite")
    try:
        connection.execute("pragma journal_mode=off")
        connection.execute("pragma synchronous=off")
        connection.execute("pragma temp_store=file")
        connection.execute(f"pragma cache_size=-{max(32, budget // 8192)}")
        connection.execute(
            "create table cells(c integer, seq integer, rows blob, primary key(c,seq)) without rowid"
        )
        connection.executemany(
            "insert into cells values(?,?,?)",
            (
                (cell_index, sequence, payload)
                for sequence, (cell_index, payload) in enumerate(fragments)
            ),
        )
        connection.commit()
        yield from connection.execute("select c, rows from cells order by c,seq")
    finally:
        connection.close()


def _read_cell_table(source, table_key, columns):
    """Read the selected cell annotations and their coordinate metadata."""
    if not isinstance(source, (Path, str)):
        table = source.tables[table_key]
        return table.obs, table.uns.get("sonic_coordinates", {})
    import zarr
    from anndata.io import read_elem

    # Read only the requested columns. The count matrix can contain billions of entries.
    group = zarr.open_group(Path(source) / "tables" / table_key, mode="r")
    obs = group["obs"]
    keys = [k for k in columns if k in obs]
    frame = pd.DataFrame(
        {k: read_elem(obs[k]) for k in keys}, index=pd.Index(read_elem(obs[obs.attrs["_index"]]))
    )
    meta = read_elem(group["uns/sonic_coordinates"]) if "uns/sonic_coordinates" in group else {}
    return frame, meta


def iter_spatial_cells(  # noqa: C901
    source,
    *,
    points_key="transcripts",
    table_key="cells",
    cell_key=None,
    feature_key=None,
    dimension=2,
    origin_columns=None,
    origin_kind="nuclear",
    coordinate_system="global",
    annotations=(),
    cell_ids=None,
    qv_key=None,
    min_qv=20,
    valid_origin_key=None,
    cell_ordered=False,
    memory_budget_bytes=256 << 20,
    scratch_dir=None,
) -> Iterator[TranscriptCell]:
    """Yield one segmented cell at a time from SpatialData or a local Zarr store.

    The reader uses the instance and feature columns named in the SpatialData
    points metadata. If a key is absent, it uses ``cell_index`` or ``feature_name``,
    respectively. Set ``cell_key`` or ``feature_key`` to override either choice.
    Cell IDs must match the same column in the cell table, or its index if the column is absent.

    Supply cell origins in micrometres in the selected coordinate system.
    The reader converts transcript coordinates to that system. All transcripts
    that pass the quality filter provide the background for each cell.
    Set ``valid_origin_key`` to skip cells whose origin flag is false or missing.

    Set ``cell_ordered=True`` if the transcripts follow the row order of the cell table
    across all input batches. Otherwise, the reader groups transcripts on local disk.

    ``memory_budget_bytes`` controls the reader's block size. A Zarr store supplies
    rows in batches. An in-memory SpatialData object must also fit one Dask partition.
    Allow extra memory for input data, cell and feature metadata, decoder buffers,
    and results you keep.
    """
    from spatialdata import read_zarr
    from spatialdata.models import PointsModel, get_axes_names
    from spatialdata.transformations import get_transformation

    if dimension not in (2, 3) or origin_kind not in ("cell", "nuclear"):
        raise ValueError("Use dimension 2 or 3 and a nuclear or cell origin")
    if not isinstance(memory_budget_bytes, int) or memory_budget_bytes < (1 << 20):
        raise ValueError("memory_budget_bytes must be an integer >= 1 MiB")
    if origin_columns is None:
        prefix = "nucleus" if origin_kind == "nuclear" else "cell"
        origin_columns = [f"{prefix}_centroid_{axis}" for axis in "xyz"[:dimension]]
    if len(origin_columns) != dimension:
        raise ValueError("One explicit origin coordinate per dimension is required")

    # Load SpatialData object and use its API to get coordinate transformation.
    sdata = read_zarr(source, selection=["points"]) if isinstance(source, (Path, str)) else source
    points = sdata.points[points_key]
    point_keys = points.attrs.get(PointsModel.ATTRS_KEY, {})
    if cell_key is None:
        cell_key = point_keys.get(PointsModel.INSTANCE_KEY) or "cell_index"
    if feature_key is None:
        feature_key = point_keys.get(PointsModel.FEATURE_KEY) or "feature_name"
    requested_columns = {cell_key, *origin_columns, *annotations}
    if valid_origin_key:
        requested_columns.add(valid_origin_key)
    # Read the cell table with the requested columns.
    obs, meta = _read_cell_table(source, table_key, requested_columns)
    if meta and (meta.get("system") != coordinate_system or meta.get("unit") != "um"):
        raise ValueError("Table origin coordinate system/unit mismatch")
    missing = set(origin_columns) | set(annotations)
    if valid_origin_key:
        missing.add(valid_origin_key)
    if missing - set(obs):
        raise ValueError(f"Cell table missing columns {sorted(missing - set(obs))}")
    keys = pd.Index(obs[cell_key]) if cell_key in obs else obs.index
    if keys.hasnans or not keys.is_unique:
        raise ValueError("Cell table requires unique nonmissing IDs")
    origins = obs[list(origin_columns)].to_numpy(dtype=float)
    valid_origins = (
        obs[valid_origin_key].fillna(False).to_numpy(dtype=bool) if valid_origin_key else None
    )
    groups = {name: obs[name].array for name in annotations}
    requested = None if cell_ids is None else set(cell_ids)
    if requested is not None and not pd.Index(list(requested)).isin(keys).all():
        raise ValueError("Unknown requested cell ID")
    axes = get_axes_names(points)
    if len(axes) < dimension:
        raise ValueError("Missing spatial axes")
    affine = get_transformation(points, to_coordinate_system=coordinate_system).to_affine_matrix(
        axes, axes
    )
    # Store each transcript as two or three coordinates and an integer feature code.
    dtype = np.dtype([("xyz", "f8", dimension), ("gene", "i4")])
    # Allow 512 bytes per input row to account for temporary arrays during conversion.
    block_rows = max(1, memory_budget_bytes // 512)
    columns = [*axes, cell_key, feature_key] + ([qv_key] if qv_key else [])
    frames = _iter_transcript_frames(
        source, points, points_key, columns, block_rows, requested, cell_key
    )
    # Each fragment holds one cell's rows from one input batch.
    # All batches share the same list of feature names so each code keeps its meaning.
    feature_names = []
    fragments = _iter_cell_fragments(
        frames,
        keys,
        affine,
        axes,
        feature_key,
        cell_key,
        qv_key,
        min_qv,
        dtype,
        feature_names,
        requested,
    )
    with tempfile.TemporaryDirectory(dir=scratch_dir, prefix="sonic-cells-") as directory:
        root = Path(directory)
        # A cell can span batches. For unordered input, sort fragments on disk
        # so that all fragments for the same cell are adjacent.
        ordered_fragments = (
            fragments
            if cell_ordered
            else _sort_fragments_on_disk(fragments, root, memory_budget_bytes)
        )
        previous_cell_index = -1
        for cell_index, group in itertools.groupby(
            ordered_fragments, key=lambda fragment: fragment[0]
        ):
            # A repeated or decreasing table index here means the input order was incorrect.
            if cell_index <= previous_cell_index:
                raise ValueError("Cells cross ordered batches out of order; use cell_ordered=False")
            previous_cell_index = cell_index
            # Skip cells that the table flags. For each remaining cell, require a finite origin.
            if valid_origins is not None and not valid_origins[cell_index]:
                continue
            origin = origins[cell_index]
            if not np.isfinite(origin).all():
                raise ValueError(f"Invalid origin for cell {keys[cell_index]}")
            row_buffer = bytearray()
            cell_file = None
            try:
                for _, payload in group:
                    # When a cell outgrows one block, move its buffered rows to disk.
                    # Append the rest of this cell to the same file.
                    if (
                        cell_file is None
                        and len(row_buffer) + len(payload) > block_rows * dtype.itemsize
                    ):
                        cell_file = tempfile.TemporaryFile(dir=root)
                        cell_file.write(row_buffer)
                        row_buffer.clear()
                    if cell_file is None:
                        row_buffer.extend(payload)
                    else:
                        cell_file.write(payload)
                # Expose the rows as an array. A memory map lets the caller read a large cell in blocks.
                if cell_file is None:
                    data = np.frombuffer(row_buffer, dtype=dtype)
                else:
                    cell_file.flush()
                    data = np.memmap(cell_file, mode="r", dtype=dtype)
                # Yield one complete cell. Keep its temporary file open while the caller reads it.
                yield TranscriptCell(
                    keys[cell_index],
                    origin,
                    origin_kind,
                    {name: values[cell_index] for name, values in groups.items()},
                    data,
                    feature_names,
                    block_rows,
                )
            finally:
                if cell_file is not None:
                    cell_file.close()
