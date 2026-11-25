"""Stream complete segmented cells from SpatialData transcript points."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sonic.utils import _parse_memory_budget, _require_integer

_DEFAULT_MIN_QV = 20


@dataclass
class TranscriptCell:
    """Hold the transcripts and origin for one segmented cell.

    Each cell owns its packed transcript rows in memory. Feature indices refer
    to a shared list of names that grows as the reader encounters new genes.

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


def _group_cell_rows(fragments, keys, cell_ordered, budget):
    """Keep one ordered cell, or all unordered rows, within the reader allowance."""
    buffers = {}
    buffered_bytes = 0
    previous = None
    for index, payload in fragments:
        if cell_ordered and previous is not None and index != previous:
            if index < previous:
                raise ValueError("Cells cross ordered batches out of order; use cell_ordered=False")
            yield previous, buffers.pop(previous)
            buffered_bytes = 0
        previous = index
        buffered_bytes += len(payload)
        if buffered_bytes > budget:
            hint = "" if cell_ordered else " Use cell_ordered=True for cell-table-ordered input."
            raise MemoryError(
                f"Cell {keys[index]!r}: buffering transcript rows requires at least "
                f"{buffered_bytes} bytes; reader memory_budget_bytes is {budget} bytes.{hint}"
            )
        if index not in buffers:
            buffers[index] = bytearray()
        buffers[index].extend(payload)
    for index in sorted(buffers):
        yield index, buffers.pop(index)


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
    min_qv=_DEFAULT_MIN_QV,
    min_cell_molecules: int = 1,
    valid_origin_key=None,
    cell_ordered=False,
    memory_budget_bytes: int | str = 256 << 20,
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
    Set ``min_cell_molecules`` to a positive integer to yield cells with at least that many
    transcripts after quality filtering and assembly across input batches.
    The default of one yields every nonempty selected cell.
    Set ``valid_origin_key`` to skip cells whose origin flag is false or missing.

    Set ``cell_ordered=True`` if the transcripts follow the row order of the cell table
    across all input batches to buffer one cell at a time. Otherwise, the reader
    groups all selected rows in memory. Exceeding the packed-row budget raises
    MemoryError. The legacy scratch_dir argument is accepted and has no effect.

    ``memory_budget_bytes`` accepts a byte count or a size string such as ``"32 MiB"``
    (default 256 MiB, minimum 1 MiB). It also controls the input block size. A Zarr store
    supplies rows in batches. An in-memory SpatialData object must also fit one Dask partition.
    Allow extra memory for input data, cell and feature metadata, decoder buffers,
    and results you keep.
    """
    from spatialdata import read_zarr
    from spatialdata.models import PointsModel, get_axes_names
    from spatialdata.transformations import get_transformation

    if dimension not in (2, 3) or origin_kind not in ("cell", "nuclear"):
        raise ValueError("Use dimension 2 or 3 and a nuclear or cell origin")
    memory_budget_bytes = _parse_memory_budget(memory_budget_bytes, minimum_bytes=1 << 20)
    min_cell_molecules = _require_integer(min_cell_molecules, "min_cell_molecules")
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
    # Bound decoder and coordinate-conversion batches independently of the packed-cell buffer.
    frames = _iter_transcript_frames(
        source,
        points,
        points_key,
        columns,
        batch_rows=min(block_rows, 262_144),
        selected=requested,
        cell_key=cell_key,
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
        # The Parquet scanner has already selected the requested cell IDs.
        None if isinstance(source, (str, Path)) else requested,
    )
    if valid_origins is not None:
        fragments = ((index, rows) for index, rows in fragments if valid_origins[index])
    for cell_index, rows in _group_cell_rows(fragments, keys, cell_ordered, memory_budget_bytes):
        transcripts = np.frombuffer(rows, dtype=dtype)
        if len(transcripts) < min_cell_molecules:
            continue
        origin = origins[cell_index]
        if not np.isfinite(origin).all():
            raise ValueError(f"Invalid origin for cell {keys[cell_index]}")
        yield TranscriptCell(
            keys[cell_index],
            origin,
            origin_kind,
            {name: values[cell_index] for name, values in groups.items()},
            transcripts,
            feature_names,
            block_rows,
        )
