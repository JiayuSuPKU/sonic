"""
Top-level factory entry points: :func:`Detector` and :func:`Comparator`.

Thin one-liner discovery face on top of the four explicit classes
(:class:`DetectorIrregular`, :class:`DetectorGrid`,
:class:`ComparatorIrregular`, :class:`ComparatorGrid`). Dispatches on
the runtime type of the input data so users don't have to know the
``Irregular`` / ``Grid`` split:

>>> det = Detector(adata)             # → DetectorIrregular
>>> det = Detector(sdata)             # → DetectorGrid
>>> cmp = Comparator([adata, ...])    # → ComparatorIrregular
>>> cmp = Comparator([sdata, ...])    # → ComparatorGrid

The factories only check ``isinstance`` to pick the right class, then
forward kwargs verbatim. Asymmetry between the two:

- :func:`Detector` does **not** pass the data argument to the
  constructor — the caller chains ``.setup_data(data)`` afterwards
  (matching the explicit-class flow).
- :func:`Comparator` **does** pass the sample list as the first
  positional argument, since both comparator constructors take
  ``samples`` there. Cross-sample contrasts (``design``) are
  supplied later, at test time, on
  :meth:`~sonic.ComparatorIrregular.test_diff_freq` /
  :meth:`~sonic.ComparatorIrregular.test_diff_expr`.

For advanced use (custom kernel selection, sample-list inputs that
mix two backends intentionally) prefer the explicit class names —
the factories deliberately reject mixed-type lists with a
:class:`TypeError`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from sonic.comparators import ComparatorGrid, ComparatorIrregular, ComparatorSpherical
from sonic.detectors.grid import DetectorGrid
from sonic.detectors.irregular import DetectorIrregular
from sonic.detectors.spherical import DetectorSpherical

__all__ = ["Detector", "Comparator"]


def _is_anndata(obj: Any) -> bool:
    """Return True if ``obj`` is an :class:`anndata.AnnData`. Lazy
    import so the factories work even when ``anndata`` isn't
    available — though in practice ``anndata`` is a hard dependency
    of :mod:`sonic`.
    """
    try:
        from anndata import AnnData
    except ImportError:  # pragma: no cover — anndata is a hard dep
        return False
    return isinstance(obj, AnnData)


def _is_spatialdata(obj: Any) -> bool:
    """Return True if ``obj`` is a :class:`spatialdata.SpatialData`.
    Lazy import so the factories raise a clear :class:`TypeError`
    rather than :class:`ImportError` when ``spatialdata`` isn't
    installed.
    """
    try:
        from spatialdata import SpatialData
    except ImportError:
        return False
    return isinstance(obj, SpatialData)


def _supported_types_msg() -> str:
    return (
        "supported types: anndata.AnnData (→ DetectorIrregular / "
        "ComparatorIrregular) or spatialdata.SpatialData (→ "
        "DetectorGrid / ComparatorGrid)"
    )


def Detector(data: Any, **kwargs: Any) -> Any:  # noqa: N802 - factory mimics class names
    """Construct the right :class:`~sonic.Detector` for ``data``.

    Dispatches on ``type(data)``:

    - :class:`anndata.AnnData` → :class:`~sonic.DetectorIrregular`.
    - :class:`spatialdata.SpatialData` → :class:`~sonic.DetectorGrid`.
    - SpatialData or its backed path with ``backend="spherical"`` → :class:`~sonic.DetectorSpherical`.

    The data itself is **not** passed to the constructor — the caller
    is expected to chain ``.setup_data(data, ...)`` afterwards (the
    factory only uses ``data``'s type to pick a class).

    Parameters
    ----------
    data : anndata.AnnData or spatialdata.SpatialData
        The dataset whose type drives the dispatch.
    **kwargs
        Forwarded to the chosen class's ``__init__`` verbatim.

    Returns
    -------
    DetectorIrregular or DetectorGrid
        Constructed (but not yet set up) detector instance.

    Raises
    ------
    TypeError
        If ``data`` is neither an ``AnnData`` nor a ``SpatialData``.

    Examples
    --------
    >>> from sonic import Detector
    >>> det = Detector(adata, kernel_method="gaussian", backend="matrix")
    >>> det = det.setup_data(adata)
    >>> df = det.compute_qstat()
    """
    if kwargs.get("backend") == "spherical":
        if not isinstance(data, (str, Path)) and not _is_spatialdata(data):
            raise TypeError("The spherical detector requires SpatialData or a local Zarr path")
        kwargs.pop("backend")
        return DetectorSpherical(**kwargs)
    if _is_anndata(data):
        return DetectorIrregular(**kwargs)
    if _is_spatialdata(data):
        return DetectorGrid(**kwargs)
    raise TypeError(
        f"Detector cannot dispatch on type {type(data).__name__!r}; {_supported_types_msg()}."
    )


def Comparator(  # noqa: N802 - factory mimics class names
    data_list: Sequence[Any] | Path, **kwargs: Any
) -> Any:
    """Create a comparator for a set of biological samples.

    Parameters
    ----------
    data_list : sequence of anndata.AnnData or sequence of spatialdata.SpatialData
        One object per sample. Use the same input type for all samples.
    **kwargs
        Options for :class:`~sonic.comparators.irregular.ComparatorIrregular`
        (irregular coordinates) or :class:`~sonic.comparators.grid.ComparatorGrid`
        (regular grids). For transcript SpatialData or backed Zarr paths, use
        ``backend="spherical"`` and the options of
        :class:`~sonic.comparators.spherical.ComparatorSpherical`, such as
        ``dimension``, ``freq_edges``, and ``transform_backend``.

    Returns
    -------
    ComparatorIrregular, ComparatorGrid or ComparatorSpherical
        Use ``compute_spectra()`` before testing gene power or mean expression.
        Use ``compute_cross_spectra(pairs)`` before testing gene pairs.
        Supply the sample design when you call a test.

    Raises
    ------
    TypeError
        If the sequence is empty or contains mixed or unsupported types.

    Examples
    --------
    >>> from sonic import Comparator
    >>> comparison = Comparator([control1, control2, case1, case2]).compute_spectra()
    >>> results = comparison.test_diff_freq([0, 0, 1, 1])
    """
    items = [data_list] if isinstance(data_list, (str, Path)) else list(data_list)
    if len(items) == 0:
        raise TypeError(
            f"Comparator requires a non-empty list of samples; {_supported_types_msg()}."
        )
    if kwargs.get("backend") == "spherical":
        if not all(isinstance(item, (str, Path)) or _is_spatialdata(item) for item in items):
            raise TypeError(
                "The spherical comparator requires SpatialData objects or local Zarr paths"
            )
        kwargs.pop("backend")
        return ComparatorSpherical(items, **kwargs)
    all_anndata = all(_is_anndata(x) for x in items)
    all_spatialdata = all(_is_spatialdata(x) for x in items)
    if all_anndata:
        return ComparatorIrregular(items, **kwargs)
    if all_spatialdata:
        return ComparatorGrid(items, **kwargs)
    raise TypeError(
        f"Comparator received a list of mixed / unsupported types "
        f"{[type(x).__name__ for x in items]}; {_supported_types_msg()}."
    )
