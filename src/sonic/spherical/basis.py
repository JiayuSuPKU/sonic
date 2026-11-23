"""Evaluate polar and spherical Fourier basis functions at molecule positions.

A basis function describes a reference pattern. Its radial part depends on
distance from the origin. Its angular part depends on direction. Degree zero
uses distance alone. Higher degrees also describe variation with direction.
Use ``iter_basis_orders`` to evaluate these functions in 2D or 3D.
"""

from __future__ import annotations

import numpy as np
from scipy.special import j0, j1, jv, spherical_jn

from sonic.utils import _require_integer

try:
    from scipy.special import sph_harm_y
except ImportError:  # SciPy < 1.15 reverses the angle and index arguments.
    from scipy.special import sph_harm

    def sph_harm_y(n, m, theta, phi):
        """Evaluate one spherical harmonic with an older SciPy version.

        ``n`` is the degree and ``m`` is the mode index. Give the polar angle
        ``theta`` first and the azimuth ``phi`` second. Both angles are in radians.
        """
        return sph_harm(m, n, phi, theta)


def _mode_indices(dimension, max_order):
    """Return the degree and signed mode number for each public coefficient column."""
    if dimension == 2:
        modes = np.arange(-max_order, max_order + 1)
        return np.abs(modes), modes
    degrees = np.arange(max_order + 1)
    modes = np.concatenate([np.arange(-degree, degree + 1) for degree in degrees])
    return np.repeat(degrees, 2 * degrees + 1), modes


def _restore_signed_modes(values, dimension, degree):
    """Reconstruct the negative modes for one degree from the nonnegative modes."""
    if degree == 0:
        return values
    if dimension == 2:
        negative = (-1) ** degree * values.conj()
    else:
        # Count down from m = degree to 1 so that the output starts at -degree.
        parity = (-1.0) ** np.arange(degree, 0, -1)
        negative = values[..., :0:-1].conj() * parity
    return np.concatenate((negative, values), axis=-1)


def _angular_basis(points, dimension, max_order):
    """Return the radius and the nonnegative angular modes for each point.

    Give coordinates relative to the origin. The radius array has one entry per
    point. Columns run by degree, then by nonnegative mode number.

    In 2D, mode m has value ``exp(-1j * m * azimuth)``. In 3D, each column
    contains the conjugate spherical harmonic multiplied by ``sqrt(4*pi)``.
    This factor gives the degree-zero angular mode a value of one.
    """
    radius = np.linalg.norm(points, axis=1)
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    if dimension == 2:
        orders = np.arange(max_order + 1)
        return radius, np.exp(-1j * azimuth[:, None] * orders)
    cosine = np.divide(points[:, 2], radius, out=np.ones_like(radius), where=radius > 0)
    theta = np.arccos(np.clip(cosine, -1, 1))
    angular = np.column_stack(
        [
            np.sqrt(4 * np.pi) * sph_harm_y(ell, m, theta, azimuth).conj()
            for ell in range(max_order + 1)
            for m in range(ell + 1)
        ]
    )
    return radius, angular


def _radial_basis(argument, dimension, max_order):
    """Return one array of radial factors per degree, starting at degree zero.

    Supply the dimensionless argument ``2*pi*radius*frequency``. Each result
    has the same shape as the input. In 2D, degree L uses the Bessel function
    ``J_L``. In 3D, it uses the spherical Bessel function ``j_L``.
    """
    if dimension == 3:
        return [spherical_jn(ell, argument) for ell in range(max_order + 1)]
    result = [j0(argument)]
    if max_order:
        result.append(j1(argument))
    # Use the recurrence only where the argument exceeds the largest order.
    use_recurrence = argument > max_order
    for order in range(2, max_order + 1):
        values = np.empty_like(argument)
        values[use_recurrence] = (
            2 * (order - 1) / argument[use_recurrence] * result[-1][use_recurrence]
            - result[-2][use_recurrence]
        )
        values[~use_recurrence] = jv(order, argument[~use_recurrence])
        result.append(values)
    return result


def iter_basis_orders(offsets, frequencies, *, max_order, nonnegative_only=False):
    """Yield Fourier basis values for one angular degree at a time.

    Parameters
    ----------
    offsets : array-like
        Supply one row of finite coordinates per molecule. Subtract the chosen origin first.
        Use two columns for XY or three columns for XYZ.
    frequencies : array-like
        Supply a vector of finite, nonnegative radial frequencies in cycles per unit of
        length. For offsets in micrometres, use cycles per micrometre.
    max_order : int
        Highest angular degree to evaluate. Use zero for a radial analysis.
    nonnegative_only : bool, default False
        Return only modes with m >= 0. For degree L, this gives mode L in 2D
        and modes zero through L in 3D.

    Yields
    ------
    result : tuple
        Each tuple contains ``(degree, basis, radial)``. Degrees run from zero
        through ``max_order``. The complex ``basis`` array has shape
        (molecules, frequencies, modes). The real ``radial`` array has shape
        (molecules, frequencies). It contains the radial factor for that degree.

    Notes
    -----
    By default, the 2D modes at degree L above zero are -L and +L, in that order.
    The 3D modes run from -L through +L. Both cases have one mode at degree zero.
    The evaluator computes each nonnegative mode once. It reconstructs mode -m
    as ``(-1)**m * conj(mode_m)`` when the caller requests the full basis.
    The separate radial factor always uses degree L.
    To limit memory use, pass one block of molecules per call.

    Examples
    --------
    Two points at the same distance from the origin have the same degree-zero value.

    >>> blocks = iter_basis_orders([[2, 0], [0, 2]], [0.1], max_order=1)
    >>> degree, basis, radial = next(blocks)
    >>> degree, basis.shape, bool(np.allclose(basis[0], basis[1]))
    (0, (2, 1, 1), True)
    >>> degree, basis, radial = next(blocks)
    >>> degree, basis.shape
    (1, (2, 1, 2))
    """
    if np.iscomplexobj(offsets) or np.iscomplexobj(frequencies):
        raise ValueError("offsets and frequencies must be real.")
    points = np.asarray(offsets, dtype=float)
    frequencies = np.asarray(frequencies, dtype=float)
    if points.ndim != 2 or points.shape[1] not in (2, 3) or not np.isfinite(points).all():
        raise ValueError("offsets must be finite with shape (molecules, 2 or 3).")
    if frequencies.ndim != 1 or not np.isfinite(frequencies).all() or np.any(frequencies < 0):
        raise ValueError("frequencies must be a finite, nonnegative vector.")
    max_order = _require_integer(max_order, "max_order", 0)
    dimension = points.shape[1]
    radius, angular = _angular_basis(points, dimension, max_order)
    radial = _radial_basis(2 * np.pi * radius[:, None] * frequencies, dimension, max_order)
    start = 0
    for degree, factor in enumerate(radial):
        stop = start + (1 if dimension == 2 else degree + 1)
        values = factor[:, :, None] * angular[:, None, start:stop]
        if not nonnegative_only:
            values = _restore_signed_modes(values, dimension, degree)
        yield degree, values, factor
        start = stop
