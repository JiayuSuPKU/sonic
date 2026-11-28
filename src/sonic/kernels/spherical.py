r"""Spherical kernels for subcellular patterns within one cell.

Connection to flat SONIC kernels
--------------------------------

SONIC's flat ``FFTKernel`` and ``NUFFTKernel`` use Cartesian Fourier waves
to build kernels whose entries depend on the displacement between two positions.
``SphericalKernel`` expands those waves around a chosen origin, such as the
nuclear center. This separates variation with distance from the origin from
variation with direction around it.

Radial and angular similarity
-----------------------------

Let :math:`s_i` be the position of molecule :math:`i`, :math:`o` the origin, and
:math:`r_i=\lVert s_i-o\rVert`. Let :math:`\gamma_{ij}` be the angle between
:math:`s_i-o` and :math:`s_j-o`. The dimension is :math:`d=2` or :math:`3`.
The bandwidth :math:`h` uses the same length unit as the coordinates.

Expanding a Fourier wave in polar or spherical coordinates gives a radial
Bessel function and an angular harmonic. At each frequency, the kernel
multiplies the radial responses at :math:`r_i` and :math:`r_j`. Summing over
the angular modes of degree :math:`\ell` gives a factor that depends only on
:math:`\gamma_{ij}`.

Up to a positive constant for each degree, the similarity matrix is

.. math::

   B_\ell(i,j) \propto A_\ell(\gamma_{ij})
   \int_0^8 t^{d-1} e^{-t^2/2}
   b_\ell(t r_i/h)\, b_\ell(t r_j/h)\,dt.

In 2D, :math:`b_\ell=J_\ell` is a Bessel function and
:math:`A_\ell(\gamma)=\cos(\ell\gamma)`. In 3D, :math:`b_\ell=j_\ell` is a
spherical Bessel function and :math:`A_\ell(\gamma)=P_\ell(\cos\gamma)`,
where :math:`P_\ell` is a Legendre polynomial.

The variable :math:`t` corresponds to a frequency of :math:`t/(2\pi h)`
cycles per unit length. The factor :math:`t^{d-1}` accounts for the size of a
frequency shell in :math:`d` dimensions. The Gaussian weight :math:`e^{-t^2/2}`
suppresses high frequencies. A larger :math:`h` therefore favors broader spatial
patterns. The code uses Gauss-Legendre quadrature on :math:`0\le t\le 8`.
At the origin, the radial response is zero for degrees 1 and 2, so the angle
there has no effect.

Kernel normalization
--------------------

Let :math:`H=I-\mathbf{1}\mathbf{1}^{\mathsf T}/n` subtract the mean over the
:math:`n` measured molecules. Each active degree has positive weight
:math:`w_\ell` and sufficient variation. The normalized kernel is

.. math::

   G=\sum_{\ell\ \mathrm{active}}
     w_\ell\,\frac{B_\ell}{\operatorname{tr}(H B_\ell H)}, \qquad
   C_{ij}=\frac{G_{ij}}{\sqrt{G_{ii}G_{jj}}}, \qquad
   K=\frac{H C H}{\operatorname{tr}(H C H)}.

A molecule with a zero feature vector has zero similarity to all sites before
centering. It still contributes to the cell background.

The code stores a real feature matrix :math:`U` with :math:`K=UU^{\mathsf T}`.
It computes gene scores from :math:`U` without constructing the full kernel.
See :ref:`spherical-kernel-guide` for the degree table and normalization steps.

Binary Q and R scores
---------------------

Let :math:`x_i` be 1 if molecule :math:`i` belongs to gene A and 0 otherwise.
Define :math:`y_i` in the same way for a different gene B. Then
:math:`U^{\mathsf T}x` is the sum of the centered feature vectors for gene A.
Let :math:`a` and :math:`b` be the two gene counts and let
:math:`v(c)=c(n-c)/[n(n-1)]`. For nonconstant labels, :func:`sonic.spatial_q_test`
and :func:`sonic.spatial_r_test` compute

.. math::

   Q_A=\frac{\lVert U^{\mathsf T}x\rVert^2}{v(a)}, \qquad
   R_{AB}=\frac{(U^{\mathsf T}x)^{\mathsf T}(U^{\mathsf T}y)}
                  {\sqrt{v(a)v(b)}}.

The null model fixes the observed positions and gene counts, then assigns labels
uniformly across those positions. Under this model, :math:`E_0[Q_A]=1`.
Each molecule can carry only one gene label, so
:math:`E_0[R_{AB}]=-\sqrt{ab/[(n-a)(n-b)]}`.
Q tests for a score above its null mean. R tests for a score on either side
of its null mean.
"""

import warnings
from functools import cached_property

import numpy as np
from scipy import sparse
from scipy.special import roots_legendre

from sonic.kernels.base import Kernel
from sonic.spherical.basis import iter_basis_orders
from sonic.utils import _parse_memory_budget, _require_integer


class DegenerateSupport(ValueError):
    """The selected degrees have too little spatial variation to form a kernel."""


def _binary_columns(data, n):
    """Prepare a molecule-by-label matrix for feature slicing before dispatch."""
    if not sparse.issparse(data):
        data = np.asarray(data)
    if data.ndim == 1:
        data = data.reshape(-1, 1)
    if data.ndim != 2 or data.shape[0] != n:
        raise ValueError("Binary labels must have shape (molecules,) or (molecules, features)")
    # Keep CSR inputs in their original format until the feature chunk is selected.
    if sparse.issparse(data) and data.format not in {"csr", "csc"}:
        return data.tocsc()
    return data


def _binary_mask(data, j):
    col = data[:, j : j + 1]
    col = col.toarray().ravel() if sparse.issparse(col) else col.ravel()
    if not ((col == 0) | (col == 1)).all():
        raise ValueError("Spherical tests require binary molecule labels (0 or 1)")
    return col.astype(bool)


def _basis_layout(points, origin, bandwidth, order_weights, quadrature_order, *, check_points):
    """Resolve the kernel dimensions for construction and worker memory planning."""
    if (
        np.asarray(bandwidth).ndim != 0
        or np.asarray(bandwidth).dtype.kind not in "fiu"
        or not np.isfinite(bandwidth)
        or bandwidth <= 0
    ):
        raise ValueError("bandwidth must be finite and positive")
    weights = np.asarray(order_weights)
    if weights.dtype.kind not in "fiu":
        raise ValueError("order_weights must be real numbers")
    weights = weights.astype(float)
    if (
        weights.shape != (3,)
        or not np.isfinite(weights).all()
        or np.any(weights < 0)
        or not np.any(weights > 0)
    ):
        raise ValueError(
            "order_weights must contain three finite nonnegative weights with positive total"
        )
    if check_points or quadrature_order is None:
        radius = 0.0
        for i in range(0, len(points), 2048):
            lengths = np.linalg.norm(points[i : i + 2048] - origin, axis=1)
            if not np.isfinite(lengths).all():
                raise ValueError("Nonfinite molecule coordinates or radius")
            radius = max(radius, lengths.max())
    order = (
        max(32, int(np.ceil(4 * radius / bandwidth + 12)))
        if quadrature_order is None
        else _require_integer(quadrature_order, "quadrature_order")
    )
    dims = (1, 2, 2) if points.shape[1] == 2 else (1, 3, 5)
    return order, np.where(weights > 0, dims, 0), weights


class SphericalKernel(Kernel):
    """Build a Fourier-Bessel kernel for one cell in two or three dimensions.

    The constructed kernel combines three degree kernels and is normalized
    to have unit trace. Each degree kernel measures a specific type of pattern:
    Degree 0 measures changes with distance from the origin.
    Degree 1 can detect a pattern on one side of the origin.
    Degree 2 can detect a pattern along an axis in both directions.

    Parameters
    ----------
    coords : array-like
        Physical coordinates with shape ``(n, 2)`` or ``(n, 3)``. Supply one row per molecule.
    origin : array-like of shape (2,) or (3,)
        Reference point in the same coordinate system as ``coords``.
    bandwidth : float
        Positive length in the same units as the coordinates. A larger value
        gives more weight to broad spatial patterns relative to fine patterns.
    order_weights : array-like of length 3, optional
        Relative weights for degrees 0, 1, and 2 before normalization.
        The defaults are 0.50, 0.35, and 0.15. Use zero to omit a degree.
        Use a positive weight for at least one degree. All weights must be nonnegative.
    quadrature_order : int, optional
        Number of radial frequency points for numerical integration.
        By default, the kernel selects this number from the bandwidth and the
        greatest distance from the origin.
    memory_budget_bytes : int or str, default 67108864 (64 MiB)
        Work array budget as a byte count or a size such as ``"32 MiB"`` (minimum 1 MiB).
        The kernel uses this budget to select block sizes and check allocations.
        Total process memory can exceed the budget.

    Raises
    ------
    DegenerateSupport
        The cell has fewer than two molecules, or the kernel cannot normalize
        its spatial features.
    MemoryError
        A required work array exceeds its allowance. The error gives the
        minimum budget for that allocation.

    Examples
    --------
    >>> import numpy as np
    >>> from sonic import SphericalKernel, spatial_q_test, spatial_r_test
    >>> coords = [(0, 0), (1, 0), (0, 1), (2, 1), (2, 2)]
    >>> kernel = SphericalKernel(coords, origin=(0, 0), bandwidth=1.5)
    >>> genes = np.array(["A", "B", "B", "A", "C"])
    >>> q, p_q = spatial_q_test(genes == "A", kernel)
    >>> r, p_r = spatial_r_test(genes == "A", genes == "B", kernel)
    """

    def __init__(
        self,
        coords,
        *,
        origin,
        bandwidth,
        order_weights=(0.50, 0.35, 0.15),
        quadrature_order=None,
        memory_budget_bytes: int | str = 64 << 20,
    ):
        super().__init__()
        points = np.asarray(coords)
        center = np.asarray(origin)
        if points.ndim != 2 or points.shape[1] not in (2, 3) or points.dtype.kind not in "fiu":
            raise ValueError("coords must be a real array with shape (molecules, 2 or 3)")
        self.n, self.dimension = points.shape
        if (
            center.shape != (self.dimension,)
            or center.dtype.kind not in "fiu"
            or not np.isfinite(center).all()
        ):
            raise ValueError("origin must contain one finite physical coordinate per axis")
        self.memory_budget_bytes = _parse_memory_budget(memory_budget_bytes, minimum_bytes=1 << 20)
        if self.n < 2:
            raise DegenerateSupport("At least two molecules are required")
        self.origin = center.astype(float)
        self.quadrature_order, dims, weights = _basis_layout(
            points, self.origin, bandwidth, order_weights, quadrature_order, check_points=True
        )
        self._finite_laws = {}
        self.method = "spherical"
        self.params = {
            "bandwidth": float(bandwidth),
            "order_weights": tuple(weights),
            "quadrature_order": self.quadrature_order,
        }
        # SphericalKernel is low-rank by design, K = UU^T.
        # The factor U has sum(dims) columns per evaluated frequency.
        width = self.quadrature_order * int(dims.sum())
        self._check_workspace("Radial quadrature workspace", 128 * width)
        self._check_workspace("Feature matrix", 8 * self.n * width, divisor=2)
        edges = self.quadrature_order * np.r_[0, np.cumsum(dims)]
        self.order_slices = tuple(slice(a, b) for a, b in zip(edges[:-1], edges[1:], strict=True))
        self.block_rows = min(512, self.memory_budget_bytes // (128 * width))
        # Construct the factor U directly and normalize it.
        self._factor = np.empty((self.n, width), dtype=float)
        self._fill(points, dims)
        self._normalize(weights)
        self._factor.flags.writeable = False

    @classmethod
    def from_coordinates(cls, coords, **kwargs):
        """Build a kernel from molecule coordinates. Supply the origin and bandwidth."""
        return cls(coords, **kwargs)

    def _check_workspace(self, name, required_bytes, *, divisor=1):
        """Check the allowance for one allocation before requesting memory."""
        allowance = self.memory_budget_bytes // divisor
        if required_bytes > allowance:
            minimum = required_bytes * divisor
            mib = 1 << 20
            raise MemoryError(
                f"{name} requires {required_bytes} bytes, exceeding its allowance of "
                f"{allowance} bytes. Set memory_budget_bytes to at least {minimum} bytes "
                f"({(minimum + mib - 1) // mib} MiB rounded up) for this allocation."
            )

    def _blocks(self):
        for start in range(0, self.n, self.block_rows):
            yield slice(start, min(self.n, start + self.block_rows))

    def _fill(self, points, dims):
        """Evaluate the spatial features at each molecule position.

        This gives a real factor U for the kernel. The construction scales
        linearly with the number of molecules. Use polar coordinates in 2D
        and spherical coordinates in 3D. Store the real and imaginary parts
        of each positive angular mode in separate columns.
        """
        nodes, weights = roots_legendre(self.quadrature_order)
        t = (nodes + 1) * 4
        k = t / self.params["bandwidth"]
        # Common factors in the shell measure cancel in per-degree trace scaling.
        weight = np.sqrt(weights * t ** (self.dimension - 1) * np.exp(-t * t / 2))
        max_order = int(np.flatnonzero(dims)[-1])
        for block in self._blocks():
            offsets = points[block] - self.origin
            for degree, basis, _ in iter_basis_orders(
                offsets, k / (2 * np.pi), max_order=max_order, nonnegative_only=True
            ):
                if dims[degree] == 0:
                    continue
                real = self._factor[block, self.order_slices[degree]].reshape(
                    len(offsets), len(k), dims[degree]
                )
                has_zero = self.dimension == 3 or degree == 0
                if has_zero:
                    real[:, :, 0] = basis[:, :, 0].real * weight
                positive = basis[:, :, int(has_zero) :]
                if positive.shape[-1]:
                    real[:, :, int(has_zero) :: 2] = (
                        positive.real * (np.sqrt(2) * weight)[None, :, None]
                    )
                    real[:, :, int(has_zero) + 1 :: 2] = (
                        positive.imag * (np.sqrt(2) * weight)[None, :, None]
                    )

    def _normalize(self, weights):
        """Scale each active degree by its weight and its centered trace.

        Scale each nonzero feature vector to unit length. Then subtract
        the mean vector across molecules. Scale the result so that the kernel
        has a trace of one.
        """
        u = self._factor
        mean = u.mean(axis=0)
        raw = 0.0
        centered = np.zeros_like(mean)
        for block in self._blocks():
            rows = u[block]
            raw += np.einsum("ij,ij->", rows, rows)
            delta = rows - mean
            centered += np.einsum("ij,ij->j", delta, delta)
        traces = np.array([centered[s].sum() for s in self.order_slices])
        active = (traces > 64 * np.finfo(float).eps * max(raw, 1.0e-300)) & (weights > 0)
        self.active_orders = tuple(np.flatnonzero(active).tolist())
        if not self.active_orders:
            raise DegenerateSupport("All weighted spherical degree blocks are constant")
        scales = np.zeros(3)
        scales[active] = np.sqrt(weights[active] / traces[active])
        scale = np.repeat(scales, [s.stop - s.start for s in self.order_slices])
        for block in self._blocks():
            rows = u[block]
            rows *= scale
            norms = np.linalg.norm(rows, axis=1)
            # Angular-only features vanish at the origin. Keep these zero rows for centering.
            np.divide(rows, norms[:, None], out=rows, where=norms[:, None] > 0)
        mean = u.mean(axis=0)
        trace = 0.0
        for block in self._blocks():
            u[block] -= mean
            trace += np.einsum("ij,ij->", u[block], u[block])
        if trace <= 64 * np.finfo(float).eps * self.n:
            raise DegenerateSupport("Normalized spherical features are constant")
        u /= np.sqrt(trace)

    @cached_property
    def _gram(self):
        """Return the matrix of inner products between columns of the feature factor."""
        width = self._factor.shape[1]
        self._check_workspace("Feature Gram matrix", 8 * width * width, divisor=3)
        gram = np.empty((width, width), dtype=float)
        block = max(1, min(width, self.memory_budget_bytes // (32 * width)))
        for i in range(0, width, block):
            np.matmul(self._factor[:, i : i + block].T, self._factor, out=gram[i : i + block])
        return gram

    @cached_property
    def _site_geometry(self):
        """Return the unit-trace kernel diagonal and the sum of its squared entries."""
        diag = np.einsum("ij,ij->i", self._factor, self._factor)
        return diag, float(diag @ diag)

    @cached_property
    def _singleton_variance(self):
        """Variance across singleton placements, using the exact tail's score tolerance."""
        diag, _ = self._site_geometry
        if self.n * np.ptp(diag) <= 1e-12:
            return 0.0
        return float(self.n**2 * np.var(diag))

    @property
    def effective_sites(self):
        """Effective number of molecule sites, the reciprocal of the squared diagonal sum."""
        # Equal site weights give n; cap roundoff at this exact upper bound.
        return min(float(self.n), 1.0 / self._site_geometry[1])

    @staticmethod
    def _sites_are_concentrated(effective_sites, n_molecules):
        """Apply the site concentration rule to live or saved kernel geometry."""
        return bool(effective_sites <= 10 and effective_sites <= 0.25 * n_molecules)

    @cached_property
    def concentrated_sites(self):
        """True if the effective site count is at most 10 and at most 25% of all sites."""
        return self._sites_are_concentrated(self.effective_sites, self.n)

    @cached_property
    def _geometry(self):
        r"""Cache the cell geometry used to calibrate Q and R.

        Return :math:`(d,D,F,\alpha,n_{\mathrm{eff}})` for the centered, unit-trace kernel.
        Here :math:`d` is the kernel diagonal, :math:`D` is the sum of its squared
        diagonal entries, and :math:`F` is the sum of all squared kernel entries.
        The last two values are the gamma shape and the effective number of
        molecule sites, :math:`1/D`.

        See :func:`~sonic.spherical._calibration.moments` for the exact null
        variance equations and :ref:`spherical-fixed-count` for their derivation.
        """
        gram = self._gram
        width = len(gram)
        block = max(1, min(width, self.memory_budget_bytes // (32 * width)))
        third = 0.0
        for i in range(0, width, block):
            rows = gram[i : i + block]
            third += np.einsum("ij,ij->", rows, rows @ gram)
        diag, squared_sum = self._site_geometry
        f = self.square_trace()
        return diag, squared_sum, f, float(f**3 / (2 * third**2)), self.effective_sites

    def __setstate__(self, state):
        """Rebuild derived site summaries from the saved kernel factor on first use."""
        self.__dict__.update(state)
        self.__dict__.pop("_site_geometry", None)
        self.__dict__.pop("_singleton_variance", None)
        self.__dict__.pop("concentrated_sites", None)
        self.__dict__.pop("_geometry", None)

    def _project(self, x):
        if not sparse.issparse(x):
            x = np.asarray(x)
        if x.ndim not in (1, 2) or x.shape[0] != self.n:
            raise ValueError("Kernel inputs must have shape (n,) or (n, features)")
        return (x.T @ self._factor).T

    def Kx(self, x):
        """Apply the kernel to a vector or to each column of a matrix.

        Supply one row per molecule. The result has the same shape as the input.
        """
        return self._factor @ self._project(x)

    def xtKx(self, x):
        """Return the quadratic form ``x.T @ K @ x`` for each input column."""
        projection = self._project(x)
        return np.sum(projection * projection, axis=0)

    def xtKy(self, x, y):
        """Return the bilinear form ``x.T @ K @ y`` for each pair of matching columns."""
        one, two = self._project(x), self._project(y)
        if one.shape != two.shape:
            raise ValueError("xtKy requires paired columns of the same shape")
        return np.sum(one * two, axis=0)

    def trace(self):
        """Return the sum of the diagonal entries of the kernel. This sum is one."""
        return 1.0

    def square_trace(self):
        """Return the sum of the squared eigenvalues of the kernel."""
        return float(np.einsum("ij,ij->", self._gram, self._gram))

    def eigenvalues(self, k=None):
        """Return the largest ``k`` kernel eigenvalues in decreasing order.

        Omit ``k`` to get one value per molecule. This calculation uses a
        dense matrix of inner products between feature columns.
        """
        count = self.n if k is None else min(self.n, _require_integer(k, "k"))
        vals = np.maximum(np.linalg.eigvalsh(self._gram)[::-1][:count], 0)
        return np.pad(vals, (0, count - len(vals)))

    def _components(self, count, vector, other_count=None, other=None):
        r"""Return the contributions of angular degrees 0, 1, and 2 to Q or R.

        Parameters
        ----------
        count : int
            Number of molecules with label A. The count must lie between 1 and
            :math:`n-1`, where :math:`n` is the number of molecules in the cell.
        vector : ndarray of shape (width,)
            Sum :math:`U^{\mathsf T}x` of the normalized feature vectors for
            molecules with label A. Here :math:`x` is its binary label vector.
        other_count : int, optional
            Number of molecules with label B. Supply this count with ``other``
            for R. The two labels must be disjoint and nonconstant.
        other : ndarray of shape (width,), optional
            Sum :math:`U^{\mathsf T}y` for label B. Omit it to compute Q.

        Returns
        -------
        components : ndarray of shape (3,)
            Contributions in degree order. Their sum is the full Q or R score.
            Q contributions are nonnegative. R contributions can have either sign.
            An inactive degree contributes zero.

        Notes
        -----
        Let :math:`U_\ell` select the feature columns for degree :math:`\ell`.
        Write :math:`s_{A\ell}=U_\ell^{\mathsf T}x` and
        :math:`s_{B\ell}=U_\ell^{\mathsf T}y`. For counts :math:`a,b` and
        :math:`v(c)=c(n-c)/[n(n-1)]`, the entries are

        .. math::

           Q_\ell=\frac{\lVert s_{A\ell}\rVert^2}{v(a)},\qquad
           R_\ell=\frac{s_{A\ell}^{\mathsf T}s_{B\ell}}{\sqrt{v(a)v(b)}}.

        The p-value uses the full score.
        """

        def v(m):
            return m * (self.n - m) / (self.n * (self.n - 1))

        if other is None:
            other = vector
            scale = v(count)
        else:
            scale = np.sqrt(v(count) * v(other_count))
        return np.array([vector[s] @ other[s] for s in self.order_slices]) / scale

    def _binary_test(self, x, y, return_pval):
        """Test one binary label column at a time.

        For Q, supply one label array. For R, supply two arrays with matching
        columns. In each pair, a molecule can have at most one positive label.
        A constant label gives a missing score. If requested, return p-values
        under the fixed-count null model with the scores.
        """
        from sonic.spherical._calibration import CONCENTRATED_SITES_WARNING, FixedCountSum

        if y is not None and x.shape != y.shape:
            raise ValueError("Spherical R requires paired columns of the same shape")
        if sparse.issparse(x):
            x = x.tocsc()
        if sparse.issparse(y):
            y = y.tocsc()
        scores = np.full(x.shape[1], np.nan)
        pvals = np.full_like(scores, np.nan)
        warn_concentrated_sites = False
        for j in range(len(scores)):
            one = _binary_mask(x, j)
            two = None if y is None else _binary_mask(y, j)
            if two is not None and np.any(one & two):
                raise ValueError("Spherical R requires disjoint gene labels")
            a = int(one.sum())
            b = self.n - a if two is None else int(two.sum())
            if not (0 < a < self.n and 0 < b < self.n):
                continue
            s = self._project(one)
            t = None if two is None else self._project(two)
            terms = self._components(a, s, b, t)
            scores[j] = terms.sum()
            if return_pval:
                summary = FixedCountSum(int(y is not None), population=False, return_pval=True)
                summary.add(self, a, b, terms)
                result = summary.result()
                pvals[j] = result["P_value"]
                warn_concentrated_sites |= result["status"] == "concentrated_sites"
        if warn_concentrated_sites:
            warnings.warn(CONCENTRATED_SITES_WARNING, RuntimeWarning, stacklevel=2)
        if scores.size == 1:
            scores, pvals = float(scores[0]), float(pvals[0])
        return (scores, pvals) if return_pval else scores
