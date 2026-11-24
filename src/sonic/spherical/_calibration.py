r"""Calculate fixed-count null means, variances, and p-values for spherical Q and R.

Keep the molecule positions and the count of each gene fixed within each cell.
Give equal probability to each allowed assignment of labels. Q uses one binary
label (test 0). R uses two disjoint binary labels (test 1).

.. rubric:: Calibration strategy

**Single cell.** For Q, use the exact null when the gene or its complement has
one molecule. For R, use it when the two genes are a singleton and its
complement. For other counts, approximate centered Q with one centered gamma
and centered R with the difference of two independent centered gammas. Q uses
the upper tail. R uses the absolute deviation from its null mean.

**Population.** Sum the scores, exact null means, and variances over cells
with independent label assignments. For each gamma component, sum its
variances and modeled third central moments across cells. Fit one centered
gamma for Q or a difference of two for R, then evaluate the group tail.
If only one cell contributes null variance, use its single-cell tail.
See :ref:`spherical-fixed-count` for the equations. A large contribution from cells with
concentrated sites flags an approximate tail. See :ref:`spherical-calibration-diagnostics`
for the thresholds, decision order, and output flags.

See :func:`~sonic.spherical._calibration.moments` for the exact single-cell
null means and variances of Q and R.
"""

import math
from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import product

import numpy as np
from scipy.special import gammainc, gammaincc, gammaincinv, roots_legendre

CONCENTRATED_SITES_WARNING = (
    "Concentrated molecule sites in this cell can make its approximate p-values too small."
)
HIGH_VARIANCE_SHARE_WARNING = (
    "Cells with concentrated molecule sites account for a large share of this test's "
    "null variance. The approximate p-value can be too small."
)

# Group products A[i,j] * A[k,l] by which indices are equal.
# For example, (0, 0, 1, 1) represents i = j and k = l with two distinct sites.
INDEX_PARTITIONS = sorted(
    [
        p
        for p in product(range(4), repeat=4)
        if p[0] == 0 and all(p[i] <= 1 + max(p[:i]) for i in range(1, 4))
    ],
    key=max,
)
COARSER_PARTITIONS = [
    [
        j
        for j, b in enumerate(INDEX_PARTITIONS[:i])
        if all(a[k] != a[jj] or b[k] == b[jj] for k in range(4) for jj in range(k))
    ]
    for i, a in enumerate(INDEX_PARTITIONS)
]


@lru_cache(maxsize=4096)
def _falling_factorial(n, k):
    return math.prod(range(n - k + 1, n + 1)) if k <= n else 0


def moments(n, a, b, D, F):
    r"""Calculate the exact fixed-count null means and variances of Q and R.

    Parameters
    ----------
    n : int
        Number of molecule positions in the cell.
    a, b : int
        Counts of two disjoint labels. Both are positive and their sum is at
        most ``n``. Q uses label A. R uses both labels.
    D : float
        Sum of the squared diagonal entries of the centered, unit-trace kernel.
    F : float
        Sum of the squares of all kernel entries.

    Returns
    -------
    means : ndarray of shape (2,)
        Null means in Q, R order.
    variances : ndarray of shape (2,)
        Null variances in the same order.

    Raises
    ------
    ValueError
        The counts are incompatible with two disjoint, nonconstant labels.
    ArithmeticError
        A computed variance falls below the numerical tolerance of -1e-9.

    Notes
    -----
    Let :math:`n` be the molecule count and :math:`a,b` the two gene counts.
    The cell kernel :math:`K=UU^{\mathsf T}` has zero row sums and trace one.
    These properties give the exact null means

    .. math::

       E_0[Q]=1,\qquad E_0[R]=\rho=-\sqrt{\frac{ab}{(n-a)(n-b)}}.

    The kernel caches the geometry once per cell. The two sums
    :math:`D=\sum_i K_{ii}^2` and :math:`F=\operatorname{tr}(K^2)` suffice
    to compute the exact variances from the label counts. Set
    :math:`v(c)=c(n-c)/[n(n-1)]` and :math:`L=1+2F`. For distinct sites, the
    probability of a specified assignment of :math:`r` labels A and :math:`s`
    labels B is :math:`p_{rs}=(a)_r(b)_s/(n)_{r+s}`, where :math:`(c)_r` is a
    falling factorial and :math:`(c)_0=1`. Set :math:`p_{rs}=0` if :math:`r+s>n`.
    Write :math:`p_j=p_{j0}` for Q.

    For nonconstant labels, let :math:`M_Q` and :math:`M_R` be the second
    moments of the unnormalized score numerators. Then

    .. math::

       \begin{aligned}
       M_Q &= D(p_1-7p_2+12p_3-6p_4) + L(p_2-2p_3+p_4),\\
       M_R &= (F-D)p_{11}+(2D-F)(p_{12}+p_{21})+(L-6D)p_{22},\\
       \operatorname{Var}_0(Q) &= M_Q/v(a)^2 - 1,\\
       \operatorname{Var}_0(R) &= M_R/[v(a)v(b)] - \rho^2,\qquad
         \rho=-\sqrt{ab/[(n-a)(n-b)]}.
       \end{aligned}

    Group the products :math:`K_{ij}K_{kl}` by which indices refer to the
    same site (``INDEX_PARTITIONS``). Subtract the sums for patterns with
    additional equalities (``COARSER_PARTITIONS``) to count each term once.
    """

    def label_variance(m):
        return m * (n - m) / (n * (n - 1))

    if not 0 < a < n or not 0 < b < n or a + b > n:
        raise ValueError("need disjoint nonconstant labels")
    # The kernel rows sum to zero. Subtract terms already counted under more index equalities.
    partition_sums = []
    for p, coarser_partitions in zip(INDEX_PARTITIONS, COARSER_PARTITIONS, strict=True):
        if max(p) == 0:
            total = D
        elif p in [(0, 0, 1, 1), (0, 1, 0, 1), (0, 1, 1, 0)]:
            total = 1.0 if p == (0, 0, 1, 1) else F
        else:
            total = 0.0
        partition_sums.append(total - sum(partition_sums[j] for j in coarser_partitions))
    q_second_moment = r_second_moment = 0.0
    for p, partition_sum in zip(INDEX_PARTITIONS, partition_sums, strict=True):
        k = max(p) + 1
        if k > n:
            continue
        q_second_moment += partition_sum * _falling_factorial(a, k) / _falling_factorial(n, k)
        first = {p[0], p[2]}
        other = {p[1], p[3]}
        if first.isdisjoint(other):
            r_second_moment += (
                partition_sum
                * _falling_factorial(a, len(first))
                * _falling_factorial(b, len(other))
                / _falling_factorial(n, k)
            )
    r_mean = -math.sqrt(a * b / ((n - a) * (n - b)))
    var = np.array(
        [
            q_second_moment / label_variance(a) ** 2 - 1.0,
            r_second_moment / (label_variance(a) * label_variance(b)) - r_mean**2,
        ]
    )
    if (var < -1e-9).any():
        raise ArithmeticError(var)
    return np.array([1.0, r_mean]), np.maximum(var, 0.0)


@lru_cache(maxsize=2048)
def cell_model(n, a, b, d, f, shape, singleton_variance=None):
    r"""Calculate the null means and gamma component moments for one cell.

    Parameters
    ----------
    n : int
        Number of molecule positions.
    a, b : int
        Positive counts of disjoint labels A and B. Their sum is at most ``n``.
    d, f : float
        Sum of the squared kernel diagonals and sum of all squared kernel
        entries, respectively. The centered kernel has trace one.
    shape : float
        Positive gamma shape :math:`\alpha=F^3/(2T^2)` from the kernel
        geometry. For :math:`G=U^{\mathsf T}U`, the kernel computes
        :math:`F=\operatorname{tr}(G^2)` and :math:`T=\operatorname{tr}(G^3)`.
    singleton_variance : float, optional
        Variance across singleton placements for a gene and its complement.

    Returns
    -------
    means : ndarray of shape (2,)
        Exact null means of Q and R, in that order.
    state : ndarray of shape (2, 3)
        The columns describe Q, the positive component of R, and the component
        subtracted from it. The first row holds component variances. The second
        holds modeled third central moments, :math:`2V^{3/2}/\sqrt{\mathrm{shape}}`
        for a component with variance :math:`V`.
    """
    if singleton_variance is not None:
        # Complementary R is -Q. Both have the variance of the scaled kernel diagonal.
        mean = np.array([1.0, -1.0])
        var = (singleton_variance, singleton_variance)
    elif a > n // 2:
        mean, var = moments(n, b, a, d, f)
        var[0] = moments(n, n - a, a, d, f)[1][0]
    else:
        mean, var = moments(n, a, b, d, f)
    rho = mean[1]
    # Use separate gamma components for the positive and negative terms of R.
    v = np.array([var[0], var[1] * (1 + rho) ** 2, var[1] * (1 - rho) ** 2])
    v[1:] /= 2 * (1 + rho**2)
    return mean, np.array([v, 2 * v**1.5 / np.sqrt(shape)])


def _has_singleton_law(n, a, b, test):
    return min(a, n - a) == 1 and (test == 0 or a + b == n)


def exact_atoms(u, diag, a, b, test):
    r"""Enumerate the centered null scores for supported singleton counts.

    Parameters
    ----------
    u : ndarray of shape (n, width)
        Normalized kernel factor with one row per molecule.
    diag : ndarray of shape (n,)
        Diagonal of the cell kernel.
    a, b : int
        Counts of labels A and B. Q uses only ``a``.
    test : {0, 1}
        Use 0 for Q and 1 for R.

    Returns
    -------
    atoms : ndarray or None
        One centered score per equally probable label assignment, including
        repeated scores. Returns ``None`` for unsupported counts.

    Notes
    -----
    Let :math:`i` be the position of the singleton and :math:`K=UU^{\mathsf T}`.
    Q supports a singleton or its complement. R supports a singleton paired
    with its complement. The centered scores for site :math:`i` are

    .. math::

       Q_i-1=nK_{ii}-1,\qquad R_i-E_0[R]=1-nK_{ii}.
    """
    n = len(u)
    if not _has_singleton_law(n, a, b, test):
        return None
    return n * diag - 1 if test == 0 else 1 - n * diag


@lru_cache(maxsize=8)
def quadrature(nodes):
    """Return the Gauss-Legendre rule on the unit interval.

    Parameters
    ----------
    nodes : int
        Positive number of integration points.

    Returns
    -------
    points : ndarray of shape (nodes,)
        Integration points between zero and one.
    weights : ndarray of shape (nodes,)
        Integration weights. They sum to one.
    """
    x, w = roots_legendre(nodes)
    return (1 + x) / 2, w / 2


def signed_tail(state, test, nodes=32):
    r"""Build the upper and lower tails of the centered gamma model.

    Parameters
    ----------
    state : ndarray of shape (2, 3)
        Component variances and modeled third central moments. Columns are Q,
        the positive R component, and the subtracted R component.
    test : {0, 1}
        Use 0 for Q and 1 for R.
    nodes : int, default 32
        Number of quadrature points for integration when both R components vary.

    Returns
    -------
    tail : callable
        ``tail(x)`` accepts a scalar or array of centered thresholds and returns
        the upper and lower probabilities, in that order. Each result has the
        shape of ``x``. A constant null places all probability at zero.

    Notes
    -----
    The null of R is approximated as the difference of two independent centered gammas.
    For scaled binary labels :math:`x,y` and kernel :math:`K`, the identity
    :math:`4R=(x+y)^\top K(x+y)-(x-y)^\top K(x-y)` motivates the model
    :math:`S=R-E_0[R]\approx A-B`.
    Let :math:`a_i=F_A^{-1}(u_i)` for Gauss-Legendre nodes and weights
    :math:`(u_i,w_i)` on :math:`[0,1]`. Conditioning on :math:`A` gives

    .. math::

       \Pr(S\ge t) \approx \sum_i w_i F_B(a_i-t), \qquad
       \Pr(S\le t) \approx \sum_i w_i \overline F_B(a_i-t),

    where :math:`F_B` and :math:`\overline F_B` are the CDF and survival
    function of :math:`B`. The code integrates over the smaller-variance
    component, using :math:`S=-(B-A)` for the reversed order. Q uses one
    centered gamma and requires no quadrature.
    """
    var, third = state
    parts = (0,) if test == 0 else (1, 2)
    parts = sorted(parts, key=lambda j: var[j], reverse=True)
    if var[parts[0]] <= 0:
        return lambda x: (np.asarray(x) <= 0, np.asarray(x) >= 0)
    i = parts[0]
    shape = 4 * var[i] ** 3 / third[i] ** 2
    scale = third[i] / (2 * var[i])
    shift, weights = np.array([shape * scale]), np.array([1.0])
    if len(parts) == 2 and var[parts[1]] > 0:
        j = parts[1]
        k = 4 * var[j] ** 3 / third[j] ** 2
        t = third[j] / (2 * var[j])
        u, weights = quadrature(nodes)
        shift = shift + (gammaincinv(k, u) - k) * t

    def tail(x):
        value = np.asarray(x)[..., None]
        z = np.maximum(((value if i != 2 else -value) + shift) / scale, 0)
        upper, lower = gammaincc(shape, z) @ weights, gammainc(shape, z) @ weights
        return (lower, upper) if i == 2 else (upper, lower)

    return tail


def atom_bins(atoms, bins=96):
    """Summarize equally probable null scores in equal-width bins.

    Parameters
    ----------
    atoms : ndarray of shape (n_atoms,)
        Nonempty array of centered null scores, including ties.
    bins : int, default 96
        Number of bins.

    Returns
    -------
    values : ndarray
        Mean score in each occupied bin, in ascending bin order.
    weights : ndarray
        Fraction of scores in each corresponding bin. The weights sum to one.
    """
    counts, edges = np.histogram(atoms, bins=bins)
    sums, _ = np.histogram(atoms, bins=edges, weights=atoms)
    keep = counts > 0
    return sums[keep] / counts[keep], counts[keep] / len(atoms)


def rejection_tail(state, test, *, mixture=None, nodes=32):
    """Build the p-value function for a Q or R score.

    For the population-level score, one dominant cell can account for much of the
    group's null variance. Supplying ``mixture`` allows keeping the score shifts
    caused by that cell's label assignments. The gamma model describes the
    remaining variation.

    Parameters
    ----------
    state : ndarray of shape (2, 3)
        Component variances and modeled third central moments for the gamma
        part of the score sum. Columns are Q, positive R, and subtracted R.
    test : {0, 1}
        Use 0 for Q and 1 for R.
    mixture : tuple of two ndarrays, optional
        ``(offsets, weights)`` from binned, centered singleton scores. Each
        weight is the fraction of singleton placements in that bin. The default
        uses a single offset of zero.
    nodes : int, default 32
        Number of quadrature points for the R tail.

    Returns
    -------
    law : callable
        ``law(t)`` returns a scalar p-value. Supply the signed excess above
        the null mean for Q, or the absolute excess for R. For each offset
        ``v``, use the upper tail at ``t - v``. For R, add the lower tail at
        ``-t - v``. Average the results with the mixture weights.
    """
    values, weights = (0.0, 1.0) if mixture is None else mixture
    tail = signed_tail(state, test, nodes)

    def law(t):
        upper = tail(t - values)[0]
        if test == 1:
            upper = upper + tail(-t - values)[1]
        return float(np.clip(np.sum(upper * weights), 0, 1))

    return law


def variance(state, j):
    """Extract the null variance of a Q or R score from its component moments.

    Parameters
    ----------
    state : ndarray of shape (2, 3)
        Rows contain component variances and modeled third central moments.
        Columns are Q, positive R, and subtracted R.
    j : {0, 1}
        Use 0 for Q and 1 for R.

    Returns
    -------
    var : float
        Q variance for ``j=0``, or the sum of the two R component variances
        for ``j=1``.
    """
    return state[0, 0] if j == 0 else state[0, 1:].sum()


class _DiscreteNullDistribution:
    """Represent the null scores for all possible singleton positions in one cell.

    Each of the ``n`` sites has probability ``1/n`` of holding the singleton.
    If several sites give the same score, each site counts toward its probability.

    For a single cell, :meth:`upper` uses all site scores. For a group test,
    :attr:`mixture` summarizes the signed scores in bins on first use.

    Parameters
    ----------
    atoms : ndarray of shape (n,)
        Signed scores from :func:`exact_atoms`, with the null mean subtracted.
    test : {0, 1}
        Use 0 for Q and 1 for R.
    """

    def __init__(self, atoms, test):
        self.atoms = atoms
        self.sorted_values = np.sort(abs(atoms) if test else atoms)

    def upper(self, target):
        """Return the exact single-cell p-value, including ties at the threshold.

        For Q, compare the centered scores with the observed centered score.
        For R, compare their absolute values with the absolute observed excess.
        """
        edge = target - 1e-12 * max(1.0, abs(target))
        return 1.0 - np.searchsorted(self.sorted_values, edge) / len(self.atoms)

    @cached_property
    def mixture(self):
        """Return each occupied bin's mean centered score and fraction of sites."""
        return atom_bins(self.atoms)


def _finite_law(kernel, a, b, test):
    """Return the cell's cached singleton distribution."""
    if not _has_singleton_law(kernel.n, a, b, test):
        return None
    if test not in kernel._finite_laws:
        atoms = exact_atoms(kernel._factor, kernel._geometry[0], a, b, test)
        kernel._finite_laws[test] = _DiscreteNullDistribution(atoms, test)
    return kernel._finite_laws[test]


@dataclass(frozen=True, slots=True)
class _LargestVarianceCell:
    """Keep the diagnostics and optional singleton law of one cell."""

    cell_id: object
    n_molecules: int
    effective_sites: float
    variance: float
    concentrated: bool
    sparse: bool
    exact_pvalue: float | None = None
    mixture: tuple[np.ndarray, np.ndarray] | None = None
    gamma_moments: np.ndarray | None = None


class FixedCountSum:
    """Collect one Q test for a gene or one R test for a gene pair.

    Call ``add()`` for each eligible cell. It adds the cell's three degree
    scores and its fixed-count null moments. Call ``merge()`` to combine
    independent batches of cells. Call ``result()`` to read the totals and
    the calibration status. Each accumulator keeps one cell summary and
    can release the kernel after each call to ``add()``.

    Parameters
    ----------
    test : {0, 1}
        Use 0 for Q and 1 for R.
    population : bool
        Use True for a population Q/R test, including a population with
        one eligible cell. Use False for a single-cell test.
    return_pval : bool
        Include the p-value and calibration method in ``result()``.
    """

    def __init__(self, test, *, population, return_pval):
        self._test = test
        self._population = population
        self._return_pval = return_pval
        self._degree_score_sums = np.zeros(3)
        self._null_mean_sum = 0.0
        self._gamma_moments = np.zeros((2, 3))
        self._counts = np.zeros(3, dtype=np.int64)
        self._n_eligible_cells = 0
        self._n_variable_cells = 0
        self._sum_squared_variances = 0.0
        self._largest_cell = None
        self._n_concentrated_cells = 0
        self._concentrated_variance = 0.0
        self._max_concentrated_variance = 0.0
        self._max_concentrated_cell_id = None
        self._invalid_reason = "absent_or_constant_label"

    @property
    def test(self):
        """Return the test code, 0 for Q or 1 for R."""
        return self._test

    @property
    def population(self):
        """Return True for a population test."""
        return self._population

    @property
    def return_pval(self):
        """Return True if the result includes a p-value."""
        return self._return_pval

    def note_degenerate_support(self):
        """Record why a cell could not contribute. Used if no cell is eligible."""
        self._invalid_reason = "degenerate_support"

    def add(self, kernel, a, b, components, *, cell_id=None):
        """Add the observed score and null moments for one eligible cell.

        Parameters
        ----------
        kernel : SphericalKernel
            Normalized kernel for the cell.
        a, b : int
            Counts of labels A and B. For Q, supply the count of A and its complement.
        components : ndarray of shape (3,)
            This cell's observed score for angular degrees 0, 1, and 2.
        cell_id : optional
            Cell identifier used in population results.
        """
        n = kernel.n
        _, d, f, shape, effective_sites = kernel._geometry
        # Special-case singletons with exact null, which always contribute to the population sums.
        singleton_variance = kernel._singleton_variance if a + b == n and min(a, b) == 1 else None
        means, moments = cell_model(n, a, b, d, f, shape, singleton_variance)
        j = self.test
        cell_variance = variance(moments, j)
        # Add observed scores and null means to the population sums.
        self._degree_score_sums += components
        self._null_mean_sum += means[j]
        self._counts += (n, a, b if j else 0)
        self._n_eligible_cells += 1
        concentrated = kernel.concentrated_sites
        if self.population and concentrated:
            self._n_concentrated_cells += 1
        # Add per-cell variance to the population sums.
        if cell_variance <= (0.0 if singleton_variance is not None else 1e-13):
            return
        self._n_variable_cells += 1
        self._sum_squared_variances += cell_variance**2

        # For potentially problematic concentrated cells, keep track of the cumulative variance
        # and the one with the largest variance share.
        if self.population and concentrated:
            self._concentrated_variance += cell_variance
            if cell_variance > self._max_concentrated_variance:
                self._max_concentrated_variance = cell_variance
                self._max_concentrated_cell_id = cell_id
        # Also track the cell with the largest variance.
        if self._largest_cell is not None and cell_variance <= self._largest_cell.variance:
            if self._largest_cell.mixture is not None:
                self._mixture_background += moments
            self._gamma_moments += moments
            return
        # Handle singletons with exact null and record the mixture for population tests.
        exact_pvalue = mixture = None
        if self.return_pval:
            finite = _finite_law(kernel, a, b, j)
            if finite is not None:
                excess = components.sum() - means[j]
                exact_pvalue = finite.upper(abs(excess) if j else excess)
                if self.population:
                    mixture = finite.mixture
        # Stores the null variance and third moments from all cells except the leading cell.
        self._mixture_background = self._gamma_moments.copy() if mixture is not None else None
        self._gamma_moments += moments
        self._largest_cell = _LargestVarianceCell(
            cell_id=cell_id,
            n_molecules=n,
            effective_sites=effective_sites,
            variance=cell_variance,
            concentrated=concentrated,
            sparse=(min(a, b) if j else min(a, n - a)) <= 3,
            exact_pvalue=exact_pvalue,
            mixture=mixture,
            gamma_moments=moments if mixture is not None else None,
        )

    def merge(self, other):
        """Append an independent batch with the same test and settings.

        The first cell in input order wins a tie for largest variance. Merge
        consecutive batches in that order to match a single pass.
        """
        if other is self:
            raise ValueError("Cannot merge an accumulator with itself")
        if (self.test, self.population, self.return_pval) != (
            other.test,
            other.population,
            other.return_pval,
        ):
            raise ValueError("Cannot merge batches with different test or calibration settings")
        self._degree_score_sums += other._degree_score_sums
        self._null_mean_sum += other._null_mean_sum
        self._counts += other._counts
        self._n_eligible_cells += other._n_eligible_cells
        self._n_variable_cells += other._n_variable_cells
        self._sum_squared_variances += other._sum_squared_variances
        self._n_concentrated_cells += other._n_concentrated_cells
        self._concentrated_variance += other._concentrated_variance
        if other._max_concentrated_variance > self._max_concentrated_variance:
            self._max_concentrated_variance = other._max_concentrated_variance
            self._max_concentrated_cell_id = other._max_concentrated_cell_id
        cell = other._largest_cell
        if cell is not None and (
            self._largest_cell is None or cell.variance > self._largest_cell.variance
        ):
            self._mixture_background = (
                self._gamma_moments + other._mixture_background
                if cell.mixture is not None
                else None
            )
            self._largest_cell = cell
        elif self._largest_cell is not None and self._largest_cell.mixture is not None:
            self._mixture_background += other._gamma_moments
        self._gamma_moments += other._gamma_moments
        if other._invalid_reason == "degenerate_support":
            self.note_degenerate_support()

    def _population_status(self, concentrated_fraction):
        """Flag a large combined variance share among cells with concentrated sites."""
        m = self._n_variable_cells
        # In a small group a single equal-share cell should not trigger the warning.
        cutoff = max(0.25, 2 / (m + 1)) if m > 1 else 0.0
        if concentrated_fraction > cutoff and not math.isclose(
            concentrated_fraction, cutoff, rel_tol=1e-12
        ):
            return "high_variance_share_from_concentrated_cells"
        return "ok"

    def _calibrate(self, excess, total, concentrated_fraction, *, nodes=32):
        """Return the p-value, calibration method, and status for this sum."""
        cell = self._largest_cell
        if cell is None:
            return 1.0, "constant", "constant_null"
        if self._n_variable_cells == 1 and cell.exact_pvalue is not None:
            return cell.exact_pvalue, "exact", "ok"
        j = self.test
        target = abs(excess) if j else excess
        m = self._n_variable_cells
        if self.population:
            # Check if the score is dominated by concentrated cells.
            status = self._population_status(concentrated_fraction)
        else:
            status = "concentrated_sites" if cell.concentrated else "ok"
        if status == "ok" and m == 1 and cell.sparse:
            status = "sparse"

        if m > 1 and cell.mixture is not None and cell.variance > 0.25 * total:
            tail = rejection_tail(self._mixture_background, j, mixture=cell.mixture, nodes=nodes)
            return tail(target), "discrete_mixture", status
        p = rejection_tail(self._gamma_moments, j, nodes=nodes)(target)
        return p, "analytical", status

    def result(self, *, nodes=32):
        """Return the observed score, null moments, cell diagnostics, and status.

        Parameters
        ----------
        nodes : int, default 32
            Number of integration points when both gamma components of R vary.

        Returns
        -------
        row : dict
            The three degree scores sum to the statistic. The null mean and
            variance are sums over eligible cells. A population result also
            identifies the largest variance contributor overall and among cells
            with concentrated molecule sites. It reports their count among eligible
            cells and their combined share of null variance. A high share flags
            an approximate p-value.
        """
        valid = self._n_eligible_cells > 0
        cell = self._largest_cell
        total = variance(self._gamma_moments, self.test)
        concentrated_fraction = np.nan
        score = self._degree_score_sums.sum() if valid else np.nan
        excess = score - self._null_mean_sum
        row = {
            "statistic": score,
            "null_mean": self._null_mean_sum if valid else np.nan,
            "null_variance": total if valid else np.nan,
            "excess": excess,
            "n_cells": self._n_eligible_cells,
            "n_molecules": self._counts[0],
            "count_1": self._counts[1],
            "count_2": self._counts[2],
            "effective_cells": total**2 / self._sum_squared_variances if cell else 0.0,
            "max_variance_fraction": cell.variance / total if cell else np.nan,
            "status": "ok" if valid else self._invalid_reason,
        }
        if self.population:
            if cell:
                concentrated_fraction = min(self._concentrated_variance / total, 1.0)
            peak = self._max_concentrated_variance
            row.update(
                n_variable_cells=self._n_variable_cells,
                n_concentrated_cells=self._n_concentrated_cells,
                concentrated_variance_fraction=concentrated_fraction,
                max_concentrated_variance_cell_id=self._max_concentrated_cell_id,
                max_concentrated_variance_fraction=peak / total if peak > 0 else np.nan,
                max_variance_cell_id=cell.cell_id if cell else None,
                max_variance_cell_effective_sites=cell.effective_sites if cell else np.nan,
                max_variance_cell_n_molecules=cell.n_molecules if cell else 0,
            )
        row.update(
            {f"degree_{i}": v if valid else np.nan for i, v in enumerate(self._degree_score_sums)}
        )
        if self.return_pval:
            if valid:
                p, method, row["status"] = self._calibrate(
                    excess, total, concentrated_fraction, nodes=nodes
                )
            else:
                p, method = np.nan, "unavailable"
            row.update(P_value=p, calibration=method)
        return row

    def __setstate__(self, state):
        """Require every accumulator field and finite concentration totals before loading."""
        missing = _REQUIRED_CHECKPOINT_FIELDS.difference(state)
        totals = ("_n_concentrated_cells", "_concentrated_variance", "_max_concentrated_variance")
        if missing:
            reason = f"missing required attributes {', '.join(sorted(missing))}"
        elif not all(math.isfinite(state[key]) for key in totals):
            reason = "non-finite concentration diagnostics"
        else:
            self.__dict__.update(state)
            cell = self._largest_cell
            if cell is not None and cell.mixture is not None and "_mixture_background" not in state:
                # Older checkpoints stored only the total and the leader's moments.
                self._mixture_background = self._gamma_moments - cell.gamma_moments
            return
        raise ValueError(
            f"Stale FixedCountSum checkpoint: {reason}. "
            "Recompute this batch from the original molecule coordinates and labels."
        )


# All modes initialize the same fields. Derive the schema once from the constructor.
_REQUIRED_CHECKPOINT_FIELDS = frozenset(vars(FixedCountSum(0, population=True, return_pval=True)))
