Spherical analysis of transcript localization
=============================================

Use :class:`~sonic.detectors.spherical.DetectorSpherical` to ask two questions
about a segmented cell. **Q** tests whether one gene's transcripts have a
spatial pattern around the nucleus or cell centroid. **R** tests whether the
patterns of two genes align or oppose each other more than expected. The
reference for both tests is the set of all retained transcript positions in
that cell. A gene has label one at its own transcripts and zero at every
other transcript.

Run Q and R on SpatialData
--------------------------

Start with a SpatialData object or a local Zarr store that contains transcript
points and a cell table. Replace ``study.zarr``, ``GENE_A``, ``GENE_B`` and the
``cell_type`` column with the corresponding names in your dataset.
In a Python script, guard setup, scoring and file writes so that only the
main process runs them.

.. code-block:: python

   from sonic import DetectorSpherical

   if __name__ == "__main__":
       path = "study.zarr"
       genes = ["GENE_A", "GENE_B"]
       pairs = [("GENE_A", "GENE_B")]
       detector = DetectorSpherical().setup_data(
           path, min_cell_molecules=500, min_gene_count=5
       )

       q = detector.compute_qstat(features=genes)
       print(q[["cell_id", "Feature", "Q", "excess", "P_adj", "status"]].head())

       r = detector.compute_rstat(pairs=pairs, groupby="cell_type")
       print(r[["group", "Feature_1", "Feature_2", "R", "excess", "n_cells", "P_adj"]])

Both methods accept ``groupby``. Omit it for one row per cell and test.
Set it to a cell-table column to sum each test's scores and null moments over
eligible cells of the same type. A grouped p-value answers whether localization
or alignment is present **within that type** on this slide. Each cell keeps
its own origin, transcript positions and gene counts throughout the test.
For example, one-sided patterns can contribute to group Q even when their
orientations vary across cells.

Input coordinates and cell selection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Transcripts.** The default points element is ``transcripts``. The reader
  uses its feature and instance keys, with ``feature_name`` and ``cell_index``
  as fallbacks. Cell IDs must match the corresponding column or the index of
  the ``cells`` table. Override the names with ``points_key``, ``table_key``,
  ``feature_key`` and ``cell_key`` in ``setup_data``.
* **Origin and units.** With ``dimension="auto"``, the detector selects 3D if
  both the transcripts and the selected origin have X, Y and Z. XYZ transcripts
  with only nuclear XY centroids give a 2D analysis. Set ``dimension=2`` to
  project onto XY or ``dimension=3`` to require XYZ. Inspect ``dimension_``
  after setup. All axes and centroids must use micrometres in
  the same coordinate system (default ``global``). Use ``origin_kind="cell"``
  for cell centroids or ``origin_columns`` for custom column names. The
  detector subtracts the supplied origin and retains physical distances.
* **Filtering.** Use ``cell_ids`` to select cells or ``valid_origin_key`` to
  skip cells whose centroid validity flag is false or missing. Set ``qv_key``
  to enable transcript quality filtering (``min_qv=20`` by default).
  The example keeps cells with at least 500 transcripts and tests genes
  with at least 5 copies in a cell. All retained transcripts contribute to
  that cell's background.

See :func:`~sonic.spherical.data.iter_spatial_cells` for all reader options.

Read a result
~~~~~~~~~~~~~

* **Q.** An eligible cell has null mean one. A large positive ``excess``
  (``Q - null_mean``) supports localization. Q alone cannot distinguish
  central enrichment from peripheral enrichment.
* **R.** The null mean is negative because each transcript carries only one
  gene label. Read ``excess`` (``R - null_mean``) to determine direction.
  Positive values indicate greater alignment than expected and negative values
  indicate greater opposition. The p-value uses both tails.
* **Angular contributions.** ``degree_0``, ``degree_1`` and ``degree_2`` sum
  to the reported score. They describe its radial, one-sided and axial
  components. Each gene or pair receives one p-value for the combined score.
  See :ref:`spherical-kernel-guide` for examples.
* **Multiplicity.** ``P_adj`` applies Benjamini–Hochberg correction to finite
  ``P_value`` entries separately across Q genes and across R pairs **within
  each cell or group**. With count filters, only qualifying tests from the
  requested panel enter the correction family.
  Set ``return_pval=False`` to skip p-value calculation.

For grouped results, check ``n_cells`` (eligible for this gene or pair) against
``n_cells_seen`` (all cells in the group that pass the cell filter, including
cells with no qualifying tests). A cell contributes when its geometry supports
the kernel and each tested label is present, nonconstant and meets the count cutoff.
If no cell contributes to an explicit test, the group row has ``n_cells=0``.
Its status reports the furthest check reached by any cell in the group:
count cutoff, label variation, then kernel geometry (``degenerate_support``).
Group Q has null mean ``n_cells``. Group R has null mean equal to the sum of the
cell-specific means. Read ``excess`` alongside ``null_variance`` and
``n_cells`` when groups differ in size.

Regroup per-cell Q and R results
--------------------------------

Per-cell results can also be converted to population-level Q and R results post hoc
for any grouping of those cells. To enable this, we will write two files in the local
``cell_stats`` directory.

.. code-block:: python

   detector.write_per_cell_statistics("cell_stats", features=genes, pairs=pairs)

* ``cells.parquet`` lists every retained cell, its molecule count, and the
  cell-specific information used to calibrate the tests.
* ``statistics.parquet`` holds the per-cell test results, including Q scores
  for genes, R scores for gene pairs, and their p-values.

Once the results are written, you can aggregate them by cell type or subtype.
Pass the same directory to
``aggregate_statistics`` with a different annotation column. Index the
annotations by cell ID and give every retained cell a group label.

.. code-block:: python

   by_type = DetectorSpherical.aggregate_statistics("cell_stats", groupby=annotations["cell_type"])
   by_subtype = DetectorSpherical.aggregate_statistics("cell_stats", groupby=annotations["subtype"])

.. _spherical-kernel-guide:

How the kernel measures a pattern
---------------------------------

The kernel uses circular harmonics in 2D and spherical harmonics in 3D.
It integrates radial frequencies with a Gaussian weight and the physical
frequency-shell measure. The default bandwidth is **1.5 µm**, shared across
cells. A larger bandwidth gives more weight to patterns that vary slowly
with position. Changing the origin can also change the score. Translating
the whole cell and its origin together, or rotating the cell about its origin,
preserves Q and R.

.. list-table:: Default angular weights
   :header-rows: 1

   * - Degree
     - Weight
     - Example relative to the origin
   * - 0 (radial)
     - 0.50
     - Transcripts concentrated in a central region, ring or shell.
   * - 1 (one-sided)
     - 0.35
     - Transcripts enriched on one side of the nucleus.
   * - 2 (axial)
     - 0.15
     - Transcripts enriched at opposite ends of an axis through the nucleus.

The kernel scales each active degree by its variation across the cell's sites
before applying the weights. It scales each nonzero molecule feature vector
to unit length, subtracts the mean vector across all sites, and scales the
resulting kernel to trace one. A molecule with a zero feature vector still
enters the background mean. This normalization sets the per-cell Q null mean
to one. The observed contributions of the degrees depend on the data.

If you already have one cell's XY or XYZ array in µm, its measured centroid
and a matching array of gene labels, you can reuse its kernel directly.

.. code-block:: python

   from sonic import SphericalKernel, spatial_q_test, spatial_r_test

   kernel = SphericalKernel(xy_um, origin=nuclear_centroid_um, bandwidth=1.5)
   q_score, p_q = spatial_q_test(gene_labels == "GENE_A", kernel)
   r_score, p_r = spatial_r_test(gene_labels == "GENE_A", gene_labels == "GENE_B", kernel)

.. _spherical-fixed-count:

Fixed-count calibration
-----------------------

The null assigns gene labels uniformly to the observed transcript sites while
keeping the counts of each gene fixed within each cell. It therefore retains
the cell's observed sampling density and shape. Counts and geometry can still
affect power and the accuracy of an approximate p-value.

**Per cell.** Q uses the upper tail of its null distribution. R uses the
probability of an absolute departure from its null mean at least as large as
the observed departure. The null means and variances follow from the counts
and the kernel (see :ref:`spherical-null-moments`).

* ``calibration="exact"``. When a gene or its complement occurs once,
  the detector enumerates the possible sites for that singleton. For a
  singleton at site :math:`i`, :math:`Q=nK_{ii}`, so the Q p-value is the
  fraction of sites with a diagonal at least as large, including ties.
  R has an exact tail for a singleton paired with its complement.
* ``calibration="analytical"``. For other counts, the detector approximates
  the Q tail with a centered gamma distribution and the R tail with the
  difference of two independent centered gamma variables. Both models match the exact null variance.
  Two singleton genes with other labels present use this approximation for R.

For the analytical tail, write :math:`Z(V)` for a gamma variable of shape
:math:`\alpha` and scale :math:`\sqrt{V/\alpha}` with its mean subtracted,
and set :math:`Z(0)=0`. With :math:`\rho=E_0[R]`, the two models are

.. math::

   Q-1 \approx Z(V_Q),\qquad R-\rho \approx Z(V_+)-Z(V_-),\qquad
   V_\pm=\frac{V_R(1\pm\rho)^2}{2(1+\rho^2)}.

**Per group.** Assuming independent label assignments across cells, the score,
null mean and null variance each add across eligible cells. When only one cell
has a variable null score, its tail determines the group p-value. Otherwise
the detector fits the gamma components using their summed variances and
modeled third central moments. Every group with two or more variable cells
uses this analytical tail.

.. _spherical-calibration-diagnostics:

Check eligibility and calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Missing or constant.** With no eligible cell, the score and p-value are
  missing (``calibration="unavailable"``). If all eligible cells have a
  constant null score, the detector reports ``status="constant_null"`` and
  :math:`p=1`. For exact singleton cases it computes the variance across all
  possible sites and treats a score range up to :math:`10^{-12}` as tied.
  For other counts it treats a null variance up to :math:`10^{-13}` as zero.
* **Sparse labels.** ``status="sparse"`` flags an approximate tail with one
  variable cell when at most three molecules carry the gene or its complement
  for Q, or the rarer gene for R. Check the counts when interpreting this row.
* **Concentrated sites.** ``effective_sites`` measures how many sites carry
  the kernel's diagonal weight. A cell is flagged when this value is at most
  ten and at most one quarter of its transcript count. An approximate per-cell
  tail then has ``status="concentrated_sites"``. The approximation can give
  an overly small p-value when a few sites dominate.
* **Concentrated cells in a group.** ``effective_cells`` equals
  :math:`(\sum_c V_c)^2/\sum_c V_c^2`, where :math:`V_c` is a cell's null
  variance. Inspect ``max_variance_cell_id`` and ``max_variance_fraction`` to
  identify the largest contributor. ``concentrated_variance_fraction`` is the
  combined share from all cells with concentrated sites. For :math:`m>1`
  variable cells, a share above :math:`\max(0.25,2/(m+1))` flags an approximate
  tail as ``high_variance_share_from_concentrated_cells``. With one variable
  cell, its site concentration sets the flag.
* **Dominant singleton.** For two or more variable cells, inspect the cell with
  the largest null variance. If it has a supported singleton law and its own
  variance share exceeds the same cutoff, the group row has
  ``dominant_singleton=True``. For two variable cells the cutoff is two thirds.
  For seven or more it is one quarter. A share equal to the cutoff clears the
  check. The row reports ``status="dominant_singleton"`` unless the concentration
  warning takes priority. The boolean records singleton dominance in either case.
  Both checks use the number of cells with positive null variance.

Flagged approximate p-values remain in the BH adjustment. For a dominant
singleton, use ``max_variance_cell_id`` to find the leading cell in the
per-cell output. For a site-concentration warning, use
``max_concentrated_variance_cell_id`` to find the largest contributor among
the cells with concentrated sites.
For each gene or pair, a cell's share is its ``null_variance`` divided by the
group's ``null_variance`` when the latter is positive.

Run both tests on a large slide
-------------------------------

Use ``iter_statistics`` to compute Q and R in the same pass. It builds one
kernel per cell for all requested genes and pairs. With per-cell output, write
each frame as it arrives. With ``groupby``, it keeps summaries for each group
and yields the group frames after reading all cells.

.. code-block:: python

   if __name__ == "__main__":
       with open("cell_qr.csv", "w", newline="") as output:
           for i, frame in enumerate(detector.iter_statistics(features=genes, pairs=pairs)):
               frame.to_csv(output, index=False, header=(i == 0))

The three scoring methods default to ``n_jobs=-1``. This schedules complete
cells across available processes within the scoring workspace. A single
batch runs in the caller with the available scoring workspace, avoiding process startup. Pass ``n_jobs=1`` for
serial scoring, including when an outer workflow already distributes the work.
Frames follow serial order. Group p-values and BH adjustments are computed
after the parent merges all contributing batches.

Set ``memory_budget_bytes`` on the detector to set its default workspace
(2 GiB, minimum 1 MiB). Supply an integer byte count or a size string.
For example, ``"256 MB"`` uses decimal units and ``"256 MiB"`` uses binary units.
The standalone reader, kernel and transform accept the same formats. Their defaults
are 256 MiB for buffered transcripts, 64 MiB for one kernel and 256 MiB per
active transform cell.
Pass the same keyword to a statistics method to override it for that call::

   detector.compute_qstat(genes, n_jobs=4, memory_budget_bytes="256 MiB")

The detector and comparator share a memory policy. Each compute call has one
estimated workspace budget, with a default of 2 GiB.
Use fewer workers or raise the call budget if its work arrays do not fit.
For ordered input, pass ``cell_ordered=True`` when all partitions follow the
cell table order.

The detector keeps a molecule-by-feature matrix for one cell in RAM. Only
degrees with positive weights occupy columns. For a radial-only analysis, set
``order_weights=(1, 0, 0)`` when constructing the detector.
Each kernel limits its main work arrays. The matrix may use half its
allowance, the feature Gram
matrix one third when needed, and the detector's per-gene sums one quarter.
Each limit applies to an individual allocation. A ``MemoryError`` identifies
the cell and the minimum kernel allowance for that allocation. Reader buffers
can coexist with worker allocations. Metadata, process overhead, input partitions
and results retained by the caller also contribute to peak RSS. The automatic radial quadrature
uses :math:`\max(32,\lceil 4r_{\max}/h + 12\rceil)` points for maximum
radius :math:`r_{\max}` and bandwidth :math:`h`. To check numerical convergence
on selected cells, rerun with twice the reported ``quadrature_order``.

Inspect radial frequency bands in one cell
------------------------------------------

Q and R integrate over frequencies. To see which bands carry a gene's power,
use :class:`~sonic.spherical.transform.SphericalTransform` with the same origin
and physical units. The example assumes arrays of XY positions and gene labels
for one cell and its measured nuclear centroid.

.. code-block:: python

   from sonic.spherical import SphericalTransform

   transform = SphericalTransform([0, 0.05, 0.10, 0.20], dimension=2, max_order=2)
   profile = transform.transform(
       xy_um, gene_labels, origin=nuclear_centroid_um, origin_kind="nuclear",
       features=genes,
   )

The three bands are in cycles/µm. For each gene the transform subtracts its
fraction among all transcripts at the observed sites. ``profile.power`` has
axes (gene, band, angular degree). It sums power over modes within a degree
and averages over frequency within a band. ``profile.radial`` retains the
sign of the degree-zero coefficient. Check ``profile.valid`` for
labels with enough transcripts of both classes (default 20 each). For 3D,
supply XYZ positions, an XYZ centroid and ``dimension=3``. The standalone
transform defaults to 2D and direct evaluation. It also supports ``backend="nufft3"``.

.. _spherical-null-moments:

Kernel geometry and exact null moments
--------------------------------------

**Kernel geometry.** Let :math:`U` be the cell's feature matrix and
:math:`u_i` its row for molecule :math:`i`. The kernel is
:math:`K=UU^{\mathsf T}`. It has zero row sums and trace one.
The detector computes these quantities once per cell and reuses them for
every gene and pair.

.. list-table::
   :header-rows: 1

   * - Value
     - Definition and use
   * - Diagonal :math:`d`
     - :math:`d_i=K_{ii}=\lVert u_i\rVert^2`. A large value means this site's
       feature vector lies far from the cell mean.
   * - :math:`D`
     - :math:`D=\sum_i d_i^2`. This measures how concentrated the diagonal is.
   * - :math:`F`
     - :math:`F=\sum_{ij}K_{ij}^2=\operatorname{tr}(K^2)`. Together with
       :math:`D` and the counts, it determines the exact null variances.
   * - Gamma shape :math:`\alpha`
     - :math:`\alpha=F^3/(2T^2)`, where :math:`T=\operatorname{tr}(K^3)`.
       This sets the skewness of the approximate tail.
   * - Effective molecule sites
     - :math:`n_{\mathrm{eff}}=1/D`. Equal weights on ten sites give ten
       effective sites. A smaller count indicates more concentrated weights.

The code computes :math:`F` and :math:`T` from :math:`G=U^{\mathsf T}U`.
The traces of :math:`G^2` and :math:`G^3` equal the traces of :math:`K^2`
and :math:`K^3`, respectively. This avoids forming :math:`K` for these summaries.

**Exact mean and variance.** Let :math:`x,y` mark the molecules for genes A
and B. They have counts :math:`a,b` in a cell with :math:`n` molecules.
Define :math:`v(c)=c(n-c)/[n(n-1)]`. The scores and their null means are

.. math::

   Q=\frac{x^{\mathsf T}Kx}{v(a)},\qquad E_0[Q]=1,\qquad
   R=\frac{x^{\mathsf T}Ky}{\sqrt{v(a)v(b)}},\qquad
   E_0[R]=\rho=-\sqrt{\frac{ab}{(n-a)(n-b)}}.

The R mean is negative because a molecule can carry only one gene label.
To compute a variance, expand the square of the score into products
:math:`K_{ij}K_{kl}`. Group the products by which molecule indices are equal.
For example, if a product requires label A at :math:`m_A` distinct sites and
label B at :math:`m_B` other sites, its label probability is

.. math::

   p_{m_A m_B}=\frac{(a)_{m_A}(b)_{m_B}}{(n)_{m_A+m_B}},\qquad
   (c)_m=c(c-1)\cdots(c-m+1),\quad (c)_0=1.

For Q, set :math:`m_B=0`. For R, a site required to carry both labels has
probability zero. The kernel's zero row sums and unit trace reduce the sums
of products to functions of :math:`D` and :math:`F`. Weight each sum by its
label probability to obtain the second moments :math:`M_Q` and :math:`M_R`
of the unnormalized score numerators. Set :math:`p_{rs}=0` if :math:`r+s>n`,
write :math:`p_j=p_{j0}`, and let :math:`L=1+2F`. Dividing by the squared
score normalization and subtracting the squared null mean gives

.. math::

   \begin{aligned}
   M_Q &= D(p_1-7p_2+12p_3-6p_4) + L(p_2-2p_3+p_4),\\
   M_R &= (F-D)p_{11}+(2D-F)(p_{12}+p_{21})+(L-6D)p_{22},\\
   \operatorname{Var}_0(Q) &= M_Q/v(a)^2 - 1,\\
   \operatorname{Var}_0(R) &= M_R/[v(a)v(b)] - \rho^2,\qquad
     \rho=-\sqrt{ab/[(n-a)(n-b)]}.
   \end{aligned}

Compare spectra between cell types or conditions
------------------------------------------------

Use :class:`~sonic.ComparatorSpherical` to test whether a gene's localization
differs between groups. Each eligible cell contributes equally to its unit's
mean spectrum. DF compares log power across radial frequencies and angular
orders. DF-norm compares each bin's share of total power.
Use ``cmp.get_spectra()`` to retrieve fitted spectra. To inspect observed power
alongside its random-label expectation, use ``cmp.iter_profiles()``.

To compare two cell types across donors, the cell table needs a donor ID
and a cell-type label for each cell. The example uses ``donor_id`` and
``cell_type``. Replace ``type_A`` and ``type_B`` with the labels to compare.

.. code-block:: python

   from sonic import ComparatorSpherical

   cmp = ComparatorSpherical("study.zarr", gene_names=["GENE_A", "GENE_B"], min_label_count=5)
   cmp.compute_spectra(unit_key="donor_id", groupby="cell_type", min_cells=5)
   cell_type = cmp.profile_index_["cell_type"]
   labels = cell_type[cell_type.isin(["type_A", "type_B"])]
   result = cmp.test_diff_freq(
       labels, paired=True, normalize_shape=True, statistic="log_t_cauchy"
   )
   print(result[["Feature", "n_pairs", "Best_bin", "P_adj"]])

Each eligible cell has equal weight by default. To give more weight to cells
with more molecules of both the gene and its background, pass
``cell_weighting="effective_molecules"`` to ``compute_spectra()``.
The weight is :math:`k(N-k)/N` for gene count :math:`k` and cell depth :math:`N`.

For each gene, ``n_pairs`` counts donors with enough contributing cells of
both types. ``Best_bin`` indexes the radial band and angular order in
``cmp.bin_index_``. A positive ``Estimate_per_bin`` means a higher mean log
power share in the first sorted label (``type_A`` here). ``P_adj`` gives the
p-value adjusted across tested genes.

For a two-condition study with different donors in each condition, fit with
``unit_key="donor_id"`` and ``groupby="condition"``, then pass the condition
labels to ``test_diff_freq()`` with ``paired=False``. If each donor supplies
both conditions, use ``paired=True``. On a single slide, a tissue-region ID
can serve as the unit for a paired cell-type comparison within that slide.

In ``get_spectra()`` and ``test_diff_freq()``, use ``representation="excess"`` to subtract the random-label expectation,
or ``"noise_corrected"`` to subtract the estimated sampling noise of the gene
and background separately. Noise correction needs at least two molecules in
each group within a contributing cell. Both estimates can be negative.
DF compares them in linear power units with ``statistic="l2"`` (default) or
``"t_cauchy"``. Shape normalization requires observed power.
