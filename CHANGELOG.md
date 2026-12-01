# Changelog

All notable changes to this project. Language policy: English throughout [DD-30].

## [0.28.0.dev0] — unreleased

Development after 0.27.0. Planned: FAN and per-block thresholds and the
thresholds of `windowed_recurrence` on the GPU; two GPUs from one call; the
user guide.

- The benchmark of the 0.27.0 release, with joint and cross plots on one card
  and on both at once, is in
  `docs/data/benchmarks/gpu_rtx3090_0.27.0_release_jrp_crp.txt`. DD-128 and
  `docs/INSTALL.md` now say what the first call of a process costs: 8 to 12 s
  for the first joint plot, paid again by every new process even when another
  one has compiled the same kernels, and not again within the process.
- The recurrence plot measured again on the 0.27.0 engine: 1000 and 441
  windows per second at 1280 and 2560 points, the speeds of 0.26.0, and about
  9 s for the first call of a process
  (`docs/data/benchmarks/gpu_rtx3090_0.27.0_release_rp.txt`).
- `tools/benchmark_engine.py --out` adds `.csv` when the name lacks it. A name
  with dots and no extension, such as `run_0.27.0_rp`, was read as ending in
  the extension `.0_rp`: the CSV was written without one and the text output
  as `run_0.27.txt`.

## [0.27.0] — 2026-12-01

Joint and cross recurrence plots in batches, on the CPU or a GPU. `batch_rqa`
takes `kind="jrp"` and `kind="crp"` with the other trajectories in
`sources`, as `windowed_recurrence` does, and each row is what the
single-plot path gives with the same seed. On an RTX 3090 one card computes
joint plots 11 to 19 times faster than twenty CPU cores and cross plots 5 to
6 times, for windows of 1280 and 2560 points (DD-128, DD-129). No existing
number changes.

**Upgrading from 0.26**

- Nothing moves: every existing table, threshold and histogram is the same.
- `batch_rqa`'s `theiler` defaults to `None`, which is 1 for recurrence plots
  as before. A call that passes `theiler=1` explicitly is unaffected.
- Pin this release with
  `pip install "recurra @ git+https://github.com/IgnacioRodro/recurra.git@v0.27.0"`.

**New: joint and cross plots in batches, on the CPU or a GPU** (DD-128, DD-129)

- `batch_rqa(windows, kind="jrp", sources=[...])`: the joint recurrence plots
  of two or more subsystems with the same number of points and any
  dimensions, each with its own threshold. Each row is what
  `joint_recurrence_plot` gives with the same seed, with
  `epsilon_subsystem_k`, `achieved_rr_subsystem_k`, `rr_subsystem_k` (each
  subsystem's own rate), `independence_ratio` and the RQA of the joint plot.
  A fixed `epsilon` may be one per subsystem.
- `batch_rqa(x, kind="crp", sources=[y])`: cross recurrence plots of two
  trajectories in the same space, of any lengths, with no Theiler window. Each
  row is `cross_recurrence_plot` with the same seed; `profile=True` adds the
  peak offset, lag and density and the asymmetry of the diagonal profile, as
  `crqa` reports them.
- On a GPU both give the reference's numbers, count for count, in double and
  mixed precision: a joint plot is decided subsystem by subsystem, each with
  its own band near epsilon, and searched as one symmetric plot; a cross
  plot is decided twice, once each way, so its columns are found as rows.
- `metrics()` of windowed joint and cross analyses runs on the GPU too.
- `batch_rqa`'s `theiler` defaults to `None`: 1 for recurrence and joint
  plots, as before, and refused for a cross plot, which has none. No number
  changes.
- `sample_cross_indices` (the pairs a cross threshold measures, split from
  `sample_cross_distances` with the same use of the generator), and the
  diagonal profile's summary shared by `crqa` and the batches.
- `tools/benchmark_engine.py --kinds rp jrp crp` measures the three; on the
  device it now warms up with the timed call itself and then measures a batch
  of another size, so a session's first-call costs stay out of the speed.
- Measured on an RTX 3090 (mixed precision, windows per second at 1280 and
  2560 points): joint plots of a phase circle and an amplitude 813 and 399,
  of two amplitudes 870 and 464; cross plots of two phase circles 955 and
  367; twenty CPU cores 76, 68 and 200 at 1280 points. Two cards together
  double it. Data in `docs/data/benchmarks/gpu_rtx3090_0.27.0.dev0_jrp_crp.txt`.

**Corrections to the 0.26.0 notes**

- The GPU was said to do 9 to 16 times the work of twenty CPU cores. The CPU
  figures behind that included starting the worker processes; measured on the
  release with them already started, one RTX 3090 does 6.7 to 9.0 times the
  work of twenty cores, and two cards together twice that (DD-125,
  `docs/data/benchmarks/gpu_rtx3090_0.26.0_release.txt`). The 0.26.0 entry
  below now gives the corrected figure.
- The single search for vertical and white vertical lines (DD-127) changed
  nothing measurable on an RTX 3090 (within 3 % of the version before it);
  it is kept because it gives the same counts with less code per band and is
  faster on the CPU build of PyTorch.

## [0.26.0] — 2026-11-26

The GPU engine. With a CUDA device and PyTorch, the RQA of many windows runs
on the GPU and gives the CPU's numbers: on an RTX 3090 one card did 6.7 to 9
times the work of twenty CPU cores, for windows of 1280 to 10 240 points, and
two cards twice that (DD-125, DD-127; corrected after the release, which said
9 to 16). Without a GPU nothing is needed and the CPU path is faster
than in 0.25, and uses every physical core by default (DD-124, DD-126). Before
the engine, the measurement rules a second engine has to agree with were
fixed (DD-122, DD-123). Changes that alter results are listed first.

**Upgrading from 0.25**

- Results move only where a decision was arbitrary (an epsilon equal to a
  sampled distance, a sample drawn with replacement from fewer pairs than it
  asked for) or wrong (FAN rows, `per_block` weights); see the first section.
- With PyTorch installed and a GPU visible, `batch_rqa` and `metrics()` use
  it (`engine="auto"`) and say so once; `engine="numpy"` keeps the CPU.
- Batches on the CPU now take every physical core (`n_jobs=None`); pass
  `n_jobs=1`, or `rc.set_config(n_jobs=...)`, to use fewer.
- Pin this release with
  `pip install "recurra @ git+https://github.com/IgnacioRodro/recurra.git@v0.26.0"`;
  for the GPU, install PyTorch first (`docs/INSTALL.md`, section 10).

**Changes that alter results**

- **Sampled distances add their coordinates in a fixed order** (DD-125).
  `np.einsum`'s order depends on the numpy build and the processor (on one
  machine it added coordinates 0 and 2 first); `pairwise_rows` now adds them
  one after another, which another engine can reproduce. Some epsilons move
  in their last bit.

- **Epsilon is never an observed distance** (DD-122). A quantile very often
  *is* a sampled distance, and the matrix then decided that pair by the last
  bit of rounding: against `scipy`'s `cdist`, plots differed from the
  reference in 5% to 20% of random draws at every size from 12 to 1280
  points. Epsilon is now moved, when it lies within 1e-9 (relative) of a
  sampled distance, to the middle of the gap around it; the pairs the sample
  counts as recurrent do not change and ties are inside. Every draw now equals
  the reference. Results move only where the decision was arbitrary.
- **A small sample is the whole population** (DD-122). With fewer admissible
  pairs than `n_samples` (below about 447 points by default), every pair is
  taken once instead of drawing as many *with replacement*. A 12-point plot
  asked for 0.20 got anything from 0.146 to 0.346 depending on the seed; it
  now gets the exact quantile for every seed. Affects short windows and
  meta-recurrence plots; cross plots likewise when `n1 * n2 <= n_samples`.
- **FAN plots hold the neighbours they promise** (DD-122, DD-35 revised).
  47% of the rows of a 10-neighbour plot held 9, because the k-th neighbour's
  distance was recomputed by another formula. Every row now holds 10.
- **`per_block` thresholds no longer depend on the block weights** (DD-35
  revised). Each block's epsilon was estimated on the unweighted coordinates
  while the matrix compares the weighted ones: on a phase-amplitude space the
  phase block came out at 0.221 and the amplitude block at 0.181 for a target
  of 0.20. Both now get 0.20; the epsilons are reported in weighted units.
- **One rule for raw arrays** (DD-123). A 1-D vector is one column and a 2-D
  array is always (n_points, n_dimensions), never transposed. `estimate_tau`,
  `estimate_m`, `custom` and the dynamical measures used to transpose a wide
  array silently; the plots refused it; `threshold` and the scaling helpers
  read a 1-D vector as one point. A wide array now warns once
  (`GeometryWarning`) and is used as given; 1-D input works everywhere.
  `read_npy` keeps its channels-first reading of short wide files but
  announces it (`CaveatWarning`) and records it.

**New: the GPU engine** (DD-125, replacing the plan of DD-16)

- `batch_rqa(windows, ...)`: the RQA of many windows in one call, one row per
  window, each equal to the single-plot path with the same integer seed.
  Windows of one length share their sampled pairs, so splitting a batch
  between calls or devices changes nothing.
- `engine="auto"` (the default of `batch_rqa` and of `metrics()`) runs on the
  first CUDA device when PyTorch sees one and the windows have at least 128
  points (the GPU was measured faster at every size from there up), and on
  the CPU otherwise; with a device present the choice is announced once and
  always recorded in the provenance. `engine="torch"` insists on the device
  and fails rather than fall back; `engine="numpy"` is the reference.
- The same answer by construction: thresholds bit for bit (the device sorts,
  numpy does the deciding arithmetic), histograms count for count (integer
  counts only, no matrix products, TF32 off and recorded), whatever the batch
  size, band height or device.
- Precisions `mixed` (the default on the device: float32, with every cell near
  epsilon recomputed in float64, so the numbers of `double`, faster),
  `double` and `single`. The band of cells recomputed widens with how far a
  window's points reach from its centre, so the equality holds for any data.
- New `gpu` extra (PyTorch), `Config.gpu_memory_budget_gb` (8 GB by default;
  batches and bands are sized from it), and `recurra doctor` reports the CUDA
  devices, the choice of `auto` and the physical cores. Installation and GPU
  tests: `docs/INSTALL.md`, sections 10 and 11.
- Scope: recurrence plots with a scalar threshold and the euclidean,
  Chebyshev or Manhattan metric. Cross and joint plots, FAN and per-block
  thresholds and the cosine metric stay on the CPU (in `metrics()` those
  windows simply take the CPU path).
- Validated on two RTX 3090 (PyTorch 2.14.1, CUDA 13.0): the `cuda` tests
  (equality with the CPU in double and mixed, determinism with PyTorch's
  deterministic mode, batch sizes 1 and N, both cards equal) pass.

**Faster on the GPU, same numbers** (DD-127)

- The device finds the lines using the symmetry of its plots (cell `(i, j)`
  and cell `(j, i)` are decided by the same operations, so the plots are
  symmetric to the last bit): the vertical and white vertical lines along the
  rows, in one search and without copies, the diagonals in the upper half
  only.
- On CUDA, the float32 decisions of `mixed` and `single` run as one kernel
  compiled with `torch.compile` (the first call compiles it, in seconds to a
  minute, and it is cached on disk). If that fails the engine says so once and
  decides without it; `Config.gpu_compile=False` skips it. The provenance
  records `fused_decisions`.
- An RTX 3090 computed 1.3 times more windows per second at 1280 points and
  2.0 times more at 10 240 (mixed) than with the first version of the engine;
  double, which is not fused, 1.2 to 1.4 times more.

**Changed: batches use every physical core by default** (DD-126)

- With `n_jobs=None` (now the default of `Config.n_jobs`), `batch_rqa` on the
  CPU, `batch_windowed_recurrence` and the batch `metrics()` with RQA,
  dynamics or invariants start one worker process per physical core when the
  batch is large enough to gain from it, and say so once. Inside a worker
  process the default is one core, so nested batches do not multiply.
  `n_jobs=1` keeps one core. The numbers do not change.

**Faster on the CPU, same results**

- **Worker processes by default** (DD-82 revised). `backend="auto"` meant
  threads; on a 20-core server threads gave at most 4.2 times one core with 8
  workers and less with 38, because RQA holds the interpreter lock, while
  processes reached 11 to 13 times with 20 workers. Identical results. A
  second hardware thread per core added nothing: use the physical cores.
- Bands of 2**18 cells instead of 2**20 (DD-124): with 20 workers at once the
  larger bands no longer fit in cache (5.75 against 4.51 s per window of
  10 240 points).

- **Line histograms by whole-array operations** (DD-124): full-width row
  bands, every run of a band found at once, the tile carry and the white-line
  rule of DD-56 and DD-57 applied with array masks. Identical counts to the
  naive dense version and to the 0.25 tile version. Plot plus histograms of one
  window: 9.6 times faster at 1280 points, 6.5 times at 10 240.
- The matrix is walked in cache-sized bands for the histograms, the rate and
  materialisation, and the Theiler band is cleared one strided diagonal at a
  time (DD-124).
- One pass per window: the comparability check of `batch_windowed_recurrence`
  no longer computes every matrix to describe a record, and `metrics(rqa=True)`
  and `rqa()` read the rate from the histogram (DD-124). A batch of windows
  runs 5.5 times faster at 1280 points and 9.9 times at 10 240, on one core.

**Tests and tools**

- `tools/benchmark_engine.py`: windows per second for a range of window sizes,
  core counts, engines, devices and precisions, appended to a CSV file as
  each is measured, with the machine and the versions; `--profile` times each
  stage on the GPU and `--fusion both` measures with and without the fused
  decisions. The numbers in DD-124, DD-125 and DD-127 come from it
  (`docs/data/benchmarks/`).
- Tests marked `cuda` run only where PyTorch sees a GPU; the `torch-cpu` CI
  job runs the rest of the engine suite, slow battery included, on every
  push. The test suite pins `n_jobs=1`, since `pytest -n auto` already puts a
  test on every core.
- New tests against external references: thresholds against `scipy`'s
  `cdist`, band histograms against two independent implementations, band
  clearing against the integer mask it replaced.
- `test_the_plot_does_not_depend_on_the_number_of_blas_threads`: the plot and
  its DET with one BLAS thread and with all of them. On a 40-core server, 1, 8
  and 38 threads gave the same matrix and the same DET (recorded in DD-33).

## [0.25.0] — 2026-11-26

The audit release, and the first one published on GitHub. Changes that alter
results are listed first; the last section lists what was done to the
repository for the release itself.

**Added**

- **Meta-recurrence [DD-119]:** `meta_space`, `meta_recurrence` (RP, CRP and
  JRP of the per-window measurements), `meta_theiler`, and
  `WindowedRecurrence.meta_recurrence()`. The Theiler window excludes
  overlapping windows automatically.

- **Figures that explain a recurrence plot [DD-120]:** `plot_recurrence_panel`
  (RP, CRP, JRP or meta-RP with its trajectories in the margins and,
  optionally, its RQA measures), `plot_joint_recurrence` (each subsystem, the
  conjunction and a coloured overlay) and `plot_rqa_summary` (the line-length
  distributions behind DET and LAM). A gallery in the README, regenerated by
  `tools/make_gallery.py`.
- **Licence:** MIT, in `LICENSE` and `pyproject.toml`; `CITATION.cff` for
  GitHub's citation button. The logo is in `docs/_static/`.

**Usability [DD-118]** (old spellings keep working)

- `threshold()` defaults to `theiler=1`, like the plots; a plot built from a
  `Threshold` inherits its Theiler window and warns if given a different
  window or metric.
- `store="stream"` replaces `store="none"` (still accepted).
- The generators accept `rng` as well as `seed`; `mvl` accepts `normalise`.
- `windowed_recurrence`, `windowed_cross_recurrence` and
  `windowed_joint_recurrence` list `target_rr`, `theiler`, `metric`, `store`
  and `precision` explicitly; `precision` now reaches windowed plots, and
  `cross_recurrence_plot` has it too.
- `threshold()` warns when epsilon falls to rounding level.

**Changed (results move)**

- **The Theiler window follows the standard convention [DD-115].**
  `theiler=w` now excludes `|i - j| < w`, as in the CRP Toolbox, pyunicorn
  and PyRQA; it excluded `|i - j| <= w` before. `theiler=1` removes the line
  of identity only. To reproduce an earlier result, pass `theiler=w + 1`.
  Applied to the matrix, the rate denominator, both line histograms, the
  white-line band and the pair sampler; neighbour searches (FAN, geometry
  descriptors, D2, K2, Lyapunov) use `|i - j| >= max(theiler, 1)`. DD-19 is
  marked revised.
- At `theiler=0` the threshold sampler now keeps self-pairs, matching the
  matrix, which keeps its line of identity.
- **Cosine recurrence plots are correct [DD-110 revised].** The coordinates
  were centred before every kernel, which is exact for Euclidean, Chebyshev
  and Manhattan and wrong for cosine: on an offset point cloud at a target
  rate of 0.05 the matrix came out at 0.0013. Only translation-invariant
  metrics are centred now; all four are checked against `scipy` cell by cell.
- **Classical indices refuse a rescaled amplitude [DD-116].** In the windowed
  table, a z-scored amplitude gave MVL 13.3 and MI 0.88. A rescaled amplitude
  block now yields NaN for MVL, MI and the modulogram summaries, with one
  `CaveatWarning`; `mvl`, `modulation_index` and `modulogram` warn when the
  amplitude has negative values, and MI returns NaN when a phase bin's mean is
  negative. `CoordGroup.params` records `scale` and `smooth_hz` per block.
- **The fine-scale decimation keeps at least 64 samples [DD-99 revised]**,
  and warns when the cap acts. It left nine samples on a 250-point window.
- **Envelope smoothing preserves the sign [DD-117].** The default smoother is
  now a Gaussian kernel with gain 1/2 at the cut-off, as the Butterworth had.
  The Butterworth rang below zero on strongly modulated envelopes (4.7% of
  samples at alpha 0.9). The Gaussian rolls off more gently, so it keeps less
  of the modulation just below the cut-off: place the cut-off at about 1.5
  times the phase band's upper edge. `smooth_method="butterworth"` reproduces
  earlier results.

**Fixed**

- **A recurrence plot rendered one pixel smaller when stored than when
  streamed** whenever its size was not a multiple of the display reduction
  factor: `pool_matrix` cropped the remainder that the streamed path kept.
  `plot_joint_recurrence` failed on such sizes (found by running the
  cookbook end to end). Both paths now keep the partial last block.
- `plot_recurrence_panel` transposed a meta-space with more metrics than
  windows (13 over 12) and failed; coordinates are now always read as
  (points, dimensions).
- **D2 could lock onto the saturating plateau of the correlation sum [DD-121].**
  On a Lorenz trajectory 1e-9 away from the test's, it returned 1.61 against
  2.05, unflagged. The automatic search now stays where `C(r) <= max_C`
  (5% by default). Found through the first GitHub CI run, which failed on the
  macOS (ARM) runners for the same test.
- `dynamics_measures` given a plain 1-D array computed every measure on its
  first sample only (`atleast_2d(x).T[0]`), so all of them failed.
- `modulogram` did not wrap the phase: a phase in [0, 2π) put every value
  above π in the last bin. `modulation_index` always wrapped it.
- **FNN and Cao picked exact duplicates as nearest neighbours.** On a sine
  sampled at an integer number of samples per period (or on quantised EEG),
  FNN counted every duplicate as a false neighbour and returned the top of
  `m_range` (12 for a circle). Both now use the nearest *distinct* neighbour,
  after collapsing points closer than 1e-9 of the attractor size; Lorenz still
  gives m=3 and tau=16, a sine now gives m=2.
- **The declared floor `numpy>=1.24` did not work.** `spawn_rngs` read
  `bit_generator.seed_seq`, public only from numpy 1.25, so every parallel or
  multi-stream path failed at 1.24. Found by running the suite at the floors
  (Python 3.10, numpy 1.24, scipy 1.10, pandas 1.5) for the first time.
- `estimate_tau` and `estimate_m` warn when the estimate is the edge of the
  search range or the criterion was never met, instead of returning it
  silently (P3).
- `recurra generate` wrote the ground-truth table and discarded the signals it
  had generated. It now writes each signal under `<out>/signals/`.
- `examples/run_all.py --out DIR` did not redirect anything, because every
  example fixed its own output directory. They now honour
  `RECURRA_EXAMPLES_OUT`, which `run_all.py` sets.

- `tests/test_docs.py` read the changelog in the platform's default encoding,
  which fails on a Windows code page for characters such as subscripts.

**Tests**

- The slow validation tests pin the conditions their findings were measured
  under, `l_min = v_min = 2` and the pre-0.25 Theiler window, in one place at
  the top of `tests/test_validation.py`. Seven of them had failed since DD-98
  moved the defaults to 8.
- Three Lyapunov tests asserted facts about one chaotic trajectory, which
  differs between scipy versions: two passed on Python 3.12 and failed on 3.14
  with identical code. They are replaced by two contracts checked on three
  trajectories: an unflagged exponent lies within 25% of the reference.
- The Lyapunov contract test passed its contract (every unflagged estimate
  within 25%, no bad value unflagged) and failed a second clause that assumed
  `max_steps=300` is always sound; on one trajectory it gave 1.273. The
  clause now asks only that the guard does not flag everything, and DD-101
  records the measured specificity: two of four good estimates were flagged.
- A regression test for the windowed options: `target_rr`, `theiler` and
  `metric` set to non-default values must reach every window's threshold.
  An intermediate draft of this version dropped them silently (DD-118).
- New tests for the command line (it had none) and for embedding estimation:
  AMI against an independent histogram estimate, Lorenz recovered, an exactly
  periodic series, warnings at the edge of the search range.
- New fast tests: every distance metric against `scipy`; the exact Theiler
  band at four windows and two tile sizes; FAN never counting a point as its
  own neighbour; classical indices on a rescaled amplitude; the modulogram's
  phase wrapping; the fine-scale cap.

**Documentation**

- DD-98 now carries the `v_min` revision it announced; DD-99, DD-101 and
  DD-110 carry revision notes; DD-115 and DD-116 are new.
- This changelog: the 0.15.0.dev0 entry was an exact copy of 0.22.0.dev0's
  and now says so; the three 0.7.3.dev0 entries are one entry with three
  passes.
- The last four Spanish words in docstrings ("memoria") are translated.

**Release housekeeping**

- `CONTRIBUTING.md`: the rules the project follows, with the reason for each.
- `docs/ROADMAP.md`: sections 4 and 5 rewritten with the real state (they
  still described the nine broken slow tests and 183 lint findings) and a
  release checklist that runs every example, the cookbook included.
- Test counts are written only where a test checks them (`ARCHITECTURE.md`
  and the status line of `README.md`); `INSTALL.md`, `ROADMAP.md` and the
  README's test commands quoted counts several versions old.
- `tests/test_docs.py` now also checks the README's test count and figure
  count, that a release heading in the changelog carries a date and a
  development one says `unreleased`, and that `CITATION.cff` names the latest
  release with its date.
- CI gains a `build` job: the wheel is built, installed in a clean
  environment and imported, so packaging is checked on every push.
- `README.md` and `docs/INSTALL.md` show how to install a release pinned to
  its tag. DD-16 carries a note on the hardware the GPU backend will be
  measured on.
- `docs/EXAMPLES.md`: two sections numbered 8b.4 and 8b.5 twice are now 8b.7
  and 8b.8.

## [0.24.0] — 2026-09-20

Consolidation release. One line of code changes with respect to 0.24.0.dev0
(below). The 514 fast test cases pass; nine of the 31 slow ones fail, exactly
as they did on 0.24.0.dev0 (see Known issues). The documentation is brought
into step with what the code already did.

**Fixed**
- `dynamics/invariants.py` used `Sequence` in an annotation without importing
  it. Harmless at run time because annotations are postponed, but
  `typing.get_type_hints(invariants_from_series)` raised `NameError`

**Known issues** (pre-existing in 0.24.0.dev0, measured here, not fixed)

The fast suite (514 cases) passes. Of the 31 slow cases, nine fail on Linux
with numpy 2.4.4, scipy 1.17.1 and pandas 3.0.2: eight in `test_validation.py`
and one in `test_dynamics.py`. The same nine fail on 0.24.0.dev0; the slow
suite was run on both. Being slow, these tests were not re-run when the
decisions that broke them landed. Three causes:

- Seven tests in `test_validation.py` re-derive findings that were measured with
  line floors of 2 (DD-65, DD-67, DD-70, DD-77) but call `rqa()` with its
  defaults, which DD-98 moved to 8 in 0.22. In a synthetic space laminar
  states are short, so LAM at `v_min=8` is near zero and carries no
  information (AUC 0.500, one division by zero). Run with `l_min=2, v_min=2`
  injected, 27 of the 28 slow validation tests pass. The findings stand; the
  tests must pin the floors they were measured at
- `test_every_measure_is_computable_on_a_short_window`: on a 250-point window
  the fine-scale decimation of DD-99 leaves 9 samples, and every fractal and
  entropy measure of both blocks fails as too short. A library behaviour gap:
  the decimation needs a floor on the samples it leaves
- `test_the_lyapunov_exponent_is_averaged_over_samplings` (DD-101) compares the
  spread of four single-sampling estimates with four averaged ones and is
  decided by chance (SD 0.054 against 0.088). Over twelve seeds averaging
  narrows it modestly, SD 0.138 to 0.119, means 0.932 and 0.928 against 0.906.
  The test is underpowered and DD-101 overstates the gain

Proposed fixes in `docs/ROADMAP.md`. CI runs the slow tests, so until they
land the first push is red.

**Changed**
- `docs/ARCHITECTURE.md`: the module map no longer lists `parallel/` twice,
  once as done and once as pending; section 7 is the current roadmap instead
  of the F7 plan written before parallelism and the real-data readers landed;
  the ground-truth footnote no longer lists the Lorenz invariants as pending
- `docs/INSTALL.md` quotes the real test count
- `README.md`: the status line no longer announces as next what is already
  implemented, and links the new roadmap

**Added**
- `docs/ROADMAP.md`: what is specified and not written, what the first real
  study needed and wrote outside the library, and the release checklist

## [0.24.0.dev0] — unreleased (superseded by 0.24.0)

**Fixed**
- a cross-validation test fold holding a single class is now recorded with a
  `degenerate_test` flag and NaN scores instead of being scored: sklearn's
  balanced accuracy warned "y_pred contains classes not in y_true" there and
  returned a degenerate number. Its predictions still enter the repeat-level
  concatenation, which always holds both classes, so the reported AUCs are
  unchanged. A repeat whose usable folds only ever tested one class is
  skipped rather than scored

**Added** [DD-109]
- `classify_groups`, `classify_timecourse` and `group_timecourse` take
  `n_jobs` for their permutation loops (and, in the timecourse, for the
  aligned windows). The default 1 keeps them serial — right when the caller
  already parallelises across channels; shuffles are seeded by position or
  drawn up front, so every p-value is identical at any worker count [DD-81],
  and two tests pin `n_jobs=1` against `n_jobs=2`

## [0.23.0.dev0] — unreleased

### Correctness review: five things measured and changed

**Fixed** [DD-110]
- The distance kernel now centres the coordinates before expanding the norm.
  In single precision an offset of 1000 in every coordinate moved the
  recurrence rate from 0.051 to 0.082 and flipped 5.6% of the cells; the
  expanded norm loses a few parts in 10^7 of the *norm*, not of the distance.
  A phase-amplitude space is nearly centred and was not affected; a raw channel
  with a DC offset would have been. Offsets of 100, 1000 and 10 000 now leave a
  single-precision plot bit for bit unchanged, and a test says so. DD-79 is
  marked revised

**Changed** [DD-111]
- `ENTR_norm` and `RTE` divide by log of the number of *admissible* lengths,
  `Lmax - l_min + 1`, instead of log of the number of lengths *present*. The
  old denominator moved by one whenever a single line of a new length
  appeared. **Values of these two columns are not comparable across this
  version boundary**; raw `ENTR` is unchanged

**Added** [DD-112]
- `pac_space` warns when `smooth` cuts below the upper edge of the phase band.
  A cut-off inside the band removes the modulation before it is measured;
  8 Hz was right for theta and blind to alpha and beta
- `ingest(meta={"bands": {name: (lo, hi)}})` is the documented way to hand the
  band edges over when the decomposition was done outside the library, so
  that guard -- and the slow/fast auto-selection -- work on precomputed data

**Added** [DD-114]
- `group_timecourse`: per-window AUC curves between two groups on aligned
  windows, with subject-label permutations giving a max-statistic `p_peak`
  (corrected for taking the best window) and a `p_trend` for drift along the
  recording. Quality-masked rows stay excluded under every permutation
- `classify_timecourse`: one honestly cross-validated classification per
  aligned window (folds split by subject, learning inside the fold), the
  classifier counterpart of the same curve, with optional whole-curve
  permutation

**Added** [DD-113]
- `pac_space` warns when the amplitude band is narrower than twice the phase
  band's upper edge: the sidebands of the modulation do not fit and the
  band-pass removes the coupling before the envelope exists. Measured: a
  35-45 Hz band around a 40 Hz response gives MVL 0.014 for a theta
  modulation that a 30-50 Hz band reads at 0.203

**Changed** [DD-98]
- `WindowedRecurrence.metrics()` defaults `l_min` and `v_min` to 8, matching
  `rqa()`. They had stayed at 2 after the top-level default moved, so the two
  entry points returned different DET for the same matrix. A test pins them to
  each other

**Fixed**
- the `"classical"` feature family now matches the column names
  `coupling_indices` actually writes (`mvl`, `mi_tort`, `mod_contrast`); it
  only knew the uppercase spellings and could not find the library's own
  output. `preferred_phase` is circular and stays out of the linear features
- `dynamics_measures` no longer turns a failing scalar measure into a silent
  nan; it warns with the exception, as the invariants already did [DD-95]
- The phase-increment series a phase-circle block contributes [DD-71] is built
  with central differences and no longer starts with an artificial zero
- `sample_entropy` counts `N - m` templates for both `m` and `m + 1`, as
  Richman and Moorman define it, and records in its diagnostics when the
  series was truncated to `max_points`
- `design_bandpass`: the four-second cap on the FIR length now warns when it
  binds and reports the cycles actually delivered; a leftover `len(range(0))`
  is gone
- `lyapunov_max`: a duplicated block of the degenerate-neighbour check removed
- `subsample` states in its caveat that no anti-alias filter is applied and at
  which frequency content folds back; part of what DD-80 measured at factor 5
  is the gamma circle aliasing, not the metrics reacting to sparser sampling
- `rqa(denominator="all")` is documented as restoring the line of identity
  only: with `theiler > 1` the rest of the band was never evaluated
- `plv` documents which phase `n` multiplies

## [0.22.0.dev0] — released as 0.22.0.dev0

### Windowed metrics run in parallel

**Added** [DD-109]
- `BatchWindowedRecurrence.metrics(n_jobs=...)`. The build was already
  parallel; the metrics were not, and they are four fifths of the work --
  measured, 4.8 s to build a 19-window record against 20 s to walk it for RQA.
  On 49 subjects that was sixteen minutes per channel on one core
- The histograms DD-108 caches do not survive a process boundary: a worker
  returns a copy and its cache stays behind. They are handed back explicitly

### The windowed sweep, from milliseconds instead of minutes

**Added** [DD-108]
- `WindowedRecurrence.line_length_sweep()` and the batch equivalent: DET and
  LAM at several floors, per window, from the histograms the RQA pass already
  accumulated
- Before this the only route was calling `metrics()` once per floor, which
  invalidates its cache and re-walks every matrix. Measured on a 19-window
  batch: 50 s per floor against 13 s to build the batch, so a seven-floor
  sweep cost 350 s -- five times the analysis. Now 0.06 s
- It also silences the saturation warning, which was arriving once per floor
  per window through this path after DD-98 had removed it from the sweep

### v_min follows the evidence

**Changed** [DD-98]
- Default `v_min` moves from 2 to 8. The original 2 rested on a synthetic space
  where LAM's range went 0.71 at 2 to zero at 4; a real corpus of 49 delta-gamma
  recordings gave **LAM = 0.9983 at v_min=2**, saturated exactly as DET was.
  A synthetic envelope jumps between samples and a recorded one does not, so its
  laminar states are far shorter and a floor of 2 caught all of them
- The test now pins the departure from the classical 2 rather than the number:
  neither is right for every space, and `line_length_sweep` finds the right one

### Quieter diagnostics

**Fixed** [DD-98]
- `line_length_sweep` warned about saturation at every floor it evaluated,
  which is every floor it exists to evaluate -- once per floor, per subject,
  per channel. On a 31-channel run that buried every other message. The
  headroom column already reported the same fact as a number

### Surrogates, exported and characterised

**Fixed**
- `surrogate_significance` existed from the first phase and was reachable only
  as `recurra.metrics.classic.surrogate_significance`, which is not where
  anyone running a study looks. A 31-channel run failed on it. Exported, with
  a test that asserts the export

**Recorded** [DD-107]
- A circular-shift surrogate saturates its own z-score: the modulation index
  rose twentyfold from alpha 0.2 to 0.9 while z moved 2.04 to 2.61, because
  shifting preserves the envelope's own modulation and the null rises with the
  signal. Report the p-value; a z of 2.6 is the ceiling, not weak evidence
- The surrogate null of a realistic signal measured 0.0075 against 0.00002 for
  a smooth synthetic one. A real index compared against a synthetic baseline is
  overstated 375-fold

### The reference index, and the picture that shows coupling

**Added** [DD-106]
- `modulogram()` and `plot_modulogram()`: mean amplitude per phase bin, with
  the error bars. A scatter of the joint space cannot show coupling -- the
  spread within one phase bin is 4.4 times the movement of the mean across
  bins at a clearly detectable alpha of 0.3 -- and the conditional mean can:
  contrast 0.118 uncoupled, 0.888 at alpha 0.3, 2.546 at 0.9, with the peak on
  the true preferred phase
- `comodulogram()` and `plot_comodulogram()`: the coupling index for every
  band pair, which says *which* pair couples rather than assuming one. On a
  theta-to-gamma signal it puts that pair an order of magnitude above the rest
- `metrics(classical=True)` and `coupling_indices(..., shape=True)`: MVL, the
  modulation index, the modulogram contrast and the preferred phase, in the
  same table as DET and LAM
- 8 tests

**Why it matters**
- Forty-nine subjects and three channels had been analysed with 105 columns
  each and **no classical coupling index anywhere**. That is the difference
  between a null result and a well-measured absence: without it there is no way
  to tell whether the recurrence metrics are characterising a space that
  contains any coupling at all

### Figures normalised, and the polar view

**Fixed** [DD-105]
- Attractor figures on shared axes showed a blob, a ring and a full box for
  three control subjects whose attractors have the same shape. The state space
  was correct -- `tail_ratio_phase_theta` measured 1.407 to 1.420 across all 49
  subjects -- and what varied was epsilon, by a factor of eight
- `rms_balanced` fixes the *ratio* between blocks and leaves the absolute scale
  at `n / sum(1/rms^2)`, which follows the recording's gain. Measured over a
  thousandfold change in gain the circle radius went from 0.054 to 1.414 while
  DET moved 0.8%
- `shared_limits` and `plot_attractor` now normalise by it, and the axis labels
  say so. Nothing computed changes: the recurrence plot never used the absolute
  scale
- 6 tests

**Added**
- The polar view (`mode="torus"`) alongside the 3-D scatter in the study
  script: phase on the angle, amplitude on the radius, which is where coupling
  is legible by eye as an eccentric ring
- Panels split by group past a dozen subjects; a single figure with 49 3-D axes
  is unreadable

### Attractor figures, comparable at a glance

**Added** [DD-104]
- `shared_limits()` and `plot_attractor(..., axis_limits=)`: several figures
  written to separate files can now share their axes. The logic existed inside
  `compare_attractors` and nothing exposed it, so a caller writing one file per
  subject -- which is what examining thirty subjects across thirty-one channels
  means -- got a different scale in every picture
- All eight comparison figures are now exported at the top level. They existed
  only as `rc.viz.compare.something` while every single-object figure was
  reachable as `rc.something`; nothing intended that

### The tail as a column, and attractors as images

**Added** [DD-102]
- `shape_descriptors()`: `tail_ratio`, `skew` and `max_ratio` per coordinate
  block, and `geometry_descriptors` now includes them. The library has warned
  about heavy tails since DD-28 and never recorded how heavy, so nobody could
  check whether they differed between the groups being compared
- Measured with coupling held constant, the tail drove 22 of 39 metrics --
  spectral entropy at rho +0.93, Katz at -0.91, DET at +0.83 -- while every
  phase-block measure stayed below 0.3
- The warning's own advice was wrong: `robust` scaling changes nothing, because
  a linear rescaling cannot change the shape of a distribution. Only `rank` does

**Added** [DD-103]
- `attractor_image()` and `export_attractor_images()`: the trajectory as a
  fixed-size occupancy map, with the batch-shared scale, robust limits and the
  recorded projection that the recurrence images already had

**Verified**
- None of the feature changes since v0.13 touches the recurrence plot: matrix
  bit-for-bit identical, same epsilon, same state space, after exercising every
  changed knob. The line-length floors filter the line histogram; they do not
  decide which pairs are recurrent, and RR is identical at l_min 2 and 8



### The Lyapunov exponent, averaged rather than drawn

**Fixed** [DD-101]
- The divergence curve draws a few thousand reference points at random, and
  which ones were drawn was deciding the answer: twelve streams over identical
  Lorenz data gave 0.501 to 1.366 against a reference of 0.906, and **eleven of
  the twelve came back unflagged**
- `n_repeats` (default 3) averages over independent samplings and reports
  `sampling_cv`. Over eight runs the range narrowed from 0.380-0.903 to
  0.631-0.989 and the flag went from firing once to firing five times: the
  instability is now visible rather than silent
- DD-94's guard watches a different axis -- truncating the curve, not
  redrawing the points -- and neither replaces the other. Which dominates
  depends on the space: on a multivariate trajectory the curve length decides
  (1.13 at max_steps=150 against 0.894 at 400) and the sampling moves it by 4%
- A test that had been passing at max_steps=150 was fitting the transient and
  was corrected



### Measures that were reporting constants

**Fixed** [DD-99]
- Six of thirty-nine columns were constants across 98 real recordings --
  `petrosian_fd` at a coefficient of variation of 0.00003, `katz_fd` at
  0.00008 -- because the fine-grained measures were being asked about a scale
  where nothing happens. A gamma envelope low-passed at 8 Hz and sampled at
  250 Hz has 24 samples between changes of direction; white noise has 1.5
- `fine_scale="auto"` decimates each block to its own scale for those measures
  only, and records the factor and the ratio it came from. Higuchi goes from
  1.04 to 1.92, Lempel-Ziv from 0.17 to 0.92; DFA, Hjorth and the invariants
  are untouched to nine figures
- `samples_per_turn()` and `fine_scale_factor()` are public, because the
  diagnosis is useful on its own

**Fixed** [DD-100]
- The correlation dimension of a PAC space came out 1.9812 +- 0.0065 with
  R2 = 1.0000 on all 98 recordings. A perfect fit was the symptom: if the
  correlation sum is straight over its whole range there is no scaling region
  to find, and 2 is what a phase circle crossed with an amplitude gives
  whatever the signal does
- Flagged when the fit covers more than 90% of the curve with R2 above 0.9999;
  `region_share` is reported either way. Lorenz covers 54-57% and stays usable
  at 2.056 against a reference of 2.05

---

---

## [0.15.0.dev0] — unreleased

The notes for this version were overwritten, in an earlier edit of this
file, by an exact copy of the 0.22.0.dev0 notes above, and the originals are
not recoverable. The decisions it introduced are in `docs/DESIGN_DECISIONS.md`,
which is the authoritative record.

## [0.13.0.dev0] — unreleased

### Line-length floors, chosen from the data

**Changed** [DD-98]
- Default `l_min` is now **8**, `v_min` stays at **2**. On a real corpus DET
  came out 0.9965 +- 0.0005 at the classical floor of 2 -- a constant that
  cannot separate anything -- and 0.766 +- 0.047 at 8. Raising the vertical
  floor instead destroys LAM: its range went from 0.71 at 2 to 0.11 at 3 to
  exactly zero at 4. Treating the two as one number is wrong in both directions
- This departs from the literature and is recorded on every result; a DET
  computed here is not the DET of a paper that used 2
- The analytic ground truths now pass `l_min=2` explicitly, so a change of
  default cannot silently invalidate them

**Added** [DD-98]
- `line_length_sweep()`: DET and LAM at a range of floors, from one histogram.
  Every metric at every threshold is a sum over counts already accumulated, so
  choosing well costs milliseconds against the minutes the plot took
- The collapse case is now warned about as loudly as the saturation case. A
  metric crushed to zero separates nothing either, and the first version of the
  check only looked at the ceiling

---

---

## [0.12.0.dev0] — unreleased

### Invariants from a delay embedding, and two floors instead of one

**Fixed** [DD-95]
- `dynamics_measures` forwarded one option set to both `correlation_dimension`
  and `lyapunov_max`, which do not take the same options. Every block
  correlation dimension failed and, because the failure became a nan, the
  columns came out entirely empty across a 32-recording run

**Fixed** [DD-96]
- `theiler="auto"` for the invariants. Two points of a delay embedding closer
  than `(m-1)*tau` share coordinates; counting them as neighbours made a Lorenz
  embedding look one-dimensional. Measured: D2 of 1.60 at Theiler 1, 16, 32 and
  64, and 1.97 at 200
- The correlation sum reaches lower radii by default. At the 0.1st percentile
  the straight part spanned 0.39 decades and was rejected as too thin; at the
  0.02nd it spans 0.81
- Together: **D2 = 1.996 and lambda_1 = 1.009 on Lorenz, both unflagged**

**Added** [DD-97]
- `invariants_from_series()`: D2 and lambda_1 from a delay embedding of a
  scalar signal, built, used and discarded. A phase-amplitude space has no
  exponential divergence regime, and neither do the series its blocks
  contribute -- an instantaneous frequency and a smoothed envelope are
  descriptions, not oscillations. The delay and dimension are estimated and
  returned with the result

**Added** [DD-98]
- A `GeometryWarning` when DET or LAM sits above 0.99 with a line floor of 3 or
  less. Measured on a real corpus: DET = 0.9965 +- 0.0005 across 32 recordings,
  a metric with no room to separate anything. At `l_min=8` it moved to
  0.766 +- 0.047
- **The two floors are not the same number.** DET needs about 8; LAM collapses
  to exactly zero above `v_min=2`, because a laminar state lasts a few samples.
  The defaults stay at the conventional 2 so published values remain
  comparable
- 8 tests

---

### The Lyapunov diagnostic, corrected

**Fixed** [DD-94]
- The transient guard was wrong. It flagged a fit starting in the first
  quarter of the divergence curve, but the linear region of Lorenz begins near
  step 70 whatever the curve length, so on a 600-step curve a **correct** fit
  starts at 17% and was flagged. It was a statement about `max_steps`, not
  about the data
- Measured: on Lorenz the same estimator returns 1.06, 0.73, 1.09 or 0.30 per
  second depending only on `max_steps`, against a reference of 0.906 -- and
  the slope variation inside the fit is 0.01 in every case, because the
  saturated plateau is flat too
- Replaced by two checks that measure rather than guess: the exponent is
  refitted on truncations of the same curve and flagged when it moves, and a
  window sitting in the saturated tail is named as such
- The numerical-degeneracy check now runs first, so "the neighbours are at
  machine precision" is not masked by the generic "the curve is not straight"

**Recorded**
- Where lambda_1 is estimable, measured across state spaces: a delay embedding
  of a band-limited signal and a Lorenz trajectory both give usable values; a
  phase-circle space does not, because neighbours on a circle rotate together
  at constant separation and the envelope diffuses rather than diverging. That
  is the construction, not the estimator

---

### Recurrence plots as images, and invariants per block

**Added** [DD-90, DD-91, DD-92]
- `recurrence_image()` and `export_recurrence_images()`: the plot as a
  fixed-size density map, with a metadata table naming the class, the pooling,
  the cells behind each pixel and the brightness scale
- **Pooling, not resampling.** Reducing a 34 000-point plot to 256 squared by
  nearest neighbour keeps one cell in seventeen thousand; mean pooling makes
  every cell contribute and preserves the recurrence rate, which a test asserts
- **The brightness scale belongs to the batch.** Every recording is pinned to
  the same rate, so per-image normalisation rescales away the differences the
  images exist to show. `vmin` and `vmax` are batch quantiles, recorded
- Every image comes out the requested size even from recordings of different
  length, because a network needs that
- `decimate="match"` builds the plot from a decimated trajectory instead:
  a second per image against ninety-eight seconds, recorded so the two routes
  are never mixed
- `fmt="npy"` writes the raw density and needs no image library
- 11 tests

**Added** [DD-93]
- `block_invariants=True` on `dynamics_measures`: `lambda_1` and `D2` estimated
  from each block on its own, which the earlier draft had and this did not.
  Features, not coupling measures [DD-77]
- A block too short to embed now warns with the reason instead of returning a
  silent nan
- **Every block invariant carries an `_ok` column.** The first version
  discarded the estimator's own warning, so a block Lyapunov exponent of 55.0
  per second sat in the table unmarked. A warning scrolls past; a column does
  not [DD-63]
- 4 tests

**Checked against the original draft**
- Every metric the draft advertised is present: all 8 of its RQA metrics, all
  16 of its dynamical ones. This adds DIV, ENTR_norm, W, Wmax, ENTW, RTE,
  `hjorth_activity` and K2
- The draft's Lyapunov shortcuts were deliberately not copied: a twenty-step
  divergence curve fits the transient, and decimating the signal leaves the
  exponent in nats per decimated sample with no conversion back. The version
  here is equally fast by subsampling the reference points instead

---

---

## [0.11.0.dev0] — unreleased

### Real recordings, and the corpus around them

**Fixed** [DD-88]
- The EDF reader had been declared and exported since the first phase and had
  never been given a file. It works, and it discarded almost everything a real
  recording carries: physical units, patient code, start time, equipment,
  duration, annotations. All of it is now kept and none of it is recoverable
  later
- Mixed sampling rates -- an EEG montage beside an ECG -- were refused with a
  bare list of numbers. The error now names the channels with their rates and
  states the three ways out, and `channels=` and `exclude=` were added

**Added** [DD-89]
- `read_corpus()` and `CorpusIndex`: index a directory of recordings and join
  it to a participants table. Files without a row and rows without a file are
  both reported rather than silently dropped, which is the commonest way a
  study goes wrong
- The index holds paths, not data, because an eight-minute corpus cannot be
  loaded at once. Two files mapping to one subject is refused
- BIDS conventions are recognised, not validated: this reads files and joins a
  table
- 15 tests, writing genuine EDF files and reading them back rather than mocking

**Verified end to end**
- Twelve EDF files on disk, joined to a participants table, ingested one at a
  time, decimated to 250 Hz, cut into ten overlapping windows, measured with
  both families and classified with a permutation test: AUC 1.000, p = 0.038,
  with the small-sample and feature-count warnings firing as they should

---

---

## [0.10.0.dev0] — unreleased

### Phase F13 — classification and group statistics

**Added**
- `classify_groups()`: two-group separation from a metrics table, with the
  feature family chosen as `"rqa"`, `"dynamics"`, `"classical"`, `"both"`,
  `"all"` or an explicit list
- `level="subject"` or `"window"`; the whole-recording case is the same call
  with a single window
- **Folds split by subject** so windows of one subject never straddle a fold,
  and a test permutes the labels and asserts the AUC falls to chance [DD-83]
- Imputation, scaling and any selection fitted inside the fold [DD-84]
- AUC, balanced accuracy, accuracy, sensitivity, specificity, precision, F1 and
  MCC, beside the majority-class baseline, with balanced class weights [DD-85]
- Repeated cross-validation with the spread reported next to every mean, and
  warnings for small samples, more features than subjects, and a minority group
  too small for the requested folds [DD-86]
- Permutation test shuffling **whole subjects** and rebuilding the entire
  cross-validation; p can never be reported as zero [DD-87]
- `ClassificationReport` with per-repeat and per-fold frames and averaged
  feature importances
- `select_features`, `build_features`; `scikit-learn` added to the `ml` extra
- 21 tests

**Measured**
- On a deliberately imbalanced corpus, 10 controls against 6 study subjects:
  AUC 0.957 +- 0.015, balanced accuracy 0.850, sensitivity 0.700, specificity
  1.000, against a majority baseline of 0.625 accuracy
- Permutation null 0.468 +- 0.178 over 60 shuffles, p = 0.016
- RQA alone (0.957) beat RQA and dynamics together (0.927), consistent with
  DD-75

**Changed**
- The validation experiments carry a `slow` marker. `pytest -m "not slow"` runs
  435 tests in under four minutes; the full 463 include the findings

---

---

## [0.9.0.dev0] — unreleased

### Phase F7 — performance and parallelism

**Added**
- `parallel_map` and `resolve_jobs`; `n_jobs` and `backend` on
  `batch_windowed_recurrence`. Each unit gets its own random stream derived by
  position before any work starts, so **the result does not depend on n_jobs**
  and a test asserts it on the real pipeline [DD-81]
- `precision="single"` on `recurrence_plot`: 3.2x faster distance kernel, opt-in
  and recorded in the provenance [DD-79]
- 7 tests

**Performance**
- Profiling redirected the work: the line-length accumulator was 29% of the
  time and building tiles 63%, the opposite of what had been assumed
- The Theiler mask is now built only on tiles that can touch the band -- 30 of
  900 at 240 000 points -- and the squared norms are cached [DD-78]
- Together with single precision: 30.1 s to 18.8 s on a 15 000-point
  trajectory, metrics unchanged to six figures

**Measured** [DD-80]
- Decimation by 2 leaves RR, DET and LAM unchanged, halves L, TT and Vmax as
  counts of samples should, and **collapses Lmax from 9001 to 157**. Factor 5
  moves DET to 0.9512 and factor 10 to 0.7753
- For the eight-minute, 500 Hz use case a single full-recording plot goes from
  roughly two hours per subject to about twenty minutes
- The original draft never solved this: it allocated the whole matrix, which is
  57.6 GiB at that length, and only ever worked window by window

**Not measured**
- The container has one core, so the parallel path's correctness is verified
  and its speedup is not [DD-82]

---

---

## [0.8.0.dev0] — unreleased

### Dynamical measures reach the table

**Added**
- Five measures completing the standard set: `katz_dimension`,
  `petrosian_dimension`, `svd_entropy`, `hjorth_parameters` and
  `lempel_ziv_complexity`
- `dynamics_measures()`: a flat dict of dynamical measures, one set per
  coordinate block, ready to be a row of a table [DD-71]
- `WindowedRecurrence.metrics(dynamics=True)` and `invariants=True`, so the
  nonlinear measures flow into the windowed table, the multi-record batch,
  `group_comparison` and the comparability contract exactly as RQA does. They
  were previously computable but unreachable from the pipeline
- 16 tests

**Validated**
- Hjorth mobility matches its closed form 2*pi*f/fs to 0.1%, and complexity is
  1.000 for a sinusoid
- Lempel-Ziv 1.04 for white noise, 0.08 for a sine; SVD entropy 1.00 and 0.30
- 18 windows with RQA and the default dynamical set in 1.2 s [DD-72]

**Measured** [DD-74]
- Experiment 1 rerun with all 31 measures. The dynamical measures beat every
  RQA metric at separating the harmonic artefact: t = -6.29 for Hjorth activity
  and -4.52 for the Higuchi dimension of the gamma envelope, against 2.52 for
  the best RQA metric
- **The strongest effect is discounted as a scale confound**: Hjorth activity
  is the variance of the envelope, and the artefact adds harmonic energy in
  that band by construction (+8.4%). Higuchi is scale-invariant and is the
  defensible finding: the artefact's envelope is measurably rougher
- Methodological note recorded: DD-65's four surviving RQA metrics were
  corrected over eight tests and survive none over thirty-one. Nothing about
  the measurements changed, only the correction, and the family must be
  declared before the run rather than chosen after

**Measured** [DD-75]
- Detection surface repeated with all 36 measures on the same 216 signals.
  Five dynamical measures on the gamma envelope hold a detection floor of
  alpha 0.50 down to -5 dB, where LAM slips to 0.70 and DET, ENTR and L fail
  entirely: **the dynamical measures are more noise-robust than the RQA
  metrics**, and the difference appears in the regime real recordings live in
- Every phase-block measure fails at every level, which is the expected answer
  and a check on the block-wise design: PAC modulates amplitude, not slow-phase
  dynamics
- **Combining the families does not help; it hurts.** Leave-one-out
  cross-validated logistic regression: two classical features give AUC 0.824 at
  alpha 0.15 while all twenty-one give 0.776. Twenty-one features on
  seventy-two samples spends its degrees of freedom on noise. An in-sample fit
  would have shown the opposite
- Raw data in `docs/data/detection_surface_full.csv`

**Measured** [DD-76]
- Window length repeated with all 33 measures. **SVD entropy of the gamma
  envelope detects with a one-second window**, where the best RQA metric needs
  two and DET needs more than eight. Confirmed on independent seeds: 0.918
  against 0.684 for LAM at 1 s
- The floor for time-resolved analysis moves from four seconds to one, if the
  measure is chosen for the job, and it comes from outside the recurrence
  family
- Every measure was computable at 250 points, checked before reading the table:
  a measure that quietly failed would look like one that detects nothing
- Raw data in `docs/data/window_length_both_families.csv`

**Measured** [DD-77]
- The other three modalities rerun with both families. On PPC, nine block-wise
  dynamical measures separate coupled from control at AUC 1.000 at every
  strength, where PLV reaches 0.71
- **That reading is wrong, and the check that shows it is recorded.** All nine
  are computed on the gamma block alone and never see theta. Pairing a regular
  gamma phase with an *independent* theta leaves them separating at 1.000 while
  PLV falls to 0.60 and the joint-space line length to 0.70. They are
  regularity detectors
- Rule established: a measure computed on a single block is not a coupling
  measure, whatever its AUC. `dynamics_measures` is block-wise by construction,
  so the rule covers all of it, and the module docstring now says so
- The earlier dynamical findings are sharpened rather than undermined: DD-74,
  DD-75 and DD-76 are claims about the character of one signal, which under
  these generators is caused by coupling but need not be in a recording
- On PPA the dynamical measures lead at the weakest coupling (0.86 against 0.79
  for the best RQA metric and 0.65 for the classical index), subject to the
  same caveat
- Raw data in `docs/data/modality_{ppc,aac,ppa}_both.csv`

**Fixed** [DD-73]
- `higuchi_dimension` returned 3.16 on a smoothed envelope, outside the [1, 2]
  the dimension is defined on, because the general scaling-region finder landed
  on the bend of the curve. The fit is now anchored at k = 1 and a value
  outside the range is warned about rather than clipped
- Phase blocks contributed their wrapped angle to the scalar measures, whose
  jumps at +-pi gave DFA 0.13. They now contribute the instantaneous
  frequency [DD-71]

---

---

## [0.7.4.dev0] — unreleased

### Synthetic validation: the other three modalities

**Measured** [DD-70]
- PPC, AAC and PPA tested end to end against matched controls, each with its
  own classical baseline and its own recurrence structure. Raw data in
  `docs/data/modality_detection.csv`
- **PPC: recurrence wins decisively.** Mean diagonal line length separates
  perfectly at every coupling strength including alpha 0.3, where PLV reaches
  only 0.77. Band-pass filtering collapses the measured PLV from 0.80 to 0.12
  because the filtered high-band phase mixes the locked and free components;
  L asks a question that survives the filter
- **AAC: a tie.** Everything works above alpha 0.6, nothing at 0.3. The
  classical index is simpler and should be preferred
- **PPA: only recurrence works.** Five RQA metrics separate perfectly at
  alpha 0.9 while the modulation index never exceeds 0.63, because a bivariate
  index cannot see a trivariate constraint
- This qualifies DD-66: the classical indices win for PAC, not in general. The
  framework's case rests on covering couplings that have no adequate classical
  index, not on beating one at its own task
- DET trails again in both PPC and PPA. Three experiments now agree that the
  most-reported metric is among the weakest
- Two tests fix the findings

---

---

## [0.7.3.dev0] — unreleased

Three successive analyses of window length were delivered under this one
version number. They are kept in the order they were written here (newest
first), because each corrects the one before; DD-67 to DD-69 hold the
conclusions that stood.

### Synthetic validation: window length (pass 3, the last)

**Measured** [DD-69]
- Window lengths of 1, 2, 4 and 8 s at 500 Hz with no decimation, 240 windows
  over 48 subjects. Raw data in `docs/data/window_length.csv`
- **Only RR, DET and LAM are stable against window length.** L, ENTR, RTE drift
  8-10%, TT drifts 44%, and Lmax scales roughly with N, so comparing it between
  records of different length is meaningless rather than noisy
- **One-second windows are enough** for trapping time and laminarity at
  alpha 0.7: AUC 1.000 and 0.972 on 500 points. That sets the temporal
  resolution at about one cycle of the modulating rhythm rather than tens
- DET fails again and gets *worse* with longer windows (AUC 0.556 at 8 s),
  making the case against it twice over with DD-66
- Lmax is the only metric whose precision degrades with window length, being
  an extreme-value statistic
- A practical table of minimum window per purpose is recorded

**Corrected** [DD-59]
- `ENTR_norm` was described as the length-independent form of `ENTR`. It is
  not: dividing by log(distinct lengths) overcorrects, so the normalised
  version drifts 15% *down* where the raw one drifts 8% up. Both need a matched
  point count, and DD-43 was right to require it for the whole entropy family
- Five tests fix the drift behaviour and the one-second detection

---

### Synthetic validation: window length (pass 2)

**Measured** [DD-69]
- One 45 s record per seed, windows of increasing length taken from the same
  record, decimated to a fixed 100 Hz so length is the only variable. Raw data
  in `docs/data/window_length.csv`
- **Shortest window reaching AUC 0.90**: MVL and MI at 1 s; LAM and the joint
  independence ratio at 2 s; TT at 4 s; ENTR at 8 s; DET, L and RTE at 16 s;
  Lmax never. A factor of eight separates the recurrence measures from each
  other
- **A four-second window -- a common default -- is below the length at which
  DET functions** and comfortably above LAM's. Eight seconds is defensible;
  sixteen is needed if DET is the metric of interest
- **Length invariance measured**: DET, LAM and L drift by under 2% between 1 s
  and 32 s, vindicating the exemption of the ratio family in DD-43. Lmax nearly
  triples (2.81x) and must never be compared across lengths; RTE falls 27% and
  ENTR rises 12%, as DD-59 anticipated
- Three tests fix the ordering and the invariance

---

### Synthetic validation: window length (pass 1, the first)

**Measured** [DD-69]
- A **single** window needs about 4 seconds -- 2000 points, 24 cycles of the
  slow rhythm -- before any measure reaches AUC 0.90 against a matched control.
  Below that the metrics carry information but not enough to classify a subject
- With the whole record available, cutting it into **many short windows and
  averaging** beats using few long ones, down to 0.5 s and three theta cycles.
  Finer splitting costs per-window reliability and buys more independent
  estimates; for a subject-level comparison the second wins
- The two analyses answer different questions and the first run conflated them:
  a 0.5 s grid gives 117 windows to average and an 8 s grid only 7
- DET reaches 0.90 at no window length under either analysis, consistent with
  DD-66. The vertical-line family leads again
- Practical rule recorded: short windows averaged for subject-level work, at
  least 4 seconds for time-resolved work
- Raw data in `docs/data/window_length_single.csv` and
  `window_length_averaged.csv`; two tests fix the finding

**Fixed**
- Three sections of `DESIGN_DECISIONS.md` shared the number DD-67. Two of them
  were not attributable to any run in the current session, so their central
  claims were re-measured before being kept, and they are now DD-67 and DD-68
- DD-67 (metric stability against N) reproduced closely: RR, DET and LAM drift
  under 0.3%, TT +41% against +44% recorded, and Lmax confirmed proportional
  to N
- DD-68 (window length at a fixed rate) reproduced its **ordering** exactly but
  not its thresholds: LAM re-measured at 4 s rather than 2 s, ENTR at 4 s
  rather than 8 s, DET at 8 s rather than 16 s. The section now says the table
  is an ordering with a resolution of about one doubling, and shows both sets
  of numbers

---

---

## [0.7.2.dev0] — unreleased

### Synthetic validation: the detection surface

**Measured** [DD-66]
- Five coupling strengths crossed with four noise levels, matched controls at
  each SNR, 216 signals with distinct seeds. Raw data in
  `docs/data/detection_surface.csv`
- **The classical indices win.** MVL and the modulation index reach AUC 0.90 at
  alpha 0.30 at every noise level down to -5 dB. No recurrence measure matches
  that consistently
- **DET is the worst of the ten measures tested.** It needs alpha 0.90 at
  20 dB and never reaches AUC 0.90 below 10 dB. It is the metric the field
  reaches for first
- **The vertical-line family beats the diagonal family**: LAM and TT reach a
  floor of 0.50 against 0.70-0.90 for ENTR and L. That inverts the usual
  emphasis, and inverts the direction of DD-65 where the diagonal family
  carried the artefact information
- The joint independence ratio is the best recurrence measure and competitive
  with the classical indices
- Consequence recorded: the framework should not be sold on sensitivity. Use
  the classical indices to detect coupling and the recurrence measures to
  characterise it
- Three tests fix the ordering

---

---

## [0.7.1.dev0] — unreleased

### Synthetic validation: the harmonic artefact

**Fixed** [DD-64]
- `harmonic_contamination` produced no artefact at all. It distorted the
  waveform of a band-limited noise, which smears harmonics instead of placing
  them at multiples of the slow frequency. Measured across contamination 0 to
  8, the modulation index moved from 0.00023 to 0.00036. Every adverse-scenario
  test built on it was testing nothing
- The distortion is now applied to the phase, with a `harmonic_sharpness`
  parameter. Contamination 0.5, 1.0 and 2.0 now imitate genuine coupling at
  alpha 0.2, 0.35 and 0.65 by the classical indices
- Five tests fix that the artefact exists, is monotone, makes the slow rhythm
  non-sinusoidal, and that sharpness controls how far the harmonics reach

**Measured** [DD-65]
- At equal modulation index, four RQA metrics distinguish genuine coupling from
  a harmonic artefact after Bonferroni correction: DET (t=3.31), TT (t=-3.01),
  ENTR (t=2.89) and L (t=2.84), over 101 signals with unique seeds. The
  diagonal family is higher for genuine coupling, the vertical family for the
  artefact
- Effects are modest and four of eight metrics show nothing. The likely
  mechanism is detection of non-sinusoidality rather than of a coupling
  mechanism, and the decision says so
- **The analysis nearly went wrong four times**, including a "confirmation" run
  that reported a null because seven seeds were reused across seven coupling
  levels. Pseudo-replication: 49 rows, 7 independent draws. With twelve
  distinct seeds and the identical protocol, DET went from t=0.12 to t=4.42.
  The whole sequence is recorded in DD-65, because three of the four wrong
  turns produced a cleaner-looking answer than the right one
- `test_validation.py` fixes the finding and guards the design flaw that
  produced the false null

---

---

## [0.7.0.dev0] — unreleased

### Phase F9 — dynamical invariants and complexity

**Added**
- `find_scaling_region`: the straight part of a log-log curve is located and
  reported, not guessed from fixed percentiles [DD-61]
- `correlation_dimension` and `correlation_sum` (Grassberger-Procaccia)
- `lyapunov_max` by Rosenstein or Kantz, with `divergence_curve` exposed
- `k2_entropy` from the diagonal line-length decay, connecting F9 to F6
- `Invariant`: value, units, sampling rate, method, fitted region and curve
  [DD-62]
- `detrended_fluctuation`, `hurst_exponent`, `higuchi_dimension`,
  `permutation_entropy`, `sample_entropy`, `spectral_entropy`
- 31 tests

**Validated**
- D2: Lorenz 2.012 against 2.05, Rossler 1.766 against 1.81 — the
  **correlation** dimension, not the Kaplan-Yorke value often quoted beside it
- Lorenz λ₁ 0.89 against 0.906, in per-second units that convert correctly
- DFA: 0.512, 1.003, 1.489 for white, pink and Brownian noise
- Higuchi: 2.001 for noise, 1.020 for a sine
- Permutation entropy 1.00 for noise, 0.51 for a sine; sample and spectral
  entropies order the same way

**Known limitations, recorded rather than hidden** [DD-63]
- On noiseless synthetic data the nearest neighbours sit at machine precision
  and the divergence curve measures floating-point error. Guarded by comparing
  the initial separation against the attractor extent
- A divergence curve too short to contain a linear region fits the transient
  and roughly doubles the estimate. Guarded by flagging fits that start in the
  first quarter
- λ₁ scatters about 15% across settings; D2 is within 3%

---

---

## [0.6.1.dev0] — unreleased

**Fixed**
- Two divergent implementations of the RQA layer existed, both passing their
  own test suites while exporting different metric sets: one with `RTE`, one
  with `RATIO`. The design document reported measured results for `RTE`, so
  only one of them was consistent with its own documentation. The verified
  version is now the baseline; every claim in the F6 report was re-derived
  from it and reproduced exactly
- `test_documented_metrics_all_exist`: a metric a document reports a number
  for must be one the code produces. The previous checks tied the shape of the
  documents to the code but not their claims [DD-45]

---

---

## [0.6.0.dev0] — unreleased

### Phase F6 — recurrence quantification

**Added**
- `LineHistogram`: the three line-length distributions, accumulated by
  streaming tiles with runs carried across boundaries [DD-56]
- `rqa()`: RR, DET, L, Lmax, DIV, ENTR, ENTR_norm, LAM, TT, Vmax, W, Wmax,
  ENTW, RTE
- `crqa()` and `diagonal_profile()`: lag and direction from a cross plot
- `denominator` convention, explicit and recorded [DD-58]; `ENTR_norm`
  alongside raw ENTR [DD-59]
- White lines exclude the Theiler band; runs touching it are discarded, runs
  reaching the record ends are kept [DD-57]
- `WindowedRecurrence.metrics(rqa=True)` and `RecurrenceMatrix.rqa()`
- Figures `plot_line_histogram` and `plot_diagonal_profile`
- 52 tests

**Validated**
- Streaming histograms identical to a dense reference across 48 combinations
  of size, Theiler window and tile size
- White noise: DET matches the analytic 1−(1−RR)² within 15%
- Lorenz: DET 0.9999, LAM 0.998, ENTR 4.37
- Ordering noise < sine < Lorenz on both DET and ENTR
- CRQA recovers a known lag of 40 samples exactly

**Answered, with the three questions that were waiting on this layer**
- DD-02: DET shows the interior *excess* the original hypothesis predicted,
  while the correlation-sum slope shows a deficit. Both are right; the
  correction had over-generalised across descriptors. Coupling is a constraint
  that lowers dimension and raises determinism at once
- DD-53: on DET the observable PAC route responds six times more strongly than
  the hybrid (d = 63.0 against 10.9), reversing the geometric ordering and
  confirming the recommendation for a better reason. Takens, the null,
  responds barely at all (d = 2.3)
- DD-60: on the same corpus and windows, the joint independence ratio still
  separates the two groups better than any single RQA metric (0.966 against
  0.882 for the best, RTE), and is the only one with more than one window
  surviving Bonferroni

---

---

## [0.5.3.dev0] — unreleased

### The comparability figure explains itself

**Fixed** [DD-55]
- Four verdicts encoded as four colours with no legend. `absent` and
  `violated` mean opposite things — a quantity that does not exist for these
  units against one that exists and disagrees — and the figure conveyed
  neither. It now carries a legend, annotates absent axes with why, and labels
  each withheld metric family with the requirement it lacks

---

### The joint independence ratio as a time-resolved coupling detector

**Recorded** [DD-54]
- The joint independence ratio -- joint recurrence rate over the product of
  the subsystem rates -- detects a transient coupling with onset and offset
  latency below the window step: true 19.8 s and 39.6 s, detected 19.8 s and
  39.8 s
- The subsystem rates are identical inside and outside the transient (0.100
  each), so the effect is invisible to any analysis of either signal alone.
  Only the coincidence changes: joint rate 0.0098 outside against 0.0168 inside
- Registered as provisional with three limitations: the baseline is 0.983
  rather than 1.0 and needs surrogate calibration, overlapping windows are not
  independent samples, and only one modality, SNR and record length were tested
- This is the geometric baseline the RQA metrics will be measured against when
  F6 lands

---

### Route comparison made honest, and a recommendation

**Fixed** [DD-53]
- `compare_routes` plotted `nn_mean`, which is expressed in the units of each
  space, so a route with `scaling="none"` sat twenty times higher than one
  with `rms_balanced` for reasons unrelated to its geometry. Scale-dependent
  descriptors are excluded by default and flagged when requested across mixed
  scalings
- Routes that failed were silently dropped from the figure; they now appear in
  the caption with their reason
- The fraction of nearest neighbours shared with the reference route — the
  most directly interpretable descriptor, and already computed — was in the
  table but not the figure. It is now in the default metric set

**Measured**
- Routes over the same recording barely agree: the hybrid space shares 20% of
  its neighbourhoods with the observable PAC space, Takens 3%
- Response to coupling, Cohen's d between alpha 0 and 0.95 over three seeds:
  hybrid -75.0, observable PAC -45.2, envelopes -12.1, Takens -11.8
- Recommendation recorded: build on `observable_pac` for interpretation,
  report `hybrid_pac_m3` as a sensitivity check, run `delay_takens` as the
  null. Provisional until the RQA layer allows the decisive comparison

---

### Corrected the sign of the DD-02 hypothesis

**Changed**
- The hypothesis in DD-02 predicted that coupling would produce an *interior
  maximum* in the lambda sweep. The measured curves show the opposite: the
  **uncoupled** signal has the higher interior effective dimension, because
  independent blocks form a cartesian product whose dimension is the sum of
  the parts, while coupling is a constraint that collapses the joint space.
  The decision now records the wrong prediction, the measurement that
  contradicted it, and the corrected statement
- `lambda_sweep` renames its `*_synergy` columns to `*_deficit`; the previous
  name asserted the wrong sign
- Measured, same seed and spectrum, alpha 0 to 0.95: interior slope falls
  2.020 -> 1.452, Spearman(alpha, slope) = -0.943, consistent across three
  seeds to within 4%. Recorded with its two limitations: the effect is
  insensitive below alpha 0.6, and is uncontrolled for noise and record length
- Three tests fix the result: that the endpoints are uninformative, that
  coupling lowers the interior dimension, and that the column is named for a
  deficit

---

### Six figure and generator fixes, all reported from a first local run

**Fixed**
- The `ppc` generator produced no phase locking at any alpha except exactly 1.
  It mixed two *unwrapped* phases convexly, which averages frequencies instead
  of locking phases: at alpha=0.9 the "fast" component oscillated at 11 Hz
  rather than 60. Locking is now n:m plus a bounded phase deviation, giving
  Spearman(alpha, PLV) = 1.00 across the range [DD-48]
- `nm_ratio` is now checked against `f_high / f_low`; an incoherent ratio
  raises a `ParameterWarning` naming the frequency the component will really
  have [DD-48]
- `compare_attractors` forced shared axes across spaces in different units,
  shrinking a PAC space to a dot beside a Lorenz attractor twenty times
  larger. `share_limits="auto"` now shares only between comparable spaces and
  states in the subtitle when it declines [DD-49]
- `plot_scale_report` left its right panel empty for an unscaled space,
  because `scale_frame()` skipped the shape statistics when no policy had been
  applied — precisely the case where the diagnostic matters most [DD-28]
- `plot_attractor` autoscaled to the full range, so an instantaneous-frequency
  coordinate with phase slips compressed 98% of the data into a smear. Axis
  limits are now robust, and only when the extremes actually distort the view
  [DD-50]
- `mode="pairs"` showed the arcsine U-shape of cos(phase) on the diagonal,
  which is identical for every signal; circle blocks now show the phase itself
  [DD-51]
- `plot_quality` drew an empty frame saying "no issues detected", which reads
  as a panel that failed to render. It now lists the checks and their verdicts
  [DD-52]

**Added**
- `docs/EXAMPLE_INDEX.md`: what each example demonstrates, what data it uses,
  and every figure and table it produces, with what each one represents. Two
  tests keep it in step with what the scripts actually write [DD-45]
- `docs/TESTS.md`: a per-test index in execution order, generated from the
  test files by `tools/generate_test_index.py` and checked for freshness by
  the suite itself [DD-45]
- `ParameterWarning` for valid parameter combinations unlikely to do what was
  intended
- 11 regression tests, one per fix

---

---

## [0.5.0.dev0] — unreleased

### Comparability across subjects

**Fixed**
- `StateSpace.subsample()` left `fs` untouched, so a decimated space reported
  a duration k times shorter than the signal it covered, and every quantity in
  seconds inherited the error [DD-47]. The rate now follows the decimation
- `subsample(max_points=...)` used `linspace`, leaving unequal gaps and so no
  well-defined sampling rate; it now uses a uniform stride
- The comparability check can consequently see records decimated by different
  factors, which is failure mode 3 of DD-42

**Changed**
- Dependency floor lowered from `pandas>=2.0` to `pandas>=1.5`. The original
  constraint was conservative rather than necessary: the library uses no
  pandas 2.0 API. Verified by running the full suite on Python 3.10.9 with
  numpy 1.26.4, scipy 1.10.0 and pandas 1.5.3 under Windows, and on Python
  3.12.3 with pandas 3.0.2 under Linux. A `minimum-versions` CI job now pins
  the floors so the claim is checked

**Added**
- A warning hierarchy: `RecurraWarning` with `CaveatWarning`,
  `InferenceWarning`, `GeometryWarning` and `ComparabilityWarning`, so the
  library can be quietened without silencing numpy and scipy [DD-46]
- `filterwarnings` in `pyproject.toml`, so the test suite runs clean
- `test_docs.py`: the three living documents are kept in step by tests, not by
  discipline [DD-45]. First run found three uncited decisions, one missing
  figure entry and 22 exported names documented nowhere
- A public API index in `docs/EXAMPLES.md`
- `ComparabilityContract` and `check_comparability`: the parameters that must
  be shared, verified rather than assumed [DD-42]
- `ComparabilityReport.metric_validity()`: which metric families the observed
  matching licenses, per family and per requirement [DD-43]
- `contract_from()` to derive a contract from a reference analysis
- `group_comparison()`: window-by-window two-group statistics with Cohen's d,
  AUC, p-values and an explicit multiplicity count [DD-44]
- `feature_matrix()` and `rank_metrics()`
- `BatchWindowedRecurrence.check_comparability()`, `.metrics_by_window()`,
  `.group_comparison()`; the batch verifies comparability by default and warns
  when `n_windows` is used across records of unequal length
- Figures: `plot_comparability`, `plot_group_comparison`, `plot_feature_matrix`
- 24 new tests (268 total)

**Validated**
- The three silent failure modes are detected: auto embedding (dims 5/5/6),
  `n_windows` on unequal records (windows of 10.6/7.9/12.8 s), and
  `subsample(max_points)` (effective rates 85/115/71 Hz)
- A fixed window grid makes window 0 the same stretch (0.75-6.75 s, N=3000)
  of records of 60, 45 and 72 s
- Twenty subjects, two groups, 264 joint structures: 10 of 15 windows separate
  after Bonferroni, mean AUC 0.972, mean Cohen's d 2.25
- Spearman between true coupling and the recurrence index: **+0.937**

---

---

## [0.4.0.dev0] — unreleased

### Windowed analysis (F10, brought forward)

**Added**
- `WindowSpec`: three equivalent forms -- size+step, size+overlap, n_windows+overlap
  -- resolved against each record's own length [DD-39]
- `windowed_recurrence`, `windowed_cross_recurrence`, `windowed_joint_recurrence`
- `scope="per_window"` or `"global"`, an explicit choice of which quantity
  carries information [DD-40]
- `WindowedRecurrence`: lazy matrices, tidy per-window metrics, series
  extraction, provenance [DD-41]
- `batch_windowed_recurrence` over a corpus, handling unequal record lengths
  and giving each record an independent random stream
- Figures: `plot_window_coverage`, `plot_window_series`, `plot_window_panel`,
  `compare_window_series`
- 51 new tests (244 total)

**Validated**
- `n_windows=k` gives exactly k windows spanning the record
- `per_window` pins the rate (std 0.0004) and moves epsilon; `global` pins
  epsilon and frees the rate (range 4.14-5.64%)
- Windowing works across every threshold mode, distance metric, state-space
  route and structure kind
- Eight subjects at coupling 0 to 1, six windows each: the windowed joint
  independence ratio ranks them perfectly, Spearman **+1.000**
- Transient and ramped coupling traced in time; flat at 1.0 for the control

---

---

## [0.3.0.dev0] — unreleased

### Phase F4 — thresholds

**Added**
- `Threshold` object carrying the achieved recurrence rate, not just the request
- Eight modes: `fixed`, `target_rr`, `percentile`, `fan`, `std_fraction`,
  `maxdist_fraction`, `per_block`, `adaptive_dim` [DD-35]
- Bisection refinement against independent samples
- Theiler-aware pair sampling, matching the region the rate is defined over [DD-32]
- `cross_threshold` for cross recurrence, with no Theiler exclusion
- `percentile` rejects values outside [0, 1], the bug the old README had

### Phase F5 — recurrence structures

**Added**
- `RecurrenceMatrix`: a lazy engine, not necessarily an array [DD-36]
- Storage strategies `memory`, `sparse`, `none`, `auto`
- Tile streaming, exact and tile-size independent
- BLAS squared-norm distance kernels [DD-33]
- `MemoryPlan`: refuses over budget with the numbers and the options [DD-34]
- `recurrence_plot`, `cross_recurrence_plot`, `joint_recurrence_plot`
- Joint plots use independent per-subsystem thresholds and allow different
  dimensions [DD-20]; `independence_ratio()` exposed
- Corrected Theiler semantics: `theiler=0` excludes nothing [DD-19]
- Metrics `recurrence_rate()` and `density_profile()`, both streamed
- Figures: `plot_recurrence`, `plot_density_profile`,
  `plot_threshold_diagnostics`, `compare_recurrence`, `compare_thresholds`
- `pooling="auto"` avoids the saturation of maximum pooling [DD-38]
- `RunReport`: plain-text account of what a run did and produced [DD-37]
- 71 new tests (193 total)

**Validated**
- Tiled streaming reproduces the dense matrix bit for bit at tile sizes
  64, 128, 512, 4096; rate matches to 1e-12
- Worst deviation between requested and achieved recurrence rate: 0.0036
- A pure sine gives dense diagonals exactly at multiples of its period and
  empty ones between
- Joint recurrence independence ratio: 1.604 (PAC alpha=0.9), 1.008
  (alpha=0.3), 0.998 (uncoupled)
- Theiler bands excluded exactly, no diagonal more or less

**Changed**
- The three design documents translated to English [DD-30]

---

---

## [0.2.1.dev0] — unreleased

### Language policy and figure refactor

**Changed (breaking)**
- Whole repository in English: code, docstrings, figure titles and axes,
  exported file names and DataFrame columns [DD-30]
- Descriptive `snake_case` CSV names without numeric prefixes
- Figures renamed to `fig_<what>_<about_what>.png`; comparison prefixed `fig_compare_`
- `viz.attractor.plot_grid` removed, replaced by `viz.compare.compare_attractors`
- `plot_embedding_diagnostics` moved to `viz.diagnostics`

**Added**
- `viz.style`: palette, sizes, `save_figure`; drawing and saving separated [DD-31]
- New single figures: `plot_scale_report`, `plot_lambda_sweep`, `plot_quality`,
  `plot_phase_amplitude`, `plot_signal`, `plot_envelope_pair`
- `viz.compare` module, `share_limits` on by default
- `SINGLE_FIGURES` / `COMPARISON_FIGURES` registries, `list_figures()`, `recurra figures`
- Language guards in the test suite
- 16 new tests

---

---

## [0.2.0.dev0] — unreleased

### Phase F3 — state space

**Added**
- `StateSpace` and `CoordGroup`: weights folded into the coordinates [DD-21]
- 16 constructors covering the three routes: observable, delay, hybrid [DD-25]
- Declarative `build()` and `from_bands()` from a raw signal
- Estimation of tau (AMI / FFT-ACF / first zero) and m (normalised FNN / Cao) [DD-22, DD-23]
- `estimate_embedding_multi`: aggregates across records without concatenating [DD-24]
- `compare_routes()`, `lambda_sweep()`, `geometry_descriptors()`, `neighbour_agreement()` [DD-26]
- Shape diagnostics: per-block `tail_ratio` and skewness, with a warning [DD-28]
- Explicit, recorded envelope smoothing [DD-29]
- Visualisation: `2d`, `3d`, `pairs`, `time`, `torus` modes [DD-27]
- 43 new tests

**Validated**
- DD-21 identity to relative tolerance 1e-10
- Lorenz-x: AMI + normalised FNN recovers **m = 3**, the true dimension
- `tail_ratio` of the unit circle = 1.411 (theory sqrt(2) = 1.4142)
- Lorenz attractor reconstructed by delays matches the observable one
- Toroidal view discriminates uncoupled / distributed / preferred phase

---

---

## [0.1.0.dev0] — unreleased

### Phases F0, F1, F2 and the generator

**Added**
- Scaffolding: `pyproject.toml`, `src/` layout, CLI
- `Capability` system with plan-time validation [DD-03]
- Immutable `Recording` with copy-on-write and shared buffers [DD-07]
- `ingest()`: one door for 11 input shapes [DD-08]
- Readers: csv, npy, npz, hdf5, edf
- `QualityReport`: validation reports, it does not silence [DD-06]
- `Step` provenance with explicit caveats [DD-04]
- CSV export with provenance and environment sidecars [DD-10]
- `bandpass`/`filterbank` with minimum-cycle order [DD-11]
- `analytic`: Hilbert with an edge policy [DD-12]
- `Scaler`/`ScaleReport`: heterogeneous block scaling [DD-02]
- `generate_cfc`: PAC/PPC/AAC/PPA/none, non-stationarity, artefacts,
  harmonic contamination [DD-13]
- Reference chaotic systems with strict integration tolerances
- Canonical indices: MVL, MI (Tort), PLV, AAC, surrogates
- 63 tests

**Validated**
- RMS pairwise distance of the unit circle = sqrt(2), analytic and empirical
- `rms_balanced` gives a 0.5/0.5 split for sigma_A between 0.001 and 1000
- Spearman(alpha, MVL) = 1.00 and Spearman(alpha, MI) = 1.00
- Independence of parallel random streams
