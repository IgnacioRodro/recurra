"""Thresholds, recurrence plots and line histograms on a PyTorch device.

Design note (DD-125) -- the same answer as the reference, by construction.

The torch engine runs the band algorithm of DD-124 on a batch of windows of
equal length at once: a band of every window of the batch is decided,
differenced and counted in one set of array operations, the lines found
through the symmetry of the plot and the float32 decisions fused on CUDA
(DD-127). Three rules make its
answer the reference's answer rather than an approximation of it:

* **Thresholds.** The pairs are the ones ``sample_pair_indices`` draws, with
  the same generator, so the sample is the same. The device computes their
  distances, coordinate by coordinate, in double precision, sorts them and
  finds the two order statistics and the neighbours of epsilon; the last
  arithmetic -- numpy's linear interpolation, the move off a sampled distance
  of DD-122 and the achieved rate -- is done on the CPU with numpy's own
  operations on those few numbers. Epsilon is the reference's epsilon, bit for
  bit, whenever the distances are.
* **Decisions.** Distances are computed coordinate by coordinate, never as a
  matrix product, so neither cuBLAS's choice of algorithm nor TF32 can enter
  and the value of a cell does not depend on the shape of the block it was
  computed in. In double precision a cell can disagree with the reference
  (which expands the norm, DD-33) only if its distance is within rounding of
  epsilon; DD-122 keeps every sampled pair at least 1e-9 away, and the cells
  within ``NEAR_RTOL`` are counted and reported.
* **Counting.** Line lengths are found with differences and counted with
  integer ``bincount``: no floating-point reduction, no atomic float addition,
  so the counts cannot depend on scheduling, batch size, band height or
  device.

``precision="single"`` decides in float32 and reports how many cells were
within float32 rounding of epsilon; ``"mixed"`` decides in float32 and
recomputes those cells in float64, which restores the double-precision
decision at a fraction of its cost on cards whose float64 is slow.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np

from ..exceptions import MemoryBudgetError, ParameterError

PRECISIONS = ("double", "single", "mixed")
METRICS = ("euclidean", "chebyshev", "manhattan")

#: Cells within this relative distance of epsilon (in the compared units) are
#: counted: there, another formula for the distance could decide otherwise.
NEAR_RTOL = 1e-12

#: In single precision, cells within this relative distance of epsilon are
#: counted, and with ``precision="mixed"`` recomputed in double. Float32
#: rounding of a squared distance between centred coordinates is a few parts
#: in 10^6 of epsilon squared at the rates used in practice; this is 25 times
#: that. It is the floor: a window whose coordinates reach far from its centre
#: compared with epsilon gets a wider band (``_single_rtol``), so that no cell
#: outside the band can be decided differently in float32 and float64.
SINGLE_RTOL = 1e-4

#: Bytes per cell of a band, all temporaries included, used to fit batches in
#: the declared device memory. Measured on an RTX 3090 with an 8 GB budget
#: and the earlier 48 and 36 bytes: the peak was about 5.3 GB in double and
#: 3.5 GB in mixed, that is about 32 and 16 bytes per cell. Single keeps the
#: same float32 temporaries as mixed. The values keep a margin over those.
BYTES_PER_CELL = {"double": 36, "single": 24, "mixed": 24}


#: Set by ``tools/benchmark_engine.py --profile``: time each stage of the
#: engine, waiting for the device at every boundary (which costs a little
#: speed), and record the seconds in the provenance. Not part of the API.
PROFILE = False


class _Stages:
    """Seconds per stage when ``PROFILE`` is on; nothing at all otherwise."""

    def __init__(self, dev):
        self.on = PROFILE
        self.dev = dev
        self.seconds: dict[str, float] = {}
        self._last = 0.0
        if self.on:
            self._sync()
            self._last = time.perf_counter()

    def _sync(self):
        if self.dev.type == "cuda":
            _torch().cuda.synchronize(self.dev)

    def mark(self, name: str) -> None:
        if not self.on:
            return
        self._sync()
        now = time.perf_counter()
        self.seconds[name] = self.seconds.get(name, 0.0) + now - self._last
        self._last = now


def _torch():
    import torch

    return torch


def prepare_torch():
    """Switch off what could make the device disagree with itself [DD-125].

    TF32 only affects matrix products and convolutions, which this engine does
    not use, but it is switched off anyway and recorded, so that no later
    change can bring it in unnoticed.
    """
    torch = _torch()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


@dataclass
class BatchPlan:
    """How a batch of windows is cut to fit the device."""

    batch_size: int
    band_rows: int
    cells_budget: int


#: Extra bytes per cell for each subsystem of a joint plot beyond the first:
#: its boolean band, kept while the next subsystem is decided [DD-128].
PART_BYTES = 4


def plan_batches(n_windows: int, n_points: int, *, precision: str,
                 device_memory_gb: float, batch_size: int | None = None,
                 n_cols: int | None = None, parts: int = 1) -> BatchPlan:
    """Windows per batch and rows per band, from the declared memory (P7).

    ``n_cols`` is the width of a band when it differs from ``n_points`` (a
    cross plot); ``parts`` the subsystems of a joint plot, whose bands are
    alive together.
    """
    per_cell = BYTES_PER_CELL[precision] + PART_BYTES * (int(parts) - 1)
    budget = int(device_memory_gb * 1e9 / per_cell)
    m = n_points if n_cols is None else int(n_cols)
    row_cells = m                             # one row of one window
    if row_cells > budget:
        raise MemoryBudgetError(
            f"one row of a {n_points}-point window needs about "
            f"{row_cells * per_cell / 1e9:.2f} GB on the device; "
            f"the budget is {device_memory_gb} GB [DD-34, DD-125]")
    whole = n_points * m
    if batch_size is None:
        batch_size = max(1, min(n_windows, budget // whole)) if whole <= budget else 1
    batch_size = max(1, min(int(batch_size), n_windows))
    rows = max(1, min(n_points, budget // (batch_size * m)))
    return BatchPlan(batch_size=batch_size, band_rows=rows, cells_budget=budget)


# ---------------------------------------------------------------- thresholds
def sampled_values(X, i, j, *, metric: str, Y=None):
    """What the threshold compares, for pairs ``(i, j)`` of every window.

    ``X`` is (B, N, d); with ``Y`` (B, M, d) the pairs are ``(X[i], Y[j])``, as
    for a cross threshold [DD-129]. Coordinate by coordinate, in order, with the same
    elementwise operations as ``pairwise_rows``. For the euclidean metric the
    *squared* distances are returned: the square root is taken on the CPU, by
    numpy, on the few values that decide epsilon, because a device's square
    root need not be correctly rounded (PyTorch's on the CPU is not), and the
    order of the values is the same either way.
    """
    torch = _torch()
    A = X[:, i, :]
    C = (X if Y is None else Y)[:, j, :]
    acc = None
    for k in range(X.shape[2]):
        diff = A[:, :, k] - C[:, :, k]
        term = diff * diff if metric == "euclidean" else torch.abs(diff)
        if acc is None:
            acc = term
        elif metric == "chebyshev":
            acc = torch.maximum(acc, term)
        else:
            acc = acc + term
    return acc


def _to_distance(values: np.ndarray, metric: str) -> np.ndarray:
    v = np.asarray(values, dtype=float)
    return np.sqrt(v) if metric == "euclidean" else v


def _exact_counts(S, eps: np.ndarray, metric: str) -> np.ndarray:
    """How many sampled distances are ``<= eps``, per window, exactly.

    ``S`` holds the sorted compared values (squared distances for euclidean).
    The device narrows the boundary to the values within 1e-12 of epsilon in
    the compared units; those few are converted by numpy and compared there.
    """
    torch = _torch()
    B, k = S.shape
    e = np.asarray(eps, dtype=float)
    e_op = e * e if metric == "euclidean" else e
    lo_v = torch.as_tensor(e_op * (1 - 1e-12), dtype=S.dtype, device=S.device).reshape(B, 1)
    hi_v = torch.as_tensor(e_op * (1 + 1e-12), dtype=S.dtype, device=S.device).reshape(B, 1)
    lo = torch.searchsorted(S, lo_v, right=False).reshape(B).cpu().numpy()
    hi = torch.searchsorted(S, hi_v, right=True).reshape(B).cpu().numpy()
    out = lo.astype(np.int64)
    for w in np.flatnonzero(hi > lo):
        seg = S[w, int(lo[w]):int(hi[w])].cpu().numpy()
        out[w] += int(np.count_nonzero(_to_distance(seg, metric) <= e[w]))
    return out


def _at(S, pos: np.ndarray, metric: str) -> np.ndarray:
    """Sorted distances at positions ``pos`` (one per window), via numpy."""
    torch = _torch()
    B, k = S.shape
    idx = torch.as_tensor(np.clip(pos, 0, k - 1), dtype=torch.int64,
                          device=S.device).reshape(B, 1)
    return _to_distance(torch.gather(S, 1, idx).reshape(B).cpu().numpy(), metric)


def quantile_thresholds(V, q: float, *, metric: str = "euclidean"):
    """Epsilon per window from sampled values ``V`` (B, k), as numpy would.

    The device sorts; numpy does the arithmetic on the few values that decide
    epsilon -- the two order statistics of its linear quantile, the
    neighbours of epsilon for the move of DD-122 and the count for the
    achieved rate -- so the result is numpy's to the last bit.
    """
    from ..threshold.estimate import TIE_RTOL, _gap_midpoint

    torch = _torch()
    B, k = V.shape
    S, _ = torch.sort(V, dim=1)
    # numpy's 'linear' quantile: virtual index (n - 1) q, floor, lerp
    virtual = (k - 1) * np.asarray(q, dtype=float)
    if virtual >= k - 1:
        prev = nxt = k - 1
    else:
        prev = int(np.floor(virtual))
        nxt = prev + 1
    gamma = np.asarray(virtual - prev, dtype=float)
    a = _at(S, np.full(B, prev), metric)
    b = _at(S, np.full(B, nxt), metric)
    diff = b - a
    eps0 = a + diff * gamma
    if gamma >= 0.5:
        eps0 = b - diff * (1 - gamma)
    eps0 = np.asarray(eps0, dtype=float)

    pos = _exact_counts(S, eps0, metric)                 # sorted[:pos] <= eps0
    lower = _at(S, pos - 1, metric)
    upper = _at(S, pos, metric)
    eps = eps0.copy()
    moved = np.zeros(B, dtype=bool)
    for w in range(B):
        e = float(eps0[w])
        if not math.isfinite(e):
            continue
        kk = int(pos[w])
        tol = TIE_RTOL * abs(e)
        near_below = kk > 0 and e - float(lower[w]) <= tol
        near_above = kk < k and float(upper[w]) - e <= tol
        if not (near_below or near_above):
            continue
        moved[w] = True
        if kk == 0:
            eps[w] = 0.5 * e
        else:
            eps[w] = _gap_midpoint(float(lower[w]), float(upper[w]) if kk < k else None)
    counts = np.where(moved, _exact_counts(S, eps, metric) if moved.any() else pos, pos)
    achieved = counts / k
    return eps, achieved, moved


def fixed_rates(V, eps: float, *, metric: str = "euclidean") -> np.ndarray:
    """Achieved rate of a fixed epsilon on each window's sampled values."""
    torch = _torch()
    S, _ = torch.sort(V, dim=1)
    B, k = S.shape
    return _exact_counts(S, np.full(B, float(eps)), metric) / k


def _single_rtol(Xw: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """Per window, a relative band around epsilon that contains every cell
    whose float32 decision could differ from its float64 one.

    Rounding the coordinates to float32 moves each by at most ``u |x|``
    (``u = 2**-24``), so a difference moves by at most ``u (|x| + |y| + d)``
    and a distance near epsilon, summed over ``dim`` coordinates, by about
    ``2 u dim (2 R + eps)``, with ``R`` the largest centred coordinate. The
    band is eight times that, relative to epsilon, and never narrower than
    ``SINGLE_RTOL``.
    """
    u = 2.0 ** -24
    dim = Xw.shape[2]
    R = np.max(np.abs(Xw.reshape(Xw.shape[0], -1)), axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(eps > 0, R / eps, np.inf)
    return np.maximum(SINGLE_RTOL, 16.0 * u * dim * (2.0 * ratio + 1.0))


# ----------------------------------------------------------------- decisions
def _decide(A, C, eps_op, *, metric: str, i0: int, theiler: int, banded: bool):
    """Recurrent cells of one band: rows ``A`` (B, h, d) against ``C`` (B, m, d).

    ``eps_op`` is epsilon in the compared units, shape (B, 1, 1). Returns the
    boolean band and the raw compared values (for the near-epsilon counts).
    """
    torch = _torch()
    acc = None
    for k in range(A.shape[2]):
        diff = A[:, :, None, k] - C[:, None, :, k]
        if metric == "euclidean":
            term = diff * diff
        else:
            term = torch.abs(diff)
        if acc is None:
            acc = term
        elif metric == "chebyshev":
            acc = torch.maximum(acc, term)
        else:
            acc = acc + term
    R = acc <= eps_op
    if banded:
        h, m = R.shape[1], R.shape[2]
        rows = torch.arange(i0, i0 + h, device=R.device).reshape(h, 1)
        cols = torch.arange(m, device=R.device).reshape(1, m)
        R &= (rows - cols).abs() >= theiler
    return R, acc


# ------------------------------------------------------- fused decisions
#: Tests set this to try the fused decisions on the CPU, where torch.compile
#: generates C++ instead of GPU kernels; normal runs fuse only on CUDA.
_FUSE_ON_CPU = False
_DECIDERS: dict = {}
_FUSE_WARNED: set = set()


def _fused_kernel(metric: str, dim: int):
    """The float32 pass as one function for torch.compile: distance, decision
    and the cells near epsilon, without the intermediate arrays [DD-127]."""
    torch = _torch()

    def decide(A, C, eps, rtol, i0: int, theiler: int):
        acc = None
        for k in range(dim):
            diff = A[:, :, None, k] - C[:, None, :, k]
            term = diff * diff if metric == "euclidean" else torch.abs(diff)
            if acc is None:
                acc = term
            elif metric == "chebyshev":
                acc = torch.maximum(acc, term)
            else:
                acc = acc + term
        R = acc <= eps
        amb = (acc - eps).abs() <= rtol * eps
        if theiler > 0:
            h, m = A.shape[1], C.shape[1]
            rows = torch.arange(h, device=A.device).reshape(h, 1) + i0
            cols = torch.arange(m, device=A.device).reshape(1, m)
            keep = (rows - cols).abs() >= theiler
            R = R & keep
            amb = amb & keep
        return R, amb

    return decide


class _FusedDecider:
    """The float32 decisions of one metric and dimension, compiled once.

    If compiling or running the compiled function fails (no Triton for this
    card or platform, an old driver), it says so once and decides as before,
    with the same numbers: fusing changes the speed, never a decision outside
    the band of cells that are recomputed in float64 anyway.
    """

    def __init__(self, metric: str, dim: int):
        self.metric = metric
        self.plain = _fused_kernel(metric, dim)
        self.ok = True
        self.reason = ""
        try:
            self.compiled = _torch().compile(self.plain, dynamic=True, fullgraph=True)
        except Exception as exc:                      # pragma: no cover - platform
            self._fail(exc)

    def _fail(self, exc) -> None:
        import warnings

        from ..exceptions import CaveatWarning

        self.ok = False
        self.reason = f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"
        if self.reason not in _FUSE_WARNED:
            _FUSE_WARNED.add(self.reason)
            warnings.warn(
                "torch engine: the fused float32 decisions could not be compiled "
                f"({self.reason}); deciding without fusion, which is slower and gives "
                "the same numbers. Set recurra.set_config(gpu_compile=False) to skip "
                "the attempt [DD-127].", CaveatWarning, stacklevel=4)

    def decide(self, A, C, eps, rtol, *, i0: int, theiler: int):
        if self.ok:
            try:
                return self.compiled(A, C, eps, rtol, i0, theiler)
            except Exception as exc:                  # pragma: no cover - platform
                self._fail(exc)
        return self.plain(A, C, eps, rtol, i0, theiler)


def _fused_decider(metric: str, dim: int, dev):
    """The compiled float32 decider for this job, or None to decide unfused."""
    from ..config import get_config

    if not getattr(get_config(), "gpu_compile", True):
        return None
    if dev.type != "cuda" and not _FUSE_ON_CPU:
        return None
    key = (metric, dim)
    if key not in _DECIDERS:
        _DECIDERS[key] = _FusedDecider(metric, dim)
    return _DECIDERS[key]


# ---------------------------------------------------------------- run lengths
def _runs_by_row(X):
    """Every run of True along the rows of a 2-D boolean tensor.

    Each row is padded with False at both ends, so its changes alternate
    start, end, start, end; one search for the changes finds both.
    """
    torch = _torch()
    n_lines, h = X.shape
    P = torch.zeros((n_lines, h + 2), dtype=torch.int8, device=X.device)
    P[:, 1:-1] = X
    changes = torch.nonzero(torch.diff(P, dim=1).reshape(-1)).reshape(-1)
    s = changes[0::2]
    e = changes[1::2]
    row = torch.div(s, h + 1, rounding_mode="floor")
    return row, s - row * (h + 1), e - row * (h + 1)


def _count(counts, lengths, batch_of, size1: int) -> None:
    torch = _torch()
    if lengths.numel():
        idx = lengths + batch_of * size1
        counts += torch.bincount(idx, minlength=counts.numel())[:counts.numel()]


def _carry_runs(X, keys, line_batch, open_len, counts, size1: int) -> None:
    """Join the runs of a band to those the previous band left open [DD-56]."""
    torch = _torch()
    n_lines, h = X.shape
    row, start, end = _runs_by_row(X)
    length = end - start
    carried = open_len[keys]
    top = start == 0
    length[top] += carried[row[top]]
    continued = torch.zeros(n_lines, dtype=torch.bool, device=X.device)
    continued[row[top]] = True
    bottom = end == h
    done = ~bottom
    _count(counts, length[done], line_batch[row[done]], size1)
    closed = (carried > 0) & ~continued
    _count(counts, carried[closed], line_batch[closed], size1)
    still = torch.zeros(n_lines, dtype=torch.int64, device=X.device)
    still[row[bottom]] = length[bottom]
    open_len[keys] = still


def _shear_upper(R, j0: int):
    """The diagonals of a band that start in its first row at column ``j0`` or
    to its right, as columns: (B, h, m) -> (B, h, m - j0).

    Column ``c`` holds the cells ``(r, j0 + r + c)`` for ``r = 0 .. h-1``, and
    False past the right edge of the plot; it is a strided view of one padded
    copy of the right part of the band.
    """
    torch = _torch()
    B, h, m = R.shape
    w = m - j0
    L = w + h - 1
    P = torch.zeros((B, h, L), dtype=R.dtype, device=R.device)
    P[:, :, :w] = R[:, :, j0:]
    return torch.as_strided(P, size=(B, h, w), stride=(h * L, L + 1, 1))


#: States of a cell in the row search: recurrent, not recurrent, inside the
#: Theiler band, and the padding past either end of a row.
_WHITE, _BLACK, _BAND, _EDGE = 0, 1, 2, 3


def _row_runs(R, i0: int, theiler: int):
    """The vertical and the white vertical lines of a band, in one search.

    Each cell of each row gets one of three states -- recurrent, not
    recurrent, in the Theiler band -- and each row is padded with a fourth
    state at both ends, so every row starts and ends with a change. One
    search for the changes then gives every run of every state: consecutive
    changes in the same row bound one run, whose state is that of its first
    cell. Runs of recurrent cells are the vertical lines (column ``j`` is row
    ``j``, DD-127); runs of non-recurrent cells are white vertical lines unless
    the cell before or after them lies in the Theiler band [DD-57].

    Returns ``(lengths, window)`` for the vertical lines and for the white
    ones.
    """
    torch = _torch()
    B, h, m = R.shape
    width = m + 2
    P = torch.full((B, h, width), _EDGE, dtype=torch.int8, device=R.device)
    P[:, :, 1:-1] = R
    if theiler > 0:
        rows = torch.arange(i0, i0 + h, device=R.device).reshape(h, 1)
        cols = torch.arange(m, device=R.device).reshape(1, m)
        P[:, :, 1:-1] += (_BAND * ((rows - cols).abs() < theiler)).to(torch.int8)
    flat = P.reshape(B * h, width)
    changes = torch.nonzero(torch.diff(flat, dim=1).reshape(-1)).reshape(-1)
    line = torch.div(changes, width - 1, rounding_mode="floor")
    pos = changes - line * (width - 1)
    run = line[:-1] == line[1:]                    # not the step between two rows
    line, start, end = line[:-1][run], pos[:-1][run], pos[1:][run]
    cells = P.reshape(-1)
    base = line * width
    state = cells[base + start + 1]
    window = torch.div(line, h, rounding_mode="floor")
    black = state == _BLACK
    white = state == _WHITE
    if theiler > 0:
        white &= (cells[base + start] != _BAND) & (cells[base + end + 1] != _BAND)
    length = end - start
    return (length[black], window[black]), (length[white], window[white])


# ------------------------------------------------------------ one band
def _on_device(Xw, dev, precision: str):
    """A trajectory batch on the device: float64, and the precision decided in."""
    torch = _torch()
    X64 = torch.as_tensor(np.ascontiguousarray(Xw), dtype=torch.float64, device=dev)
    return X64, (X64 if precision == "double" else X64.to(torch.float32))


def _eps_on_device(eps, metric: str, dev, precision: str):
    """Epsilon per window in the compared units (squared for euclidean)."""
    torch = _torch()
    e = np.asarray(eps, dtype=float)
    e_op = e * e if metric == "euclidean" else e
    eps64 = torch.as_tensor(e_op, dtype=torch.float64, device=dev).reshape(-1, 1, 1)
    return eps64, (eps64 if precision == "double" else eps64.to(torch.float32))


def _decide_band(rows64, rowsc, cols64, colsc, eps64, eps_c, rtol32, *, i0: int,
                 i1: int, metric: str, precision: str, fused, theiler: int):
    """The recurrent cells of rows ``i0:i1`` of ``rows`` against every point of
    ``cols``: the single place the device decides a cell.

    Used for a recurrence plot (rows and columns the same trajectory), for each
    subsystem of a joint plot, and for both passes of a cross plot (``x``
    against ``y``, then ``y`` against ``x``). In single and mixed precision
    the cells within the band of :func:`_single_rtol` around epsilon are
    found; mixed recomputes them in float64 from the same coordinates, by the
    same operations, so the band holds the double decisions [DD-125].

    Returns the boolean band (B, h, m), the cells near epsilon and the cells
    recomputed.
    """
    torch = _torch()
    B = rows64.shape[0]
    h, m = i1 - i0, cols64.shape[1]
    banded = theiler > 0
    if fused is not None:
        R, amb = fused.decide(rowsc[:, i0:i1, :], colsc, eps_c, rtol32, i0=i0,
                              theiler=theiler)
        acc = None
    else:
        R, acc = _decide(rowsc[:, i0:i1, :], colsc, eps_c, metric=metric, i0=i0,
                         theiler=theiler, banded=banded)
    if precision == "double":
        return R, int(((acc - eps64).abs() <= NEAR_RTOL * eps64).sum()), 0
    if acc is not None:
        amb = (acc - eps_c).abs() <= rtol32 * eps_c
        del acc
        if banded:
            rows = torch.arange(i0, i1, device=R.device).reshape(h, 1)
            cols = torch.arange(m, device=R.device).reshape(1, m)
            amb &= (rows - cols).abs() >= theiler
    n_amb = int(amb.sum())
    rechecked = 0
    if precision == "mixed" and n_amb:
        b_i, r_i, c_i = torch.nonzero(amb, as_tuple=True)
        A64 = rows64[b_i, i0 + r_i, :]
        C64 = cols64[b_i, c_i, :]
        acc64 = None
        for k in range(rows64.shape[2]):
            diff = A64[:, k] - C64[:, k]
            term = diff * diff if metric == "euclidean" else diff.abs()
            if acc64 is None:
                acc64 = term
            elif metric == "chebyshev":
                acc64 = torch.maximum(acc64, term)
            else:
                acc64 = acc64 + term
        R[b_i, r_i, c_i] = acc64 <= eps64.reshape(B)[b_i]
        rechecked = n_amb
    del amb
    return R, n_amb, rechecked


def _check(metric: str, precision: str) -> None:
    if metric not in METRICS:
        raise ParameterError(
            f"the torch engine supports the metrics {METRICS}; {metric!r} needs "
            "engine='numpy'")
    if precision not in PRECISIONS:
        raise ParameterError(f"precision must be one of {PRECISIONS}, got {precision!r}")


def _upper_diagonals(R, j0: int, n_keys: int, window_ids, open_len, counts, size1: int,
                     kmin: int, profile=None) -> None:
    """Search the diagonals ``k = kmin, kmin + 1, ...`` of a band whose first row
    is row ``j0 - kmin`` of its plot, carrying runs to the next band [DD-56].

    ``profile``, when given, accumulates the recurrent cells of each diagonal
    (the diagonal profile of DD-129); each diagonal occurs once per band, so
    the indexed addition never meets a key twice.
    """
    torch = _torch()
    B, h, m = R.shape
    if j0 >= m:
        return
    w = m - j0
    ST = _shear_upper(R, j0).transpose(1, 2).reshape(B * w, h)
    b_of = window_ids.repeat_interleave(w)
    keys = b_of * n_keys + (kmin + torch.arange(w, dtype=torch.int64,
                                                device=R.device)).repeat(B)
    _carry_runs(ST, keys, b_of, open_len, counts, size1)
    if profile is not None:
        profile[keys] = profile[keys] + ST.sum(dim=1)


def _flush(open_len, n_keys: int, counts, size1: int) -> None:
    """Runs still open at the end of the plot are kept [DD-57]."""
    torch = _torch()
    done = open_len > 0
    window = torch.div(torch.arange(open_len.numel(), device=open_len.device), n_keys,
                       rounding_mode="floor")
    _count(counts, open_len[done], window[done], size1)


# ------------------------------------------------- symmetric plots: RP, JRP
def symmetric_histograms(parts, eps, *, theiler: int, metric: str, precision: str,
                         device: str, band_rows: int, stages: _Stages | None = None):
    """Line histograms of one batch of recurrence or joint recurrence plots.

    ``parts`` is a list of (B, N, d_k) float64 arrays, one per subsystem (one
    for a recurrence plot), each already centred as the reference centres it;
    ``eps`` the matching list of B thresholds. Returns the counts as numpy
    arrays and the diagnostics.

    Design note (DD-127) -- the lines are found using the symmetry of the plot.

    Cell ``(i, j)`` and cell ``(j, i)`` are decided from the same numbers by
    the same operations (a difference changes sign exactly, its square or
    absolute value does not, and the coordinates are added in the same order),
    so every plot here is symmetric to the last bit, and so is the Theiler
    band. Two consequences remove most of the copying the line search did:

    * column ``j`` is row ``j``, so the vertical lines and the white vertical
      lines are the runs along the *rows*, each of which lies whole inside one
      band: no transposed copy and nothing carried from band to band;
    * the diagonal at offset ``+k`` is the one at ``-k``, so only the upper
      half is searched and its counts are doubled; the main diagonal, when the
      Theiler window is 0, is searched once.

    Design note (DD-128) -- a joint plot is decided part by part.

    Each subsystem is decided with its own epsilon, in its own dimension,
    with its own fused kernel and its own band of cells near epsilon, and its
    recurrent cells are counted (its own rate); the joint band is the AND.
    Every part is symmetric, so the AND is, and the line search above holds
    unchanged. In mixed precision each part's band reproduces that part's
    double decisions, so the AND reproduces the joint plot's.
    """
    torch = prepare_torch()
    _check(metric, precision)
    dev = torch.device(device)
    stages = stages or _Stages(dev)
    K = len(parts)
    B, n, _ = parts[0].shape
    size1 = n + 1
    sides, fuseds = [], []
    for Xw, e in zip(parts, eps, strict=True):
        X64, Xc = _on_device(Xw, dev, precision)
        eps64, eps_c = _eps_on_device(e, metric, dev, precision)
        rtol = torch.as_tensor(_single_rtol(np.asarray(Xw, dtype=float),
                                            np.asarray(e, dtype=float)),
                               dtype=torch.float32, device=dev).reshape(B, 1, 1)
        fused = _fused_decider(metric, Xw.shape[2], dev) if precision != "double" else None
        sides.append((X64, Xc, eps64, eps_c, rtol, fused))
        fuseds.append(fused)
    stages.mark("centre_and_copy_to_device")

    diag_upper = torch.zeros(B * size1, dtype=torch.int64, device=dev)
    diag_main = torch.zeros(B * size1, dtype=torch.int64, device=dev)
    vert = torch.zeros(B * size1, dtype=torch.int64, device=dev)
    white = torch.zeros(B * size1, dtype=torch.int64, device=dev)
    diag_open = torch.zeros(B * n, dtype=torch.int64, device=dev)
    main_open = torch.zeros(B, dtype=torch.int64, device=dev)
    window_ids = torch.arange(B, dtype=torch.int64, device=dev)
    recurrent = torch.zeros(B, dtype=torch.int64, device=dev)
    part_recurrent = torch.zeros((K, B), dtype=torch.int64, device=dev)
    kmin = max(1, theiler)                # first diagonal of the upper half
    near = [0] * K
    rechecked = [0] * K

    for i0 in range(0, n, band_rows):
        i1 = min(i0 + band_rows, n)
        R = None
        for p, (X64, Xc, eps64, eps_c, rtol, fused) in enumerate(sides):
            Rp, nr, rc = _decide_band(X64, Xc, X64, Xc, eps64, eps_c, rtol, i0=i0,
                                      i1=i1, metric=metric, precision=precision,
                                      fused=fused, theiler=theiler)
            near[p] += nr
            rechecked[p] += rc
            if K > 1:
                part_recurrent[p] += Rp.reshape(B, -1).sum(dim=1)
            if R is None:
                R = Rp
            else:
                R &= Rp
                del Rp
        stages.mark("decide")
        recurrent += R.reshape(B, -1).sum(dim=1)

        # vertical and white vertical lines: column j is row j, so they are
        # the runs along the rows, all found in one search
        (v_len, v_of), (w_len, w_of) = _row_runs(R, i0, theiler)
        _count(vert, v_len, v_of, size1)
        _count(white, w_len, w_of, size1)
        stages.mark("vertical_and_white")

        # diagonals k >= kmin from the upper half, carried between bands; the
        # main diagonal on its own when the Theiler window is 0
        _upper_diagonals(R, i0 + kmin, n, window_ids, diag_open, diag_upper, size1,
                         kmin)
        if theiler == 0:
            M = torch.diagonal(R, offset=i0, dim1=1, dim2=2).contiguous()
            _carry_runs(M, window_ids, window_ids, main_open, diag_main, size1)
        stages.mark("diagonal")
        del R

    _flush(diag_open, n, diag_upper, size1)
    _flush(main_open, 1, diag_main, size1)
    diag = 2 * diag_upper + diag_main

    out = {
        "diagonal": diag.reshape(B, size1).cpu().numpy(),
        "vertical": vert.reshape(B, size1).cpu().numpy(),
        "white_vertical": white.reshape(B, size1).cpu().numpy(),
        "recurrent": recurrent.cpu().numpy(),
        "part_recurrent": part_recurrent.cpu().numpy() if K > 1 else None,
        "near_epsilon": sum(near),
        "rechecked": sum(rechecked),
        "near_by_part": near,
        "rechecked_by_part": rechecked,
        "fused_decisions": all(f is not None and f.ok for f in fuseds),
    }
    stages.mark("flush_and_copy_back")
    return out


def batch_line_histograms(Xw, eps, *, theiler: int, metric: str, precision: str,
                          device: str, band_rows: int, stages: _Stages | None = None):
    """Line histograms of one batch of recurrence plots: ``symmetric_histograms``
    with one part. ``Xw`` is (B, N, d), centred; ``eps`` the B thresholds."""
    return symmetric_histograms([Xw], [eps], theiler=theiler, metric=metric,
                                precision=precision, device=device,
                                band_rows=band_rows, stages=stages)


# ------------------------------------------------------- cross plots: CRP
def cross_histograms(Xw, Yw, eps, *, metric: str, precision: str, device: str,
                     band_rows: int, profile: bool = False,
                     stages: _Stages | None = None):
    """Line histograms of one batch of cross recurrence plots.

    ``Xw`` (B, N1, d) and ``Yw`` (B, N2, d) are centred as the reference
    centres a cross plot: both by the mean of the first trajectory [DD-110].

    Design note (DD-129) -- a cross plot in two passes.

    A cross plot ``CR`` is not symmetric, so the search of DD-127 does not
    apply as it stands. Its transpose, though, is the cross plot of ``y``
    against ``x``, and cell ``(j, i)`` of it is decided from the same numbers
    by the same operations as cell ``(i, j)`` of ``CR`` -- a difference
    changes sign exactly, its square or absolute value does not -- so it is the
    same cell, to the last bit, in every precision. The plot is therefore
    decided twice:

    1. bands of rows of ``x`` against all of ``y``: the recurrent cells and the
       diagonals ``k = j - i >= 0``, the main one included, carried between
       bands;
    2. bands of rows of ``y`` against all of ``x``, the transposed plot: its
       rows are the columns of ``CR``, so the vertical and white vertical
       lines are the runs along its rows, inside one band, with no transposed
       copy and nothing carried (and no Theiler band, so no white run is
       dropped); its upper diagonals ``k' >= 1`` are the diagonals ``-k'`` of
       ``CR``.

    Every cell is decided twice, and every diagonal is searched exactly once.
    The same passes give the diagonal profile: the recurrent cells of each
    diagonal, summed along it.
    """
    torch = prepare_torch()
    _check(metric, precision)
    dev = torch.device(device)
    stages = stages or _Stages(dev)
    B, n1, d = Xw.shape
    n2 = Yw.shape[1]
    size1 = max(n1, n2) + 1
    X64, Xc = _on_device(Xw, dev, precision)
    Y64, Yc = _on_device(Yw, dev, precision)
    eps64, eps_c = _eps_on_device(eps, metric, dev, precision)
    both = np.concatenate([np.asarray(Xw, dtype=float), np.asarray(Yw, dtype=float)],
                          axis=1)
    rtol = torch.as_tensor(_single_rtol(both, np.asarray(eps, dtype=float)),
                           dtype=torch.float32, device=dev).reshape(B, 1, 1)
    fused = _fused_decider(metric, d, dev) if precision != "double" else None
    stages.mark("centre_and_copy_to_device")

    diag = torch.zeros(B * size1, dtype=torch.int64, device=dev)
    vert = torch.zeros(B * size1, dtype=torch.int64, device=dev)
    white = torch.zeros(B * size1, dtype=torch.int64, device=dev)
    right_open = torch.zeros(B * n2, dtype=torch.int64, device=dev)   # k >= 0
    left_open = torch.zeros(B * n1, dtype=torch.int64, device=dev)    # k' = -k >= 1
    window_ids = torch.arange(B, dtype=torch.int64, device=dev)
    recurrent = torch.zeros(B, dtype=torch.int64, device=dev)
    right = torch.zeros(B * n2, dtype=torch.int64, device=dev) if profile else None
    left = torch.zeros(B * n1, dtype=torch.int64, device=dev) if profile else None
    near = rechecked = 0

    # pass 1: rows of x -- recurrent cells, diagonals k >= 0
    for i0 in range(0, n1, band_rows):
        i1 = min(i0 + band_rows, n1)
        R, nr, rc = _decide_band(X64, Xc, Y64, Yc, eps64, eps_c, rtol, i0=i0, i1=i1,
                                 metric=metric, precision=precision, fused=fused,
                                 theiler=0)
        near += nr
        rechecked += rc
        stages.mark("decide")
        recurrent += R.reshape(B, -1).sum(dim=1)
        _upper_diagonals(R, i0, n2, window_ids, right_open, diag, size1, 0, right)
        stages.mark("diagonal")
        del R

    # pass 2: rows of y, the transposed plot -- columns of CR, diagonals k < 0
    for j0 in range(0, n2, band_rows):
        j1 = min(j0 + band_rows, n2)
        RT, _, rc = _decide_band(Y64, Yc, X64, Xc, eps64, eps_c, rtol, i0=j0, i1=j1,
                                 metric=metric, precision=precision, fused=fused,
                                 theiler=0)
        rechecked += rc
        stages.mark("decide")
        (v_len, v_of), (w_len, w_of) = _row_runs(RT, j0, 0)
        _count(vert, v_len, v_of, size1)
        _count(white, w_len, w_of, size1)
        stages.mark("vertical_and_white")
        _upper_diagonals(RT, j0 + 1, n1, window_ids, left_open, diag, size1, 1, left)
        stages.mark("diagonal")
        del RT

    _flush(right_open, n2, diag, size1)
    _flush(left_open, n1, diag, size1)
    out = {
        "diagonal": diag.reshape(B, size1).cpu().numpy(),
        "vertical": vert.reshape(B, size1).cpu().numpy(),
        "white_vertical": white.reshape(B, size1).cpu().numpy(),
        "recurrent": recurrent.cpu().numpy(),
        "near_epsilon": near,
        "rechecked": rechecked,
        "fused_decisions": fused is not None and fused.ok,
        "profile_right": right.reshape(B, n2).cpu().numpy() if profile else None,
        "profile_left": left.reshape(B, n1).cpu().numpy() if profile else None,
    }
    stages.mark("flush_and_copy_back")
    return out


def _profile_values(right: np.ndarray, left: np.ndarray, n1: int, n2: int,
                    fs: float) -> dict:
    """What :func:`recurra.crqa` reports, from the device's diagonal counts."""
    from ..rqa.metrics import diagonal_cells, profile_frame, profile_summary

    k_max = max(n1, n2) - 1
    counts = np.zeros(2 * k_max + 1, dtype=np.int64)
    counts[k_max:k_max + n2] = right                 # k = 0 .. n2 - 1
    counts[k_max - np.arange(1, n1)] = left[1:]      # k = -1 .. -(n1 - 1)
    totals = diagonal_cells(n1, n2, k_max)
    return profile_summary(profile_frame(counts, totals, fs=fs), fs=fs)


# ---------------------------------------------------------------- the driver
def _threshold_values(raw_parts, i_dev, j_dev, *, metric, target_rr, epsilon, cross,
                      dev):
    """Epsilon, achieved rate and the DD-122 move of each window of a chunk."""
    torch = _torch()
    X = raw_parts[0]
    B, _, d = X.shape
    k = int(i_dev.numel())
    sub = max(1, int(1.2e8 // max(1, k * d)))        # keep the sample near 1 GB
    eps = np.empty(B)
    achieved = np.empty(B)
    moved = np.zeros(B, dtype=bool)
    for s0 in range(0, B, sub):
        part = torch.as_tensor(X[s0:s0 + sub], dtype=torch.float64, device=dev)
        other = (torch.as_tensor(raw_parts[1][s0:s0 + sub], dtype=torch.float64,
                                 device=dev) if cross else None)
        V = sampled_values(part, i_dev, j_dev, metric=metric, Y=other)
        if epsilon is None:
            e, a, mv = quantile_thresholds(V, float(target_rr), metric=metric)
        else:
            e = np.full(V.shape[0], float(epsilon))
            a = fixed_rates(V, float(epsilon), metric=metric)
            mv = np.zeros(V.shape[0], dtype=bool)
        eps[s0:s0 + sub], achieved[s0:s0 + sub], moved[s0:s0 + sub] = e, a, mv
        del V, part, other
    return eps, achieved, moved


def run_batches(ws, seeds, *, kind="rp", device, precision, batch_size,
                device_memory_gb, thresholds, hists, extras=None, target_rr, epsilon,
                theiler, metric, n_samples, profile=False, fs=None):
    """Thresholds and histograms of every window, in batches of equal shape.

    ``ws`` holds one array per window (``kind="rp"``) or one tuple of
    trajectories per window (``"jrp"``, ``"crp"``); ``epsilon`` is ``None``
    or one fixed value per subsystem. Fills ``thresholds``, ``hists`` and
    ``extras`` in window order; returns what the provenance should record.
    """
    import warnings

    from ..exceptions import GeometryWarning
    from ..recurrence.core import theiler_band_cells
    from ..rqa.histogram import LineHistogram
    from ..threshold.core import Threshold
    from ..threshold.sampling import sample_cross_indices, sample_pair_indices

    torch = prepare_torch()
    _check(metric, precision)
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    extras = extras if extras is not None else [{} for _ in ws]
    fs = fs if fs is not None else [1.0] * len(ws)
    trajs = (lambda w: (w,)) if kind == "rp" else (lambda w: tuple(w))
    groups: dict[tuple, list[int]] = {}
    for k, w in enumerate(ws):
        groups.setdefault(tuple(x.shape for x in trajs(w)), []).append(k)

    near = rechecked = 0
    K = len(trajs(ws[0]))
    near_parts = [0] * K
    rechecked_parts = [0] * K
    fused: list[bool] = []
    plans = {}
    rounding = 0
    stages = _Stages(dev)
    n_fixed = min(n_samples, 50_000)
    for shapes, members in sorted(groups.items()):
        n1 = shapes[0][0]
        n2 = shapes[1][0] if kind == "crp" else n1
        key = (n1, n2) if kind == "crp" else n1
        side = max(n1, n2)
        plan = plan_batches(len(members), side, precision=precision,
                            device_memory_gb=device_memory_gb, batch_size=batch_size,
                            parts=K if kind == "jrp" else 1)
        plans[key] = plan
        count = n_samples if epsilon is None else n_fixed
        if kind == "crp":
            i, j = sample_cross_indices(n1, n2, n_samples=count, rng=seeds[key])
            considered = n1 * n2
        else:
            i, j = sample_pair_indices(n1, n_samples=count, theiler=theiler,
                                       rng=seeds[key])
            considered = n1 * n1 - theiler_band_cells(n1, n1, theiler)
        if not i.size:
            raise ParameterError("could not sample any admissible pair of points")
        i_dev = torch.as_tensor(i, device=dev)
        j_dev = torch.as_tensor(j, device=dev)

        for b0 in range(0, len(members), plan.batch_size):
            chunk = members[b0:b0 + plan.batch_size]
            raw = [np.stack([trajs(ws[k])[p] for k in chunk]) for p in range(K)]
            # one threshold per subsystem (RP, JRP), or one cross threshold
            ths = []
            for p in range(1 if kind == "crp" else K):
                ths.append(_threshold_values(
                    raw if kind == "crp" else [raw[p]], i_dev, j_dev, metric=metric,
                    target_rr=target_rr, cross=kind == "crp", dev=dev,
                    epsilon=None if epsilon is None else epsilon[p]))
            stages.mark("threshold")
            if kind == "crp":
                # both trajectories by the mean of the first [DD-110]
                off = raw[0].mean(axis=1, keepdims=True)
                out = cross_histograms(raw[0] - off, raw[1] - off, ths[0][0],
                                       metric=metric, precision=precision,
                                       device=device, band_rows=plan.band_rows,
                                       profile=profile, stages=stages)
            else:
                # each subsystem centred as the reference centres its plot
                centred = [x - x.mean(axis=1, keepdims=True) for x in raw]
                out = symmetric_histograms(centred, [t[0] for t in ths],
                                           theiler=theiler, metric=metric,
                                           precision=precision, device=device,
                                           band_rows=plan.band_rows, stages=stages)
                for p in range(K):
                    near_parts[p] += out["near_by_part"][p]
                    rechecked_parts[p] += out["rechecked_by_part"][p]
            near += out["near_epsilon"]
            rechecked += out["rechecked"]
            fused.append(out["fused_decisions"])
            for b, k in enumerate(chunk):
                objs = []
                for p, (eps, achieved, moved) in enumerate(ths):
                    x = raw[p][b]
                    extent = float(np.max(np.ptp(x, axis=0))) if x.size else 0.0
                    if (kind != "crp" and epsilon is None and extent > 0
                            and eps[b] <= 1e-9 * extent):
                        rounding += 1
                    if epsilon is not None:
                        diag = {"criterion": "user-specified epsilon"}
                    elif kind == "crp":
                        diag = {"criterion": f"quantile {float(target_rr):g} of cross "
                                             "distances",
                                "note": "no Theiler exclusion: the two trajectories "
                                        "are different systems"}
                    else:
                        diag = {"criterion": f"quantile {float(target_rr):g} of the "
                                             "sampled distance distribution",
                                "iterations": 0}
                    if moved[b]:
                        diag["moved_off_a_sampled_distance"] = True
                    objs.append(Threshold(
                        value=float(eps[b]),
                        mode="target_rr" if epsilon is None else "fixed",
                        metric=metric, scope="global", theiler=theiler,
                        target=None if epsilon is not None else float(target_rr),
                        achieved_rr=float(achieved[b]), n_samples=int(i.size),
                        diagnostics=diag))
                thresholds[k] = tuple(objs) if kind == "jrp" else objs[0]
                hists[k] = LineHistogram(
                    diagonal=out["diagonal"][b], vertical=out["vertical"][b],
                    white_vertical=out["white_vertical"][b],
                    recurrent_points=int(out["recurrent"][b]),
                    considered_points=int(considered), n_rows=n1, n_cols=n2,
                    theiler=theiler,
                    diagnostics={"engine": "torch", "device": device,
                                 "band_rows": plan.band_rows})
                if kind == "jrp":
                    rates = [int(out["part_recurrent"][p][b]) / considered
                             if considered > 0 else float("nan") for p in range(K)]
                    prod = float(np.prod(rates))
                    rr = hists[k].recurrence_rate
                    extras[k] = {"rates": rates,
                                 "independence_ratio": rr / prod if prod > 0
                                 else float("nan")}
                elif kind == "crp" and profile:
                    extras[k] = {"profile": _profile_values(
                        out["profile_right"][b], out["profile_left"][b], n1, n2,
                        fs[k])}
            stages.mark("results")
    if rounding:
        warnings.warn(
            f"batch_rqa: in {rounding} window(s) epsilon is at rounding level for the "
            "size of the attractor: more than the target share of pairs coincide "
            "exactly (a periodic or quantised series) [DD-118].",
            GeometryWarning, stacklevel=3)
    info = {"precision": precision,
            "batch_size": {n: p.batch_size for n, p in plans.items()},
            "band_rows": {n: p.band_rows for n, p in plans.items()},
            "device_memory_gb": device_memory_gb,
            "peak_device_memory_gb": _peak_gb(dev),
            "cells_near_epsilon": int(near),
            "cells_rechecked_in_double": int(rechecked)}
    if kind == "jrp":
        info["cells_near_epsilon_by_subsystem"] = [int(v) for v in near_parts]
        info["cells_rechecked_by_subsystem"] = [int(v) for v in rechecked_parts]
    info.update({**_fused_provenance(fused), "deterministic_counts": True,
                 **({"stage_seconds": {k: round(v, 4)
                                       for k, v in stages.seconds.items()}}
                    if stages.on else {})})
    return info


def _fused_provenance(fused: list[bool]) -> dict:
    """Whether the float32 decisions ran fused, and if not why [DD-127]."""
    reasons = sorted({d.reason for d in _DECIDERS.values() if not d.ok})
    info = {"fused_decisions": bool(fused) and all(fused)}
    if reasons:
        info["fused_decisions_failed"] = reasons
    return info


def _peak_gb(dev) -> float | None:
    """Peak memory the device allocated during the call, to check the plan."""
    torch = _torch()
    if dev.type != "cuda":
        return None
    return round(torch.cuda.max_memory_allocated(dev) / 1e9, 3)


def device_histograms(items, *, device, precision, device_memory_gb,
                      batch_size=None, kind: str = "rp"):
    """Line histograms of plots whose thresholds are already fixed.

    ``items`` are ``(key, coordinates, epsilon, theiler, metric)``, the
    coordinates centred as the reference centres them: for ``kind="rp"`` one
    array; for ``"jrp"`` a tuple of arrays and a tuple of epsilons, one per
    subsystem; for ``"crp"`` the pair of trajectories, both centred by the
    mean of the first, and ``theiler`` 0. Plots of the same shapes, window and
    metric are batched together. Returns ``({key: LineHistogram}, provenance)``;
    the histogram of a joint plot carries its subsystems' rates in
    ``diagnostics["subsystem_rates"]`` [DD-128].
    """
    from ..recurrence.core import theiler_band_cells
    from ..rqa.histogram import LineHistogram

    torch = prepare_torch()
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    groups: dict[tuple, list] = {}
    for key, X, eps, theiler, metric in items:
        parts = (X,) if kind == "rp" else tuple(X)
        groups.setdefault((tuple(x.shape for x in parts), theiler, metric), []).append(
            (key, parts, eps))
    out = {}
    near = rechecked = 0
    fused: list[bool] = []
    plans = {}
    for (shapes, theiler, metric), members in sorted(groups.items(),
                                                     key=lambda g: (g[0][0], g[0][1])):
        n1 = shapes[0][0]
        n2 = shapes[1][0] if kind == "crp" else n1
        K = len(shapes)
        plan = plan_batches(len(members), max(n1, n2), precision=precision,
                            device_memory_gb=device_memory_gb, batch_size=batch_size,
                            parts=K if kind == "jrp" else 1)
        plans[(n1, n2) if kind == "crp" else n1] = plan
        considered = (n1 * n2 if kind == "crp"
                      else n1 * n1 - theiler_band_cells(n1, n1, theiler))
        for b0 in range(0, len(members), plan.batch_size):
            chunk = members[b0:b0 + plan.batch_size]
            stacked = [np.stack([parts[p] for _, parts, _ in chunk]) for p in range(K)]
            if kind == "crp":
                res = cross_histograms(stacked[0], stacked[1],
                                       np.array([e for _, _, e in chunk], dtype=float),
                                       metric=metric, precision=precision,
                                       device=device, band_rows=plan.band_rows)
            else:
                eps = ([np.array([e for _, _, e in chunk], dtype=float)] if kind == "rp"
                       else [np.array([e[p] for _, _, e in chunk], dtype=float)
                             for p in range(K)])
                res = symmetric_histograms(stacked, eps, theiler=theiler, metric=metric,
                                           precision=precision, device=device,
                                           band_rows=plan.band_rows)
            near += res["near_epsilon"]
            rechecked += res["rechecked"]
            fused.append(res["fused_decisions"])
            for b, (key, _, _) in enumerate(chunk):
                diagnostics = {"engine": "torch", "device": device,
                               "band_rows": plan.band_rows}
                if kind == "jrp":
                    diagnostics["subsystem_rates"] = [
                        int(res["part_recurrent"][p][b]) / considered
                        if considered > 0 else float("nan") for p in range(K)]
                out[key] = LineHistogram(
                    diagonal=res["diagonal"][b], vertical=res["vertical"][b],
                    white_vertical=res["white_vertical"][b],
                    recurrent_points=int(res["recurrent"][b]),
                    considered_points=int(considered), n_rows=n1, n_cols=n2,
                    theiler=theiler, diagnostics=diagnostics)
    return out, {"precision": precision,
                 "batch_size": {n: p.batch_size for n, p in plans.items()},
                 "band_rows": {n: p.band_rows for n, p in plans.items()},
                 "device_memory_gb": device_memory_gb,
                 "peak_device_memory_gb": _peak_gb(dev),
                 "cells_near_epsilon": int(near),
                 "cells_rechecked_in_double": int(rechecked),
                 **_fused_provenance(fused)}
