"""RQA of many windows in one call, on the CPU or on a GPU.

Design note (DD-125) -- a batch is a list of independent plots.

``batch_rqa`` takes windows that are already trajectories -- a ``(B, N, d)``
array, or a list of arrays or state spaces of any lengths -- and returns one
row of RQA per window. Each row is exactly what the single-plot path gives
for that window::

    rqa(recurrence_plot(X, threshold(X, target_rr=q, theiler=w, rng=seed)))

with ``seed`` the integer ``rng`` (or, for a generator, one seed drawn from
it per window length). Windows of the same length therefore share the same
sampled pairs for their thresholds, as they already do when one integer seed
is passed to every window. That is what lets a device estimate a batch of
thresholds at once: the pairs are drawn once.

``kind="jrp"`` and ``kind="crp"`` do the same for joint and cross plots
[DD-128, DD-129]: each row is what :func:`recurra.joint_recurrence_plot` or
:func:`recurra.cross_recurrence_plot` gives for that window with the same
seed.

Neither the engine nor the batch size can change a result: the windows of a
batch never interact, every count is an integer, and the torch engine
reproduces the reference's threshold arithmetic (see
:mod:`recurra.engine.torch_rqa`). The provenance of the table records which
engine and device ran it.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from ..config import SeedLike, get_config, resolve_rng
from ..core.points import as_points
from ..exceptions import ParameterError
from .histogram import LineHistogram, line_histogram
from .metrics import rqa_from_histogram

KINDS = ("rp", "jrp", "crp")


def _windows(windows, name: str = "batch_rqa") -> tuple[list[np.ndarray], list[float]]:
    """The windows as point arrays, and the sampling rate of each (1 for arrays)."""
    if isinstance(windows, np.ndarray) and windows.ndim == 3:
        return ([np.asarray(windows[b], dtype=float) for b in range(windows.shape[0])],
                [1.0] * windows.shape[0])
    if hasattr(windows, "weighted_coords"):
        return ([np.asarray(windows.weighted_coords, dtype=float)],
                [float(getattr(windows, "fs", 1.0) or 1.0)])
    if isinstance(windows, np.ndarray):
        return [as_points(windows, name=name)], [1.0]
    out, fs = [], []
    for w in windows:
        if hasattr(w, "weighted_coords"):
            out.append(np.asarray(w.weighted_coords, dtype=float))
            fs.append(float(getattr(w, "fs", 1.0) or 1.0))
        else:
            out.append(as_points(w, name=name))
            fs.append(1.0)
    return out, fs


def _trajectories(windows, sources, kind: str):
    """Per window, the tuple of trajectories of a joint or cross plot.

    As in :func:`recurra.windowed_recurrence`: the first trajectory in
    ``windows`` and the others in ``sources``, or all of them as a sequence in
    ``windows``. Each trajectory is a ``(B, N, d)`` array or a sequence of
    ``B`` windows.
    """
    if sources is not None:
        trajs = [windows, *sources]
    elif isinstance(windows, (list, tuple)):
        trajs = list(windows)
    else:
        raise ParameterError(
            f"kind={kind!r} needs several trajectories: pass the others in sources=")
    if kind == "crp" and len(trajs) != 2:
        raise ParameterError(f"kind='crp' needs exactly 2 trajectories, got {len(trajs)}")
    if kind == "jrp" and len(trajs) < 2:
        raise ParameterError(f"kind='jrp' needs at least 2 subsystems, got {len(trajs)}")
    per = [_windows(t, name=f"batch_rqa(kind={kind!r})") for t in trajs]
    counts = {len(w) for w, _ in per}
    if len(counts) > 1:
        raise ParameterError(
            f"the trajectories hold different numbers of windows: {sorted(counts)}")
    ws = [tuple(per[p][0][b] for p in range(len(per))) for b in range(len(per[0][0]))]
    fs = per[0][1]
    for b, parts in enumerate(ws):
        if kind == "jrp" and len({x.shape[0] for x in parts}) > 1:
            raise ParameterError(
                f"window {b}: the subsystems have {[x.shape[0] for x in parts]} points. "
                "A joint recurrence plot needs a common time base [DD-20].")
        if kind == "crp" and parts[0].shape[1] != parts[1].shape[1]:
            raise ParameterError(
                f"window {b}: a cross recurrence plot compares two trajectories in the "
                f"same phase space, but they have {parts[0].shape[1]} and "
                f"{parts[1].shape[1]} dimensions. Use kind='jrp' for subsystems of "
                "different dimension.")
    return ws, fs


def _length_key(w, kind: str):
    """What shares sampled pairs: the window length (RP, JRP) or both (CRP)."""
    if kind == "rp":
        return w.shape[0]
    if kind == "jrp":
        return w[0].shape[0]
    return (w[0].shape[0], w[1].shape[0])


def _seeds(rng: SeedLike, lengths) -> dict:
    """One seed per window length: the integer itself, or drawn once."""
    if isinstance(rng, (int, np.integer)) and not isinstance(rng, bool):
        return {n: int(rng) for n in lengths}
    gen = resolve_rng(rng)
    return {n: int(gen.integers(0, 2**63 - 1)) for n in sorted(lengths)}


def _epsilons(epsilon, n_parts: int):
    """A fixed epsilon per subsystem: one number for all, or one each."""
    if epsilon is None:
        return None
    if np.ndim(epsilon) == 0:
        eps = [float(epsilon)] * n_parts
    else:
        eps = [float(e) for e in epsilon]
        if len(eps) != n_parts:
            raise ParameterError(f"{len(eps)} epsilons for {n_parts} subsystems")
    if min(eps) <= 0:
        raise ParameterError(f"epsilon must be positive, got {epsilon}")
    return eps


def _numpy_window(X, *, kind, seed, target_rr, epsilon, theiler, metric, n_samples,
                  profile, fs):
    """One window on the reference path: the single-plot functions themselves."""
    from ..recurrence.builders import (
        cross_recurrence_plot,
        joint_recurrence_plot,
        recurrence_plot,
    )
    from ..threshold.estimate import cross_threshold, threshold

    extra: dict[str, Any] = {}
    if kind == "rp":
        if epsilon is None:
            th = threshold(X, target_rr=target_rr, theiler=theiler, metric=metric,
                           n_samples=n_samples, rng=seed)
        else:
            th = threshold(X, mode="fixed", value=float(epsilon[0]), theiler=theiler,
                           metric=metric, n_samples=n_samples, rng=seed)
        rm = recurrence_plot(X, th, metric=metric, store="stream")
        return th, line_histogram(rm), extra
    if kind == "jrp":
        ths = None
        if epsilon is not None:
            ths = [threshold(x, mode="fixed", value=e, theiler=theiler, metric=metric,
                             n_samples=n_samples, rng=seed)
                   for x, e in zip(X, epsilon, strict=True)]
        jrp = joint_recurrence_plot(list(X), ths, metric=metric, theiler=theiler,
                                    store="stream", target_rr=target_rr, rng=seed,
                                    n_samples=n_samples)
        h = line_histogram(jrp)
        jrp._rr = h.recurrence_rate             # counted with the lines [DD-124]
        extra["rates"] = jrp.subsystem_rates()
        extra["independence_ratio"] = jrp.independence_ratio()
        return tuple(jrp.thresholds), h, extra
    if epsilon is None:
        th = cross_threshold(X[0], X[1], target_rr=target_rr, metric=metric,
                             n_samples=n_samples, rng=seed)
    else:
        th = cross_threshold(X[0], X[1], mode="fixed", value=float(epsilon[0]),
                             metric=metric, n_samples=n_samples, rng=seed)
    crp = cross_recurrence_plot(X[0], X[1], th, metric=metric, store="stream")
    if profile:
        from .metrics import diagonal_profile, profile_summary

        extra["profile"] = profile_summary(diagonal_profile(crp), fs=fs)
    return th, line_histogram(crp), extra


def _numpy_chunk(chunk, *, rng=None, **kw):
    return [_numpy_window(X, seed=seed, fs=fs, **kw) for X, seed, fs in chunk]


def batch_rqa(windows, *, kind: str = "rp", sources: Sequence | None = None,
              target_rr: float = 0.05, epsilon=None,
              theiler: int | None = None, metric: str = "euclidean", l_min: int = 8,
              v_min: int = 8, w_min: int = 2, denominator: str = "theiler_corrected",
              metrics: Sequence[str] | str = "all", n_samples: int = 200_000,
              rng: SeedLike = None, engine: str = "auto", device: str | None = None,
              precision: str = "mixed", batch_size: int | None = None,
              device_memory_gb: float | None = None, n_jobs: int | None = None,
              profile: bool = False, return_histograms: bool = False):
    """Recurrence quantification of many windows, one row per window [DD-125].

    Parameters
    ----------
    windows
        A ``(B, N, d)`` array, or a sequence of ``(N_i, d)`` arrays or state
        spaces (their weighted coordinates are used). 1-D arrays are scalar
        series [DD-123]. For ``kind="jrp"`` or ``"crp"``, the first
        trajectory, with the others in ``sources`` -- or a sequence of all the
        trajectories, each one a batch of windows as above.
    kind
        ``"rp"`` (default) recurrence plots; ``"jrp"`` joint recurrence plots
        of two or more subsystems with the same number of points and any
        dimensions, each with its own threshold [DD-20, DD-128]; ``"crp"``
        cross recurrence plots of two trajectories in the same space, of any
        lengths, with one threshold and no Theiler window [DD-32, DD-129].
    sources
        The other trajectories of a joint or cross plot, as in
        :func:`recurra.windowed_recurrence`: window ``b`` of every trajectory
        makes plot ``b``.
    target_rr, epsilon
        Each threshold: the quantile ``target_rr`` of its sampled distances
        (default), or a fixed ``epsilon`` -- for ``kind="jrp"`` one number for
        every subsystem or one per subsystem.
    theiler
        Theiler window [DD-115]. ``None`` (default) is 1 for ``"rp"`` and
        ``"jrp"``. A cross plot has none -- its trajectories are different
        systems [DD-32] -- and refuses one.
    metric, l_min, v_min, w_min, denominator, metrics
        As for :func:`recurra.threshold`, :func:`recurra.recurrence_plot` and
        :func:`recurra.rqa`; the line floors default to 8 [DD-98].
    rng
        An integer seed is used as is for every window, so each row equals the
        single-plot path called with that seed (for a joint plot, every
        subsystem gets it, as :func:`recurra.joint_recurrence_plot` does). A
        generator, or ``None``, gives one seed per window length.
    engine, device
        ``"auto"`` (default) runs on the first CUDA device when PyTorch sees
        one and the windows have at least ``AUTO_MIN_POINTS`` points, and on
        the CPU otherwise, saying which it chose. ``"numpy"`` is the reference;
        ``"torch"`` asks for the device and fails if it is not there, never
        falling back to the CPU [DD-125].
    precision
        Torch engine: ``"mixed"`` (default: float32, with every cell near
        epsilon recomputed in float64, so the decisions of ``"double"`` and of
        the reference, faster), ``"double"`` or ``"single"`` (float32 only,
        which can differ from the reference next to epsilon) [DD-125].
    batch_size, device_memory_gb
        Torch engine: windows per batch and the device memory it may use
        (default ``Config.gpu_memory_budget_gb``). Neither changes a result.
    n_jobs
        Numpy engine: worker processes [DD-82]. ``None`` (default) uses every
        physical core when the batch is large enough to gain from it, and says
        so once [DD-126]. Torch engine: unused.
    profile
        ``kind="crp"`` only: add what :func:`recurra.crqa` adds -- the offset
        and lag of the densest diagonal and the asymmetry of the diagonal
        profile, which say at what delay the two trajectories match and which
        one leads [DD-129].
    return_histograms
        Also return the list of line histograms, in window order.

    Returns
    -------
    pandas.DataFrame
        ``window``, then for ``"rp"`` ``n_points``, ``epsilon`` and
        ``achieved_rr`` (on the threshold's sample); for ``"jrp"``
        ``n_points``, ``epsilon_subsystem_k`` and ``achieved_rr_subsystem_k``
        for each subsystem, ``rr_subsystem_k`` (its own plot's rate) and
        ``independence_ratio`` (the joint rate over their product, DD-54);
        for ``"crp"`` ``n_rows``, ``n_cols``, ``epsilon`` and ``achieved_rr``.
        Then the RQA metrics, ``RR`` being the plot's own rate, and the
        profile columns if asked. ``table.attrs["provenance"]`` records the
        engine, the device and, for torch, its versions, precision, batch plan
        and how many cells lay within rounding of epsilon.
    """
    from ..engine import resolve_engine

    if kind not in KINDS:
        raise ParameterError(f"kind must be one of {KINDS}, got {kind!r}")
    if kind == "crp":
        if theiler is not None:
            raise ParameterError(
                "a cross recurrence plot has no Theiler window: its two trajectories "
                "are different systems, so index proximity carries no "
                "autocorrelation to exclude [DD-32]. Leave theiler unset.")
    elif theiler is None:
        from ..recurrence.builders import DEFAULT_THEILER

        theiler = DEFAULT_THEILER
    elif int(theiler) < 0:
        raise ParameterError("theiler must be >= 0")
    if profile and kind != "crp":
        raise ParameterError(
            "profile=True is for cross plots: the diagonal profile of a recurrence "
            "or joint plot is symmetric, so its peak is at 0 and its asymmetry 0.")
    if epsilon is None and not 0.0 < target_rr < 1.0:
        raise ParameterError(f"target_rr must be in (0, 1), got {target_rr}")
    if kind == "rp":
        ws, fs = _windows(windows)
        n_parts = 1
    else:
        ws, fs = _trajectories(windows, sources, kind)
        n_parts = len(ws[0]) if ws else 0
    eps_parts = _epsilons(epsilon, n_parts if kind == "jrp" else 1)
    if not ws:
        raise ParameterError("batch_rqa needs at least one window")
    keys = [_length_key(w, kind) for w in ws]
    lengths = sorted(set(keys))
    shortest = min(min(k) if isinstance(k, tuple) else k for k in lengths)
    choice = resolve_engine(engine, device, n_points=shortest)
    seeds = _seeds(rng, lengths)
    w_th = 0 if kind == "crp" else int(theiler)
    common = dict(kind=kind, target_rr=target_rr, epsilon=eps_parts, theiler=w_th,
                  metric=metric, n_samples=n_samples)

    thresholds: list[Any] = [None] * len(ws)
    hists: list[LineHistogram | None] = [None] * len(ws)
    extras: list[dict] = [{} for _ in ws]
    prov: dict[str, Any] = choice.provenance()

    if choice.engine == "numpy":
        from ..parallel.runner import auto_jobs, parallel_map

        def cells(w):
            if kind == "rp":
                return w.shape[0] ** 2
            if kind == "jrp":
                return len(w) * w[0].shape[0] ** 2
            return w[0].shape[0] * w[1].shape[0]

        jobs = auto_jobs(n_jobs, n_items=len(ws),
                         work_cells=float(sum(cells(w) for w in ws)))
        items = [(w, seeds[key], f) for w, key, f in zip(ws, keys, fs, strict=True)]
        if jobs <= 1:
            results = _numpy_chunk(items, profile=profile, **common)
        else:
            size = max(1, -(-len(items) // (4 * jobs)))     # a few chunks per worker
            chunks = [items[k:k + size] for k in range(0, len(items), size)]
            results = [r for part in parallel_map(_numpy_chunk, chunks, n_jobs=jobs,
                                                  backend="process", pass_rng=False,
                                                  profile=profile, **common)
                       for r in part]
        for k, (th, h, ex) in enumerate(results):
            thresholds[k], hists[k], extras[k] = th, h, ex
        prov.update({"n_jobs": jobs})
    else:
        from ..engine.torch_rqa import run_batches

        budget = (device_memory_gb if device_memory_gb is not None
                  else get_config().gpu_memory_budget_gb)
        info = run_batches(ws, seeds, device=choice.device, precision=precision,
                           batch_size=batch_size, device_memory_gb=budget,
                           thresholds=thresholds, hists=hists, extras=extras,
                           profile=profile, fs=fs, **common)
        prov.update(info)

    rows = []
    for k, (X, th, h, ex) in enumerate(zip(ws, thresholds, hists, extras, strict=True)):
        values = rqa_from_histogram(h, l_min=l_min, v_min=v_min, w_min=w_min,
                                    denominator=denominator, metrics=metrics)
        if kind == "rp":
            head = {"window": k, "n_points": X.shape[0],
                    "epsilon": float(th.scalar), "achieved_rr": th.achieved_rr}
        elif kind == "jrp":
            head = {"window": k, "n_points": X[0].shape[0]}
            head.update({f"epsilon_subsystem_{p}": float(t.scalar)
                         for p, t in enumerate(th)})
            head.update({f"achieved_rr_subsystem_{p}": t.achieved_rr
                         for p, t in enumerate(th)})
            head.update({f"rr_subsystem_{p}": r for p, r in enumerate(ex["rates"])})
            head["independence_ratio"] = ex["independence_ratio"]
        else:
            head = {"window": k, "n_rows": X[0].shape[0], "n_cols": X[1].shape[0],
                    "epsilon": float(th.scalar), "achieved_rr": th.achieved_rr}
        rows.append({**head, **values, **ex.get("profile", {})})
    table = pd.DataFrame(rows)
    prov.update({"kind": kind, "theiler": None if kind == "crp" else int(theiler),
                 "metric": metric, "l_min": l_min, "v_min": v_min, "w_min": w_min,
                 "n_samples": n_samples,
                 "target_rr": None if epsilon is not None else target_rr,
                 "epsilon": epsilon})
    if kind == "jrp":
        prov["n_subsystems"] = n_parts
    table.attrs["provenance"] = prov
    return (table, hists) if return_histograms else table
