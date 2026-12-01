"""The compute engines [DD-125]: choice, and the same answer on every one.

Three groups:

* engine choice, and ``batch_rqa`` on the reference engine -- core only;
* the torch engine on the CPU (``requires("torch")``), which checks its logic
  on any machine with PyTorch, GPU or not;
* the torch engine on CUDA (``cuda``), which only a machine with a GPU runs.
  ``docs/TESTS.md`` says how.

The reference is the single-plot path, ``rqa(recurrence_plot(X, threshold(X,
...)))``, and the comparisons are exact: thresholds bit for bit, histograms
count for count, every column of the table equal.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import recurra as rc
from recurra.engine import select as engine_select

FLOORS = [(2, 2, 2), (8, 8, 2), (5, 3, 4)]


def _signals(n: int, seed: int = 0) -> dict[str, np.ndarray]:
    g = np.random.default_rng(seed)
    t = np.arange(n) / 200.0
    return {
        "noise": g.standard_normal((n, 3)),
        "sine": np.column_stack([np.sin(2 * np.pi * 5 * t), np.cos(2 * np.pi * 5 * t),
                                 0.1 * g.standard_normal(n)]),
        "lorenz": rc.lorenz(n, dt=0.01, transient=10.0),
    }


def _windows(n: int, count: int = 4, seed: int = 0) -> np.ndarray:
    g = np.random.default_rng(seed)
    base = rc.lorenz(n * count, dt=0.01, transient=10.0)
    return base.reshape(count, n, 3) + 0.05 * g.standard_normal((count, n, 3))


def _same_tables(a: pd.DataFrame, b: pd.DataFrame, where: str) -> None:
    assert list(a.columns) == list(b.columns), where
    for c in a.columns:
        assert a[c].equals(b[c]), f"{c} differs: {where}"


# ------------------------------------------------------------ engine choice
def test_auto_without_a_device_uses_the_reference_quietly(monkeypatch):
    monkeypatch.setattr(engine_select, "cuda_devices", lambda: ())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        choice = rc.engine.resolve_engine("auto", n_points=5000)
    assert (choice.engine, choice.device) == ("numpy", "cpu")


def test_auto_announces_what_it_chose_when_a_device_exists(monkeypatch):
    """P3: with a GPU present the choice is announced, whichever way it went."""
    monkeypatch.setattr(engine_select, "cuda_devices", lambda: ("cuda:0",))
    monkeypatch.setattr(engine_select, "_torch_details", lambda dev: {})
    monkeypatch.setattr(engine_select, "_ANNOUNCED", set())
    with pytest.warns(rc.CaveatWarning, match="torch engine on cuda:0"):
        big = rc.engine.resolve_engine("auto", n_points=5000)
    assert (big.engine, big.device) == ("torch", "cuda:0")
    with pytest.warns(rc.CaveatWarning, match="numpy engine"):
        small = rc.engine.resolve_engine("auto", n_points=40)
    assert small.engine == "numpy"


def test_torch_never_falls_back_to_the_cpu(monkeypatch):
    """G3 of the request that motivated the engine: asking for the device and
    not getting it is an error, not a slower run."""
    monkeypatch.setattr(engine_select, "torch_available", lambda: True)
    monkeypatch.setattr(engine_select, "cuda_devices", lambda: ())
    with pytest.raises(rc.ParameterError, match="does\\s+not fall back"):
        rc.engine.resolve_engine("torch")


def test_missing_torch_names_the_extra(monkeypatch):
    monkeypatch.setattr(engine_select, "torch_available", lambda: False)
    with pytest.raises(rc.BackendUnavailable, match=r"recurra\[gpu\]"):
        rc.engine.resolve_engine("torch")


def test_engine_arguments_are_checked():
    with pytest.raises(rc.ParameterError, match="numpy engine runs on the CPU"):
        rc.engine.resolve_engine("numpy", "cuda:0")
    with pytest.raises(rc.ParameterError, match="engine must be one of"):
        rc.engine.resolve_engine("cupy")
    with pytest.raises(rc.ParameterError, match="device must be"):
        rc.engine.resolve_engine("auto", "gpu0")


# ------------------------------------------------- batch_rqa, reference engine
@pytest.mark.parametrize("theiler", [0, 1, 2, 5])
def test_each_row_is_the_single_plot_path(theiler):
    """DD-125: a row of batch_rqa is rqa(recurrence_plot(X, threshold(X)))
    with the integer seed, whatever else is in the batch."""
    X = _windows(301, count=3)
    table = rc.batch_rqa(X, target_rr=0.06, theiler=theiler, l_min=2, v_min=2,
                         rng=5, engine="numpy")
    for b in range(3):
        th = rc.threshold(X[b], target_rr=0.06, theiler=theiler, rng=5)
        ref = rc.rqa(rc.recurrence_plot(X[b], th, store="stream"), l_min=2, v_min=2)
        assert table.loc[b, "epsilon"] == float(th.value)
        assert table.loc[b, "achieved_rr"] == th.achieved_rr
        for name, value in ref.items():
            assert table.loc[b, name] == value or (np.isnan(value)
                                                   and np.isnan(table.loc[b, name])), name


@pytest.mark.requires("joblib")
def test_reference_engine_gives_the_same_table_with_processes():
    """DD-81, DD-82: worker processes change the time, not the answer."""
    X = _windows(257, count=6)
    one = rc.batch_rqa(X, rng=1, engine="numpy", n_jobs=1)
    two = rc.batch_rqa(X, rng=1, engine="numpy", n_jobs=2)
    _same_tables(one, two, "n_jobs 1 vs 2")


def test_windows_of_different_lengths_keep_their_order():
    g = np.random.default_rng(2)
    ws = [g.standard_normal((300, 3)), g.standard_normal((180, 3)),
          g.standard_normal((300, 3))]
    table = rc.batch_rqa(ws, rng=0, engine="numpy")
    assert list(table["n_points"]) == [300, 180, 300]
    single = rc.batch_rqa([ws[1]], rng=0, engine="numpy")
    assert table.loc[1, "DET"] == single.loc[0, "DET"]
    assert table.attrs["provenance"]["engine"] == "numpy"


# ------------------------------------------------- torch engine, on the CPU
@pytest.mark.requires("torch")
@pytest.mark.parametrize("metric", ["euclidean", "chebyshev", "manhattan"])
@pytest.mark.parametrize("n", [40, 300, 1157])
def test_torch_thresholds_are_numpys_to_the_last_bit(metric, n):
    """The device sorts and numpy does the arithmetic that decides epsilon, so
    epsilon and the achieved rate are identical, whether every pair is taken
    (40, 300 points) or a sample is drawn (1157)."""
    import torch

    from recurra.engine.torch_rqa import quantile_thresholds, sampled_values
    from recurra.threshold.sampling import sample_pair_indices

    for theiler in (0, 1, 5):
        X = np.random.default_rng(n + theiler).standard_normal((4, n, 3)) * 2 + 1
        i, j = sample_pair_indices(n, theiler=theiler, rng=3)
        V = sampled_values(torch.as_tensor(X), torch.as_tensor(i), torch.as_tensor(j),
                           metric=metric)
        eps, achieved, _ = quantile_thresholds(V, 0.07, metric=metric)
        for b in range(4):
            ref = rc.threshold(X[b], target_rr=0.07, theiler=theiler, metric=metric, rng=3)
            assert eps[b] == float(ref.value)
            assert achieved[b] == ref.achieved_rr


def _compare_engines(X, *, theiler, device, precision="double",
                     memories=(8.0, 0.002)) -> None:
    """Histograms count for count and every column of the table, against the
    reference engine. Equal histograms make the metrics equal at any floors,
    since both engines compute them with the same function; one set of floors
    is compared anyway."""
    windows = np.stack([X, X[::-1].copy(), X + 0.3])
    l_min, v_min, w_min = FLOORS[2]
    ref, ref_h = rc.batch_rqa(windows, theiler=theiler, l_min=l_min, v_min=v_min,
                              w_min=w_min, rng=7, engine="numpy", return_histograms=True)
    for memory in memories:                  # whole plots; bands of a few rows
        got, got_h = rc.batch_rqa(windows, theiler=theiler, l_min=l_min, v_min=v_min,
                                  w_min=w_min, rng=7, engine="torch", device=device,
                                  precision=precision, device_memory_gb=memory,
                                  return_histograms=True)
        where = f"theiler={theiler}, {precision}, memory={memory}"
        _same_tables(ref, got, where)
        for a, b in zip(ref_h, got_h, strict=True):
            for kind in ("diagonal", "vertical", "white_vertical"):
                assert np.array_equal(getattr(a, kind), getattr(b, kind)), (kind, where)
            assert a.recurrent_points == b.recurrent_points, where


@pytest.mark.requires("torch")
@pytest.mark.parametrize("signal", ["noise", "sine", "lorenz"])
@pytest.mark.parametrize("theiler", [0, 1, 2, 5])
def test_torch_engine_equals_the_reference(signal, theiler):
    """The battery that verified the CPU path -- three systems, four Theiler
    windows -- against the torch engine on the CPU, on an odd size, in one
    band and in bands of a few rows."""
    _compare_engines(_signals(601)[signal], theiler=theiler, device="cpu")


@pytest.mark.slow
@pytest.mark.requires("torch")
@pytest.mark.parametrize("signal", ["noise", "sine", "lorenz"])
@pytest.mark.parametrize("theiler", [0, 1, 2, 5])
def test_torch_engine_equals_the_reference_at_1157_points(signal, theiler):
    """The same at 1157 points, the size that exposed the figure bug of 0.25,
    where the thresholds are sampled rather than exact."""
    _compare_engines(_signals(1157)[signal], theiler=theiler, device="cpu")


@pytest.mark.requires("torch")
@pytest.mark.parametrize("metric", ["chebyshev", "manhattan"])
def test_torch_engine_equals_the_reference_for_other_metrics(metric):
    X = _windows(211, count=3)
    ref = rc.batch_rqa(X, metric=metric, rng=2, engine="numpy")
    got = rc.batch_rqa(X, metric=metric, rng=2, engine="torch", device="cpu")
    _same_tables(ref, got, metric)


def _bytes(precision):
    from recurra.engine.torch_rqa import BYTES_PER_CELL

    return BYTES_PER_CELL[precision]


@pytest.mark.requires("torch")
def test_batch_size_and_band_height_change_nothing():
    """G2, G5: one window per batch or all of them, whole plots or bands of
    three rows -- identical histograms."""
    X = _windows(389, count=5)
    runs = {
        "all at once": rc.batch_rqa(X, rng=0, engine="torch", device="cpu",
                                    return_histograms=True),
        "one by one": rc.batch_rqa(X, rng=0, engine="torch", device="cpu",
                                   batch_size=1, return_histograms=True),
        "bands of 3": rc.batch_rqa(X, rng=0, engine="torch", device="cpu",
                                   batch_size=2,
                                   device_memory_gb=389 * 3 * 2 * _bytes("mixed") / 1e9,
                                   return_histograms=True),
    }
    ref_table, ref_hists = runs.pop("all at once")
    for name, (table, hists) in runs.items():
        _same_tables(ref_table, table, name)
        for a, b in zip(ref_hists, hists, strict=True):
            for kind in ("diagonal", "vertical", "white_vertical"):
                assert np.array_equal(getattr(a, kind), getattr(b, kind)), (name, kind)
    assert runs["bands of 3"][0].attrs["provenance"]["band_rows"] == {389: 3}


@pytest.mark.requires("torch")
def test_mixed_precision_restores_the_double_decision():
    """Single precision decides in float32 and counts the cells within float32
    rounding of epsilon; mixed recomputes exactly those in float64."""
    X = _windows(600, count=3) + 50.0           # far from the origin on purpose
    double = rc.batch_rqa(X, rng=0, engine="torch", device="cpu", precision="double")
    mixed = rc.batch_rqa(X, rng=0, engine="torch", device="cpu", precision="mixed")
    single = rc.batch_rqa(X, rng=0, engine="torch", device="cpu", precision="single")
    _same_tables(double, mixed, "mixed vs double")
    prov = mixed.attrs["provenance"]
    assert prov["cells_rechecked_in_double"] == prov["cells_near_epsilon"]
    assert single.attrs["provenance"]["cells_rechecked_in_double"] == 0
    assert np.allclose(single["RR"], double["RR"], atol=1e-4)


@pytest.mark.requires("torch")
def test_torch_engine_refuses_what_it_cannot_do():
    with pytest.raises(rc.ParameterError, match="supports the metrics"):
        rc.batch_rqa(_windows(100, 2), metric="cosine", engine="torch", device="cpu")
    with pytest.raises(rc.MemoryBudgetError, match="budget"):
        rc.batch_rqa(_windows(100, 2), engine="torch", device="cpu",
                     device_memory_gb=1e-9)


# ----------------------------------------------------- torch engine, on CUDA
@pytest.mark.cuda
@pytest.mark.parametrize("signal", ["noise", "sine", "lorenz"])
@pytest.mark.parametrize("theiler", [0, 1, 2, 5])
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_cuda_engine_equals_the_reference(signal, theiler, precision):
    """The same battery on the GPU, at 1157 points, in double and in mixed
    precision."""
    _compare_engines(_signals(1157)[signal], theiler=theiler, device="cuda:0",
                     precision=precision)


@pytest.mark.cuda
def test_cuda_engine_is_deterministic():
    """G5: run twice, with PyTorch's deterministic mode on, and with batch
    sizes 1 and all: identical."""
    import torch

    X = _windows(1280, count=6)
    torch.use_deterministic_algorithms(True)
    try:
        a = rc.batch_rqa(X, rng=0, engine="torch", device="cuda:0")
        b = rc.batch_rqa(X, rng=0, engine="torch", device="cuda:0")
        c = rc.batch_rqa(X, rng=0, engine="torch", device="cuda:0", batch_size=1)
    finally:
        torch.use_deterministic_algorithms(False)
    _same_tables(a, b, "run 1 vs run 2")
    _same_tables(a, c, "batch 6 vs 1")
    assert a.attrs["provenance"]["tf32_matmul"] is False


@pytest.mark.cuda
def test_both_gpus_give_the_same_answer():
    import torch

    if torch.cuda.device_count() < 2:
        pytest.skip("needs two CUDA devices")
    X = _windows(1280, count=4)
    a = rc.batch_rqa(X, rng=0, engine="torch", device="cuda:0")
    b = rc.batch_rqa(X, rng=0, engine="torch", device="cuda:1")
    _same_tables(a, b, "cuda:0 vs cuda:1")


# ------------------------------------------- the windowed path on the engine
def _pac_space():
    from recurra import statespace as sm

    sig = rc.generate_cfc(modality="pac", duration=24.0, fs=250.0, alpha=0.8,
                          preferred_phase=np.pi / 2, snr_db=15.0, rng=42)
    rec = rc.analytic(rc.filterbank(sig.to_recording("s"),
                                    {"theta": (4, 8), "gamma": (50, 70)}),
                      sources=["theta", "gamma"])
    return sm.pac_space(rec, smooth=12.0)


@pytest.mark.requires("torch")
def test_windowed_metrics_are_the_same_on_the_torch_engine():
    """The call a study makes, windowed_recurrence(...).metrics(rqa=True),
    with the histograms computed by the torch engine: the same table, and the
    engine recorded."""
    ss = _pac_space()
    spec = rc.WindowSpec(size=4.0, overlap=0.5, unit="seconds")
    ref = rc.windowed_recurrence(ss, spec, target_rr=0.05, rng=0).metrics(
        rqa=True, engine="numpy")
    got = rc.windowed_recurrence(ss, spec, target_rr=0.05, rng=0).metrics(
        rqa=True, engine="torch", device="cpu")
    _same_tables(ref, got, "windowed metrics")
    assert got.attrs["engine"]["windows_on_device"] == len(got)
    assert ref.attrs["engine"]["engine"] == "numpy"


@pytest.mark.cuda
def test_windowed_metrics_are_the_same_on_cuda():
    ss = _pac_space()
    spec = rc.WindowSpec(size=4.0, overlap=0.5, unit="seconds")
    ref = rc.windowed_recurrence(ss, spec, target_rr=0.05, rng=0).metrics(
        rqa=True, engine="numpy")
    got = rc.windowed_recurrence(ss, spec, target_rr=0.05, rng=0).metrics(
        rqa=True, engine="torch", device="cuda:0")
    _same_tables(ref, got, "windowed metrics on cuda")


def test_mixed_equals_double_on_coordinates_far_from_epsilon():
    """The float32 band widens with the window's reach [DD-125]: two clusters
    4000 apart with epsilon of order one would put float32 rounding (about
    2.4e-4 of a coordinate) far outside a fixed 1e-4 band."""
    pytest.importorskip("torch")
    g = np.random.default_rng(0)
    X = g.standard_normal((400, 3))
    X[:200] += 2000.0
    X[200:] -= 2000.0
    W = np.stack([X, X[::-1].copy()])
    kw = dict(rng=0, engine="torch", device="cpu", return_histograms=True)
    d, hd = rc.batch_rqa(W, precision="double", **kw)
    m, hm = rc.batch_rqa(W, precision="mixed", **kw)
    assert d.equals(m)
    for a, b in zip(hd, hm, strict=True):
        for kind in ("diagonal", "vertical", "white_vertical"):
            assert np.array_equal(getattr(a, kind), getattr(b, kind))


def test_stage_profile_is_off_by_default_and_complete_when_on(monkeypatch):
    """The benchmark's --profile switch: seconds per stage in the provenance,
    nothing when it is off, and the same table either way."""
    pytest.importorskip("torch")
    import recurra.engine.torch_rqa as torch_rqa

    X = _windows(200, count=2)
    plain = rc.batch_rqa(X, rng=0, engine="torch", device="cpu")
    assert "stage_seconds" not in plain.attrs["provenance"]
    monkeypatch.setattr(torch_rqa, "PROFILE", True)
    timed = rc.batch_rqa(X, rng=0, engine="torch", device="cpu")
    stages = timed.attrs["provenance"]["stage_seconds"]
    assert {"threshold", "decide", "vertical_and_white", "diagonal"} <= set(stages)
    assert plain.equals(timed)


def test_mixed_is_the_default_precision_on_the_device():
    """DD-125: the torch engine defaults to mixed, which decides as double."""
    pytest.importorskip("torch")
    X = _windows(200, count=2)
    default = rc.batch_rqa(X, rng=0, engine="torch", device="cpu")
    assert default.attrs["provenance"]["precision"] == "mixed"
    reference = rc.batch_rqa(X, rng=0, engine="numpy", n_jobs=1)
    _same_tables(reference, default, "default precision")


# ------------------------------------ symmetry and fused decisions [DD-127]
@pytest.mark.requires("torch")
@pytest.mark.parametrize("metric", ["euclidean", "chebyshev"])
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_a_theiler_window_wider_than_a_band_changes_nothing(metric, precision):
    """The diagonals are searched in the upper half only, from the first one
    outside the Theiler band; with a window of 30 and bands of 7 rows that
    first diagonal starts several bands to the right."""
    X = _windows(301, count=3)
    ref, ref_h = rc.batch_rqa(X, theiler=30, metric=metric, rng=4, engine="numpy",
                              n_jobs=1, return_histograms=True)
    for memory in (None, 301 * 7 * _bytes(precision) / 1e9):   # one window, 7 rows
        got, got_h = rc.batch_rqa(X, theiler=30, metric=metric, rng=4, engine="torch",
                                  device="cpu", precision=precision,
                                  device_memory_gb=memory, return_histograms=True)
        _same_tables(ref, got, f"{metric}, {precision}, memory={memory}")
        for a, b in zip(ref_h, got_h, strict=True):
            for kind in ("diagonal", "vertical", "white_vertical"):
                assert np.array_equal(getattr(a, kind), getattr(b, kind)), kind
    if memory is not None:
        assert got.attrs["provenance"]["band_rows"] == {301: 7}


def _fuse_here(monkeypatch):
    """Let the fused decisions run on the CPU, with a fresh cache."""
    import recurra.engine.torch_rqa as torch_rqa

    monkeypatch.setattr(torch_rqa, "_FUSE_ON_CPU", True)
    monkeypatch.setattr(torch_rqa, "_DECIDERS", {})
    monkeypatch.setattr(torch_rqa, "_FUSE_WARNED", set())
    return torch_rqa


@pytest.mark.requires("torch")
def test_fusion_that_cannot_compile_says_so_and_gives_the_same_numbers(monkeypatch):
    import torch

    _fuse_here(monkeypatch)

    def refuse(*a, **k):
        raise RuntimeError("no compiler here")

    monkeypatch.setattr(torch, "compile", refuse)
    X = _windows(200, count=2)
    ref = rc.batch_rqa(X, rng=0, engine="numpy", n_jobs=1)
    with pytest.warns(rc.CaveatWarning, match="could not be compiled"):
        got = rc.batch_rqa(X, rng=0, engine="torch", device="cpu")
    _same_tables(ref, got, "fallback")
    prov = got.attrs["provenance"]
    assert prov["fused_decisions"] is False
    assert "no compiler here" in prov["fused_decisions_failed"][0]


@pytest.mark.requires("torch")
def test_gpu_compile_false_skips_the_attempt(monkeypatch):
    import torch

    _fuse_here(monkeypatch)
    monkeypatch.setattr(torch, "compile", lambda *a, **k: pytest.fail("compiled"))
    monkeypatch.setattr(rc.get_config(), "gpu_compile", False)
    got = rc.batch_rqa(_windows(150, count=2), rng=0, engine="torch", device="cpu")
    assert got.attrs["provenance"]["fused_decisions"] is False


@pytest.mark.slow
@pytest.mark.requires("torch")
@pytest.mark.parametrize("theiler", [0, 1, 5])
def test_fused_decisions_equal_the_reference(monkeypatch, theiler):
    """Compiled on the CPU (C++ instead of GPU kernels; tens of seconds the
    first time). Mixed precision: the fused float32 pass may round otherwise
    in the last bit, and every cell where that could matter is recomputed."""
    torch_rqa = _fuse_here(monkeypatch)
    X = _signals(601)["lorenz"]
    _compare_engines(X, theiler=theiler, device="cpu", precision="mixed")
    far = X.copy()
    far[:300] += 2000.0
    far[300:] -= 2000.0
    _compare_engines(far, theiler=theiler, device="cpu", precision="mixed",
                     memories=(8.0,))
    failed = [d.reason for d in torch_rqa._DECIDERS.values() if not d.ok]
    if failed:
        pytest.skip(f"torch.compile is not usable here: {failed[0]}")


@pytest.mark.cuda
@pytest.mark.parametrize("theiler", [0, 1, 5])
def test_cuda_fused_and_plain_decisions_agree(monkeypatch, theiler):
    """On the GPU the float32 decisions run fused; they must give the plain
    path's tables and histograms, and the fusion must actually have run."""
    X = np.stack([_signals(1157)[s] for s in ("noise", "sine", "lorenz")])
    fused, fused_h = rc.batch_rqa(X, theiler=theiler, rng=3, engine="torch",
                                  device="cuda:0", return_histograms=True)
    prov = fused.attrs["provenance"]
    assert prov["fused_decisions"], prov.get("fused_decisions_failed")
    monkeypatch.setattr(rc.get_config(), "gpu_compile", False)
    plain, plain_h = rc.batch_rqa(X, theiler=theiler, rng=3, engine="torch",
                                  device="cuda:0", return_histograms=True)
    assert plain.attrs["provenance"]["fused_decisions"] is False
    _same_tables(plain, fused, f"theiler={theiler}")
    for a, b in zip(plain_h, fused_h, strict=True):
        for kind in ("diagonal", "vertical", "white_vertical"):
            assert np.array_equal(getattr(a, kind), getattr(b, kind)), kind


# ------------------------------- joint and cross plots [DD-128, DD-129]
HIST_KINDS = ("diagonal", "vertical", "white_vertical")


def _joint_parts(n: int, dims=(2, 1), seed: int = 0):
    """Subsystems of the given dimensions from one Lorenz trajectory and a
    sine, three windows each (the trajectory, reversed, shifted)."""
    g = np.random.default_rng(seed)
    lor = rc.lorenz(n, dt=0.01, transient=10.0)
    t = np.arange(n) / 200.0
    pool = np.column_stack([lor, np.sin(2 * np.pi * 3 * t), np.cos(2 * np.pi * 3 * t)])
    out, start = [], 0
    for d in dims:
        X = pool[:, start:start + d] + 0.05 * g.standard_normal((n, d))
        out.append(np.stack([X, X[::-1].copy(), X + 0.3]))
        start = (start + d) % 3
    return out


def _cross_pair(n1: int, n2: int, d: int = 2, seed: int = 0):
    """x from a Lorenz trajectory; y the same trajectory 7 samples later, noisy
    and moved 5 units away, so a wrong centring cannot go unnoticed."""
    g = np.random.default_rng(seed)
    lor = rc.lorenz(max(n1, n2) + 7, dt=0.01, transient=10.0)[:, :d]
    x = lor[:n1]
    y = lor[7:7 + n2] + 0.02 * g.standard_normal((n2, d)) + 5.0
    X = np.stack([x, x[::-1].copy(), x + 0.3])
    Y = np.stack([y, y[::-1].copy(), y - 0.2])
    return X, Y


def _compare_kind(kind, trajs, *, device="cpu", precision="mixed", memories=(8.0,),
                  batch_sizes=(None,), **kw):
    """Tables and histograms against the reference engine, count for count."""
    l_min, v_min, w_min = FLOORS[2]
    common = dict(kind=kind, sources=trajs[1:], l_min=l_min, v_min=v_min, w_min=w_min,
                  rng=7, return_histograms=True, **kw)
    ref, ref_h = rc.batch_rqa(trajs[0], engine="numpy", n_jobs=1, **common)
    for memory in memories:
        for size in batch_sizes:
            got, got_h = rc.batch_rqa(trajs[0], engine="torch", device=device,
                                      precision=precision, device_memory_gb=memory,
                                      batch_size=size, **common)
            where = f"{kind}, {precision}, memory={memory}, batch={size}, {kw}"
            _same_tables(ref, got, where)
            for a, b in zip(ref_h, got_h, strict=True):
                for h in HIST_KINDS:
                    assert np.array_equal(getattr(a, h), getattr(b, h)), (h, where)
                assert a.recurrent_points == b.recurrent_points, where
                assert a.considered_points == b.considered_points, where
    return ref, got


def test_each_joint_row_is_the_joint_plot_path():
    """kind='jrp' on the reference engine is joint_recurrence_plot itself:
    thresholds, histograms, each subsystem's rate and the ratio."""
    P, A = _joint_parts(211)
    table, hists = rc.batch_rqa(P, kind="jrp", sources=[A], theiler=2, rng=4,
                                engine="numpy", n_jobs=1, return_histograms=True)
    for b in range(3):
        j = rc.joint_recurrence_plot([P[b], A[b]], theiler=2, rng=4)
        h = j.line_histogram()
        for k in HIST_KINDS:
            assert np.array_equal(getattr(h, k), getattr(hists[b], k))
        rates = j.subsystem_rates()
        assert table.loc[b, "rr_subsystem_0"] == rates[0]
        assert table.loc[b, "rr_subsystem_1"] == rates[1]
        assert table.loc[b, "independence_ratio"] == j.independence_ratio()
        assert table.loc[b, "epsilon_subsystem_1"] == j.thresholds[1].scalar
        assert table.loc[b, "RR"] == j.recurrence_rate()


def test_each_cross_row_is_the_cross_plot_path_and_crqa():
    """kind='crp' with profile=True is cross_recurrence_plot plus crqa, also
    for trajectories of different lengths."""
    X, Y = _cross_pair(211, 157)
    table, hists = rc.batch_rqa(X, kind="crp", sources=[Y], rng=4, profile=True,
                                engine="numpy", n_jobs=1, return_histograms=True)
    for b in range(3):
        c = rc.cross_recurrence_plot(X[b], Y[b], rng=4)
        h = c.line_histogram()
        for k in HIST_KINDS:
            assert np.array_equal(getattr(h, k), getattr(hists[b], k))
        v = rc.crqa(c)
        for k, value in v.items():
            assert table.loc[b, k] == value or (np.isnan(value) and np.isnan(table.loc[b, k]))
    assert (table["n_rows"] == 211).all() and (table["n_cols"] == 157).all()


def test_fixed_epsilons_per_subsystem_and_for_a_cross_plot():
    P, A = _joint_parts(150)
    table = rc.batch_rqa(P, kind="jrp", sources=[A], epsilon=(0.8, 0.3), rng=1,
                         engine="numpy", n_jobs=1)
    j = rc.joint_recurrence_plot(
        [P[0], A[0]],
        [rc.threshold(P[0], mode="fixed", value=0.8, rng=1),
         rc.threshold(A[0], mode="fixed", value=0.3, rng=1)])
    assert table.loc[0, "RR"] == j.recurrence_rate()
    assert table.loc[0, "achieved_rr_subsystem_1"] == j.thresholds[1].achieved_rr
    X, Y = _cross_pair(150, 150)
    cross = rc.batch_rqa(X, kind="crp", sources=[Y], epsilon=1.5, rng=1,
                         engine="numpy", n_jobs=1)
    th = rc.cross_threshold(X[0], Y[0], mode="fixed", value=1.5, rng=1)
    assert cross.loc[0, "achieved_rr"] == th.achieved_rr


def test_joint_and_cross_inputs_are_checked():
    P, A = _joint_parts(120)
    X, Y = _cross_pair(120, 100)
    with pytest.raises(rc.ParameterError, match="no Theiler window"):
        rc.batch_rqa(X, kind="crp", sources=[Y], theiler=1, engine="numpy")
    with pytest.raises(rc.ParameterError, match="profile=True is for cross"):
        rc.batch_rqa(P, kind="jrp", sources=[A], profile=True, engine="numpy")
    with pytest.raises(rc.ParameterError, match="common time base"):
        rc.batch_rqa(P, kind="jrp", sources=[A[:, :100]], engine="numpy")
    with pytest.raises(rc.ParameterError, match="same phase space"):
        rc.batch_rqa(X, kind="crp", sources=[Y[:, :, :1]], engine="numpy")
    with pytest.raises(rc.ParameterError, match="exactly 2"):
        rc.batch_rqa(X, kind="crp", sources=[Y, Y], engine="numpy")
    with pytest.raises(rc.ParameterError, match="epsilons for 2"):
        rc.batch_rqa(P, kind="jrp", sources=[A], epsilon=(1.0, 1.0, 1.0), engine="numpy")
    # theiler=None is the window it always was for recurrence plots
    W = _windows(150, count=2)
    assert rc.batch_rqa(W, rng=0, engine="numpy").equals(
        rc.batch_rqa(W, theiler=1, rng=0, engine="numpy"))


def test_a_generator_gives_every_subsystem_the_same_drawn_seed():
    """With a generator, one integer per window length, shared by every
    subsystem: each row is joint_recurrence_plot with that integer [DD-128]."""
    P, A = _joint_parts(150)
    table = rc.batch_rqa(P, kind="jrp", sources=[A], rng=np.random.default_rng(5),
                         engine="numpy", n_jobs=1)
    seed = int(np.random.default_rng(5).integers(0, 2**63 - 1))
    j = rc.joint_recurrence_plot([P[2], A[2]], rng=seed)
    assert table.loc[2, "epsilon_subsystem_0"] == j.thresholds[0].scalar
    assert table.loc[2, "independence_ratio"] == j.independence_ratio()


@pytest.mark.requires("torch")
@pytest.mark.parametrize("dims", [(2, 1), (1, 1), (3, 2)])
@pytest.mark.parametrize("theiler", [0, 1, 5])
def test_torch_joint_plots_equal_the_reference(dims, theiler):
    """Each part decided with its own epsilon, dimension and band; the AND
    searched as one symmetric plot [DD-128]. Whole plots and bands of 3 rows."""
    _compare_kind("jrp", _joint_parts(211, dims), theiler=theiler,
                  memories=(8.0, 211 * 3 * (_bytes("mixed") + 4) / 1e9))


@pytest.mark.requires("torch")
@pytest.mark.parametrize("metric", ["chebyshev", "manhattan"])
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_torch_joint_plots_equal_the_reference_for_every_metric(metric, precision):
    _compare_kind("jrp", _joint_parts(211), theiler=1, metric=metric,
                  precision=precision)


@pytest.mark.requires("torch")
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("sizes", [(211, 211), (211, 157), (157, 211)])
def test_torch_cross_plots_equal_the_reference(d, sizes):
    """Two passes: x against y for the right diagonals, y against x for the
    columns and the left diagonals [DD-129]. Whole plots and bands of 3 rows;
    the profile columns too."""
    _compare_kind("crp", list(_cross_pair(*sizes, d=d)), profile=True,
                  memories=(8.0, max(sizes) * 3 * _bytes("mixed") / 1e9))


@pytest.mark.requires("torch")
@pytest.mark.parametrize("metric", ["euclidean", "chebyshev", "manhattan"])
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_torch_cross_plots_equal_the_reference_for_every_metric(metric, precision):
    _compare_kind("crp", list(_cross_pair(150, 173)), metric=metric,
                  precision=precision, profile=True)


@pytest.mark.requires("torch")
def test_batch_size_and_bands_change_nothing_for_joint_and_cross_plots():
    P, A = _joint_parts(173)
    _compare_kind("jrp", [P, A], theiler=2, batch_sizes=(1, 2, 3),
                  memories=(8.0, 173 * 7 * (_bytes("mixed") + 4) / 1e9))
    _compare_kind("crp", list(_cross_pair(173, 131)), batch_sizes=(1, 2, 3),
                  memories=(8.0, 173 * 7 * _bytes("mixed") / 1e9))


@pytest.mark.requires("torch")
@pytest.mark.parametrize("metric", ["euclidean", "chebyshev", "manhattan"])
@pytest.mark.parametrize("n_parts", [2, 3])
def test_each_subsystem_gets_its_own_band_near_epsilon(metric, n_parts):
    """Mixed precision with one subsystem 4000 units wide and the others of
    order one: a band shared from a narrow part would leave float32 decisions
    of the wide part unchecked. Mixed equals double, cell for cell."""
    P, A = _joint_parts(301)
    far = A.copy()
    far[:, :150] += 2000.0
    far[:, 150:] -= 2000.0
    others = [far] if n_parts == 2 else [P[:, :, :1] * 0.5, far]
    kw = dict(kind="jrp", sources=others, rng=0, engine="torch", device="cpu",
              metric=metric, return_histograms=True)
    double, hd = rc.batch_rqa(P, precision="double", **kw)
    mixed, hm = rc.batch_rqa(P, precision="mixed", **kw)
    _same_tables(double, mixed, "far subsystem")
    by_part = mixed.attrs["provenance"]["cells_rechecked_by_subsystem"]
    assert by_part[-1] > by_part[0]


@pytest.mark.requires("torch")
def test_single_precision_joint_and_cross_plots_stay_close():
    P, A = _joint_parts(211)
    X, Y = _cross_pair(211, 211)
    for kind, first, src in (("jrp", P, [A]), ("crp", X, [Y])):
        single = rc.batch_rqa(first, kind=kind, sources=src, rng=0, engine="torch",
                              device="cpu", precision="single")
        double = rc.batch_rqa(first, kind=kind, sources=src, rng=0, engine="torch",
                              device="cpu", precision="double")
        assert single.attrs["provenance"]["cells_rechecked_in_double"] == 0
        assert np.allclose(single["RR"], double["RR"], atol=1e-4)


@pytest.mark.parametrize("engine", ["numpy", "torch"])
def test_a_cross_plot_of_a_trajectory_with_itself_is_its_recurrence_plot(engine):
    """At the same epsilon and with no Theiler window, CR(x, x) = R(x)."""
    if engine == "torch":
        pytest.importorskip("torch")
    X = _windows(173, count=3)
    kw = dict(epsilon=2.0, rng=0, engine=engine, return_histograms=True)
    if engine == "torch":
        kw["device"] = "cpu"
    _, cross = rc.batch_rqa(X, kind="crp", sources=[X], **kw)
    _, plain = rc.batch_rqa(X, theiler=0, **kw)
    for a, b in zip(cross, plain, strict=True):
        for k in HIST_KINDS:
            assert np.array_equal(getattr(a, k), getattr(b, k)), k


@pytest.mark.parametrize("engine", ["numpy", "torch"])
def test_a_delayed_copy_puts_a_full_diagonal_at_the_delay(engine):
    """y_j = x_(j - 9): every cell (i, i + 9) is a distance of exactly zero,
    so diagonal +9 is one line of N - 9 cells and the profile peaks there,
    with density 1: x leads by 9 samples."""
    if engine == "torch":
        pytest.importorskip("torch")
    n, tau = 240, 9
    x = rc.lorenz(n, dt=0.01, transient=10.0)[:, :2]
    y = np.roll(x, tau, axis=0)
    kw = dict(kind="crp", sources=[y[None]], rng=0, profile=True, engine=engine,
              return_histograms=True)
    if engine == "torch":
        kw["device"] = "cpu"
    table, (h,) = rc.batch_rqa(x[None], **kw)
    assert h.diagonal[n - tau] >= 1
    assert table.loc[0, "peak_offset"] == tau
    assert table.loc[0, "peak_density"] == 1.0
    assert table.loc[0, "profile_asymmetry"] > 0


@pytest.mark.parametrize("engine", ["numpy", "torch"])
def test_independent_subsystems_have_a_ratio_near_one(engine):
    """Two independent noises recur independently: the ratio sits near its
    base, which DD-54 measured at 0.983 +- 0.053 with 400 points."""
    if engine == "torch":
        pytest.importorskip("torch")
    g = np.random.default_rng(11)
    a = g.standard_normal((4, 400, 2))
    b = g.standard_normal((4, 400, 1))
    kw = {"device": "cpu"} if engine == "torch" else {"n_jobs": 1}
    table = rc.batch_rqa(a, kind="jrp", sources=[b], rng=3, engine=engine, **kw)
    assert 0.85 < table["independence_ratio"].mean() < 1.15


@pytest.mark.requires("torch")
def test_coupling_raises_the_independence_ratio_on_both_engines():
    """An amplitude that follows the phase recurs when the phase does: the
    ratio grows with the coupling, and the device gives the reference's."""
    g = np.random.default_rng(2)
    n = 400
    phase = 2 * np.pi * 4 * np.arange(n) / 200.0
    circle = np.column_stack([np.cos(phase), np.sin(phase)])
    ratios = []
    for alpha in (0.0, 0.3, 0.9):
        amps = np.stack([(1 + alpha * np.cos(phase) + 0.3 * g.standard_normal(n))[:, None]
                         for _ in range(3)])
        circles = np.stack([circle + 0.05 * g.standard_normal((n, 2)) for _ in range(3)])
        ref, _ = _compare_kind("jrp", [circles, amps], theiler=1)
        ratios.append(ref["independence_ratio"].mean())
    assert ratios[0] < ratios[1] < ratios[2]


@pytest.mark.requires("torch")
@pytest.mark.parametrize("kind", ["jrp", "crp"])
def test_windowed_joint_and_cross_metrics_on_the_device(kind):
    """Path 2: metrics() of a windowed joint or cross analysis sends every
    window to the device and returns the CPU's table, rates and ratio
    included [DD-128, DD-129]."""
    g = np.random.default_rng(2)
    lor = rc.lorenz(1500, dt=0.01, transient=10.0)
    P = lor[:, :2] + 0.05 * g.standard_normal((1500, 2))
    other = (lor[:, 2:] if kind == "jrp" else np.roll(P, 9, axis=0) + 3.0)
    wr = rc.windowed_recurrence(P, 5, kind=kind, sources=[other], target_rr=0.05, rng=3,
                                **({"theiler": 2} if kind == "jrp" else {}))
    cpu = wr.metrics(rqa=True, engine="numpy")
    dev = wr.metrics(rqa=True, engine="torch", device="cpu", recompute=True)
    assert dev.attrs["engine"]["windows_on_device"] == 5
    _same_tables(cpu, dev, kind)


@pytest.mark.slow
@pytest.mark.requires("torch")
@pytest.mark.parametrize("n", [37, 601, 1280])
@pytest.mark.parametrize("dims", [(2, 1), (1, 1), (3, 2)])
@pytest.mark.parametrize("theiler", [0, 1, 2, 5, 30])
def test_torch_joint_battery(n, dims, theiler):
    """The battery of the request (sizes, dimensions, Theiler windows up to
    30, wider than a band of 7 rows), in mixed precision."""
    if theiler >= n // 2:
        pytest.skip("window wider than half the plot")
    _compare_kind("jrp", _joint_parts(n, dims), theiler=theiler,
                  memories=(8.0, n * 7 * (_bytes("mixed") + 4) / 1e9))


@pytest.mark.slow
@pytest.mark.requires("torch")
@pytest.mark.parametrize("sizes", [(37, 37), (1157, 1157), (1280, 1280), (211, 157)])
@pytest.mark.parametrize("d", [1, 2, 3])
@pytest.mark.parametrize("precision", ["double", "mixed"])
def test_torch_cross_battery(sizes, d, precision):
    _compare_kind("crp", list(_cross_pair(*sizes, d=d)), precision=precision,
                  profile=True, memories=(8.0, max(sizes) * 7 * _bytes(precision) / 1e9))


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("theiler", [0, 1, 5])
def test_cuda_joint_plots_equal_the_reference(precision, theiler):
    _compare_kind("jrp", _joint_parts(1157, (2, 1)), device="cuda:0",
                  precision=precision, theiler=theiler)
    _compare_kind("jrp", _joint_parts(601, (1, 1)), device="cuda:0",
                  precision=precision, theiler=theiler)


@pytest.mark.cuda
@pytest.mark.parametrize("precision", ["double", "mixed"])
@pytest.mark.parametrize("sizes", [(1157, 1157), (211, 157)])
def test_cuda_cross_plots_equal_the_reference(precision, sizes):
    _compare_kind("crp", list(_cross_pair(*sizes)), device="cuda:0",
                  precision=precision, profile=True)


@pytest.mark.cuda
def test_cuda_joint_and_cross_plots_are_deterministic_and_card_independent():
    import torch

    from recurra.engine import cuda_devices

    P, A = _joint_parts(601)
    X, Y = _cross_pair(601, 601)
    runs = []
    torch.use_deterministic_algorithms(True)
    try:
        for dev in ("cuda:0", "cuda:0") + (("cuda:1",) if len(cuda_devices()) > 1 else ()):
            runs.append((rc.batch_rqa(P, kind="jrp", sources=[A], rng=1, engine="torch",
                                      device=dev),
                         rc.batch_rqa(X, kind="crp", sources=[Y], rng=1, engine="torch",
                                      device=dev, profile=True)))
    finally:
        torch.use_deterministic_algorithms(False)
    for joint, cross in runs[1:]:
        _same_tables(runs[0][0], joint, "joint, repeated or other card")
        _same_tables(runs[0][1], cross, "cross, repeated or other card")


@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["jrp", "crp"])
def test_cuda_windowed_joint_and_cross_metrics(kind):
    g = np.random.default_rng(2)
    lor = rc.lorenz(3000, dt=0.01, transient=10.0)
    P = lor[:, :2] + 0.05 * g.standard_normal((3000, 2))
    other = (lor[:, 2:] if kind == "jrp" else np.roll(P, 9, axis=0) + 3.0)
    wr = rc.windowed_recurrence(P, 6, kind=kind, sources=[other], target_rr=0.05, rng=3)
    cpu = wr.metrics(rqa=True, engine="numpy")
    dev = wr.metrics(rqa=True, engine="torch", device="cuda:0", recompute=True)
    assert dev.attrs["engine"]["windows_on_device"] == 6
    _same_tables(cpu, dev, kind)
