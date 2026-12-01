<picture><source media="(prefers-color-scheme: dark)" srcset="_static/recurra-mark-dark.svg"><img alt="recurra" src="_static/recurra-mark.svg" width="56" align="right"></picture>

# Installation and first run

Aimed at running `recurra` from Spyder on a local machine. Everything here
also works from a plain terminal or a notebook.

---

## 1. Requirements

- Python **3.10 or newer**
- The core needs only `numpy>=1.24`, `scipy>=1.10` and `pandas>=1.5` — all of
  which an Anaconda distribution from 2023 onwards already satisfies, so
  installing does not upgrade anything (see section 9)
- Figures need `matplotlib` (install it: every plotting call raises a clear
  error naming the missing extra otherwise)

Check what you have:

```python
import sys; print(sys.version)
```

---

## 2. Install

To use a released version without the source, install it straight from
GitHub, pinned to its tag (this is the form to put in an analysis project's
requirements, so that the analysis can be reproduced later):

```bash
pip install "recurra[viz] @ git+https://github.com/IgnacioRodro/recurra.git@v0.27.0"
```

To work with the source, get it from GitHub (`git clone`, or **Code →
Download ZIP** and unzip) somewhere stable — **not** inside a synced folder
that rewrites files, and not inside the folder you will run scripts from, to
avoid shadowing. Then, from a terminal (Anaconda Prompt on Windows):

```bash
cd path/to/recurra
pip install -e ".[dev,viz]"
```

`-e` (editable) means the installed package points at the source, so any edit
takes effect on the next kernel restart without reinstalling.

### If you use conda environments

```bash
conda create -n recurra python=3.11 numpy scipy pandas matplotlib spyder-kernels
conda activate recurra
cd path/to/recurra
pip install -e ".[dev,viz]"
```

Then point Spyder at that environment: **Tools → Preferences → Python
interpreter → Use the following interpreter**, and select the `python`
executable inside the environment. Spyder needs `spyder-kernels` installed in
that environment, which the command above does.

### Without installing

If you would rather not install anything, add the source directory to the path
at the top of each script:

```python
import sys
sys.path.insert(0, r"C:\path\to\recurra\src")   # adjust
import recurra as rc
```

This works but skips the dependency check, so make sure `numpy`, `scipy`,
`pandas` and `matplotlib` are present.

---

## 2b. Installing into the interpreter Spyder actually uses

The commonest installation failure is `ModuleNotFoundError: No module named
'recurra'` right after a `pip install` that appeared to succeed: the package
went into one interpreter and Spyder is running another.

First find out which interpreter Spyder is using, from its console:

```python
import sys
print(sys.executable)
print(sys.version)
```

Then install into **that** interpreter, driving pip from it directly so there
is no ambiguity about which pip runs:

```python
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-e",
                r"C:\path\to\recurra"])
```

Restart the kernel afterwards (Ctrl+.). Nothing installed while a kernel was
running is visible to it until it restarts.

If `sys.version` reports **3.9 or older**, the install will have failed with a
`requires-python` message that is easy to miss in the scroll. Create a newer
environment as in section 2.


---

## 9. Verified environments

The dependency floors in `pyproject.toml` are a claim about what works, so
they are checked rather than assumed. On every push, CI runs the fast suite:

| Job | Python | numpy, scipy, pandas | Platforms |
|---|---|---|---|
| `minimum-versions` | 3.10 | exactly the floors: 1.24, 1.10, 1.5 | Linux |
| `test` | 3.10, 3.11, 3.12, 3.13, 3.14 | current releases | Linux, macOS, Windows |
| `core-only` | 3.12 | current releases, no optional extra | Linux |

The slow validation suite runs weekly and on demand (`slow.yml`). The versions
between the floors and the current releases are not each tested, but the
library uses no API that changed across them; if that stops being true, one of
these jobs shows it rather than a user discovering it.

**Practical consequence:** an Anaconda base environment from 2023 (Python
3.10, pandas 1.5) needs **no package upgrades**. Installing there will not
touch numpy, scipy or pandas.

---

## 3. Verify

Restart the kernel first (**Consoles → Restart kernel**, or Ctrl+.), then:

```python
import recurra as rc
print(rc.__version__)
print(rc.doctor())
```

Expected (the first line shows the version you installed):

```
recurra 0.27.0
  OK  numpy
  OK  scipy
  OK  pandas
  --  scikit-learn
  OK  matplotlib
  ...
```

Lines marked `--` are optional backends that are not installed. The core runs
without any of them; each extra (`io`, `ml`, `viz`, `parallel`) enables the
functions that need it, and a missing one raises `BackendUnavailable` naming
the extra to install.

Run the test suite from a terminal (not from Spyder):

```bash
cd path/to/recurra
pytest -q
```

Every test should pass. `pytest -m "not slow"` runs the fast ones; on a
laptop that takes about ten minutes, on a slower machine up to forty. The EDF
reader tests need the `io` extra (`pyedflib`) and are skipped without it, as
are other tests whose optional backend is missing (`-rs` lists them).
`pytest -m slow` runs the slow ones, which regenerate corpora to re-derive
measured findings and take much longer.

---

## 4. Figures in Spyder

The library calls `matplotlib.use("Agg", force=False)`. The `force=False` is
deliberate: if Spyder has already set its own backend, that backend is kept and
figures appear inline as usual. You do not need to do anything.

If figures do not appear:

- **Tools → Preferences → IPython console → Graphics → Backend → Inline**
  (or `Automatic` for separate windows)
- Restart the kernel

Every plotting function **returns** a `Figure` and writes nothing. Saving is a
separate, explicit step:

```python
fig = rc.plot_recurrence(rm)      # appears inline in Spyder
rc.save_figure(fig, "rp.png")     # writes to the configured output directory
```

Note that `save_figure` closes the figure by default. Pass `close=False` to
keep it on screen.

---

## 5. Where the output goes

```python
rc.set_config(output_dir="results")     # created if missing, relative to cwd
```

In Spyder the working directory is shown in the top-right corner and is often
not what you expect. Use an absolute path if in doubt:

```python
rc.set_config(output_dir=r"C:\work\recurra_results")
```

Every exported table writes three files: the table, `*_environment.csv` and,
where applicable, `*_provenance.csv`.

---

## 6. Running the examples

The example scripts are ordinary Python files:

```bash
python examples/example_01_pipeline.py
python examples/example_02_statespace.py
python examples/example_03_recurrence.py
python examples/example_04_windowed.py
python examples/example_05_comparability.py
```

To run them all in sequence with a summary of what each produced:

```bash
python examples/run_all.py
```

Nothing is generated until you run something: the package ships with no output
directory. It is created on first use.

`examples/example_06_cookbook.py` is different: it is split into Spyder
**cells** with `# %%` markers. Open it in Spyder and run cells one at a time
with **Ctrl+Enter**, or the whole file with **F5**. Each cell is a short,
self-contained recipe, and the file covers every command and configuration in
the library.

---

## 7. Common problems

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: recurra` | wrong interpreter, or kernel started before install | see section 2b: check `sys.executable`, install with `sys.executable -m pip`, restart the kernel |
| Install seemed to work but the import fails | Python 3.9 or older; `requires-python` error missed in the scroll | check `sys.version`, create a 3.10+ environment |
| `RuntimeWarning: _imaging extension was built for another version` | Pillow mixed between conda and pip | `conda install -c conda-forge --force-reinstall pillow`, or a clean environment |
| Long `autoreload of ... failed` tracebacks | Spyder's UMR reloading a broken package | fix that package; the tracebacks are a symptom |
| `BackendUnavailable: backend 'matplotlib' ...` | matplotlib missing | `pip install matplotlib` |
| Figures do not appear | backend set to Agg by something else | **Preferences → IPython console → Graphics → Inline**, restart kernel |
| Edits to the source have no effect | kernel holds the old module | restart the kernel (Ctrl+.) |
| `MemoryBudgetError` | the matrix does not fit the declared budget | `rc.set_config(memory_budget_gb=8)`, or `store="none"`, or window the record |
| Warnings about tail ratio or dominant blocks | the library telling you something real | read them; see `docs/DESIGN_DECISIONS.md` DD-02 and DD-28 |
| Output files not where expected | Spyder's working directory | set an absolute `output_dir` |

### Pillow built for a different version

```
RuntimeWarning: The _imaging extension was built for another version of Pillow
Core version: 9.4.0
Pillow version: 12.3.0
```

followed by `autoreload of PIL.Image failed`. This is a damaged Pillow
install, usually from pip putting a wheel on top of a conda build or the
reverse. The compiled extension and the Python package no longer match.

It does **not** affect the core of the library: numpy, scipy and pandas are
untouched, so thresholds, recurrence structures and metrics all work. But
matplotlib writes PNG through Pillow, so `save_figure` will fail.

```bash
conda install -c conda-forge --force-reinstall pillow
```

If that does not settle it, the environment has mixed package managers more
generally and the quickest route is a clean environment (section 2), letting
conda provide the compiled dependencies and pip provide only `recurra`:

```bash
conda create -n recurra python=3.11 numpy scipy pandas matplotlib pillow spyder-kernels
conda activate recurra
cd path/to/recurra
pip install -e ".[dev]"
```

Mixing the two managers for the same binary package is what causes this in the
first place, so it is worth keeping the split clean.

### Spyder's autoreload is noisy about a broken package

Long `autoreload of ... failed` tracebacks are a *symptom*, not the cause:
Spyder's user module reloader tries to reload a package that cannot import.
Fix the underlying package. To quieten it meanwhile, **Tools → Preferences →
Python interpreter → User Module Reloader → uncheck "Enable UMR"**, then
restart the kernel. Note that with UMR off you must restart the kernel to pick
up edits to the library source.

### Many warnings during a run

Messages such as

```
UserWarning: statespace: phase channel 'phase_theta' chosen as slowest (6 Hz)
UserWarning: statespace: block 'amp_gamma' has a much heavier tail than the others
```

are **not errors**. They are the library reporting what it did without being
asked: which channel it picked, a block that dominates the geometry, records
that are not comparable. During real analysis they are worth reading.

They carry their own category, so you can quieten the library without going
deaf to numpy and scipy [DD-46]:

```python
import warnings
import recurra as rc
warnings.simplefilter("ignore", rc.RecurraWarning)        # all of ours
warnings.simplefilter("ignore", rc.InferenceWarning)      # only one kind
```

The test suite already filters them through `pyproject.toml`, so `pytest`
output is clean.

Turning them off at the source is possible but not recommended, since the
choice stops being announced anywhere except the provenance trail:

```python
rc.set_config(warn_on_caveat=False)
```

---

## 8. Minimal first run

```python
import numpy as np
import recurra as rc
from recurra import statespace as sm

sig = rc.generate_cfc(modality="pac", duration=20.0, fs=500.0, alpha=0.8,
                      preferred_phase=np.pi/2, snr_db=15.0, seed=42)
rec = rc.analytic(rc.filterbank(sig.to_recording("sub01"),
                                {"theta": (4, 8), "gamma": (50, 70)}),
                  sources=["theta", "gamma"])
ss = sm.pac_space(rec, smooth=8.0).subsample(max_points=1500)
th = rc.threshold(ss, target_rr=0.05, theiler=1, rng=0)
rm = rc.recurrence_plot(ss, th, theiler=1)

print(rm.summary())
rc.plot_recurrence(rm)
```

## 10. The GPU engine [DD-125]

recurra computes on a GPU through PyTorch when one is there: with
`engine="auto"`, the default of `batch_rqa` and of `metrics()`, it uses the
first CUDA device PyTorch can see and says so once; without one it uses the
CPU. Nothing else changes, and the results are the same.

**Which PyTorch.** PyTorch publishes a build per CUDA version, and the right
one is set by the NVIDIA driver. Run `nvidia-smi`: the top right corner says
`CUDA Version: 13.0` (for example), the newest CUDA the driver supports.
Install the PyTorch build for that version or an older one, *before*
recurra, from PyTorch's own index:

```bash
nvidia-smi                                                   # e.g. CUDA Version: 13.0
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install "recurra[gpu]"          # or, from the source: pip install -e ".[all,dev]"
```

The index names are `cu126`, `cu128`, `cu130`, `cu132`, ... and pytorch.org
lists the current ones. `pip install "recurra[gpu]"` alone also works: it
takes PyTorch's default build from PyPI, which suits a recent driver.

**Check it.** `recurra doctor` lists the CUDA devices, their memory, and what
`engine="auto"` will choose:

```
  torch 2.15.0+cu130, built for CUDA 13.0
  cuda:0: NVIDIA GeForce RTX 3090, 25.4 GB, 25.1 GB free
  cuda:1: NVIDIA GeForce RTX 3090, 25.4 GB, 25.1 GB free
  engine='auto' -> torch on cuda:0 (a CUDA device is available)
```

**Two GPUs, and the CPU workers.** One call uses one device. To use two, run
two processes, each with its own device: `device="cuda:1"` in the second, or
`CUDA_VISIBLE_DEVICES=1` before starting it (the device it sees is then
`cuda:0`). On the GPU, `n_jobs` is not used. On the CPU the batch functions
already use one worker process per physical core when the batch is large
enough (they say so once) [DD-126]; a second hardware thread per core gave
nothing for this work [DD-82]. To keep a shared machine partly free, pass a
smaller `n_jobs` or set it once with `rc.set_config(n_jobs=8)`.

**Memory.** The engine sizes its batches to `Config.gpu_memory_budget_gb`
(8 GB by default) or to `device_memory_gb=` in the call, and refuses with the
numbers rather than run out of memory.

**The first call is slower.** On a CUDA device the engine compiles its
float32 decisions into one GPU kernel with `torch.compile` [DD-127], which
takes from a few seconds to a minute the first time a metric and dimension are
used in a process. PyTorch keeps what it compiled on disk, but every new
process pays most of it again: on an RTX 3090 the first call of a process
took about 9 s for a recurrence plot and 8 to 12 s for a joint plot, even
after another process had compiled the same kernels [DD-128]. Later calls in the same process do not pay it, whatever
their batch size or window length, so start one process per GPU and give it
many windows. The Linux builds of PyTorch include
the compiler it needs (Triton). Where it is missing or fails, the engine says
so once and decides without the fused kernel: slower, with the same numbers.
`rc.set_config(gpu_compile=False)` skips the attempt.

## 11. Running the GPU tests

The tests marked `cuda` need a CUDA device and are skipped everywhere else,
continuous integration included. On a machine with a GPU, in an environment
with PyTorch and recurra installed from the source:

```bash
cd recurra
python -m pytest -m cuda -rs            # the GPU battery: equivalence, determinism, both GPUs
python -m pytest tests/test_engine.py   # the whole engine suite, CPU and GPU
python -m pytest -m "not slow" -n 20    # and the fast suite, as before
```

`-rs` lists what was skipped and why: with one GPU, the test that compares
two devices is skipped. Then the benchmark, which writes a CSV file:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python tools/benchmark_engine.py --engines numpy torch --jobs 1 20 \
  --devices cuda:0 --out benchmark_gpu.csv
```

Two variants answer the questions that remain open. With small windows,
`--sizes 128 256 384 512 768 1024`, it shows where the GPU starts to beat the
CPU cores, which is what `engine="auto"` uses (`AUTO_MIN_POINTS`). With
`--profile`, each GPU line is followed by the seconds spent in each stage
(thresholds, decisions, each kind of line, copying back), which shows what is
worth optimising; it waits for the device at every stage, so it runs a little
slower than without it. With `--fusion both`, each GPU measurement is made
with the fused decisions and without them, to show what the fusion is worth on
the card. `--kinds rp jrp crp` measures joint and cross plots as well
(`--jrp-dims 2 1` and `--crp-dim 2` by default).
