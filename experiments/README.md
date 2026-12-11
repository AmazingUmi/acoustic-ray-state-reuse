# Experiment Suite

This directory contains the Python driver, configuration, scene generators, verification checks, timing harness, and unit tests used to reproduce the numerical verification and performance benchmarks in the paper.

## Architecture

Experiments are split into two decoupled layers under `<root>/latest/<profile>/`:

1. `baseline/` (official BELLHOP layer): built once from the unpacked Acoustics Toolbox (`at_2026_10_27/at`) using `gfortran -O2 -ffp-contract=off -std=gnu` into an isolated build workspace. Produces the single-frequency SHD/ARR reference outputs and official timing records shared across all tasks.
2. `work/`, `records/`, `results/` (solver layer): builds `swift_ray_grid` and `swift_ray_batch` from `solver/` into an isolated build workspace, screens environment admission (`s0-screening`), executes verification and timed runs in randomized blocks (1 warm-up + 5 measured blocks in `full`, 3 blocks for parameter calibration), and exports JSON/CSV summaries into `results/{data,tables}/`.

Execution order: `baseline` -> `screen` -> `run` -> `export` (followed optionally by `q6` subtasks).

## Task Manifest and Paper Mapping

### Core Suite (`make run`, `RUN_ORDER`)

| Task ID | Description | Paper correspondence |
| :--- | :--- | :--- |
| `s0-screening` | Scene admission probes across the 17 Acoustics Toolbox environments and performance waveguides (`make screen`) | Sec. IV.B (admission / exclusion of `block-bottom`) |
| `q1-grid-consistency` | Grid bitwise checks among strategies and tolerance checks against BELLHOP (17 AT environments + 2 waveguides, 8 frequencies) | Sec. V.A, Table VI (Grid) |
| `q3-batch-consistency` | Single-group Prefix and Checkpoint checks against BELLHOP (17 AT environments, 16 frequencies) | Sec. V.A, Table VI (Single group) |
| `q2-grid-performance` | Serial ($N_f=16, W=1$) and parallel ($N_f=128, W=1\text{--}16$) grid timings vs. Repeated ray tracing and BELLHOP | Sec. V.B, Figs. 7-8, Table VII |
| `q4-batch-parameters` | 8-group calibration sweep over retention budget $M_{\mathrm{ret}}$ and checkpoint interval $\Delta$ across all 40 workloads ($N_f=128$) | Sec. IV.B, Sec. V.C ($M_{\mathrm{ret}}=2048$ MiB, $\Delta=16$) |
| `q5-batch-performance` | 16-group attenuation-free sequential sessions across all 40 workloads (5 layouts x 2 waveguides x 2 outputs x 2 beams, $N_f=128$) | Sec. V.C, Fig. 9, Table VIII |
| `q5b-speed-sensitivity` | Shallow-water target-speed sweep ($v \in \{2, 5, 10, 20, 40\}$ m/s and 1D scattered $\infty$) with tight (256 MiB) and calibrated Prefix vs. Checkpoint | Sec. V.D, Fig. 10 |
| `q5c-lossy-comparison` | Paired attenuation-free (`CVW`) vs. Thorp volume-attenuation (`CVWT`) 16-group hat-beam sessions (Range track and 1D scattered) | Sec. V.D, Fig. 11 |

### Additional Control & Analysis Subtasks (`make q6 ID=<id>`)

| Subtask ID | Description | Paper correspondence |
| :--- | :--- | :--- |
| `q6a-field-rays` (`q6a`) | Dense TL fields (100 and 1000 Hz) and ray traces for both waveguides | Sec. V.A, Fig. 6 |
| `q6b-cost-decomposition` (`q6b`) | Same-epoch breakdown: per-frequency run vs. all-frequency run vs. sequential session (Range track, hat pressure) | Sec. V.C (cost attribution paragraph) |
| `q6d-oneshot-bound` (`q6d`) | Single $1\times 1024$ receiver-line grid evaluation (BELLHOP and Per-frequency reuse) vs. 16-group Prefix | Sec. V.C (one-shot receiver-line comparison) |
| `q6e-session-peer` (`q6e`) | Full 16-group bitwise peer verification across strategies on all 1D workloads | Sec. V.A, Table VI (Multi-group) |
| `q6c`, `q6f`, `q6g`, `q6x` | Additional exploratory controls (frequency-dependent bottom attenuation, adapted fan count, arrival synthesis, export reanalysis) | Supplementary diagnostics |

## Configuration

Copy `config.example.toml` to `config.toml` and edit `[bellhop]`:

```toml
[bellhop]
upstream = "/path/to/at_2026_10_27/at"
build_workspace = "../runs/build/bellhop"
tests_dir = "/path/to/at_2026_10_27/at/tests"
fc = "gfortran"
fflags = ["-O2", "-ffp-contract=off", "-std=gnu"]
rebuild = false
```

Relative paths in `config.toml` are resolved relative to the directory containing the configuration file. Absolute paths are used as given.

Two profiles are defined inside `config.example.toml`:

- `verification`: reduced frequency counts, batch counts, and worker counts for quick end-to-end smoke checks.
- `full`: exact parameters reported in the paper (`seed = 20261113`, $N_f = 128$, 16 groups x 64 positions, 5 timed blocks, 20 GiB RSS cap, 3 h per-process timeout).

## Running Long Jobs Detached

For long `full`-profile runs over SSH, `job.sh` launches commands in a detached session (`setsid`) with live progress tracking:

```sh
JOB_DIR=runs/job sh experiments/job.sh start <<'EOF'
uv run --frozen --project experiments python -B experiments/src/run.py \
  --config experiments/config.toml --profile full run \
  --progress runs/job/progress.json
EOF

JOB_DIR=runs/job sh experiments/job.sh status
JOB_DIR=runs/job sh experiments/job.sh wait
```

## Unit Tests

The `tests/` directory contains 151 pure-logic unit tests covering configuration validation, scene/track geometry audits, workload expansion, comparison gates, and end-to-end pipeline orchestration with mock processes:

```sh
# From repository root:
make test

# Including tests that read the 17 Acoustics Toolbox .env files:
ACOUSTICS_TOOLBOX_TESTS_DIR=/path/to/at_2026_10_27/at/tests make test
```
