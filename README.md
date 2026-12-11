# Two-Level State Reuse in Underwater Acoustic Ray Modeling

Source code and numerical experiment suite accompanying the paper:

> **Two-Level State Reuse Across Frequencies and Receiver Positions in Underwater Acoustic Ray Modeling**  
> Yiyang Lu, Peng Qian, and Zhenglin Li

This repository provides:

1. `solver/`: C++20 two-dimensional ray-modeling implementation supporting propagation-state reuse (grid evaluation) and recurrence-state reuse (sequential evaluation via on-demand along-ray prefix retention and fixed-interval checkpoint reconstruction), for Cartesian geometric hat and Gaussian beams, coherent complex pressure, and discrete arrivals.
2. `experiments/`: experiment driver, scene generators, verification gates, timing harness, and configuration file containing all inputs, environment settings, random seeds, and compiler flags used in the paper.

## Repository Layout

```text
.
├── Makefile                      # Top-level build, test, and benchmark commands
├── LICENSE                       # GNU General Public License v3.0
├── solver/                       # C++20 ray-modeling implementation
│   ├── Makefile                  # Canonical build: -std=c++20 -O2 -ffp-contract=off
│   ├── app/                      # CLI entry points (grid_main.cpp, batch_main.cpp)
│   ├── include/swift_ray/        # Headers (core, io, grid, trajectory)
│   ├── src/                      # Sources (core, io, grid, trajectory)
│   └── tests/                    # SHD/ARR/HDF5 parity readers imported by experiments/
└── experiments/                  # Verification and performance benchmark suite
    ├── README.md                 # Task manifest and paper figure/table mapping
    ├── config.example.toml       # Full and verification profiles, scenes, and build flags
    ├── pyproject.toml, uv.lock   # Locked Python environment (numpy, h5py)
    ├── job.sh                    # Optional detached job wrapper for long runs
    ├── src/                      # Driver (run.py) and experiment package
    └── tests/                    # Pure-logic unit tests (no solver run required)
```

## Paper-to-Code Terminology Mapping

The manuscript uses physical and algorithmic names, whereas the solver CLI and experiment scripts retain compact engineering identifiers:

| Paper term | Code / CLI / configuration identifier |
| :--- | :--- |
| Grid evaluation | `swift_ray_grid` (`grid` tasks) |
| Sequential evaluation (session / group) | `swift_ray_batch` (`batch` tasks, `--target-batch-size`) |
| Repeated ray tracing | `nonreuse` |
| Per-frequency propagation-state reuse | `reuse-serial` ($W=1$), `reuse-frequency` ($W>1$) |
| Multifrequency propagation-state reuse | `reuse-range` (`--range-projection-budget-gib`, 8 MiB shared buffer) |
| On-demand along-ray prefix retention (`Prefix`) | `--projection-mode prefix` (`prefix-0`, `prefix`, `prefix-tight`, `prefix-ample`) |
| Fixed-interval checkpoint reconstruction (`Checkpoint`) | `--projection-mode sparse` (`sparse`, `--projection-checkpoint-stride`) |
| Coherent complex pressure / Discrete arrivals | Mode `C` / Mode `A` |
| Cartesian geometric hat / Gaussian beams | `hat` (`G`) / `gaussian` (`B`) |
| Deep-water / Shallow-water waveguide | `deep-munk` / `shallow-waveguide` (`*-lossy` for Thorp absorption) |
| Range / Depth / Patrol / 1D scattered / 2D scattered | `sail` / `dive` / `patrol` / `scattered-1d` / `scattered-2d` |

## Requirements

### Building the C++20 Solver

- GNU Make
- GCC with C++20 support (the paper benchmarks used GCC 15.2.0 on Linux; on macOS, install Homebrew GCC and pass `CXX=g++-16`)
- HDF5 C development library (`libhdf5-dev` on Debian/Ubuntu, `hdf5` via Homebrew on macOS) and `pkg-config`

### Running the Experiment Suite

- Linux with `taskset`, GNU `/usr/bin/time`, `lscpu`, and `/proc` (used for core binding and peak RSS measurement)
- GNU Fortran (`gfortran`, tested with 15.2.0) for building the external BELLHOP reference
- [`uv`](https://docs.astral.sh/uv/) (recommended) or Python 3.12-3.14 with `numpy` and `h5py`
- Official Acoustics Toolbox release of 27 October 2026 (`at_2026_10_27.zip`), obtained separately from OALIB:
  <http://oalib.hlsresearch.com/AcousticsToolbox/at_2026_10_27.zip>

The Acoustics Toolbox (Fortran BELLHOP and its test environments) is distributed separately under the GNU General Public License v3 and is not bundled here.

## Build Options Used in the Paper

Both the C++ implementation and the Fortran BELLHOP reference are compiled with fused multiply-add contraction disabled (`-ffp-contract=off`) and `-O2` optimization:

- **C++ solver** (`solver/Makefile`):
  ```text
  g++ -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Wshadow
  ```
- **Fortran BELLHOP reference** (`experiments/config.example.toml`, `[bellhop]`):
  ```text
  gfortran -O2 -ffp-contract=off -std=gnu
  ```
  built as a single-threaded executable (parallelism on the BELLHOP baseline uses $W$ concurrent single-frequency processes).

When running through the experiment driver (`experiments/src/run.py`), both the solver and BELLHOP are copied into disjoint build workspaces before compilation so neither source tree is modified.

## Quick Start

### 1. Build the Solver Directly

```sh
make build-solver                   # Linux (uses g++)
make build-solver CXX=g++-16        # macOS (Homebrew GCC)
```

This builds `solver/build/bin/swift_ray_grid` and `solver/build/bin/swift_ray_batch`. Run `--help-all` on either binary to inspect all supported options.

### 2. Run the Experiment Logic Unit Tests

```sh
make test
```

To also run the tests that parse the 17 Acoustics Toolbox verification `.env` files:

```sh
ACOUSTICS_TOOLBOX_TESTS_DIR=/path/to/at_2026_10_27/at/tests make test
```

### 3. Configure and Reproduce the Paper Experiments (Linux)

1. Download and unpack `at_2026_10_27.zip`.
2. Copy the example configuration and set the two Acoustics Toolbox paths under `[bellhop]`:
   ```sh
   cp experiments/config.example.toml experiments/config.toml
   ```
   Edit `bellhop.upstream` (path to `at_2026_10_27/at`) and `bellhop.tests_dir` (path to `at_2026_10_27/at/tests`). By default, `run.upstream` points to `../solver` and all build/work/result files are placed under `../runs/`.
3. Verify the pipeline quickly with the reduced `verification` profile:
   ```sh
   make plan     PROFILE=verification
   make baseline PROFILE=verification
   make screen   PROFILE=verification
   make run      PROFILE=verification
   make export   PROFILE=verification
   ```
4. Run the full publication suite (`PROFILE=full`, the default):
   ```sh
   make baseline
   make screen
   make run
   make export
   ```
   Additional control and figure-generation experiments (`q6a`-`q6e`, etc.) are invoked individually via `make q6 ID=<id>` (see [experiments/README.md](experiments/README.md) for the complete task list and mapping to paper figures and tables).

## License

Copyright (C) 2026 Yiyang Lu.

This repository is free software: you can redistribute it and/or modify it under the terms of the [GNU General Public License v3.0](LICENSE) (GPL-3.0), consistent with the Acoustics Toolbox / BELLHOP. The Acoustics Toolbox itself is not bundled here and must be obtained separately from OALIB.
