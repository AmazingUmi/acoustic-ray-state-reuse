# Top-level entry points for building the C++20 solver and running the experiment suite.
# Numerical verification and timing experiments run on Linux (taskset, GNU time, lscpu, /proc).

CXX     ?= g++
JOBS    ?= 4
UV      ?= uv
CONFIG  ?= experiments/config.toml
PROFILE ?= full
TASK    ?=
ID      ?=

RESUME_FLAG  := $(if $(filter 1 true yes,$(RESUME)),--resume)
REBUILD_FLAG := $(if $(filter 1 true yes,$(REBUILD)),--rebuild)
RERUN_FLAG   := $(if $(filter 1 true yes,$(RERUN)),--rerun)
TASK_ARGS    := $(foreach t,$(TASK),--task "$(t)")

RUN_PY = $(UV) run --frozen --project experiments python -B experiments/src/run.py --config "$(CONFIG)" --profile "$(PROFILE)"

.DEFAULT_GOAL := help
.PHONY: help build-solver clean test plan baseline screen run export q6 q6-plan q6-export diagnose check-config

help:
	@echo "Solver targets:"
	@echo "  make build-solver [CXX=g++] [JOBS=4]    Build swift_ray_grid and swift_ray_batch in solver/build/bin/"
	@echo "  make clean                              Remove solver/build/"
	@echo ""
	@echo "Experiment targets (default CONFIG=experiments/config.toml, PROFILE=full):"
	@echo "  make test                               Run pure-logic unit tests for the experiment suite"
	@echo "  make plan [PROFILE=verification]        Show baseline state and planned executions"
	@echo "  make baseline [RERUN=1] [REBUILD=1]     Build BELLHOP and compute official references and timings"
	@echo "  make screen [REBUILD=1]                 Run s0-screening probes against the BELLHOP baseline"
	@echo "  make run [TASK=...] [RESUME=1]          Run verification and performance tasks (Q1-Q5c)"
	@echo "  make export [TASK=...]                  Export JSON/CSV summaries from recorded runs"
	@echo "  make q6-plan [ID=q6a]                   Show planned executions for Q6 control/analysis subtasks"
	@echo "  make q6 ID=q6a [RESUME=1]               Run one Q6 subtask (q6a..q6g, q6x)"
	@echo "  make q6-export ID=q6a                   Re-export one Q6 subtask"
	@echo "  make diagnose ID=volatt-arrivals        Run a standalone diagnostic (volatt-arrivals, wedge-arrivals, prefix-cache, range-budget)"
	@echo ""
	@echo "Tasks: q1-grid-consistency q2-grid-performance q3-batch-consistency q4-batch-parameters"
	@echo "       q5-batch-performance q5b-speed-sensitivity q5c-lossy-comparison"
	@echo "See README.md and experiments/README.md for setup and Acoustics Toolbox configuration."

build-solver:
	$(MAKE) -C solver CXX="$(CXX)" -j"$(JOBS)" all

clean:
	$(MAKE) -C solver clean

test:
	$(UV) run --frozen --project experiments python -B -m unittest discover -s experiments/tests -v

check-config:
	@test -f "$(CONFIG)" || { \
		echo "Missing $(CONFIG). Copy experiments/config.example.toml to $(CONFIG) and set [bellhop] paths first." >&2; \
		exit 1; \
	}

plan: check-config
	$(RUN_PY) plan $(TASK_ARGS)

baseline: check-config
	$(RUN_PY) baseline $(TASK_ARGS) $(RERUN_FLAG) $(REBUILD_FLAG)

screen: check-config
	$(RUN_PY) screen $(REBUILD_FLAG)

run: check-config
	$(RUN_PY) run $(TASK_ARGS) $(RESUME_FLAG) $(REBUILD_FLAG)

export: check-config
	$(RUN_PY) export $(TASK_ARGS)

q6-plan: check-config
	$(RUN_PY) q6 --plan $(if $(strip $(ID)),--id "$(ID)")

q6: check-config
	@test -n "$(ID)" || { echo "Specify ID=q6a (one of q6a..q6g, q6x)" >&2; exit 1; }
	$(RUN_PY) q6 --id "$(ID)" $(RESUME_FLAG) $(REBUILD_FLAG)

q6-export: check-config
	@test -n "$(ID)" || { echo "Specify ID=q6a (one of q6a..q6g, q6x)" >&2; exit 1; }
	$(RUN_PY) q6 --export-only --id "$(ID)"

diagnose: check-config
	@test -n "$(ID)" || { echo "Specify ID=volatt-arrivals (one of volatt-arrivals, wedge-arrivals, prefix-cache, range-budget)" >&2; exit 1; }
	$(RUN_PY) diagnose --id "$(ID)"
