# C++20 broadband underwater acoustic ray solver with two-level state reuse.
#
# Canonical build: GNU Make + GCC + C++20 + -O2 -ffp-contract=off.
# On macOS install Homebrew GCC and invoke `make CXX=g++-16`.

.DEFAULT_GOAL := all
CXX      ?= g++
AR       ?= ar

# Single authoritative flag set shared across platforms.
# Disable FMA contraction so reuse strategies match bit for bit.
CXXFLAGS_CORE ?= -std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Wpedantic -Wshadow
CXXFLAGS      ?= $(CXXFLAGS_CORE)
DEPFLAGS       = -MMD -MP -MT $@
VERSION       ?= 1.0.0

HDF5_CFLAGS ?= $(shell pkg-config --cflags hdf5 2>/dev/null)
HDF5_LIBS   ?= $(shell pkg-config --libs hdf5 2>/dev/null)
INCLUDES    := -Iinclude $(HDF5_CFLAGS)

# Build provenance is captured only in the IO writer object, keeping numerical
# object files independent of changing repository status and version strings.
SWIFT_BUILD_COMMIT ?= $(shell git rev-parse HEAD 2>/dev/null || echo unavailable)
SWIFT_BUILD_DIRTY  ?= $(shell git status --porcelain --untracked-files=normal 2>/dev/null | wc -l | awk '{if ($$1 == 0) print "false"; else print "true"}')
IO_WRITER_DEFS := '-DSWIFT_BUILD_VERSION="$(VERSION)"' '-DSWIFT_BUILD_COMMIT="$(SWIFT_BUILD_COMMIT)"' '-DSWIFT_BUILD_DIRTY="$(SWIFT_BUILD_DIRTY)"' '-DSWIFT_BUILD_FLAGS="objects: $(CXXFLAGS); executables: $(CXXFLAGS_CORE)"'
.PHONY: build-provenance

BUILD_DIR    ?= build
OBJ_DIR      := $(BUILD_DIR)/obj
LIB_DIR      := $(BUILD_DIR)/lib
BIN_DIR      := $(BUILD_DIR)/bin
BUILD_CONFIG := $(BUILD_DIR)/.build-config

shell_quote = '$(subst ','"'"',$(1))'
BUILD_CONFIG_KEYS := CXX AR CXXFLAGS_CORE CXXFLAGS INCLUDES HDF5_LIBS VERSION
BUILD_CONFIG_CHANGED := $(shell printf '%s\n' $(foreach key,$(BUILD_CONFIG_KEYS),$(call shell_quote,$(key)=$($(key)))) | cmp -s - "$(BUILD_CONFIG)" || echo changed)
ifneq ($(BUILD_CONFIG_CHANGED),)
BUILD_CONFIG_FORCE := build-config-changed
.PHONY: build-config-changed
endif
.PHONY: build-config-check
$(BUILD_CONFIG): build-config-check
	@mkdir -p $(dir $@)
	@printf '%s\n' $(foreach key,$(BUILD_CONFIG_KEYS),$(call shell_quote,$(key)=$($(key)))) > "$@.tmp"
	@if ! cmp -s "$@.tmp" "$@"; then $(if $(filter 3.%,$(MAKE_VERSION)),sleep 1; touch "$@.tmp";) mv "$@.tmp" "$@"; fi
	@rm -f "$@.tmp"

CORE_LIB       := $(LIB_DIR)/libswift_ray_core.a
IO_LIB         := $(LIB_DIR)/libswift_ray_io.a
GRID_LIB       := $(LIB_DIR)/libswift_ray_grid.a
TRAJECTORY_LIB := $(LIB_DIR)/libswift_ray_trajectory.a

CORE_SRCS       := $(shell find src/core -name '*.cpp' | sort)
IO_SRCS         := $(shell find src/io -name '*.cpp' | sort)
GRID_SRCS       := $(shell find src/grid -name '*.cpp' | sort)
TRAJECTORY_SRCS := $(shell find src/trajectory -name '*.cpp' | sort)

CORE_OBJS       := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(CORE_SRCS))
IO_OBJS         := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(IO_SRCS))
GRID_OBJS       := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(GRID_SRCS))
TRAJECTORY_OBJS := $(patsubst src/%.cpp,$(OBJ_DIR)/%.o,$(TRAJECTORY_SRCS))
ALL_OBJS        := $(CORE_OBJS) $(IO_OBJS) $(GRID_OBJS) $(TRAJECTORY_OBJS)
DEPS            := $(ALL_OBJS:.o=.d)

$(OBJ_DIR)/io/hdf5_results_writer.o: build-provenance

GRID_APP_SRC  := app/grid_main.cpp
GRID_APP_BIN  := $(BIN_DIR)/swift_ray_grid
BATCH_APP_SRC := app/batch_main.cpp
BATCH_APP_BIN := $(BIN_DIR)/swift_ray_batch
VERSION_DEFS  := -DSWIFT_RAY_VERSION=\"$(VERSION)\"

ifeq ($(strip $(HDF5_LIBS)),)
ifneq ($(filter-out clean,$(or $(MAKECMDGOALS),all)),)
$(error HDF5 C development library required: install hdf5/pkg-config or set HDF5_CFLAGS and HDF5_LIBS)
endif
endif

.PHONY: all clean dirs compile-check

all: dirs $(CORE_LIB) $(IO_LIB) $(GRID_LIB) $(TRAJECTORY_LIB) $(GRID_APP_BIN) $(BATCH_APP_BIN)
	@echo "=================================================="
	@echo " Solver build complete: $(GRID_APP_BIN), $(BATCH_APP_BIN)"
	@echo "=================================================="

dirs:
	@mkdir -p $(LIB_DIR) $(BIN_DIR)
	@mkdir -p $(sort $(dir $(ALL_OBJS)))

$(CORE_LIB): $(CORE_OBJS)
	@mkdir -p $(dir $@)
	@echo "[AR] $@"
	@rm -f $@
	@$(AR) rcs $@ $(CORE_OBJS)

$(IO_LIB): $(IO_OBJS)
	@mkdir -p $(dir $@)
	@echo "[AR] $@"
	@rm -f $@
	@$(AR) rcs $@ $(IO_OBJS)

$(GRID_LIB): $(GRID_OBJS)
	@mkdir -p $(dir $@)
	@echo "[AR] $@"
	@rm -f $@
	@$(AR) rcs $@ $(GRID_OBJS)

$(TRAJECTORY_LIB): $(TRAJECTORY_OBJS)
	@mkdir -p $(dir $@)
	@echo "[AR] $@"
	@rm -f $@
	@$(AR) rcs $@ $(TRAJECTORY_OBJS)

$(GRID_APP_BIN): $(GRID_APP_SRC) $(GRID_LIB) $(IO_LIB) $(CORE_LIB) $(BUILD_CONFIG) $(BUILD_CONFIG_FORCE)
	@echo "[CXX] $< -> $@"
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS_CORE) $(DEPFLAGS) -MF $@.d $(INCLUDES) $(VERSION_DEFS) $< $(GRID_LIB) $(IO_LIB) $(CORE_LIB) $(HDF5_LIBS) -o $@

$(BATCH_APP_BIN): $(BATCH_APP_SRC) $(TRAJECTORY_LIB) $(IO_LIB) $(CORE_LIB) $(BUILD_CONFIG) $(BUILD_CONFIG_FORCE)
	@echo "[CXX] $< -> $@"
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS_CORE) $(DEPFLAGS) -MF $@.d $(INCLUDES) $< $(TRAJECTORY_LIB) $(IO_LIB) $(CORE_LIB) $(HDF5_LIBS) -o $@

$(OBJ_DIR)/%.o: src/%.cpp $(BUILD_CONFIG) $(BUILD_CONFIG_FORCE)
	@echo "[CXX] $<"
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(@:.o=.d) $(INCLUDES) $(if $(filter src/io/hdf5_results_writer.cpp,$<),$(IO_WRITER_DEFS),) $(if $(filter src/grid/application.cpp src/io/run_configuration.cpp,$<),$(VERSION_DEFS),) -c $< -o $@

CHECK_DIR  := $(BUILD_DIR)/compile-check
CHECK_SRCS := $(CORE_SRCS) $(IO_SRCS) $(GRID_SRCS) $(TRAJECTORY_SRCS) $(GRID_APP_SRC) $(BATCH_APP_SRC)
CHECK_OBJS := $(patsubst %.cpp,$(CHECK_DIR)/%.o,$(CHECK_SRCS))
DEPS       += $(GRID_APP_BIN).d $(BATCH_APP_BIN).d $(CHECK_OBJS:.o=.d)

compile-check: $(CHECK_OBJS)
	@echo "=================================================="
	@echo " Compile-only check passed ($(CXX))"
	@echo "=================================================="

$(CHECK_DIR)/%.o: %.cpp $(BUILD_CONFIG) $(BUILD_CONFIG_FORCE)
	@echo "[CXX CHECK] $<"
	@mkdir -p $(dir $@)
	@$(CXX) $(CXXFLAGS_CORE) $(DEPFLAGS) -MF $(@:.o=.d) $(INCLUDES) $(VERSION_DEFS) $(if $(filter src/io/hdf5_results_writer.cpp,$<),$(IO_WRITER_DEFS),) -c $< -o $@

clean:
	@echo "[CLEAN] Removing $(BUILD_DIR)..."
	@rm -rf $(BUILD_DIR)

-include $(DEPS)
