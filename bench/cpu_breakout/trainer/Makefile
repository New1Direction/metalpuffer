# Builds the CPU trainer. REFERENCE is the frozen evaluator tree, whose compiled game goes into the trainer. OUT must exist.
CXX := /usr/bin/clang++
CPU ?= native
FLAGS := -O3 -std=c++20 -mcpu=$(CPU) -Wall -Wextra
REFERENCE ?= ../../..
OUT ?= build
XP := $(REFERENCE)/bench/cross-platform
GAME := $(XP)/build/breakout_ref_fma.o
CONFIG := $(XP)/reference/pufferlib/config

.PHONY: trainer check
trainer: $(OUT)/breakout_cpu
$(OUT)/breakout_cpu: breakout_cpu.cpp recipe.hpp cpu_learner.hpp $(GAME)
	$(CXX) $(FLAGS) -I$(XP)/reference $< $(GAME) -framework Accelerate -o $@
$(OUT)/check_play: check_play.cpp breakout_cpu.cpp recipe.hpp slow_network.hpp cpu_learner.hpp $(GAME)
	$(CXX) $(FLAGS) -I$(XP)/reference $< $(GAME) -framework Accelerate -o $@
$(OUT)/check_%: check.cpp slow_network.hpp cpu_learner.hpp
	$(CXX) $(FLAGS) -DMP_INPUTS=$* $< -framework Accelerate -o $@

check: $(OUT)/breakout_cpu $(OUT)/check_8 $(OUT)/check_118 $(OUT)/check_play
	$(OUT)/check_8
	$(OUT)/check_118
	$(OUT)/check_play $(CONFIG)
	python3 -B check_runs.py $(OUT)/breakout_cpu $(CONFIG) $(OUT)
