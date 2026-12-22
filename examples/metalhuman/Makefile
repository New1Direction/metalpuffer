CXX := clang++
CXXFLAGS := -I../../shaders -std=c++20 -O3 -Wall -Wextra -fobjc-arc -ffp-contract=off
LDLIBS := -framework Metal -framework Foundation
PYTHON ?= python3
PHYSICS := ../../shaders/xpbd.h ../../shaders/xpbd3.h ../../src/metal_ctx.hpp metal_runner.hpp

.PHONY: check-physics

check-physics: build/physics build/tree
	$(PYTHON) check_physics.py

build/tree: tree.cpp $(PHYSICS) | build
	$(CXX) $(CXXFLAGS) $< -o $@

build/physics: physics.mm physics_sizes.h physics_cases.h $(PHYSICS) | build
	$(CXX) $(CXXFLAGS) $< $(LDLIBS) -o $@

build:
	mkdir -p $@
