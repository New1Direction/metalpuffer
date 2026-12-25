CXX := clang++
# Contract like the Metal compiler does, or the host solver and the shader round differently.
CXXFLAGS := -I../../shaders -std=c++20 -O3 -Wall -Wextra -fobjc-arc -ffp-contract=on
LDLIBS := -framework Metal -framework Foundation
PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)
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

HUMAN := ../../shaders/metalhuman.h ../../shaders/common.h $(PHYSICS)

build/walk.dylib: walk.cpp batch.cpp $(HUMAN) ../../envs/plugin_abi.h ../../runtime/puffernet.h | build
	$(CXX) $(CXXFLAGS) -shared -fPIC -fblocks walk.cpp batch.cpp -o $@

.PHONY: trainer
trainer: build/walk.dylib
	$(MAKE) -C ../.. metalpuffer

MJ = $(shell $(PYTHON) -c 'import mujoco,os; print(os.path.dirname(mujoco.__file__))')
MJLIB := libmujoco.4.2.0.dylib

# The frozen walking results were recorded without contraction. Keep them reproducible byte for byte.
build/assess: CXXFLAGS += -ffp-contract=off
build/assess: assess.mm reference.hpp rollout.metal $(HUMAN) ../../runtime/puffernet.h | build
	mkdir -p build/mujoco.framework/Versions/A
	ln -sf "$(MJ)/$(MJLIB)" build/mujoco.framework/Versions/A/$(MJLIB)
	$(CXX) $(CXXFLAGS) -I"$(MJ)/include" $< "$(MJ)/$(MJLIB)" $(LDLIBS) -Wl,-rpath,@executable_path -o $@

.PHONY: check-walk
check-walk: build/assess
	$(PYTHON) check_walk.py

.PHONY: check-plugins
check-plugins: build/plugins
	./build/plugins

build/plugins: plugins.mm walk.metal build/walk.dylib $(HUMAN) | build
	$(CXX) $(CXXFLAGS) $< $(LDLIBS) -o $@

.PHONY: train check-score
train: build/walk.dylib
	VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) train.py --updates 100

# The same task on the engine itself: no Python, no PyTorch, about a minute on a base M3.
SEED ?= 7
NATIVE := examples/metalhuman/build/native-$(SEED)
RECIPE := ./metalpuffer --env-metal examples/metalhuman/walk.metal --arch mlp --hidden 128 --layers 2 \
	  --num-envs 2048 --bptt 32 --epochs 5 --minibatches 8 --obs-rms --squash-actions --ent-coef 0 --lr 3e-4 \
	  --target-kl 0.008 --gamma 0.99 --gae-lambda 0.95 --total-steps 4194304 --seed $(SEED) --no-tui
.PHONY: train-metal
train-metal: | build
	$(MAKE) -C ../.. metalpuffer
	cd ../.. && $(RECIPE) --log $(NATIVE).jsonl --export-infer $(NATIVE).mpw

# The same training with a window beside it that plays the newest policy.
build/demo: demo.mm $(HUMAN) ../../runtime/puffernet.h | build
	$(CXX) $(CXXFLAGS) $< $(LDLIBS) -framework Cocoa -framework QuartzCore -o $@

DEMO := examples/metalhuman/build/demo
.PHONY: demo
demo: build/demo
	@$(MAKE) -s -j4 -C ../.. metalpuffer
	@cd ../.. && $(DEMO) $(DEMOFLAGS) --policy $(DEMO).mpw --log $(DEMO).jsonl -- \
	  $(RECIPE) --log $(DEMO).jsonl --export-infer $(DEMO).mpw --save-every 2

check-score:
	$(PYTHON) -m unittest -v test_protocol
