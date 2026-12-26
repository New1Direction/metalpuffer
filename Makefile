CC       := clang
CXX      := clang++
CXXFLAGS := -O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions
LDFLAGS  := -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -framework Cocoa -framework QuartzCore

SRCS     := src/main.mm src/network.mm src/ppo.mm src/td3.mm src/protein.mm src/dashboard.mm src/live_view.mm src/tests.mm src/tests_algo.mm src/tests_muon.mm src/tests_bricks.mm src/tests_fused.mm src/tests_entity_live.mm src/tests_matmul.mm src/cpu_ppo.mm src/cpu_share.mm src/cpu_mingru.mm src/learners/train.mm src/learners/display.mm
HDRS     := src/arena.hpp src/algo_flags.hpp src/algo_opts.hpp src/muon.hpp src/test_util.hpp src/sme2_gemm.hpp src/cpu_ppo.hpp src/cpu_share.hpp src/cpu_mingru.hpp src/live_view.hpp src/jit_megakernel.hpp src/metal_ctx.hpp src/kernel_profiler.hpp src/flash_spec.hpp src/dist.hpp src/rnd.hpp src/td3.hpp src/replay_inspector.hpp shaders/common.h shaders/physics2d.h shaders/xpbd.h envs/puffer_env.h envs/plugin_abi.h envs/squared.h envs/snake.h envs/breakout.h
SHADERS  := shaders/puffernet.metal shaders/matmul.metal shaders/ppo.metal shaders/envs.metal shaders/opt.metal shaders/muon_split.metal shaders/fused.metal
OBJS     := $(SRCS:.mm=.o)

XC_METAL    := $(shell xcrun -sdk macosx -f metal 2>/dev/null)
XC_METALLIB := $(shell xcrun -sdk macosx -f metallib 2>/dev/null)

.PHONY: all clean shaders examples demo demo-walk people reproduce reproduce-cpu reproduce-fourrooms

all: metalpuffer shaders

# Keep the demo self-contained. MiniGrid compiles its Metal sources at runtime.
demo:
	@bash scripts/demo.sh

# Watch a simulated human learn to walk, in about a minute.
demo-walk:
	@$(MAKE) -C examples/metalhuman demo

# Meet 1,000 people who don't exist (downloads Google's GNM Head once, 57 MB).
people:
	@$(MAKE) -C examples/metalhuman/people

# Run training and scoring checks. See bench/reproduce/README.md.
reproduce:
	@python3 bench/reproduce/run.py breakout

reproduce-cpu:
	@python3 bench/reproduce/run.py cpu-breakout

reproduce-fourrooms:
	@python3 bench/reproduce/run.py fourrooms

metalpuffer: $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LDFLAGS)

src/main.o: src/learners/entry.hpp
src/protein.o src/learners/train.o: src/protein_selection.hpp
src/learners/train.o src/learners/display.o: $(wildcard src/learners/*.h src/learners/*.hpp envs/minigrid/*.h)

# The archived head-to-head study reconstructs its instrumented workers
# from src/cpu_mingru.mm byte for byte. Keep that input frozen. Build
# the current worker under the same object name for existing link scripts.
src/cpu_mingru.o: src/training/cpu_mingru.mm $(HDRS) Makefile
	$(CXX) $(CXXFLAGS) -Isrc -c $< -o $@

src/%.o: src/%.mm $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

examples: examples/ocean_coop_gather.dylib examples/shm_bridge.dylib

examples/ocean_coop_gather.dylib: examples/ocean_coop_gather.c envs/plugin_abi.h envs/puffer_env.h shaders/common.h
	$(CC) -O3 -shared -fPIC -Wall -Wextra -I. examples/ocean_coop_gather.c -o $@

examples/shm_bridge.dylib: examples/shm_bridge.c envs/plugin_abi.h envs/puffer_env.h shaders/common.h
	$(CC) -O3 -shared -fPIC -Wall -Wextra -I. examples/shm_bridge.c -o $@

ifneq ($(strip $(XC_METAL)),)
shaders: default.metallib

# The compiler defaults to fast math. envs.metal and opt.metal need the precise math src/metal_ctx.hpp gives them.
default.metallib: $(SHADERS) shaders/common.h Makefile
	cat shaders/puffernet.metal shaders/matmul.metal > shaders/nn_all.air.metal
	$(XC_METAL) -c -I shaders shaders/nn_all.air.metal -o shaders/puffernet.air
	$(XC_METAL) -c -I shaders shaders/ppo.metal       -o shaders/ppo.air
	$(XC_METAL) -c -fno-fast-math -I shaders shaders/envs.metal -o shaders/envs.air
	cat shaders/opt.metal shaders/muon_split.metal > shaders/opt_all.air.metal
	$(XC_METAL) -c -fno-fast-math -I shaders shaders/opt_all.air.metal -o shaders/opt.air
	$(XC_METAL) -c -I shaders shaders/fused.metal     -o shaders/fused.air
	$(XC_METALLIB) shaders/puffernet.air shaders/ppo.air shaders/envs.air shaders/opt.air shaders/fused.air -o default.metallib
	rm -f shaders/*.air shaders/opt_all.air.metal shaders/nn_all.air.metal
else
shaders: metalpuffer $(SHADERS) shaders/common.h
	./metalpuffer --compile-shaders
endif

clean:
	rm -f metalpuffer $(OBJS) default.metallib shaders/*.air shaders/opt_all.air.metal shaders/nn_all.air.metal examples/*.dylib
