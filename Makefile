CC       := clang
CXX      := clang++
CXXFLAGS := -O3 -std=c++20 -fobjc-arc -Wall -Wextra -fno-exceptions
LDFLAGS  := -framework Metal -framework MetalPerformanceShaders -framework Foundation -framework Accelerate -framework Cocoa -framework QuartzCore

SRCS     := src/main.mm src/network.mm src/ppo.mm src/td3.mm src/protein.mm src/dashboard.mm src/live_view.mm src/tests.mm src/tests_algo.mm src/tests_muon.mm src/tests_fused.mm src/cpu_ppo.mm src/cpu_share.mm src/cpu_mingru.mm src/learners/train.mm src/learners/display.mm src/drive/drive.mm src/drive/checks.mm src/drive/inspect.mm src/drive/bench.mm src/drive/replay.mm
HDRS     := src/arena.hpp src/algo_flags.hpp src/algo_opts.hpp src/muon.hpp src/test_util.hpp src/sme2_gemm.hpp src/cpu_ppo.hpp src/cpu_share.hpp src/cpu_mingru.hpp src/live_view.hpp src/jit_megakernel.hpp src/metal_ctx.hpp src/kernel_profiler.hpp src/flash_spec.hpp src/dist.hpp src/rnd.hpp src/td3.hpp src/replay_inspector.hpp shaders/common.h shaders/physics2d.h shaders/xpbd.h envs/puffer_env.h envs/plugin_abi.h envs/squared.h envs/snake.h envs/breakout.h
SHADERS  := shaders/puffernet.metal shaders/ppo.metal shaders/envs.metal shaders/opt.metal shaders/fused.metal
DRIVE_HDRS := shaders/futures.h shaders/drive.h src/futures/futures.hpp src/drive/entry.hpp src/drive/drive.hpp src/drive/reference.h src/drive/replay_page.inc
OBJS     := $(SRCS:.mm=.o) src/drive/reference_f32.o src/drive/reference_f64.o

XC_METAL    := $(shell xcrun -sdk macosx -f metal 2>/dev/null)
XC_METALLIB := $(shell xcrun -sdk macosx -f metallib 2>/dev/null)

.PHONY: all clean shaders examples demo drive-test drive-demo drive-bench

all: metalpuffer shaders

# Keep the demo self-contained. MiniGrid compiles its Metal sources at runtime.
demo:
	@bash scripts/demo.sh

metalpuffer: $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJS) $(LDFLAGS)

src/main.o: src/learners/entry.hpp src/drive/entry.hpp
src/drive/drive.o src/drive/checks.o src/drive/inspect.o src/drive/bench.o src/drive/replay.o: $(DRIVE_HDRS)
src/protein.o src/learners/train.o: src/protein_selection.hpp
src/learners/train.o src/learners/display.o: $(wildcard src/learners/*.h src/learners/*.hpp envs/minigrid/*.h)

src/%.o: src/%.mm $(HDRS)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# The Drive reference is plain C11, built in both precisions.
src/drive/reference_f32.o: src/drive/reference.c src/drive/reference.h shaders/drive.h shaders/common.h
	$(CC) -O2 -std=c11 -Wall -Wextra -DDRIVE_SINGLE -c $< -o $@
src/drive/reference_f64.o: src/drive/reference.c src/drive/reference.h shaders/drive.h shaders/common.h
	$(CC) -O2 -std=c11 -Wall -Wextra -c $< -o $@

drive-test:
	@MAKE="$(MAKE)" bash bench/drive/check.sh

drive-demo: metalpuffer
	./metalpuffer drive inspect --scene stopped-lead --controller fixed --out runs/drive/demo-held
	./metalpuffer drive inspect --scene stopped-lead --out runs/drive/demo
	./metalpuffer drive inspect --scene stopped-lead-traffic --out runs/drive/demo-traffic
	open runs/drive/demo-held/replay.html

drive-bench: metalpuffer
	./metalpuffer drive bench --out runs/drive/bench

examples: examples/ocean_coop_gather.dylib examples/shm_bridge.dylib

examples/ocean_coop_gather.dylib: examples/ocean_coop_gather.c envs/plugin_abi.h envs/puffer_env.h shaders/common.h
	$(CC) -O3 -shared -fPIC -Wall -Wextra -I. examples/ocean_coop_gather.c -o $@

examples/shm_bridge.dylib: examples/shm_bridge.c envs/plugin_abi.h envs/puffer_env.h shaders/common.h
	$(CC) -O3 -shared -fPIC -Wall -Wextra -I. examples/shm_bridge.c -o $@

ifneq ($(strip $(XC_METAL)),)
shaders: default.metallib

# The compiler defaults to fast math. envs.metal and opt.metal need the precise math src/metal_ctx.hpp gives them.
default.metallib: $(SHADERS) shaders/common.h Makefile
	$(XC_METAL) -c -I shaders shaders/puffernet.metal -o shaders/puffernet.air
	$(XC_METAL) -c -I shaders shaders/ppo.metal       -o shaders/ppo.air
	$(XC_METAL) -c -fno-fast-math -I shaders shaders/envs.metal -o shaders/envs.air
	$(XC_METAL) -c -fno-fast-math -I shaders shaders/opt.metal  -o shaders/opt.air
	$(XC_METAL) -c -I shaders shaders/fused.metal     -o shaders/fused.air
	$(XC_METALLIB) shaders/puffernet.air shaders/ppo.air shaders/envs.air shaders/opt.air shaders/fused.air -o default.metallib
	rm -f shaders/*.air
else
shaders: metalpuffer $(SHADERS) shaders/common.h
	./metalpuffer --compile-shaders
endif

clean:
	rm -f metalpuffer $(OBJS) bench/drive/oracle bench/drive/reference_test default.metallib shaders/*.air examples/*.dylib
