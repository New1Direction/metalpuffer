# PufferLib's CUDA Admiral (ocean/admiral/admiral.cu, vendored verbatim) as a portable reference: the upstream file
# with its kernel launches rewritten by EMU_SED, compiled with the host emulation of the CUDA runtime
# (cuda/emu/cuda_runtime.h) and driven through upstream's puf_vec_create, puf_reset and puf_step on zeroed buffers,
# as pufferl.cu drives a GPU env. Built without contraction (-ffp-contract=off), like the Breakout emulation; nvcc
# contracts by default (--fmad=true) and has its own sinf, cosf, hypotf and asinf, so a GPU can differ from it in
# the last bits of a float.
#
# The Metal port (examples/puffer_admiral.metal) is not a MetalPuffer plugin: the plugin contract cannot express
# Admiral's actions (15 multidiscrete branches and 65 logits per team; shaders/common.h allows 8 branches and 32
# logits). The same port also compiles as C++ (parity/admiral_metal_shim.h) and runs on the CPU, so its logic and
# arithmetic order can be tested on any machine; that says nothing about Metal's math library or an Apple GPU.
ADM_UPSTREAM := $(UPSTREAM)/ocean/admiral
ADM_EMU_SRC := $(EMU)/ocean/admiral/admiral.cu
ADM_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -ffp-contract=off
ADM_REF_INC := -Icuda/emu -Icuda/admiral_shim -I$(EMU) -I$(ADM_UPSTREAM) -I$(UPSTREAM)/src -Ireference
ADM_REF_DEPS := reference/admiral_ref.cpp reference/admiral_ref.h reference/admiral_env_view.hpp $(ADM_EMU_SRC) \
	$(ADM_UPSTREAM)/admiral.h cuda/emu/cuda_runtime.h cuda/admiral_shim/raylib.h
ADM_PORT := ../../examples/puffer_admiral.metal

$(ADM_EMU_SRC): $(ADM_UPSTREAM)/admiral.cu
	@mkdir -p $(@D)
	$(EMU_SED) $< > $@
	@if grep -q '<<<' $@; then echo "a kernel launch was not rewritten in $@"; exit 1; fi

$(B)/admiral_ref_strict.o: $(ADM_REF_DEPS)
	$(CXX) $(ADM_CXXFLAGS) $(ADM_REF_INC) -c $< -o $@

$(B)/test_admiral_ref.o: tests/test_admiral_ref.c reference/admiral_ref.h
	@mkdir -p $(B)
	$(CC) -std=c11 -O1 -Wall -Wextra -ffp-contract=off -Ireference -c $< -o $@

$(B)/test_admiral_ref: $(B)/test_admiral_ref.o $(B)/admiral_ref_strict.o
	$(CXX) $^ -lm -o $@

$(B)/admiral_ref_run: reference/admiral_ref_run.cpp reference/admiral_policy.h reference/admiral_ref.h \
		$(B)/admiral_ref_strict.o
	$(CXX) $(ADM_CXXFLAGS) -Ireference $< $(B)/admiral_ref_strict.o -lm -o $@

# The port compiled as C++ for the CPU.
ADM_PORT_CPU_FLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-attributes -fno-strict-aliasing -I../../examples -Iparity \
	-Ireference
ADM_PORT_CPU_DEPS := parity/admiral_metal_cpu_port.cpp parity/admiral_metal_cpu_port.h parity/admiral_metal_shim.h \
	$(ADM_PORT) reference/admiral_ref.h

$(B)/admiral_metal_cpu_port_strict.o: $(ADM_PORT_CPU_DEPS)
	@mkdir -p $(B)
	$(CXX) $(ADM_PORT_CPU_FLAGS) -ffp-contract=off -c $< -o $@

$(B)/test_admiral_metal_math: tests/test_admiral_metal_math.cpp parity/admiral_metal_cpu_port.h \
		$(B)/admiral_metal_cpu_port_strict.o
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Iparity $< $(B)/admiral_metal_cpu_port_strict.o -lm -o $@

.PHONY: admiral admiral-port-cpu test-admiral test-admiral-port test-admiral-battery
admiral: $(B)/test_admiral_ref $(B)/admiral_ref_run
admiral-port-cpu: $(B)/test_admiral_metal_math

test-admiral-port: admiral-port-cpu
	./$(B)/test_admiral_metal_math

test-admiral-battery:
	python3 tests/test_run_admiral_parity.py

# The unit test runs from bench/cross-platform; the run test calls the CLI from the repository root.
test-admiral: admiral admiral-port-cpu
	./$(B)/test_admiral_ref
	python3 tests/test_admiral_ref_run.py
	$(MAKE) test-admiral-port test-admiral-battery

test: test-admiral
