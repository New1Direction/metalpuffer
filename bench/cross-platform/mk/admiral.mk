# PufferLib's CUDA Admiral (ocean/admiral/admiral.cu, vendored verbatim) as a portable reference: the upstream file
# with its kernel launches rewritten by EMU_SED, compiled with the host emulation of the CUDA runtime
# (cuda/emu/cuda_runtime.h) and driven through upstream's puf_vec_create, puf_reset and puf_step on zeroed buffers,
# as pufferl.cu drives a GPU env. Two floating-point modes, as for Breakout:
#   strict: -ffp-contract=off, every operation rounded as written
#   fma:    -ffp-contract=fast, multiply-adds fused, which is what nvcc does by default (--fmad=true)
# nvcc also has its own sinf, cosf, hypotf, asinf and sqrtf, so a GPU can differ from either in the last bits.
#
# The Metal port (examples/puffer_admiral.metal) is not a MetalPuffer plugin: the plugin contract cannot express
# Admiral's actions (15 multidiscrete branches and 65 logits per team; shaders/common.h allows 8 branches and 32
# logits). Its parity harness compiles and dispatches it itself (parity/admiral_parity.mm, macOS). The same port
# also compiles as C++ (parity/admiral_metal_shim.h) and runs on the CPU, so its logic and arithmetic order are
# tested here on any machine (the metal-cpu backend); that says nothing about Metal's math library or an Apple GPU.
#
# Targets: admiral (reference), admiral-port-cpu, admiral-cuda-emu and admiral-metal (the Metal harness, macOS), and
# test-admiral, which runs their tests. On macOS that includes tests/test_admiral_parity.py, which runs the harness on
# the GPU; it skips itself when XP_SKIP_GPU_TESTS is set (a Mac busy with timed runs). The other tests use the CPU.
ADM_UPSTREAM := $(UPSTREAM)/ocean/admiral
ADM_EMU_SRC := $(EMU)/ocean/admiral/admiral.cu
ADM_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -ffp-contract=off
ADM_FMA_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -ffp-contract=fast $(FMA_ARCH)
ADM_REF_INC := -Icuda/emu -Icuda/admiral_shim -I$(EMU) -I$(ADM_UPSTREAM) -I$(UPSTREAM)/src -Ireference
ADM_REF_DEPS := reference/admiral_ref.cpp reference/admiral_ref.h reference/admiral_env_view.hpp $(ADM_EMU_SRC) \
	$(ADM_UPSTREAM)/admiral.h cuda/emu/cuda_runtime.h cuda/admiral_shim/raylib.h
ADM_CORE := parity/admiral_core.hpp parity/admiral_compare.hpp parity/admiral_episodes.hpp \
	reference/admiral_policy.h reference/admiral_ref.h
ADM_PORT := ../../examples/puffer_admiral.metal

$(ADM_EMU_SRC): $(ADM_UPSTREAM)/admiral.cu
	@mkdir -p $(@D)
	$(EMU_SED) $< > $@
	@if grep -q '<<<' $@; then echo "a kernel launch was not rewritten in $@"; exit 1; fi

$(B)/admiral_ref_strict.o: $(ADM_REF_DEPS)
	$(CXX) $(ADM_CXXFLAGS) $(ADM_REF_INC) -c $< -o $@

$(B)/admiral_ref_fma.o: $(ADM_REF_DEPS)
	$(CXX) $(ADM_FMA_CXXFLAGS) $(ADM_REF_INC) -c $< -o $@

$(B)/test_admiral_ref.o: tests/test_admiral_ref.c reference/admiral_ref.h
	@mkdir -p $(B)
	$(CC) -std=c11 -O1 -Wall -Wextra -ffp-contract=off -Ireference -c $< -o $@

$(B)/test_admiral_ref: $(B)/test_admiral_ref.o $(B)/admiral_ref_strict.o
	$(CXX) $^ -lm -o $@

$(B)/admiral_ref_run: reference/admiral_ref_run.cpp reference/admiral_policy.h reference/admiral_ref.h \
		$(B)/admiral_ref_strict.o
	$(CXX) $(ADM_CXXFLAGS) -Ireference $< $(B)/admiral_ref_strict.o -lm -o $@

# The port compiled as C++ for the CPU, without contraction (strict) and with it allowed (fast): its barriers
# (ADM_R) must keep the fast build bit-identical to the strict one.
ADM_PORT_CPU_FLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-attributes -fno-strict-aliasing -I../../examples -Iparity \
	-Ireference
ADM_PORT_CPU_DEPS := parity/admiral_metal_cpu_port.cpp parity/admiral_metal_cpu_port.h parity/admiral_metal_shim.h \
	$(ADM_PORT) reference/admiral_ref.h

$(B)/admiral_metal_cpu_port_strict.o: $(ADM_PORT_CPU_DEPS)
	@mkdir -p $(B)
	$(CXX) $(ADM_PORT_CPU_FLAGS) -ffp-contract=off -c $< -o $@

$(B)/admiral_metal_cpu_port_fast.o: $(ADM_PORT_CPU_DEPS)
	@mkdir -p $(B)
	$(CXX) $(ADM_PORT_CPU_FLAGS) -ffp-contract=fast $(FMA_ARCH) -c $< -o $@

# The parity harness on the CPU port. The _mutant build disables the divergence check
# (ADMP_MUTANT_NO_DIVERGENCE_CHECK): tests/test_admiral_port_cpu.py shows its checks fail with it.
ADM_CPU_HARNESS := parity/admiral_metal_cpu.cpp $(ADM_CORE) parity/admiral_metal_cpu_port.h

$(B)/admiral_parity_metal_cpu: $(ADM_CPU_HARNESS) $(B)/admiral_metal_cpu_port_strict.o $(B)/admiral_ref_strict.o
	$(CXX) $(ADM_CXXFLAGS) -DREF_MODE='"strict"' -Iparity -Ireference $< \
		$(B)/admiral_metal_cpu_port_strict.o $(B)/admiral_ref_strict.o -lm -o $@

$(B)/admiral_parity_metal_cpu_fast: $(ADM_CPU_HARNESS) $(B)/admiral_metal_cpu_port_fast.o $(B)/admiral_ref_strict.o
	$(CXX) $(ADM_CXXFLAGS) -DREF_MODE='"strict"' -Iparity -Ireference $< \
		$(B)/admiral_metal_cpu_port_fast.o $(B)/admiral_ref_strict.o -lm -o $@

$(B)/admiral_parity_metal_cpu_mutant: $(ADM_CPU_HARNESS) $(B)/admiral_metal_cpu_port_strict.o $(B)/admiral_ref_strict.o
	$(CXX) $(ADM_CXXFLAGS) -DREF_MODE='"strict"' -DADMP_MUTANT_NO_DIVERGENCE_CHECK -Iparity -Ireference $< \
		$(B)/admiral_metal_cpu_port_strict.o $(B)/admiral_ref_strict.o -lm -o $@

$(B)/test_admiral_metal_math: tests/test_admiral_metal_math.cpp parity/admiral_metal_cpu_port.h \
		$(B)/admiral_metal_cpu_port_strict.o
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Iparity $< $(B)/admiral_metal_cpu_port_strict.o -lm -o $@

# The CUDA harness on the host emulation (see the cuda-emu target in the Makefile): admiral.cu and the harness with
# their launches rewritten into loops. It must match the reference exactly in every mode.
$(EMU)/admiral_parity_cuda_emu.cpp: cuda/admiral_parity_cuda.cu
	@mkdir -p $(@D)
	$(EMU_SED) $< > $@
	@if grep -q '<<<' $@; then echo "a kernel launch was not rewritten in $@"; exit 1; fi

ADM_EMU_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
	-Wno-missing-field-initializers -Wno-c99-extensions -Wno-unknown-pragmas -ffp-contract=off \
	$(ADM_REF_INC) -Iparity

$(B)/admiral_parity_cuda_emu_strict: $(EMU)/admiral_parity_cuda_emu.cpp $(ADM_REF_DEPS) $(ADM_CORE) \
		$(B)/admiral_ref_strict.o
	$(CXX) $(ADM_EMU_CXXFLAGS) -DREF_MODE='"strict"' $< $(B)/admiral_ref_strict.o -lm -o $@

# The Metal harness (macOS): strict and fma reference builds, as for Breakout. Run from the repository root.
ADM_METAL := $(B)/admiral_parity_strict $(B)/admiral_parity_fma
ADM_PARITY_CXXFLAGS := -O2 -std=c++20 -fobjc-arc -ffp-contract=off -Wall -Wextra -Wno-unused-function \
	-Wno-unused-parameter -Iparity -Ireference

$(ADM_METAL): $(B)/admiral_parity_%: parity/admiral_parity.mm $(ADM_CORE) $(B)/admiral_ref_%.o
	$(CXX) $(ADM_PARITY_CXXFLAGS) -DREF_MODE='"$*"' $< $(B)/admiral_ref_$*.o $(METAL_LDFLAGS) -o $@

.PHONY: admiral admiral-port-cpu admiral-cuda-emu admiral-metal test-admiral test-admiral-port test-admiral-cuda-emu \
	test-admiral-battery test-admiral-metal
admiral: $(B)/test_admiral_ref $(B)/admiral_ref_run $(B)/admiral_ref_fma.o
admiral-port-cpu: $(B)/admiral_parity_metal_cpu $(B)/admiral_parity_metal_cpu_fast $(B)/admiral_parity_metal_cpu_mutant \
	$(B)/test_admiral_metal_math
admiral-cuda-emu: $(B)/admiral_parity_cuda_emu_strict
admiral-metal: $(ADM_METAL)

# The unit tests run from bench/cross-platform; the harness tests call their binaries from the repository root.
test-admiral-port: admiral-port-cpu
	./$(B)/test_admiral_metal_math
	python3 tests/test_admiral_port_cpu.py

test-admiral-cuda-emu: admiral-cuda-emu
	python3 tests/test_admiral_cuda_emu.py

test-admiral-battery:
	python3 tests/test_run_admiral_parity.py

ifeq ($(UNAME_S),Darwin)
test-admiral-metal: admiral-metal
	python3 tests/test_admiral_parity.py
else
test-admiral-metal:
	@echo "test-admiral-metal: the Metal harness needs macOS; nothing to run"
endif

test-admiral: admiral admiral-port-cpu admiral-cuda-emu
	./$(B)/test_admiral_ref
	python3 tests/test_admiral_ref_run.py
	$(MAKE) test-admiral-port test-admiral-cuda-emu test-admiral-battery test-admiral-metal

test: test-admiral
