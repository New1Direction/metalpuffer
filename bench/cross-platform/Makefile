# Cross-platform benchmark tooling: the portable Breakout reference, its tests and the parity harnesses.
# Run from the repository root: make -C bench/cross-platform test
#
# The reference is PufferLib's breakout.cu compiled verbatim as C11, in two floating-point modes:
#   strict: -ffp-contract=off, every operation rounded as written
#   fma:    -ffp-contract=fast, multiply-adds fused, which is what nvcc does by default (--fmad=true)
# On macOS this also builds the Metal parity harness and the sin/cos accuracy check. On Linux it builds the
# reference objects and tests; the CUDA harness is built by cuda/build_parity.sh, which links these objects.

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)
ifeq ($(UNAME_S),Darwin)
ifeq ($(origin CC),default)
CC := clang
endif
ifeq ($(origin CXX),default)
CXX := clang++
endif
endif
# x86-64 has no FMA instruction without -mfma, so contraction would silently do nothing there.
FMA_ARCH :=
ifeq ($(UNAME_M),x86_64)
FMA_ARCH := -mfma
endif

B := build
UPSTREAM := reference/pufferlib
CUT_MARKER := typedef struct BreakoutClient {

# puf_log is the one non-static upstream function in the cut; renaming it lets the reference link next to the
# CUDA harness, which compiles the whole breakout.cu again with nvcc.
REF_CFLAGS := -std=c11 -O2 -Wall -Wno-unused-function -Wno-unknown-pragmas -Dpuf_log=bref_upstream_puf_log \
	-Ireference/shim -I$(UPSTREAM)/src -Ireference -I$(B)

PARITY_CXXFLAGS := -O2 -std=c++20 -fobjc-arc -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
	-I../../src -Ireference -Iparity -Ieval
# The evaluator's policy code (mk/eval.mk builds it), linked into the Breakout parity harnesses for --mode native.
EVAL_POLICY_OBJS := $(B)/eval_policy.o $(B)/eval_policy_puffer.o $(B)/eval_policy_mpw.o
NATIVE_EVAL_DEPS := parity/native_eval.hpp eval/eval_policy.h eval/eval_protocol.h $(EVAL_POLICY_OBJS)
METAL_LDFLAGS := -framework Metal -framework Foundation

REF_ALL := $(B)/test_breakout_ref_strict $(B)/test_breakout_ref_fma
ifeq ($(UNAME_S),Darwin)
ALL := $(REF_ALL) $(B)/breakout_parity_strict $(B)/breakout_parity_fma $(B)/trig_check
else
ALL := $(REF_ALL)
endif

.PHONY: all ref-objs cuda-emu test test-ref test-cuda-emu clean
all: $(ALL)
ref-objs: $(B)/breakout_ref_strict.o $(B)/breakout_ref_fma.o

# breakout.cu up to its raylib renderer. The marker must occur exactly once, or the cut is refused.
$(B)/breakout_cu_cut.c: $(UPSTREAM)/ocean/breakout/breakout.cu
	@mkdir -p $(B)
	@n=$$(grep -c -F '$(CUT_MARKER)' $<); if [ "$$n" != 1 ]; then echo "cut marker found $$n times in $<"; exit 1; fi
	awk -v m='$(CUT_MARKER)' 'index($$0, m) == 1 {exit} {print}' $< > $@
	echo '#endif  // closes the include guard; the cut drops the original' >> $@

$(B)/breakout_ref_strict.o: reference/breakout_ref.c reference/breakout_ref.h $(B)/breakout_cu_cut.c reference/shim/*.h
	$(CC) $(REF_CFLAGS) -ffp-contract=off -c $< -o $@

$(B)/breakout_ref_fma.o: reference/breakout_ref.c reference/breakout_ref.h $(B)/breakout_cu_cut.c reference/shim/*.h
	$(CC) $(REF_CFLAGS) -ffp-contract=fast $(FMA_ARCH) -c $< -o $@

$(B)/test_breakout_ref_%: tests/test_breakout_ref.c $(B)/breakout_ref_%.o
	$(CC) -std=c11 -O1 -Wall -Ireference $^ -lm -o $@

# Run from the repository root: the harness finds examples/, shaders/ and the vendored configs from there.
$(B)/breakout_parity_%: parity/breakout_parity.mm parity/parity_core.hpp parity/parity_common.h \
		$(B)/breakout_ref_%.o ../../src/metal_ctx.hpp $(NATIVE_EVAL_DEPS)
	$(CXX) $(PARITY_CXXFLAGS) -DREF_MODE='"$*"' $< $(B)/breakout_ref_$*.o $(EVAL_POLICY_OBJS) $(METAL_LDFLAGS) -o $@

$(B)/trig_check: parity/trig_check.mm parity/trig_common.hpp
	@mkdir -p $(B)
	$(CXX) -O2 -std=c++20 -fobjc-arc -Wall -Iparity $< $(METAL_LDFLAGS) -o $@

# Host emulation of the CUDA harness (cuda/emu/cuda_runtime.h): breakout.cu and the harness with their kernel
# launches rewritten into loops, nothing else changed. It runs PufferLib's host path on the CPU and must match the
# reference exactly; it is a test of the tooling, not a measurement of any GPU. Only the strict build is made:
# with contraction on, clang's C (reference) and C++ (emulation) front ends fuse a few collision expressions
# differently (19 of 18,432 adversarial edge transitions differed in float fields), which says nothing about the
# harness. Without contraction both compute every operation as written and must agree bit for bit.
EMU := $(B)/emu
EMU_SED := sed -E 's/([A-Za-z_][A-Za-z0-9_]*)<<<([^>]*)>>>/puf_emu_launch(\1, puf_emu_cfg{\2})/g'
EMU_CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Wno-unused-function -Wno-unused-parameter \
	-Wno-missing-field-initializers -Wno-c99-extensions -Wno-unknown-pragmas \
	-Icuda/emu -Icuda/shim -Ireference/shim -I$(EMU) -I$(UPSTREAM)/src -Ireference -Iparity -Ieval

$(EMU)/ocean/breakout/breakout.cu: $(UPSTREAM)/ocean/breakout/breakout.cu
	@mkdir -p $(@D)
	$(EMU_SED) $< > $@
	@if grep -q '<<<' $@; then echo "a kernel launch was not rewritten in $@"; exit 1; fi

$(EMU)/breakout_parity_cuda_emu.cpp: cuda/breakout_parity_cuda.cu
	@mkdir -p $(@D)
	$(EMU_SED) $< > $@
	@if grep -q '<<<' $@; then echo "a kernel launch was not rewritten in $@"; exit 1; fi

$(B)/breakout_parity_cuda_emu_%: $(EMU)/breakout_parity_cuda_emu.cpp $(EMU)/ocean/breakout/breakout.cu \
		parity/parity_core.hpp parity/parity_common.h cuda/emu/cuda_runtime.h cuda/shim/raylib.h $(B)/breakout_ref_%.o \
		$(NATIVE_EVAL_DEPS)
	$(CXX) $(EMU_CXXFLAGS) -ffp-contract=off -DREF_MODE='"$*"' $< $(B)/breakout_ref_$*.o $(EVAL_POLICY_OBJS) -lm -o $@

cuda-emu: $(B)/breakout_parity_cuda_emu_strict

test-cuda-emu: cuda-emu
	python3 tests/test_cuda_emu.py

test-ref: $(REF_ALL)
	./$(B)/test_breakout_ref_strict
	./$(B)/test_breakout_ref_fma

test: test-ref test-cuda-emu

clean:
	rm -rf $(B)

# Rules for the evaluator and the other environments live in their own fragments.
-include mk/*.mk
