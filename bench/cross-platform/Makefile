# Cross-platform benchmark tooling: the portable Breakout reference and its tests.
# Run from the repository root: make -C bench/cross-platform test
#
# The reference is PufferLib's breakout.cu compiled verbatim as C11, in two floating-point modes:
#   strict: -ffp-contract=off, every operation rounded as written
#   fma:    -ffp-contract=fast, multiply-adds fused, which is what nvcc does by default (--fmad=true)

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

# puf_log is the one non-static upstream function in the cut; renaming it keeps the reference linkable next to
# other builds of breakout.cu.
REF_CFLAGS := -std=c11 -O2 -Wall -Wno-unused-function -Wno-unknown-pragmas -Dpuf_log=bref_upstream_puf_log \
	-Ireference/shim -I$(UPSTREAM)/src -Ireference -I$(B)

REF_ALL := $(B)/test_breakout_ref_strict $(B)/test_breakout_ref_fma
ALL := $(REF_ALL)

.PHONY: all ref-objs test test-ref clean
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

test-ref: $(REF_ALL)
	./$(B)/test_breakout_ref_strict
	./$(B)/test_breakout_ref_fma

test: test-ref

clean:
	rm -rf $(B)
