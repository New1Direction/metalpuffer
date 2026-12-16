# PufferLib's Squared: the portable reference (squared.h compiled verbatim as C11, with glibc's rand_r), its tests
# and the Metal parity harness. Included by ../Makefile, whose variables it uses (B, UPSTREAM, CC, CXX, UNAME_S,
# PARITY_CXXFLAGS, METAL_LDFLAGS). Run from the repository root: make -C bench/cross-platform test-squared
#
#   squared           everything this OS can build: the reference and its test; on macOS also the Metal harness
#   test-squared-ref  the reference tests (any OS)
#   test-squared      the reference tests; on macOS also tests/test_squared_parity.py, which runs the harness
#                     (lockstep and free for each policy, the exhaustive transition set, mutated plugins)
#   parity-squared    macOS: the full parity battery, one JSON report per run in $(B)/parity_squared/

SQ_UPSTREAM_FILES := ocean/squared/squared.h src/pufferenv.h src/ini.h config/squared.ini config/default.ini LICENSE
SQ_VENDORED := $(addprefix $(UPSTREAM)/,$(SQ_UPSTREAM_FILES))
SQ_MANIFEST_RE := '  (ocean/squared/squared\.h|src/pufferenv\.h|src/ini\.h|config/squared\.ini|config/default\.ini|LICENSE)$$'
SQ_SHA256 := $(shell command -v sha256sum 2>/dev/null || echo shasum -a 256)
# Upstream's headers have parameters they ignore (squared.h:177, pufferenv.h:55); they are vendored unmodified.
SQ_REF_CFLAGS := -std=c11 -O2 -Wall -Wextra -Wno-unused-parameter \
	-Ireference/shim_squared -I$(UPSTREAM)/src -Ireference

# The reference is compiled only from vendored files that match reference/MANIFEST.sha256.
$(B)/squared_manifest.ok: reference/MANIFEST.sha256 $(SQ_VENDORED)
	@mkdir -p $(B)
	@n=$$(grep -cE $(SQ_MANIFEST_RE) reference/MANIFEST.sha256); \
		if [ "$$n" != 6 ]; then echo "MANIFEST.sha256 lists $$n of Squared's 6 vendored files"; exit 1; fi
	cd $(UPSTREAM) && grep -E $(SQ_MANIFEST_RE) ../MANIFEST.sha256 | $(SQ_SHA256) -c -
	@touch $@

$(B)/squared_ref.o: reference/squared_ref.c reference/squared_ref.h reference/shim_squared/raylib.h $(SQ_VENDORED) \
		$(B)/squared_manifest.ok
	$(CC) $(SQ_REF_CFLAGS) -c $< -o $@

$(B)/test_squared_ref: tests/test_squared_ref.c reference/squared_ref.h $(B)/squared_ref.o
	$(CC) -std=c11 -O1 -Wall -Wextra -Ireference $< $(B)/squared_ref.o -o $@

ifeq ($(UNAME_S),Darwin)
# Run from the repository root: the harness loads examples/puffer_squared.metal, shaders/ and the vendored configs.
$(B)/squared_parity: parity/squared_parity.mm reference/squared_ref.h $(B)/squared_ref.o ../../src/metal_ctx.hpp \
		../../shaders/common.h
	$(CXX) $(PARITY_CXXFLAGS) $< $(B)/squared_ref.o $(METAL_LDFLAGS) -o $@
SQ_ALL := $(B)/test_squared_ref $(B)/squared_parity
else
SQ_ALL := $(B)/test_squared_ref
endif

.PHONY: squared test-squared-ref test-squared parity-squared
all: $(SQ_ALL)
squared: $(SQ_ALL)

test-squared-ref: $(B)/test_squared_ref
	./$(B)/test_squared_ref

ifeq ($(UNAME_S),Darwin)
test-squared: test-squared-ref $(B)/squared_parity
	python3 tests/test_squared_parity.py

SQ_FROM_ROOT := bench/cross-platform
SQ_PARITY_OUT := $(B)/parity_squared
SQ_RUN = $(SQ_FROM_ROOT)/$(B)/squared_parity
parity-squared: $(B)/squared_parity
	@mkdir -p $(SQ_PARITY_OUT)
	@cd ../.. && for obs in fp16 fp32; do \
		for mode in lockstep free; do for policy in random sticky seeker; do \
			out=$(SQ_FROM_ROOT)/$(SQ_PARITY_OUT)/$$mode-$$policy-$$obs.json; \
			$(SQ_RUN) --mode $$mode --policy $$policy --obs $$obs --json $$out > /dev/null \
				|| { echo "parity-squared: $$mode $$policy $$obs is not exact, see $$out"; exit 1; }; \
		done; done; \
		out=$(SQ_FROM_ROOT)/$(SQ_PARITY_OUT)/exhaustive-$$obs.json; \
		$(SQ_RUN) --mode exhaustive --obs $$obs --json $$out > /dev/null \
			|| { echo "parity-squared: exhaustive $$obs is not exact, see $$out"; exit 1; }; \
	done
	@echo "parity-squared: all 14 runs exact; reports in $(SQ_PARITY_OUT)/"
else
test-squared: test-squared-ref
endif

test: test-squared
