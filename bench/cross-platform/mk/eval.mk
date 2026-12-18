# Independent Breakout evaluator (eval/): the reference env, fma build (closest to both GPUs' contraction), plus
# each engine's own CPU inference code: PufferLib's src/puffercpu.c and MetalPuffer's runtime/puffernet.h.
EVAL_CFLAGS := -std=c11 -O2 -Wall -Wextra -Ieval -Ireference

$(B)/eval_policy.o: eval/eval_policy.c eval/eval_policy.h
	@mkdir -p $(B)
	$(CC) $(EVAL_CFLAGS) -c $< -o $@

# Upstream's file is compiled as it is; only its warnings are relaxed.
$(B)/eval_policy_puffer.o: eval/eval_policy_puffer.c eval/eval_policy.h $(UPSTREAM)/src/puffercpu.c
	@mkdir -p $(B)
	$(CC) -std=c11 -O2 -Wall -Ieval -Ireference -Wno-unused-function -Wno-unused-variable -c $< -o $@

$(B)/eval_policy_mpw.o: eval/eval_policy_mpw.c eval/eval_policy.h ../../runtime/puffernet.h
	@mkdir -p $(B)
	$(CC) $(EVAL_CFLAGS) -I../../runtime -c $< -o $@

$(B)/breakout_eval: eval/breakout_eval.c eval/eval_protocol.h $(B)/eval_policy.o $(B)/eval_policy_puffer.o \
		$(B)/eval_policy_mpw.o $(B)/breakout_ref_fma.o
	$(CC) $(EVAL_CFLAGS) $(filter-out %.h,$^) -lm -o $@

# Checks that each env's logits do not depend on the batch it is evaluated in (tests/test_eval.py runs it).
$(B)/eval_logits: eval/eval_logits.c $(B)/eval_policy.o $(B)/eval_policy_puffer.o $(B)/eval_policy_mpw.o
	$(CC) $(EVAL_CFLAGS) $^ -lm -o $@

# The evaluator on the strict reference build, for tests that compare it with the strict parity harnesses
# (tests/test_native_eval.py). The benchmark's evaluator is the fma build above.
$(B)/breakout_eval_strict: eval/breakout_eval.c eval/eval_protocol.h $(EVAL_POLICY_OBJS) $(B)/breakout_ref_strict.o
	$(CC) $(EVAL_CFLAGS) $(filter-out %.h,$^) -lm -o $@

.PHONY: eval eval-objs
eval: $(B)/breakout_eval $(B)/eval_logits
eval-objs: $(EVAL_POLICY_OBJS)
