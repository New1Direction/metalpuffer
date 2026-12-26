# CPU challenger and regression checks

The worker and policy kernels derive from the local MetalPuffer revision
`4ab252af0f919161a65938949ba0d90431fb90c9` under `bench/verification`.
The earlier direct build failed an ordered episode comparison. Its faster
timings are disqualified. In three full single-game traces the first difference
was in ball position after a paddle collision. Substituting the packed policy
alone preserved all bits. Substituting the other physics translation alone
reproduced the difference.

This version links the frozen evaluator's existing `breakout_ref_fma.o`.
The parent performs all 1,024 upstream resets in the new scorer process and
preserves the global lane seed, state, log and observation. Each child reuses
its own loaded policy within that invocation and refills retired slots. No
state survives into the next measured launch. The original Python code still
writes and hashes all ordered games before the verified timestamp.

Each build tests the linked physics wrapper against the three recorded collision
states. The fixture runs in a separate executable and never enters a timed
binary. It also verifies the pinned cooperative observation layout. Eight
CUDA lanes write scalar entries 0 through 7. Slots 8 and 9 remain zero in
this upstream path, and all 108 brick entries are binary. The sparse encoder
relies on these facts. No observations are overwritten to enforce them.

The independent check build compares policy logits against the
separately compiled frozen policy object, checks the recurrent state,
encoder, projection and sampled actions, and replays each step to compare
observations, rewards, environment state and logs. Every export must also
pass an independent frozen `evaluate.py --crosscheck`. Identical scores
alone cannot qualify the scorer.
