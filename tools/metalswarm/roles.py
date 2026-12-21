"""The role ledger defines responsibilities. An entry alone is never counted as activity."""

GROUPS = {
    "cpu": (
        "Repack live CPU lanes and preserve global sampler IDs",
        "Eliminate redundant policy loads, allocations and file opens",
        "Preserve the NEON projection reduction order under specialization",
        "Optimize sparse input encoding without changing BF16 observation bits",
        "Separate queue tail latency from differences in episode length",
        "Investigate alternative recurrent layouts and exact logits-only inference",
        "Amortize output construction while retaining canonical game order",
        "Measure cache locality, core mix and worker scheduling costs",
    ),
    "metal": (
        "Reduce unnecessary command boundaries during recurrent rollout",
        "Trace dispatch frequency and GPU idle gaps in policy learning",
        "Investigate a different mapping of recurrent operations onto SIMD groups",
        "Reuse intermediate buffers without stale reads or hidden initialization",
        "Examine memory fences and minimum synchronization at rollout boundaries",
        "Test alternate Metal execution strategies and CPU/GPU cooperation",
    ),
    "ppo": (
        "Measure advantage computation and PPO memory traffic",
        "Optimize Muon updates while retaining finite gradients",
        "Study gradient clipping and update pass fusion",
        "Investigate optimizer numerics and competing factorizations",
        "Audit training threadgroup efficiency across minibatches",
    ),
    "sample": (
        "Find shorter fixed budgets preserving the low tail of scores",
        "Investigate unusual gain schedules and training representations",
        "Optimize rollout geometry at equal sample count",
        "Study learning-rate and momentum effects on sample efficiency",
    ),
    "startup": (
        "Separate process startup and synchronized learning on identical policies",
        "Profile export and checkpoint cost including all writes",
        "Account for the full launch-to-verified wall clock and its uncertainty",
    ),
    "review": (
        "Reproduce independent controls, exact game fields and sampled actions",
        "Challenge numerical behavior, parity and silent regressions",
        "Check statistical uncertainty, quality tails and missing outcomes",
        "Try to disprove reported savings with independent clean builds",
    ),
    "coord": (
        "Resolve candidate conflicts, combine discoveries and ablate interactions",
        "Investigate failed hypotheses, resource stalls and duplicated research",
    ),
}

PROTECTED = frozenset({"cpu-06", "metal-06", "ppo-04", "sample-02"})
PILOT = ("cpu-01", "startup-03", "coord-01", "review-01")
ROLES = {
    f"{family}-{i:02}": (family, brief)
    for family, group in GROUPS.items()
    for i, brief in enumerate(group, 1)
}

BRIEF = (
    "Own one measurable bottleneck. Read the last three relevant experiments before editing. "
    "State what would disprove your hypothesis, reproduce the problem, make a minimal change, "
    "and request an isolated benchmark. Post a patch, raw evidence and a command for a different "
    "agent to prove you wrong. Record failures and change direction when evidence warrants it."
)
