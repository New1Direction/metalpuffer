# Matched NAVIX log memory

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

[Plan](POPULATION_PLAN.md) · [PIN](../navix_compare/PLAN.md) · Ordinary · Packed · Qualification

The original `jax.jit(jax.vmap(agent.train))` at 512 learners, 16 lanes,
1M decisions each on KeyCorridor needs 7,753,318,048 bytes according to
XLA on this M4. That is a compiler estimate for input, output and
temporary storage, net of aliases. It excludes JAX, Python and other
memory. The uncompressed 1M job was compiled only. It exceeded the
4 GB predeclared buffer limit.

| XLA report in bytes | Ordinary logging | Packed logging |
|---|---:|---:|
| Arguments | 4,096 | 4,096 |
| Output | 4,687,382,792 | 149,142,800 |
| Temporary | 3,065,931,160 | 1,276,299,680 |
| Total | 7,753,318,048 | 1,425,446,576 |

[The adapter](packed.py) calls the pinned `PPO.update` unchanged and
returns its state unchanged. The outer scan now accumulates a packed
episode mask, exact reward subtotals and an integrity flag along with
the original diagnostic logs. It validates every episode time against
the preceding frame, the following frame, and the boundary states,
including every reset. The game reward is zero outside a terminal step
and lies in [−1, 1]. Nonzero values in these registrations have magnitude
at least 0.1. A float32 reward here is an exact multiple of 2⁻²⁷.
Two signed integer subtotals recover the exact FP64 sum for every
800-decision rollout without enabling JAX x64. Each residual is checked
before summation. Both packing and in-graph checks run on the training
clock. The host restores the existing archive format, checks the
integrity flags, model weights, optimizer and environment counters,
and replays exports on the same CPU evaluator.

## Paired qualification

Before the larger comparison, run all six matched tasks first with
16 policies at 32,000 decisions, then 512 policies at 8,000 decisions
each. Use fresh seeds with the offsets in [the fixture code](check_logs.py).
Alternate which program runs first. Both use the same observation
adapter, starting parameters and random keys. Across 12 pairs and
27,648,000 decisions per mode, all 240 pairs of final state arrays
matched bit for bit. This includes actor, optimizer, counters, RNG
and the complete final environment state. All reported diagnostics,
done masks, per-rollout episode counts and rewards agreed. Peak RSS
during these checks reached 2,115,239,936 bytes. These runs exercise
logging integrity. Use the main study for speed and learning.

Use the [JAX environment and CPU bridge](../navix_compare/README.md)
on Apple Silicon. Run from the repository root.

```bash
C=bench/learners/controls
D=$(mktemp -d)
python "$C/xla_memory.py" "$D/ordinary.json"
python "$C/xla_memory.py" "$D/compact.json" --packed
python "$C/check_logs.py" "$D/qualification.jsonl" --collect
python "$C/check_logs.py" "$D/qualification.jsonl"
```
