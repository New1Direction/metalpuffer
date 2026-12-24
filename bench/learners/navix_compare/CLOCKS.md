# NAVIX replication and clocks

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

The first control paired a steady-clock training duration with the difference between two CLOCK_MONOTONIC timestamps for validation. Its analyzer rejected two records. Both failures remain reproducible. The measured outer difference subtracts the process uptime duration from the process monotonic duration. All times below are milliseconds.

| Launch | First training difference | First outer difference | New training difference |
|---|---:|---:|---:|
| `simplecrossing-1000000-0-metal` | -2.48250 | -2.50558 | +0.00017 |
| `empty-8x8-1000000-1-metal` | -1.73667 | -1.75600 | +0.00021 |

The second control uses new uptime endpoints around the original Metal training interval and checks the same 1 ms bound. The largest absolute difference was 0.006125 ms. All 60 commands were repeated, in the same order. Both experiments replayed every evaluation from the exported parameters. Repeated seeds count once.

Across passes, 36/36 JAX terminal masks and 36/36 final JAX parameter digest lists agreed. 768/768 matched-workload policies had identical exported FP32 weights and 76,800/76,800 CPU episodes agreed on reward bits, termination flags and duration.

Every array in every corresponding archive was byte-identical.

The historical clock failure requires both sets of original timestamps,
which are omitted. [The clock comparison](../navix_clocks.py) takes
the two audit summaries as inputs. A [fresh collection](README.md#reproduction)
uses the corrected clock checks.
