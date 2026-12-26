# Isolated M4 measurements

Additional raw data is omitted. See the [evidence guide](../EVIDENCE.md).

These experiments inform engineering choices. No number from these
microbenchmarks is reported as a training or a policy inference rate.
Run in the project root on an idle Apple Silicon Mac.

```bash
D=$(mktemp -d)
DPROBE=bench/learners/probes
bash "$DPROBE/build.sh"
"$DPROBE/probe" > "$D/probes.jsonl"
python3 "$DPROBE/summary.py" "$D/probes.jsonl" --json "$D/summary.json"
```

## Encoder projection

Use the real first-layer shapes from the relative encoder. Each learner
has its own 16 by 96 input and H by 96 weight matrix. The isolated
operator is X times W transpose. The test varies H from 16 to 64 and the
population from one to 512. No bias, nonlinear activation, environment
or update is present. Generate dyadic inputs with small exact partial
sums. Check every FP32 output bit against double precision, including
after the warmup.

The CPU methods use the existing [NEON and SME2 code](../../../src/sme2_gemm.hpp).
Both hold their preferred weight layout prepacked across repetitions.
SME2 packs inputs on each call and pads width 16 to 32. Multiple
workers process disjoint learner slices without a per-tick join. Each
Metal dispatch uses a pair of SIMD groups per 16 by 16 tile. The
Metal measurement includes host encoding, command buffers of at most
256 dispatches each and blocking completion. Application training
normally fuses many of these operations and has additional dependencies.
The measurement tests an isolated offload decision, and cannot estimate
the benefit of a future fused CPU trainer or concurrent CPU/GPU split.

## World transport

Use 8,192 lanes. Each dispatch takes 64 decisions per lane for eight
dispatches. The native step, reset, random sampling and seed allocation
run unmodified. Each method uses the same initial boards, final
board and RNG comparison against the host, and a rolling check of
the step count, reward type, time and termination bits. Primary
differential coverage against Python lives in [the parity report](../ENVIRONMENTS.md).

* **aos** stores 625 cells in each lane's world regardless of board size.
* **compact** specializes the cell array length to the current task's
  area, retaining every cell and the exact header.
* **thread** gathers one compact world per thread at dispatch start
  and scatters it at dispatch end. This isolates the cost of local storage.
* **soa** stores a separate column for each aligned 32-bit field or
  pair of 16-bit cells across all lanes. It uses the same local gather
  and scatter, transposed for neighboring lanes.

Both experiments rotate contenders in a fixed pseudorandom order. Raw
outputs retain one validation warmup (−1) and five timed repeats per
configuration. Specialization and transfers between the CPU and GPU
are outside the timed loop. Application startup and output are measured
separately in the full runs.

## Results on the base Apple M4

Raw trials contain all 63 combinations with six
observations apiece. All 378 checks were exact. Rates below are medians
of the five timed repeats, in millions per second.

| Independent matrices | H | NEON, 1 worker | NEON, 10 workers | SME2, 1 worker | SME2, 4 workers | Metal |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 31.00 | — | 120.47 | — | 4.53 |
| 1 | 32 | 15.41 | — | 123.33 | — | 4.39 |
| 1 | 64 | 7.70 | — | 64.20 | — | 4.41 |
| 16 | 16 | 30.53 | 141.53 | 123.66 | 233.02 | 63.46 |
| 16 | 32 | 15.46 | 71.37 | 124.95 | 239.50 | 51.54 |
| 16 | 64 | 7.69 | 37.25 | 64.53 | 124.58 | 35.81 |
| 512 | 16 | 30.60 | 149.78 | 113.38 | 223.45 | 209.10 |
| 512 | 32 | 15.53 | 79.59 | 113.20 | 230.32 | 109.80 |
| 512 | 64 | 7.75 | 39.21 | 61.45 | 122.12 | 56.78 |

SME2 performed well here, including at 512 learners. These are
first-layer output rows. Moving just this layer to the CPU would
split a fused policy and introduce two synchronization points per
tick. There is no evidence here that such a split improves training.

| Task | AoS bytes | Compact bytes | AoS | Compact | Thread | SoA |
|---|---:|---:|---:|---:|---:|---:|
| Empty 8 | 1,368 | 240 | 1,228.48 | 2,141.04 | 1,377.04 | 1,440.02 |
| FourRooms | 1,368 | 840 | 1,280.52 | 1,315.02 | 1,077.22 | 1,123.45 |
| Dynamic Obstacles | 1,368 | 240 | 172.07 | 155.03 | 175.02 | 174.70 |

Here the rates are game decisions with random actions. The compact
layout saved space on every board but lost throughput on Dynamic
Obstacles. The transposed layout also has no consistent lead across
tasks. All registered end-to-end measurements use the general world
layout with exact checkpoint serialization.
