# Phase 9: profiling and optimizing MetalPuffer after the frozen baseline

This directory holds the tools for the brief's Phase 9. The Metal baseline (the confirmatory session at commit
`b07d140`) is frozen and is not rerun. [PLAN.md](PLAN.md) states the rules and fixes each change's checks before its
runs.

| File | What it does |
|---|---|
| `run_profile.py` | Runs each confirmatory arm's exact command, shortened and with `MP_PROFILE_KERNELS=1`, and records the GPU time of each phase of an iteration |
| `phases.py` | Builds those commands from `runner/jobs.py`, reads the engine's profile output, groups the phases and computes the layer products' rates |
| `gemm_reference.mm` | Times Apple's MPS fp16 GEMM on the MinGRU layers' matrix shapes (each arm's, and Track A's at hidden 128), with the weight gradient also into fp32 as MetalPuffer's MPS path writes it, and on a 4096³ product as the GPU's practical ceiling |
| `speed_compare.py` | Runs configurations with and without one engine option, alternately in a balanced order, and compares their steady-state rates as the benchmark defines them |
| `learning_check.py` | Reruns the tuned arm's confirmatory seeds with one engine option on, launched and recorded as `run_metal.py` does, for the learning-quality check |
| `learning_compare.py` | The learning-quality check's analysis: each seed's final score against the frozen run of the same seed, and PLAN.md's three conditions. It refuses runs other than the plan's |

## Commands

From the repository root, on an otherwise idle Mac:

```sh
make metalpuffer
python3 bench/cross-platform/optimization/run_profile.py --out bench/cross-platform/results/profile/<name>
clang++ -O2 -std=c++20 -fobjc-arc bench/cross-platform/optimization/gemm_reference.mm \
    -o bench/cross-platform/build/gemm_reference -framework Metal -framework MetalPerformanceShaders -framework Foundation
bench/cross-platform/build/gemm_reference > bench/cross-platform/results/profile/<name>/gemm_reference.jsonl

# Speed of an engine option against the default path, 4 interleaved repeats in a balanced order
python3 bench/cross-platform/optimization/speed_compare.py --option MP_MPS_GEMM=1 --out <dir>

# The learning-quality check of an engine option; sealing its session (learning_check.py does not), evaluating it,
# and the plan's analysis
python3 bench/cross-platform/optimization/learning_check.py --option MP_MPS_GEMM=1 --seeds 101 130
(cd bench/cross-platform && python3 -c "from pathlib import Path; from runner.sums import write_sums; \
    write_sums(Path('runs/metal/<session>'))")
PYTHONPATH=bench/cross-platform python3 -m runner.evaluate bench/cross-platform/runs/metal/<session>/tuned-*/
python3 bench/cross-platform/optimization/learning_compare.py \
    --baseline bench/cross-platform/runs/metal/confirmatory-20261216 \
    --option bench/cross-platform/runs/metal/<session> --out <dir>
```

## How the profile works

With `MP_PROFILE_KERNELS=1`, MetalPuffer gives each phase its own compute encoder and samples the GPU's timestamps at
the encoder's start and end:
- the rollout's network and the env step;
- the minibatch gather;
- each MinGRU layer's forward product and scan;
- the heads and the loss;
- each layer's backward scan, weight gradient and input gradient;
- the gradient norm and AdamW.

It prints the GPU time per iteration of each phase, averaged after 3 warm-up iterations, and the update's shape.
Splitting encoders adds a little GPU time: the sums come to 97–99% of the command buffers' GPU time.

The profiler only adds encoders. With it on, and with it off, each arm's saved weights equal the frozen binary's byte
for byte (checked on all three arms).
