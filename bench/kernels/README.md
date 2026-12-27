# Checking Metal kernels

Run these checks from a clean checkout on Apple silicon. They test numerical
correctness. They do not measure training speed or policy quality.

```sh
set -e
make -j2
./metalpuffer --test-grad
./metalpuffer --test-algo
python3 -B bench/kernels/same_weights.py
d=$(mktemp -d)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation \
    -framework MetalPerformanceShaders bench/kernels/attention.mm -o "$d/attention"
"$d/attention"
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation \
    bench/kernels/tanh_all.mm -o "$d/tanh_all"
"$d/tanh_all"
rm "$d/attention" "$d/tanh_all"
rmdir "$d"
```

## What the checks compare

- `--test-grad` checks MinGRU gradients with cross-attention alone and with
  self-attention. `--test-algo` compares Muon and AdamW updates against a
  double-precision host implementation, checks which parameters each optimizer
  owns, and compares the split and single-threadgroup updates byte for byte.
- `same_weights.py` repeats each reference run before comparing saved
  checkpoints. Its Breakout object cases group the brick flags into eight
  slots. Each case changes only the Muon implementation while keeping the
  object layout and attention arithmetic fixed.
- `attention.mm` loads both production FP16 self-attention kernels and checks
  their forward outputs against a scalar FP64 softmax. It covers each slot
  count from 1 through 32, head widths 8, 16 and 32, and empty, full,
  single-slot and mixed masks. Masked rows must be zero. The absolute error
  limit for active rows is 0.002, the same bound used in the fused kernel
  tests. A nonfinite output or an incomplete GPU command fails the check.
- `tanh_all.mm` checks half-precision rounding for every FP32 bit pattern.
  NaNs compare by class. The learner retains the precise fallback near
  rounding boundaries.

## Controls

| Setting | Effect |
| --- | --- |
| `MP_MUON_SPLIT=0` | Use one threadgroup per matrix. |
| `MP_FIXED_LOOPS=0` | Use the original matrix loops. |
| `MP_ROLLOUT_ONE_BUFFER=1` | Request the original CPU game rollout schedule. |
| `MP_ENT_LIVE=1` | Pack used object slots on eligible FP16 networks without self-attention. This can reorder gradient sums. |
| `MP_SA_ROWS=0` | Use matrix self-attention for eligible FP16 heads. This can change rounding. |

The last two settings are opt-in. Checkpoint equality within a mode does
not imply equality across modes. A change to those defaults would need
a separate evaluation of learning quality.
