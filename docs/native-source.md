# MetalPuffer native source

Build and train reinforcement learning policies on an Apple silicon Mac.
You need Metal and the Xcode Command Line Tools. If the compiler is missing,
run `xcode-select --install` and finish the installer first. Use a native
arm64 terminal in this directory.

```bash
make -j2
make demo DEMO_VIEW=terminal
```

The demo trains on MiniGrid Empty 8×8 and prints evaluation results. To see
the dashboard, use `make demo DEMO_VIEW=dashboard` in a graphical session.
For a checkpoint you can keep, follow the
[save and reload example](https://github.com/New1Direction/metalpuffer/blob/v0.1.0/RELEASE.md#save-and-reload-a-policy).

## What is included

- The trainer, Metal shaders, CPU environments and inference runtimes.
- The MiniGrid demo and top-level C and Metal plugin examples. `make examples`
  builds the C plugins. `./metalpuffer --init-env my_game` creates a new
  Metal environment if the destination is free.
- Two optional checks. With Python 3.13 or later, run them after building.

```bash
python3 -B bench/test_first_run.py
python3 -B bench/test_checkpoint_roundtrip.py
```

Use the [full repository](https://github.com/New1Direction/metalpuffer/tree/v0.1.0)
for the benchmark archives, historical checks, driving reference tests,
MetalHuman demos and tooling. The research and MetalHuman targets in the
shared Makefile require files from that checkout.
