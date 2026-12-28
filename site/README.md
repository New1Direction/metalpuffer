# The MetalPuffer page

This folder is [new1direction.github.io/metalpuffer](https://new1direction.github.io/metalpuffer/).
It is plain HTML, CSS and JavaScript with no build step and no libraries. To see it on your own
computer, run this from the repository root and open <http://localhost:8000>.

```bash
python3 -m http.server 8000 -d site
```

[The workflow](../.github/workflows/site.yml) publishes the folder when a change reaches `main`. It runs
this check first, which needs Node 20 or later and takes about 15 seconds.

```bash
node site/check.mjs
```

## What is real

**The walkers** are the repository's own solver ([xpbd3.h](../shaders/xpbd3.h)), body
([metalhuman.h](../shaders/metalhuman.h)), inference runtime ([puffernet.h](../runtime/puffernet.h)) and
frozen policy ([walk.mpw](../examples/metalhuman/results/walk.mpw)), compiled to WebAssembly by
[wasm/walk.cpp](wasm/walk.cpp). The check replays the 100 trials recorded in
[walk-metal.csv](../examples/metalhuman/results/walk-metal.csv). Every one stays up for 20 seconds and ends
within a centimetre of the distance recorded on Metal, about 15 metres. With the policy off, all 100 fall.

**The starter game** is the one `--init-env` writes. The check compares the listing with
[main.mm](../src/main.mm) line by line.

**The big fish and the letters** are not recordings either. The fish is a formula in
[js/metal.js](js/metal.js) that goes from a flat sheet to a ball. The letters solve for the shape a thin
steel skin takes under pressure. See [tools/letters.py](tools/letters.py).

## Live training

[wasm/train.cpp](wasm/train.cpp) is a port of what `make demo` runs. It uses the same game code
([envs/minigrid](../envs/minigrid)), network, inputs, starting weights, random numbers, rollouts, loss and
optimizer settings. The learning code is new, and these things differ:

- It runs on the CPU, in up to four workers, and stops after 131,072 decisions for each policy. The demo
  runs on the GPU for a million.
- It uses 32-bit floats throughout. The demo keeps activations and working weights in 16 bits, so the same
  seed drifts apart over time.
- The page holds it to about six and a half rollouts a second, or there would be nothing to watch. How long
  it takes says nothing about the speed of either version.
- The page shows each policy's exact average score. The game has 144 positions and one starting board, so
  this can be worked out without playing. The demo plays 100 games.

Both versions compute the network once for each position and look the result up for every decision.

The check trains the 512 seeds of an [earlier study](../bench/learners/experiments/REPLICATION.md) and
compares them with what was recorded on Metal.

| Decisions for each policy | Average score here | Recorded on Metal | Correlation over the 512 seeds |
|---:|---:|---:|---:|
| 24,576 | 0.381 | 0.382 | 0.993 |
| 49,152 | 0.922 | 0.921 | 0.974 |

Each average is over 100 games for each policy. This shows that the port learns the same way. It is not a
benchmark of anything.

## Rebuilding the parts

The compiled files are checked in, so you only need these after a change.

| File | Made by | Needs |
|---|---|---|
| `engine/walk.wasm`, `engine/train.wasm` | `wasm/build.sh` | LLVM clang with wasm32, wasi-libc, binaryen |
| `engine/letters.gz` | `tools/letters.py` | Python with numpy, scipy, shapely, triangle, fonttools and brotli |
| `engine/walk.mpw`, `engine/mannequin.bin` | copied from `examples/metalhuman` | |
| `images/`, `../assets/banner-*`, `../assets/walkers.jpg` | `tools/film.cjs`, which films the page a frame at a time | Playwright |

## Licences

The code here is under the repository's [MIT licence](../LICENSE). The typefaces are Gasoek One, Archivo and
Martian Mono, each under the SIL Open Font License in [fonts/](fonts). The mannequin is from
[Quaternius' Universal Animation Library](https://quaternius.itch.io/universal-animation-library) (CC0).
The credits for the picture of the crowd are in
[its own README](../examples/metalhuman/people/README.md#credits).
