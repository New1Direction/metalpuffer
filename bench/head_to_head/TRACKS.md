# What is matched

## Reference revisions

[Source inventory](manifests/sources.json) records the default branches,
HEADs, releases and availability check. At the 2026-12-20 UTC fetch,
[PufferAI/PufferLib on 5.0](https://github.com/PufferAI/PufferLib/tree/64e45702080a4fd60873ba0fbd0de6f08a16520b)
still resolved to the commit from the historical experiment. A branch name
is insufficient to pin a training executable. The runner fetches that
specific object into a clean checkout and checks the environment, config
and CPU inference files against the [vendored manifest](../cross-platform/reference/MANIFEST.sha256).
[MetalPuffer on main](https://github.com/New1Direction/metalpuffer/tree/d079611c09025e0af35f1e301c3ae16b7a8cae8e)
is also pinned. Generated benchmark sources live under the ignored build
directory. [prepare.py](prepare.py) and [overlay.py](overlay.py) require
their input contexts to match. They do not overwrite the two checkouts.

## A · Matched computation

A isolates a workload both engines can train. The Metal version is explicitly
adapted. The comparison would apply to these builds, schedules, accelerator
paths and system configurations. It cannot distinguish the hardware effect
from the software effect.

| Property | Shared choice or technical difference |
|---|---|
| Task | Upstream GPU Breakout, 118 ordered features, 3 categorical actions, one agent, 3 frames per call, 4,096 simultaneous games |
| Storage and math | Upstream features rounded to bf16 before widening. FP32 parameters, network inputs, hidden activations and gradients. MPS matrix operations and Metal kernels on M4, cuBLAS and CUDA on RTX. Reduction order, contraction, transcendental implementation and internal math modes can differ. |
| Network | Linear 118→32 encoder, 4 independent MinGRU layers with highway skips, one 32→4 policy/value projection. 3,776 + 4 × 3,072 + 128 = 16,192 trainable scalars. No convolution, feature standardization, symlog, trainable bias, self-play or recurrent weight tying. |
| Parameter layout | Metal pads 118 columns for alignment. It stores the three-action and scalar value heads separately. [Muon groups them](../../src/network.mm#L1243) into one 4×32 matrix. The adapter sets the scalar slots to zero, suppresses their gradients before norm clipping and disables their Adam update. Every export checks the zeroes. |
| Nonlinearity | Identity after the encoder. Sigmoid update and highway gates. Candidate equals a+0.5 for a≥0, sigmoid(a) otherwise. Metal stores gate before candidate. [The exporter](evaluate.py) reorders rows without changing values. |
| Initialization | Uniform over ±gain/√fan-in with gain √2 on the encoder and 1 elsewhere. Same distributions. Different generators, stream consumption, action sampling and seeded initial draws. The shared diagnostic explicitly supplies the same tensors. |
| Sequence handling | Carry across 32-step horizons. Zero recurrent state before a first observation. Backpropagate within horizon. Two sequential minibatches of 2,048 complete sequences (65,536 samples), one pass, synchronous training. |
| PPO targets | Recompute values for GAE at each minibatch, zero final advantage, clipped training rewards in [−1,1], no advantage normalization, no V-trace. CUDA stores the reward from action t at t+1, Metal at t. Apply the terminal mask of the successor. |
| Discount and loss | γ 0.96761483, λ 0.982877254, policy clip 0.81228894, value clip 4.97819614, value coefficient 3.46657705 and entropy coefficient 0.00489364704. |
| Update | Global norm cap 1.10759413. Muon with Nesterov momentum 0.869982362, five Newton–Schulz polynomials and aspect-ratio scale. Initial learning rate 0.0627130643, cosine decay with zero floor, no weight decay. The final update precedes the mathematical schedule endpoint. |
| Total | 762 rollouts, 1,524 optimizer updates, 99,876,864 agent decisions and 299,630,592 simulated frames. |

Upstream implementation references include [initialization and recurrence](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu#L201-L309),
[Muon](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu#L966-L1154),
[loss and advantage](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/algo.cu#L1424-L1685)
and [the minibatch loop](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/pufferl.cu#L1458-L1639).
The old 37-feature environment and its return threshold are outside this study.

### Shared update diagnostic

[diagnostic.py](diagnostic.py) derives a fixed 64 × 32 decision batch
from the held-out observations. Synthetic actions, log probabilities,
values, rewards and reset masks exercise clipping and BPTT. Two 32-sequence
minibatches use the full four-layer model. The CPU and CUDA diagnostics read
the same archived initialization from development seed 240003. The M4
diagnostic captures it at initialization. These are **test vectors only**.
No timed process imports them.

The [scalar calculation](native/update_cpu.cpp) uses double accumulation,
detaches GAE targets for a directional derivative check and follows the
upstream update equations. The numerical and analytic derivatives differ
by less than 6.0 × 10⁻⁹ in the two checks. On M4 the weight change has
relative L2 error 5.582 × 10⁻⁵, with maximum absolute parameter discrepancy
8.565 × 10⁻⁶. The corresponding momentum error is 1.310 × 10⁻⁷ relative.
[Raw vectors and per-minibatch statistics](raw/metal/diagnostic/update.json)
are retained. The prespecified diagnostic tolerance is 0.005 relative L2
for each full vector. This small-batch test supports the Metal adaptation.
It cannot establish bitwise equality, large-batch equality, identical
learning dynamics or agreement with an unexecuted CUDA update.

## B · Native training and H · Fixed recipe

The [menu](configs/arms.json) fixes four native candidates per system and
three equally weighted tuning seeds. Only tuning data select B. The
[selection rule](BENCHMARK_PLAN.md) is deterministic. H has its own fresh
runs at the earlier 55M budget even when the selected architecture matches
the anchor. Its cosine schedule therefore differs at equal intermediate
step counts. The earlier winner's [full recipe](../looped_m4/README.md)
is represented by the two-layer, four-minibatch setting. The control uses
corrected math, new seeds and the common clock and evaluation protocol.

On M4, the native preset uses a SiLU encoder, tanh candidate, learned
biases, mixed FP16/FP32 training and a separate Adam learning rate for
biases. Its training path is **hybrid**. Rollouts use the Metal GPU. Six
CPU threads with SME2 can compute part of the recurrent minibatch,
including a lagged portion, sharing memory with the GPU. The trainer
selects between fused rollout paths online. The synchronized clock charges
that choice and all deferred CPU work. See [the fence amendment](AMENDMENTS.md).

The pinned [upstream configuration](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/config/breakout.ini)
uses four layers, bf16 training with FP32 master weights, asynchronous
one-rollout pipelining and replay ratio 1.88528275. This yields three
complete optimizer minibatches per 131,072-sample rollout. The menu
includes trial 13 from the prior study, the upstream default and two
other native variants. Asynchronous runs may prefetch a rollout for the
next update. The checkpoint counter always measures consumed rollout
steps and the fence charges GPU work already issued. On the last rollout
there is no prefetch. No native ranking is inferred without running the menu.

## C · Same M4

The pinned PufferLib 5.0 implementation offers no official M4 **training**
path for this task. [The CPU option](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/build.sh#L279-L297)
defines PUFFERCPU_EVAL_MAIN for the standalone player, which builds
against the separate environment header. Its [entry point](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/src/puffercpu.c#L698-L768)
plays or evaluates checkpoints. [The training build](https://github.com/PufferAI/PufferLib/blob/64e45702080a4fd60873ba0fbd0de6f08a16520b/build.sh#L490-L528)
compiles pufferl.cu and links CUDA, NCCL, NVML, cuBLAS, cuSOLVER and cuRAND.
The switch --cu chooses the GPU environment. Omitting it does not enable
Apple GPU training. The checkout has no MPS or Metal trainer. The M4 CPU
does run the official inference code in the common evaluator. No same-M4
training ratio is available.
