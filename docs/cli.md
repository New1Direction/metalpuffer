# Command-line options

Run `./metalpuffer --help` for the full list, and `./metalpuffer --minigrid-help`
for the independent MiniGrid trainer. `--env breakout` is Mini Breakout
(built-in), our own small game. PufferLib's Breakout is
`--env-metal examples/puffer_breakout.metal`.

- **Games and plugins:** `--env <squared|snake|breakout>`, `--env-lib <path.dylib>` (incl. `examples/shm_bridge.dylib`), `--env-metal <path.metal>` (supports `#include "physics2d.h"`), `--backend <gpu|cpu>`, `--init-env <name> [--metal|--c11]`
- **Algorithm, curiosity and TD3:** `--algo <ppo|td3>`, `--rnd-coef <float>`, `--rnd-lr <float>`, `--replay-size <N>`, `--batch-size <N>`, `--tau <float>`, `--explore-noise <float>`, `--policy-noise <float>`, `--td3-updates <U>`, `--td3-warmup <N>`
- **Network and precision:** `--arch <mingru|mlp>`, `--fp16` (default), `--fp32`, `--obs-rms`, `--symlog`, `--squash-actions`
- **Encoders and rollout:** `--obs-shape <C,H,W>`, `--entity-obs <E,K,D>`, `--entity-self-attn`, `--entity-embed <Dm>`, `--entity-heads <nH>`, `--num-envs <N>`, `--bptt <T>`, `--hidden <H>`, `--layers <L>`, `--epochs <E>`, `--minibatches <M>`, `--total-steps <S>`, `--async`, `--seed <u64>`
- **Several Macs (tested on one Mac over loopback):** `--dist-master <host:port>`, `--dist-rank <r>`, `--dist-world <W>`, `--dist-mode <sync|pbt>`, `--sync-every <K>`, `--dist-momentum <beta>`
- **Imitation:** `--bc <demos.bin>`, `--bc-epochs <E>`, `--kl-ref <ckpt>`, `--kl-coef <float>`, `--record-demos <out.bin>`
- **Automatic difficulty:** `--curriculum <metric|return>`, `--curr-target <float>`, `--curr-step <float>`, `--difficulty <float>`
- **Self-play and several policies:** `--self-play`, `--sp-pool <N>`, `--sp-every <I>`, `--num-policies <K>`, `--eval-opp <ckpt>`
- **PPO and optimizer:** `--lr`, `--target-kl <float>`, `--gamma`, `--gae-lambda`, `--clip-coef`, `--vf-coef`, `--ent-coef`, `--max-grad-norm`, `--wd`, `--no-anneal`
- With `--opt muon`, plain and `--entity-obs` encoders support matrix updates. Both Muon scopes include entity projection and attention weights. Biases use AdamW. Convolutional encoders and separate critic observations remain unsupported.
- For plain encoders on the GPU backend, `--muon-input-gains COUNTxGAIN,...` optionally scales Muon updates by input group. Entity encoders consume pooled features and reject these gains. The counts must cover all inputs in order, with gains greater than zero and at most 4096. The default is one for every input. See the [Breakout recipe and transfer results](../bench/learning/README.md#training).
- **Checkpoints, logs, scoring and export:** `--save <ckpt>`, `--save-best <ckpt>`, `--log <metrics.jsonl>`, `--load <ckpt>`, `--eval [ckpt]`, `--episodes <N>`, `--deterministic` / `--stochastic`, `--record-eval <out.html|out.json>`, `--export-infer <out.json|out.mpw>`, `--convert <ckpt> <out.json|out.mpw>`
- **Monitoring and tuning:** `--sweep <trials>`, `--web <port>` (live Canvas + SSE plugin RGBA streaming), `--no-tui`, `--profile`

## Environment variables

- `MP_CPU_SHARE=0` trains on the GPU only. A fraction such as `0.2` fixes the
  CPU's part of each minibatch. By default it adapts to timing, so identical
  seeds can give different weights.
- `MP_CPU_THREADS` sets the number of CPU training threads.
- `MP_CPU_LAG=0` keeps every update in the same iteration. `MP_CPU_LAG=1` lets
  the CPU finish part of the first minibatch one iteration later. Self-play uses
  0 by default, because the later updates may weaken play.
- `MP_PROFILE_KERNELS=1` prints GPU time per kernel, and `MP_CPU_SHARE_DEBUG=1`
  prints the CPU split and wait times. Leave both off when timing.
- `MP_FLASH128=1` turns on the 128-unit FlashPPO kernel.
