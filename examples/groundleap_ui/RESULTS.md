# Simulated desktop results

**Keep the deterministic preparation rule.** On this structured benchmark it resolved every request, matched the best joint PPO policy's simulated latency and cost less to run. The PPO experiment exposed two important failure modes, waiting indefinitely and missing an abstention when the control had no label. No policy was promoted or linked to the real desktop.

## Experiment

The [reproduction guide](README.md) specifies the task, split, training hyperparameters, model cards and measurement protocol. The host was an 8-core Apple M3 with 16 GiB, macOS 26.5 and Apple Clang 21.0.0. The local run used MetalPuffer base revision cb1ab54ebbcdaca7097742d92f1cc468cf8b2299 plus this uncommitted example. The frozen manifest records hashes for the added sources and the engine binary.

Training 14 models took 60.74 seconds of aggregate trainer wall time, including process startup and export. This excludes compilation, demonstration generation, test execution and evaluation. The timing actor has 7,044 parameters, the joint actor 7,434. Each has an additional 65-parameter value head. Native inference files are 28,564 bytes for timing PPO, 28,884 for timing BC and 30,444 for joint policies.

## Independent measures

Every row uses the same synthetic tasks within each split. Dev measures resolved requests out of 512. Test measures resolved requests out of 2,048, including 219 interruptions and 224 correct abstentions when handled. CI gives a 95% Wilson interval in percent for test resolution. Done counts the 1,605 executable test tasks with verified transitions. Clean counts test resolutions without excess work. RSS is peak training process memory in MiB. CPU p50/p95/p99 are nanoseconds per native policy invocation over 20,000 warm development decisions. Rules cost about 12.5 ns on average including timer overhead, below the timer granularity for meaningful single-call medians.

| Policy | Dev | Test | CI (%) | Done | Clean | Train s | RSS | CPU p50/p95/p99 ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| idle | 0 | 0 | 0.00–0.19 | 0 | 0 | – | – | – |
| random | 34 | 411 | 18.39–21.86 | 75 | 3 | – | – | – |
| final | 512 | 2048 | 99.81–100.00 | 1605 | 2048 | – | – | – |
| rules | 512 | 2048 | 99.81–100.00 | 1605 | 2048 | – | – | – |
| bc-joint-13 | 511 | 2045 | 99.57–99.95 | 1602 | 2045 | 0.78 | 34.6 | 417/500/542 |
| bc-joint-37 | 451 | 2040 | 99.23–99.80 | 1597 | 2040 | 0.77 | 35.2 | 417/459/500 |
| bc-joint-71 | 494 | 2017 | 97.86–98.93 | 1603 | 2017 | 0.28 | 34.4 | 458/459/500 |
| bc-timing-13 | 502 | 2048 | 99.81–100.00 | 1605 | 2048 | 0.79 | 33.5 | 417/458/500 |
| bc-timing-37 | 451 | 2048 | 99.81–100.00 | 1605 | 2048 | 0.72 | 33.5 | 417/458/459 |
| bc-timing-71 | 477 | 2048 | 99.81–100.00 | 1605 | 2005 | 0.33 | 33.5 | 417/458/459 |
| fp32-13 | 512 | 2048 | 99.81–100.00 | 1605 | 2048 | 11.16 | 38.1 | 458/459/541 |
| low-wait-13 | 27 | – | – | – | – | 7.13 | 27.2 | 417/459/459 |
| ppo-joint-13 | 512 | 2048 | 99.81–100.00 | 1605 | 2048 | 11.11 | 27.3 | 417/459/459 |
| ppo-joint-37 | 512 | 2012 | 97.58–98.73 | 1605 | 2012 | 10.03 | 26.9 | 458/459/459 |
| ppo-joint-71 | 512 | 2012 | 97.58–98.73 | 1605 | 2012 | 10.41 | 26.8 | 458/459/459 |
| ppo-timing-13 | 512 | 2048 | 99.81–100.00 | 1605 | 2048 | 2.65 | 27.1 | 417/417/459 |
| ppo-timing-37 | 512 | 2020 | 98.03–99.05 | 1577 | 2020 | 2.41 | 26.9 | 417/458/459 |
| ppo-timing-71 | 512 | 2048 | 99.81–100.00 | 1605 | 2048 | 2.18 | 26.9 | 417/458/459 |

Seed 13 joint PPO reached 387,298 training steps/s over 4,194,304 steps. Its native CPU process peaked at 1.55 MiB. One warm-cache load took 22.9 µs. The FP32 training control also resolved every test request and used 38.1 MiB trainer RSS versus 27.3 MiB for mixed precision. A single paired run cannot establish a speed advantage. CPU inference uses FP32 exports from both.

## Timing and failures

| Policy | Mean simulated completion | First effect p50/p95/p99 | Completion p50/p95/p99 |
| --- | ---: | ---: | ---: |
| Final-only rules | 860.9 ms | 400/800/1000 ms | 800/1300/1500 ms |
| Speculative rules | 764.0 ms | 300/700/900 ms | 700/1200/1500 ms |
| Joint PPO seed 13 | 764.0 ms | 300/700/900 ms | 700/1200/1500 ms |

These are elapsed virtual milliseconds after the final speech tick for the same 1,605 successful executable tasks. Preparation saved 96.8 ms on average under the simulator's assumed cache cost. Live voice, screen capture, AX, app response and human confirmation were never measured here.

- On development, low-wait PPO seed 13 resolved 27 of 512 requests. It timed out on every executable task. Its worst MetalPuffer recording contains 28 consecutive WAIT decisions. Increasing final waiting and timeout costs resolved all 512 in the matching joint PPO run. Its best recorded episode prepared, cancelled and re-prepared before completion.
- Joint PPO seeds 37 and 71 each missed 36 abstentions on icon-only missing controls. Their executable tasks all succeeded. Timing PPO seed 37 timed out on 28 icon-only requests with repeated questions, including 25 corrections.
- Joint BC seeds 13, 37 and 71 issued a wrong synthetic target in 3, 8 and 2 requests respectively, all involving retries. Seed 71 also missed 29 abstentions. No PPO policy issued a wrong target in this test. No tested policy issued on a partial, stale, unclarified or blocked observation. These protections exist in the simulator independently of learned behavior.
- Each evaluated trained model matched the first five ticks of the paired GitHub Issues request, cached MetalPuffer, explicitly cancelled on the correction and reached the correct repository tab on both branches.
- Both ABI builds passed address and undefined-behavior sanitizer checks. Every archived trace reproduced exactly from its exported policy and separately from its tape across 9,216 development and 34,816 held-out policy episodes. These reuses of tasks are not independent additional examples.

A stronger follow-up would replace near-perfect lexical and context indicators with real error distributions from consented, disposable fixtures. Freeze new app families and layout generators before tuning. Keep a deterministic abstention fallback.

## Local evidence

Under sweeps/groundleap_ui/release/ the checkpoint stem matches each policy name. For example ppo-joint-13.ckpt holds the trainer state and ppo-joint-13.mpw is the native model. [The guide](README.md) describes the remaining artifacts. Full SHA-256 values for this run follow.

~~~text
d78406d12061366104ec81d2ca7c98f3f720678cf65d9599936c5963dc11afd3  frozen.json
6bdee0ae56e0b7c888dadd15af8689dccc0f5ce77cb34ea4c36164c5357eb4f7  development/report.json
70704d4b2d00e8446d2735afe2f075a0195451aa653761be72c049910d15a442  held-out/report.json
~~~
