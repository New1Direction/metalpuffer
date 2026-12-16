# Native play of the evaluator check's checkpoints (development data)

The evaluator check `../20261216T145025Z-8f293a9/` compared MetalPuffer's own GPU evaluation with the independent
evaluator. It failed for trial 08's MLP. This diagnosis plays the same two checkpoints through the parity harness's
`--mode native` (plan amendment 5) under the check's own protocol: 4,096 envs, one episode each, seed 900003, step cap
36,000. The harness plays the evaluator's CPU policy, with its sampler and draws, in the Metal port of `breakout.cu`
and, paired, in the reference env. No plan registers this analysis.

- Commit `e526a24`, clean tree. Harness `build/breakout_parity_fma`, SHA-256 `d6ddfb106113aaa3…f9a4`. MetalPuffer
  binary (for the conversion only) `52a5e2d0…f934`, as in the check.
- Command, from the repository root:

  ```sh
  python3 bench/cross-platform/runner/native_check.py results/evaluator_check/20261216T145025Z-8f293a9/report.json
  ```

- Files: `report.json`, and one episodes CSV per checkpoint (each env's reference and native score, steps,
  truncation, and the step after which its two copies first differed).

## Results (measured)

The reference side reproduced the check's evaluator result exactly (episodes, truncated, mean score, mean steps).

| | trial 08, MLP 256×7 | trial 10, MinGRU 128×5 |
|---|---|---|
| Evaluator: reference env, CPU policy | 15.470 | 75.551 |
| Native: Metal env, the same CPU policy and draws | 16.505 | 77.055 |
| Native minus reference, paired, 95% t interval | +1.036 (+0.839 to +1.232) | +1.504 (+0.164 to +2.845) |
| MetalPuffer's own `--eval`: Metal env, GPU policy, 12,800 episodes | 15.976 | 75.162 |
| `--eval` minus native, two independent samples, 95% interval (calculated) | −0.529 (−0.898 to −0.160) | −1.893 (−3.178 to −0.609) |
| Envs whose two copies parted | 4,096 of 4,096, median after step 1 | 4,096 of 4,096, median after step 1 |

**Control (`uniform_control/`):** a uniform random policy, 8 seeds × 4,096 envs, the same harness:

```sh
for s in 1 2 3 4 5 6 7 8; do
  bench/cross-platform/build/breakout_parity_fma --mode native --eval-policy uniform --envs 4096 \
      --seed $((910000 + s)) --max-steps 36000 --episodes-csv s$s.csv > s$s.json
done
```

Native minus reference: +0.0006 (95% interval −0.0009 to +0.0020) over 32,768 paired episodes, with a mean score of
0.58; every env parted.

## Reading

- The two trained policies score higher in the env they trained in, the Metal port with Metal's own `sin` and `cos`,
  than in the reference env: by about 1 to 1.5 points, or 2% to 7%. Every pair parts after its first step, so the two
  sides play different episodes from the same start.
- A uniform policy shows no such difference, so the Metal env is not easier in itself. A uniform policy seldom returns
  the ball, though, so this control covers little more than the start of an episode.
- MetalPuffer's own `--eval` scored below the evaluator's CPU policy playing in the same Metal env, by 0.53 and 1.89
  points. Its protocol differs (64 envs, 12,800 episodes, the first to finish), and so do its network's arithmetic
  (fp16 on the GPU) and its random draws. This diagnosis does not say which of these matters.
- So the check's +0.51 gap for trial 08 is the net of two opposite effects: about +1.0 from the env's arithmetic and
  about −0.5 from MetalPuffer's own evaluation path. Neither is a fault in the evaluator, whose reference side was
  reproduced exactly.
