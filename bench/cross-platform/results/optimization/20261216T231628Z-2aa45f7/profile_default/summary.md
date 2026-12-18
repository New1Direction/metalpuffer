# GPU time by phase

GPU ms per iteration of each group of phases (measured; the shares are calculated), and the rate of the MinGRU layer products (calculated from their measured times and the shapes the engine printed).

| Group | track_a | defaults | tuned |
|---|---|---|---|
| layer_gemm | 7.05 (30.4%) | 31.79 (52.6%) | 7623.16 (61.6%) |
| scan | 6.00 (25.9%) | 11.69 (19.3%) | 2712.23 (21.9%) |
| rollout | 6.51 (28.1%) | 9.17 (15.2%) | 1282.65 (10.4%) |
| input_layer | 1.55 (6.7%) | 3.83 (6.3%) | 358.62 (2.9%) |
| heads_and_loss | 1.17 (5.0%) | 2.58 (4.3%) | 232.47 (1.9%) |
| gather | 0.85 (3.7%) | 1.12 (1.8%) | 144.56 (1.2%) |
| optimizer | 0.03 (0.1%) | 0.25 (0.4%) | 25.26 (0.2%) |
| advantages | 0.03 (0.1%) | 0.02 (0.0%) | 0.87 (0.0%) |
| sum of phases | 23.19 | 60.44 | 12379.82 |
| command buffers | 23.78 | 62.05 | 12479.08 |
| fwd_gemm TFLOPS | 1.54 | 2.65 | 2.51 |
| bwd_dx TFLOPS | 1.12 | 2.40 | 2.45 |
| bwd_dw TFLOPS | 1.56 | 2.27 | 2.35 |
