# GPU time by phase

GPU ms per iteration of each group of phases (measured; the shares are calculated), and the rate of the MinGRU layer products (calculated from their measured times and the shapes the engine printed).

| Group | track_a | defaults | tuned |
|---|---|---|---|
| rollout | 6.44 (27.9%) | 8.98 (84.9%) | 1289.72 (87.4%) |
| gather | 0.84 (3.7%) | 1.10 (10.4%) | 145.47 (9.9%) |
| optimizer | 0.03 (0.1%) | 0.26 (2.4%) | 24.67 (1.7%) |
| heads_and_loss | 1.16 (5.0%) | 0.22 (2.1%) | 14.26 (1.0%) |
| layer_gemm | 7.04 (30.5%) | 0.00 (0.0%) | 0.00 (0.0%) |
| scan | 6.01 (26.0%) | 0.00 (0.0%) | 0.00 (0.0%) |
| input_layer | 1.55 (6.7%) | 0.00 (0.0%) | 0.00 (0.0%) |
| advantages | 0.03 (0.1%) | 0.02 (0.2%) | 0.87 (0.1%) |
| sum of phases | 23.11 | 10.58 | 1474.99 |
| command buffers | 23.71 | 53.13 | 10301.21 |
| fwd_gemm TFLOPS | 1.55 | nan | nan |
| bwd_dx TFLOPS | 1.12 | nan | nan |
| bwd_dw TFLOPS | 1.55 | nan | nan |
