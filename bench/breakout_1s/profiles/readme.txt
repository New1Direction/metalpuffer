[profile] dispatch flash_ppo_train_h64_fast_f16 depth=1 obs_pad=40 threads=256 simd_width=32 static_tg_bytes=32768 max_threads=1024
[profile] config: horizon=32 envs=8192 hidden=64 layers=1 epochs=1 minibatches=2 minibatch_samples=131072
[profile] GPU time per iteration over 913 iterations (77 encoders/iter; samples at encoder boundaries, 1 GPU tick = 1.000 ns):
[profile]   flash_ppo         2.718 ms/iter  53.7%
[profile]   rollout_net       1.384 ms/iter  27.3%
[profile]   env_step          0.752 ms/iter  14.8%
[profile]   gae               0.072 ms/iter   1.4%
[profile]   rollout_boot      0.040 ms/iter   0.8%
[profile]   adv_stats         0.036 ms/iter   0.7%
[profile]   flash_reduce      0.033 ms/iter   0.7%
[profile]   rollout_copy      0.012 ms/iter   0.2%
[profile]   grad_norm         0.010 ms/iter   0.2%
[profile]   adamw             0.009 ms/iter   0.2%
[profile] host encode + submit 0.4251 ms/iter (overlaps GPU execution)
[profile] sum    5.066 ms/iter | command buffers    5.169 ms/iter | coverage  98.0%
[metalpuffer] Finished breakout (gpu-mlp-fp16): steps=240123904 | time=4.76s | Total SPS=50473627 | Trained SPS=50473627 | final_ep_return=20.303 (peak=20.594) | ep_len=976.7 | approx_kl=0.00000 | NaNs=NO
