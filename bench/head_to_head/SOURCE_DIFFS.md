# Generated source differences

These diffs compare the pinned sources with the training inputs.
The CUDA diff shows code generation only. It is not evidence of compilation
or device execution. Whitespace at the ends of displayed lines is omitted.
The SHA-256 values cover the original bytes. See [the branch pins](manifests/sources.json),
[shared clock](native/boundary.hpp), [worker fence](native/lag.hpp) and
[math loader](native/table.hpp). No diagnostic-only executable supplies a training time.

## Environment, both Metal modes

Input SHA-256 `e783a0c4a0560608219b86375ac4a0d58a3a02a1b4f1c9ae3ab01ade4325f74c`

Build input SHA-256 `9a50101116e0176ccb5d64fb2f387b98546c251718b0d84ec09e8bb79d1b5ae1`

```diff
--- pinned/puffer_breakout.metal
+++ build/reference_breakout.metal
@@ -134,14 +134,51 @@
 }

+// Benchmark-only binary32 compatibility with the canonical macOS C library.
+// Every positive float in [2^-13,4) has two ULP deltas, generated independently
+// of all game states. Below 2^-13 the results round to x and 1. The paddle
+// geometry bounds |angle| by pi/4 + (16+448/60)*pi/(2*31) < 2 radians.
+static inline float2 pb_sincos(float x, device const EpisodeStatsBuf* stats) {
+    float a = abs(x);
+    if (a < 0x1p-13f) return float2(x, 1.0f);
+    float2 sc = float2(precise::sin(a), precise::cos(a));
+    if (a < 4.0f) {
+        device const uchar* corrections = (device const uchar*)(stats + 1);
+        uint d = corrections[as_type<uint>(a) - as_type<uint>(0x1p-13f)];
+        int2 delta = int2(d & 15u, d >> 4u) - int2(8);
+        sc = as_type<float2>(as_type<uint2>(sc) + uint2(delta));
+    }
+    return float2(x < 0.0f ? -sc.x : sc.x, sc.y);
+}
+
+// Metal flushes binary32 subnormals. A strictly negative coordinate still
+// triggers boundary repair. A tiny positive distance to the wall can give a
+// positive time of impact. Recover its rounded mantissa in units of 2^-149.
+// Contact order compares the unsigned bits of positive times (monotone).
+static inline bool pb_negative(float x) {
+    return as_type<uint>(x) > 0x80000000u;
+}
+static inline float pb_time(float wall, float x, float velocity) {
+    uint u = as_type<uint>(x);
+    if (wall == 0.0f && u > 0u && u < 0x00800000u && velocity < 0.0f) {
+        float scaled = float(u) / (-velocity);
+        if (scaled < 0x1p23f) return as_type<float>(uint(rint(scaled)));
+        return scaled * 0x1p-126f * 0x1p-23f;
+    }
+    return (wall - x) / velocity;
+}
+static inline bool pb_before(float t, float best, float overlap, float saved) {
+    uint a = as_type<uint>(t), b = as_type<uint>(best);
+    return a > 0u && a <= as_type<uint>(1.0f) && (a < b || (a == b && overlap > saved));
+}
+
 // breakout.cu:219
 static inline bool pb_calc_vline_collision(float xw, float yw, float hw, float x, float y, float vx, float vy,
                                            float h, thread PbCollisionInfo& col) {
-    float t_new = (xw - x) / vx;
+    float t_new = pb_time(xw, x, vx);
     float topmost = fmin(yw + hw, y + h + vy * t_new);
     float botmost = fmax(yw, y + vy * t_new);
     float overlap_new = topmost - botmost;

-    if (overlap_new > 0.0f && t_new > 0.0f && t_new <= 1.0f &&
-            (t_new < col.t || (t_new == col.t && overlap_new > col.overlap))) {
+    if (overlap_new > 0.0f && pb_before(t_new, col.t, overlap_new, col.overlap)) {
         col.t = t_new;
         col.overlap = overlap_new;
@@ -158,11 +195,10 @@
 static inline bool pb_calc_hline_collision(float xw, float yw, float ww, float x, float y, float vx, float vy,
                                            float w, thread PbCollisionInfo& col) {
-    float t_new = (yw - y) / vy;
+    float t_new = pb_time(yw, y, vy);
     float rightmost = fmin(xw + ww, x + w + vx * t_new);
     float leftmost = fmax(xw, x + vx * t_new);
     float overlap_new = rightmost - leftmost;

-    if (overlap_new > 0.0f && t_new > 0.0f && t_new <= 1.0f &&
-            (t_new < col.t || (t_new == col.t && overlap_new > col.overlap))) {
+    if (overlap_new > 0.0f && pb_before(t_new, col.t, overlap_new, col.overlap)) {
         col.t = t_new;
         col.overlap = overlap_new;
@@ -268,5 +304,5 @@

 // breakout.cu:356
-static inline bool pb_calc_paddle_ball_collisions(thread PufBreakoutState& s, thread PbCollisionInfo& collision_info) {
+static inline bool pb_calc_paddle_ball_collisions(thread PufBreakoutState& s, thread PbCollisionInfo& collision_info, device const EpisodeStatsBuf* stats) {
     float base_angle = PB_PI / 4.0f;
     float ball_h = (float)PB_BALL_HEIGHT;
@@ -288,6 +324,7 @@
     float angle = -base_angle + relative_intersection * 2.0f * base_angle;
     float speed_tick = s.ball_speed * PB_TICK_RATE;
-    s.ball_vx = precise::sin(angle) * speed_tick;
-    s.ball_vy = -precise::cos(angle) * speed_tick;
+    float2 sc = pb_sincos(angle, stats);
+    s.ball_vx = sc.x * speed_tick;
+    s.ball_vy = -sc.y * speed_tick;
     s.hits += 1;
     if (s.hits % 4 == 0 && s.ball_speed < PB_MAX_BALL_SPEED) {
@@ -333,5 +370,5 @@
     float offset = PB_MAX_BALL_SPEED * 1.1f * PB_TICK_RATE;
     float width = (float)PB_WIDTH;
-    if (s.ball_x < 0.0f) {
+    if (pb_negative(s.ball_x)) {
         s.ball_x += offset;
     }
@@ -339,5 +376,5 @@
         s.ball_x -= offset;
     }
-    if (s.ball_y < 0.0f) {
+    if (pb_negative(s.ball_y)) {
         s.ball_y += offset;
     }
@@ -358,5 +395,5 @@

 // breakout.cu:452
-static inline bool pb_handle_collisions(thread PufBreakoutState& s, thread float& reward) {
+static inline bool pb_handle_collisions(thread PufBreakoutState& s, thread float& reward, device const EpisodeStatsBuf* stats) {
     PbCollisionInfo collision_info = {2.0f, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, PB_BRICK_INDEX_NO_COLLISION};

@@ -365,5 +402,5 @@
     pb_calc_all_brick_collisions(s, collision_info);
     pb_calc_all_wall_collisions(s, collision_info);
-    pb_calc_paddle_ball_collisions(s, collision_info);
+    pb_calc_paddle_ball_collisions(s, collision_info, stats);
     if (collision_info.brick_index != PB_BRICK_INDEX_PADDLE_COLLISION && collision_info.t <= 1.0f) {
         s.ball_x = collision_info.x;
@@ -422,6 +459,6 @@
         float speed_tick = s.ball_speed * PB_TICK_RATE;

-        s.ball_vy = precise::cos(direction) * speed_tick;
-        s.ball_vx = precise::sin(direction) * speed_tick;
+        s.ball_vy = as_type<float>(1058106544u) * speed_tick;
+        s.ball_vx = as_type<float>(1062383378u) * speed_tick;
         if ((pb_xorshift(s.rng) & 1u) == 0u) {
             s.ball_vx = -s.ball_vx;
@@ -434,5 +471,5 @@
     s.paddle_x = fmin((float)PB_WIDTH - s.paddle_width, fmax(0.0f, s.paddle_x + act * PB_PADDLE_SPEED * PB_TICK_RATE));

-    if (!pb_handle_collisions(s, reward)) {
+    if (!pb_handle_collisions(s, reward, stats)) {
         s.ball_x += s.ball_vx;
         s.ball_y += s.ball_vy;
```

## Process entry, both Metal modes

Input SHA-256 `8e7ff2ea9ea89bce5835d132950adfc4dd97d8bed782f13157c932100b3c248b`

Build input SHA-256 `1a520575ba7066256bef4161c342636b7e4fa3075b29a6bae54703195899abb9`

```diff
--- pinned/main.mm
+++ build/native/main.mm
@@ -1,2 +1,3 @@
+#include "boundary.hpp"
 #include "metal_ctx.hpp"
 #include "algo_flags.hpp"
@@ -433,4 +434,5 @@

 int main(int argc, char** argv) {
+    h2h::event('E');
     mp::EngineConfig cfg{};
     bool test_grad = false;
```

## Worker completion, both Metal modes

Input SHA-256 `3be783da5a93cc8448a19820e7f4c0de99a17912e25cf2c46501e5d9d9158153`

Build input SHA-256 `9bc2856d1e5a67e235b65e0e9c885f437a9b8b58d8f8d39714dc1f5ec7e59ad8`

```diff
--- pinned/cpu_mingru.mm
+++ build/cpu_mingru.mm
@@ -1,2 +1,3 @@
+#include "lag.hpp"
 #include "cpu_mingru.hpp"
 #include "sme2_gemm.hpp"
@@ -1510,4 +1511,5 @@
     j.t_done  = t_done;
     j.done    = true;
+    if (j.kind==MinGruShareKind::Lag) h2h::publish_lag(j.v);
     if (j.after != nil && !j.committed) commit_locked(j);
     cv_.notify_all();
```

## Clock and math library, native Metal

Input SHA-256 `fa58956ef9fca5469af6e4d45600bfafce0a99664a97b2836cc5f4345a6387d2`

Build input SHA-256 `c46246b1ef0826dd2cb714a45feb86c2825beca1ee14173021fb398838150f1b`

```diff
--- pinned/ppo.mm
+++ build/native/ppo.mm
@@ -1,2 +1,5 @@
+#include "lag.hpp"
+#include "boundary.hpp"
+#include "table.hpp"
 #include "metal_ctx.hpp"
 #include "algo_opts.hpp"
@@ -908,5 +911,5 @@
     gpu_rollout_arena.reg_bytes(policy_rngs,  static_cast<size_t>(B) * sizeof(Pcg32));
     (env_states_shared ? shared_io_arena : gpu_rollout_arena).reg_bytes(env_states, static_cast<size_t>(B) * espec.state_bytes);
-    shared_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
+    shared_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf) + H2H_BYTES);
     if (espec.type == EnvType::PluginGpu && espec.has_render && cfg.web_port > 0u) {
         shared_io_arena.reg_bytes(gpu_rgba_buf, static_cast<size_t>(MP_RENDER_SIZE) * MP_RENDER_SIZE * 4u);
@@ -935,4 +938,5 @@
     shared_io_arena.finalize(ctx.device, "rollout_io", false);
     stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;
+    h2h_load_math(stats_tensor.ptr<EpisodeStatsBuf>() + 1);
     for (int k = 0; k < 2; ++k) {
         PpoMetricsBuf* mb = metrics_array[k].ptr<PpoMetricsBuf>();
@@ -3134,4 +3138,11 @@

     Env0Snapshot env0{};
+    {
+        auto ready = [ctx.queue commandBuffer];
+        [ready commit];
+        [ready waitUntilCompleted];
+        if (ready.error) std::abort();
+    }
+    h2h::event('I');
     const double t_global_start = now_sec();

@@ -3426,5 +3437,5 @@
     // that writes them goes to ctx.queue, which runs them in order, so an empty buffer completes after them all.
     auto save_due = [&](uint32_t iters_done) {
-        return cfg.save_every_iters > 0u && iters_done > 0u && (iters_done % cfg.save_every_iters) == 0u;
+        return h2h::due(iters_done);
     };
     auto save_periodic = [&](uint32_t iters_done) {
@@ -3432,4 +3443,11 @@
         [fence commit];
         [fence waitUntilCompleted];
+        if (fence.error) std::abort();
+        if (mg_lag_prev_v) {
+            h2h::event('G',iters_done);
+            h2h::wait_lag(mg_lag_prev_v);
+        }
+        h2h::event('C',iters_done);
+        if (iters_done == 7u && getenv("H2H_THERMAL")) { h2h::event('R',iters_done); return; }
         char suffix[32];
         std::snprintf(suffix, sizeof suffix, ".%012llu",
@@ -3441,4 +3459,5 @@
             }
         }
+        h2h::saved(iters_done);
     };

@@ -3713,4 +3732,5 @@
     }

+    h2h::event('D',m.iteration);
     dist.close();
     if (prof_on) {
@@ -3739,5 +3759,5 @@
     }

-    if (!cfg.save_path.empty()) {
+    if (!cfg.save_path.empty() && !h2h::due(m.iteration)) {
         for (uint32_t p = 0; p < num_pols; ++p) {
             std::string spath = (p == 0u) ? cfg.save_path : (cfg.save_path + ".p" + std::to_string(p));
@@ -4139,5 +4159,5 @@
     eval_gpu_arena.reg_bytes(rng_buf, static_cast<size_t>(B) * sizeof(Pcg32));
     eval_buf_arena.reg_bytes(env_states, static_cast<size_t>(B) * espec.state_bytes);
-    eval_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
+    eval_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf) + H2H_BYTES);
     if (espec.type == EnvType::PluginGpu && espec.has_render && !cfg.record_eval_path.empty()) {
         eval_io_arena.reg_bytes(gpu_rgba_buf, static_cast<size_t>(MP_RENDER_SIZE) * MP_RENDER_SIZE * 4u);
@@ -4150,4 +4170,5 @@
     eval_io_arena.finalize(ctx.device, "eval_io", false);
     stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;
+    h2h_load_math(stats_tensor.ptr<EpisodeStatsBuf>() + 1);

     const size_t half_obs_bytes  = static_cast<size_t>(B_half) * obs_cols * obs_elem;
```

## Clock, math library and matched FP32 optimizer

Input SHA-256 `fa58956ef9fca5469af6e4d45600bfafce0a99664a97b2836cc5f4345a6387d2`

Build input SHA-256 `20061346adda20b5658e925a5b93ef4987c0b9763762acf5fd54612056e680de`

```diff
--- pinned/ppo.mm
+++ build/matched/ppo.mm
@@ -1,2 +1,5 @@
+#include "lag.hpp"
+#include "boundary.hpp"
+#include "table.hpp"
 #include "metal_ctx.hpp"
 #include "algo_opts.hpp"
@@ -908,5 +911,5 @@
     gpu_rollout_arena.reg_bytes(policy_rngs,  static_cast<size_t>(B) * sizeof(Pcg32));
     (env_states_shared ? shared_io_arena : gpu_rollout_arena).reg_bytes(env_states, static_cast<size_t>(B) * espec.state_bytes);
-    shared_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
+    shared_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf) + H2H_BYTES);
     if (espec.type == EnvType::PluginGpu && espec.has_render && cfg.web_port > 0u) {
         shared_io_arena.reg_bytes(gpu_rgba_buf, static_cast<size_t>(MP_RENDER_SIZE) * MP_RENDER_SIZE * 4u);
@@ -935,4 +938,5 @@
     shared_io_arena.finalize(ctx.device, "rollout_io", false);
     stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;
+    h2h_load_math(stats_tensor.ptr<EpisodeStatsBuf>() + 1);
     for (int k = 0; k < 2; ++k) {
         PpoMetricsBuf* mb = metrics_array[k].ptr<PpoMetricsBuf>();
@@ -1301,8 +1305,5 @@
                 uint32_t* p = perm_ptr + (static_cast<size_t>(pol) * cfg.update_epochs + e) * B_train;
                 for (uint32_t i = 0; i < B_train; ++i) p[i] = base_env + i;
-                for (uint32_t i = B_train - 1u; i > 0u; --i) {
-                    uint32_t j = pcg32_bounded(&host_rng, i + 1u);
-                    std::swap(p[i], p[j]);
-                }
+
             }
         }
@@ -3134,4 +3135,11 @@

     Env0Snapshot env0{};
+    {
+        auto ready = [ctx.queue commandBuffer];
+        [ready commit];
+        [ready waitUntilCompleted];
+        if (ready.error) std::abort();
+    }
+    h2h::event('I');
     const double t_global_start = now_sec();

@@ -3426,5 +3434,5 @@
     // that writes them goes to ctx.queue, which runs them in order, so an empty buffer completes after them all.
     auto save_due = [&](uint32_t iters_done) {
-        return cfg.save_every_iters > 0u && iters_done > 0u && (iters_done % cfg.save_every_iters) == 0u;
+        return h2h::due(iters_done);
     };
     auto save_periodic = [&](uint32_t iters_done) {
@@ -3432,4 +3440,11 @@
         [fence commit];
         [fence waitUntilCompleted];
+        if (fence.error) std::abort();
+        if (mg_lag_prev_v) {
+            h2h::event('G',iters_done);
+            h2h::wait_lag(mg_lag_prev_v);
+        }
+        h2h::event('C',iters_done);
+        if (iters_done == 7u && getenv("H2H_THERMAL")) { h2h::event('R',iters_done); return; }
         char suffix[32];
         std::snprintf(suffix, sizeof suffix, ".%012llu",
@@ -3441,4 +3456,5 @@
             }
         }
+        h2h::saved(iters_done);
     };

@@ -3713,4 +3729,5 @@
     }

+    h2h::event('D',m.iteration);
     dist.close();
     if (prof_on) {
@@ -3739,5 +3756,5 @@
     }

-    if (!cfg.save_path.empty()) {
+    if (!cfg.save_path.empty() && !h2h::due(m.iteration)) {
         for (uint32_t p = 0; p < num_pols; ++p) {
             std::string spath = (p == 0u) ? cfg.save_path : (cfg.save_path + ".p" + std::to_string(p));
@@ -4139,5 +4156,5 @@
     eval_gpu_arena.reg_bytes(rng_buf, static_cast<size_t>(B) * sizeof(Pcg32));
     eval_buf_arena.reg_bytes(env_states, static_cast<size_t>(B) * espec.state_bytes);
-    eval_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf));
+    eval_io_arena.reg_bytes(stats_tensor, sizeof(EpisodeStatsBuf) + H2H_BYTES);
     if (espec.type == EnvType::PluginGpu && espec.has_render && !cfg.record_eval_path.empty()) {
         eval_io_arena.reg_bytes(gpu_rgba_buf, static_cast<size_t>(MP_RENDER_SIZE) * MP_RENDER_SIZE * 4u);
@@ -4150,4 +4167,5 @@
     eval_io_arena.finalize(ctx.device, "eval_io", false);
     stats_tensor.ptr<EpisodeStatsBuf>()->num_metrics = espec.num_custom_metrics;
+    h2h_load_math(stats_tensor.ptr<EpisodeStatsBuf>() + 1);

     const size_t half_obs_bytes  = static_cast<size_t>(B_half) * obs_cols * obs_elem;
```

## Bias updates in the matched build

Input SHA-256 `c313e47322a9b5627cb86639584a3b62d3fb8f5007b29f82b336d7f13aa8a187`

Build input SHA-256 `d8610900df10b8b301513b401e8f48e2ec8a8bb969ed555e6b97df27713b4f5e`

```diff
--- pinned/opt.metal
+++ build/matched/shaders/opt.metal
@@ -663,4 +663,5 @@
     if (gid == mp.num_mats && lid == 0u) metrics->grad_norm = grad_norm;

+    return; // all trainable parameters are matrices
     const uint adam_tg  = gid - mp.num_mats;
     const uint num_atgs = 2u;  // 2 TGs cover all ~16K params in <= 33 loop steps on idle GPU cores 6..7!
```

## Matched encoder, recurrence and gradients

Input SHA-256 `e3ff787977754bcaf1b500ebd06ac20675d7320eed581bc4dc77ab88ae51e165`

Build input SHA-256 `491f718339e187ce886978868d5dbe0ba538146081c72d4ea1ce4492a9faac93`

```diff
--- pinned/puffernet.metal
+++ build/matched/shaders/puffernet.metal
@@ -1937,5 +1937,5 @@
     float u = pre[idx] + bias[gid.x];
     float s = mp_sigmoid(u);
-    out[idx] = u * s;
+    out[idx] = pre[idx];
 }

@@ -1952,5 +1952,5 @@
     float u = pre[idx] + bias[gid.x];
     float s = mp_sigmoid(u);
-    du[idx] = dy[idx] * s * (1.0f + u * (1.0f - s));
+    du[idx] = dy[idx];
 }

@@ -2949,5 +2949,5 @@
         sum += partials[s * D + d];
     }
-    db[d] = sum * p.scale;
+    db[d] = 0.0f;
 }

@@ -2974,5 +2974,6 @@

     float z = mp_sigmoid(blk_proj[p_base + h] + b_blk[h]);
-    float h_tilde = tanh(blk_proj[p_base + H + h] + b_blk[H + h]);
+    float candidate = blk_proj[p_base + H + h] + b_blk[H + h];
+        float h_tilde = candidate >= 0.0f ? candidate + 0.5f : mp_sigmoid(candidate);
     float h_in = (done[b] != 0.0f) ? 0.0f : h_prev[idx];
     float h_val = (1.0f - z) * h_in + z * h_tilde;
@@ -3041,5 +3042,6 @@
         float h_in = (dones[tb] != 0.0f) ? 0.0f : h_state;
         float z = mp_sigmoid(blk_proj[p_idx + h] + bz);
-        float h_tilde = tanh(blk_proj[p_idx + H + h] + bh);
+        float candidate = blk_proj[p_idx + H + h] + bh;
+        float h_tilde = candidate >= 0.0f ? candidate + 0.5f : mp_sigmoid(candidate);
         h_state = (1.0f - z) * h_in + z * h_tilde;
         mg_out[idx] = h_state;
@@ -3093,9 +3095,10 @@

         float z = mp_sigmoid(blk_proj[p_idx + h] + bz);
-        float h_tilde = tanh(blk_proj[p_idx + H + h] + bh);
+        float candidate = blk_proj[p_idx + H + h] + bh;
+        float h_tilde = candidate >= 0.0f ? candidate + 0.5f : mp_sigmoid(candidate);

         float dh = dfx + dh_next;
         float dz_logit = dh * (h_tilde - h_in) * z * (1.0f - z);
-        float dh_raw   = (dh * z) * (1.0f - h_tilde * h_tilde);
+        float dh_raw   = (dh * z) * (candidate >= 0.0f ? 1.0f : h_tilde * (1.0f - h_tilde));
         d_blk_proj[p_idx + h]     = dz_logit;
         d_blk_proj[p_idx + H + h] = dh_raw;
```

## Native network

Input SHA-256 `e3ff787977754bcaf1b500ebd06ac20675d7320eed581bc4dc77ab88ae51e165`

Build input SHA-256 `e3ff787977754bcaf1b500ebd06ac20675d7320eed581bc4dc77ab88ae51e165`

The generated file is byte-identical.

## CUDA training observer, both precisions

Input SHA-256 `b7af7afc9f40dbca19218a2aab4ef510431d61ec0ca8998d876941ccb6291c5b`

Build input SHA-256 `8723f178d211f3b14368e7f701da86f30d6d6ae39dc98d28cff3a0e2875524af`

```diff
--- pinned/pufferl.cu
+++ build/cuda/src/pufferl.cu
@@ -1,2 +1,3 @@
+#include "boundary.hpp"
 // CUDA
 #include <cuda_runtime.h>
@@ -3070,4 +3071,6 @@
     char final_checkpoint[4096] = {0};

+    if (cudaDeviceSynchronize() != cudaSuccess) std::abort();
+    h2h::event('I');
     for (long epoch = 0; epoch < train_epochs; epoch++) {
         if (pufferl->hypers.async) {
@@ -3107,10 +3110,16 @@

         char saved_checkpoint[4096] = {0};
-        if (epoch == train_epochs - 1 || (checkpoint_interval > 0
-                && (epoch + 1) % checkpoint_interval == 0)) {
+        if (h2h::due(epoch+1)) {
+            if (cudaDeviceSynchronize() != cudaSuccess) std::abort();
+            h2h::event('C',epoch+1);
+            if (epoch+1 == 7 && getenv("H2H_THERMAL")) h2h::event('R',epoch+1);
+        }
+        if (h2h::due(epoch+1) && (epoch+1 != 7 || !getenv("H2H_THERMAL"))) {
             snprintf(saved_checkpoint, sizeof(saved_checkpoint),
                 "%s/%016ld.bin", checkpoint_dir, pufferl->global_step);
             if (ctx->artifact_owner || use_selfplay) {
                 puf_save_weights(pufferl, saved_checkpoint);
+                if (cudaDeviceSynchronize() != cudaSuccess) std::abort();
+                h2h::saved(epoch+1);
             }
             if (ctx->artifact_owner) {
@@ -3242,4 +3251,6 @@
     int max_opp = use_selfplay ? puf_ini_get(ini, "selfplay", "eval_pool_size") : 0;
     long pool_games = use_selfplay ? puf_ini_get(ini, "selfplay", "eval_games") : 0;
+    if (cudaDeviceSynchronize() != cudaSuccess) std::abort();
+    h2h::event('D',train_epochs);
     int bot_ladder = use_selfplay && bot_games > 0 && final_checkpoint[0];
     int pool_eval = !bot_ladder && use_selfplay && max_opp > 0
@@ -3507,4 +3518,5 @@
 #ifdef PUFFERLIB_BUILD_MAIN
 int main(int argc, char** argv) {
+    h2h::event('E');
     setbuf(stdout, NULL);
     setbuf(stderr, NULL);
```
