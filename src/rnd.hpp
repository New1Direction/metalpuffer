#pragma once

#include "metal_ctx.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

namespace mp {

// ============================================================================
// Native GPU Random Network Distillation (RND) Intrinsic Curiosity Module
// Frozen random Target MLP (obs -> 64 -> 32) + Online Predictor MLP (obs -> 64 -> 32)
// Runs 100% in ONE Metal compute encoder using Zero-MPS simdgroup FP16 kernels!
// ============================================================================
struct RndModule {
    static constexpr uint32_t HIDDEN  = 64u;
    static constexpr uint32_t OUT_DIM = 32u;

    uint32_t obs_dim     = 0;
    uint32_t obs_dim_pad = 0;
    uint32_t max_N       = 0;
    uint64_t adam_step   = 0;
    bool     enabled     = false;

    // Static UMA / GPU-Private arenas (zero dynamic allocs in hot loop)
    Arena targ_w_arena;     // Shared FP32 init -> cast to Private FP16
    Arena targ_w16_arena;   // Private FP16 weights
    Arena pred_w_arena;     // Shared FP32 master weights
    Arena pred_w16_arena;   // Private FP16 shadow weights
    Arena pred_g_arena;     // Private FP32 grads
    Arena pred_m_arena;     // Private FP32 Adam m
    Arena pred_v_arena;     // Private FP32 Adam v
    Arena act_arena;        // Private scratch activations & partials
    Arena rms_arena;        // Shared running reward RMS [count, mean, m2, inv_std] + metrics

    Tensor Wt1, bt1, Wt2, bt2;
    Tensor Wp1, bp1, Wp2, bp2;
    Tensor dWp1, dbp1, dWp2, dbp2;

    Tensor a_obs_f16;   // [max_N, obs_dim_pad] half (used when input is FP32 or obs_rms)
    Tensor a_ht;        // [max_N, 64] half
    Tensor a_out_t;     // [max_N, 32] float
    Tensor a_up;        // [max_N, 64] half
    Tensor a_hp;        // [max_N, 64] half
    Tensor a_out_p;     // [max_N, 32] float
    Tensor a_raw_err;   // [max_N] float
    Tensor a_d_out;     // [max_N, 32] half
    Tensor a_d_u1;      // [max_N, 64] half
    Tensor a_dw_part;   // [524288] float
    Tensor a_db_part;   // [128, 64] float
    Tensor a_rms_part;  // [64 * 3] float
    Tensor a_norm_part; // [128] float

    Tensor rms_state;   // [4] float: [count, mean, m2, inv_std]
    Tensor dummy_met;   // PpoMetricsBuf (unused except grad_norm sink)

    // Cached PSOs
    id<MTLComputePipelineState> pso_cast_f16     = nil;
    id<MTLComputePipelineState> pso_cast_obs     = nil;
    id<MTLComputePipelineState> pso_norm_obs_f16 = nil;
    id<MTLComputePipelineState> pso_sgm_silu     = nil;
    id<MTLComputePipelineState> pso_sgm_lin_f32  = nil;
    id<MTLComputePipelineState> pso_sgm_dx       = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db    = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db64  = nil;
    id<MTLComputePipelineState> pso_sgm_dw_red   = nil;
    id<MTLComputePipelineState> pso_rnd_mse      = nil;
    id<MTLComputePipelineState> pso_rnd_rms_p1   = nil;
    id<MTLComputePipelineState> pso_rnd_rms_p2   = nil;
    id<MTLComputePipelineState> pso_rnd_apply    = nil;
    id<MTLComputePipelineState> pso_norm_p1      = nil;
    id<MTLComputePipelineState> pso_adamw_f16    = nil;

    static void fill_rand_orth(float* dst, uint32_t rows, uint32_t cols, uint32_t stride, double gain, Pcg32* rng) {
        double scale = gain / std::sqrt(static_cast<double>(std::max(1u, cols)));
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t c = 0; c < cols; ++c) {
                double u1 = std::max(1e-12, static_cast<double>(pcg32_uniform(rng)));
                double u2 = static_cast<double>(pcg32_uniform(rng));
                double z  = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
                dst[static_cast<size_t>(r) * stride + c] = static_cast<float>(z * scale);
            }
            for (uint32_t c = cols; c < stride; ++c) dst[static_cast<size_t>(r) * stride + c] = 0.0f;
        }
    }

    void init(const MetalCtx& ctx, uint32_t obs_dim_, uint32_t max_N_, uint64_t seed, bool private_arenas = true) {
        obs_dim     = obs_dim_;
        obs_dim_pad = (obs_dim_ + 3u) & ~3u;
        max_N       = max_N_;
        adam_step   = 0;
        enabled     = true;

        auto reg_mlp = [&](Arena& a, Tensor& W1, Tensor& b1, Tensor& W2, Tensor& b2) {
            a.reset();
            a.reg(W1, {HIDDEN,  obs_dim_pad});
            a.reg(b1, {HIDDEN});
            a.reg(W2, {OUT_DIM, HIDDEN});
            a.reg(b2, {OUT_DIM});
        };
        reg_mlp(targ_w_arena, Wt1, bt1, Wt2, bt2);
        reg_mlp(pred_w_arena, Wp1, bp1, Wp2, bp2);
        reg_mlp(pred_g_arena, dWp1, dbp1, dWp2, dbp2);

        Tensor dm, dv, df1, df2;
        pred_m_arena.reset();   pred_m_arena.reg_bytes(dm, pred_w_arena.total_bytes);
        pred_v_arena.reset();   pred_v_arena.reg_bytes(dv, pred_w_arena.total_bytes);
        targ_w16_arena.reset(); targ_w16_arena.reg_bytes(df1, targ_w_arena.total_bytes / 2u);
        pred_w16_arena.reset(); pred_w16_arena.reg_bytes(df2, pred_w_arena.total_bytes / 2u);

        targ_w_arena.finalize(ctx.device,   "rnd_targ_f32", false);
        targ_w16_arena.finalize(ctx.device, "rnd_targ_f16", private_arenas);
        pred_w_arena.finalize(ctx.device,   "rnd_pred_f32", false);
        pred_w16_arena.finalize(ctx.device, "rnd_pred_f16", private_arenas);
        pred_g_arena.finalize(ctx.device,   "rnd_pred_g",   private_arenas);
        pred_m_arena.finalize(ctx.device,   "rnd_pred_m",   private_arenas);
        pred_v_arena.finalize(ctx.device,   "rnd_pred_v",   private_arenas);

        act_arena.reset();
        act_arena.reg(a_obs_f16,   {max_N, obs_dim_pad}, sizeof(uint16_t));
        act_arena.reg(a_ht,        {max_N, HIDDEN},      sizeof(uint16_t));
        act_arena.reg(a_out_t,     {max_N, OUT_DIM},     sizeof(float));
        act_arena.reg(a_up,        {max_N, HIDDEN},      sizeof(uint16_t));
        act_arena.reg(a_hp,        {max_N, HIDDEN},      sizeof(uint16_t));
        act_arena.reg(a_out_p,     {max_N, OUT_DIM},     sizeof(float));
        act_arena.reg(a_raw_err,   {max_N},              sizeof(float));
        act_arena.reg(a_d_out,     {max_N, OUT_DIM},     sizeof(uint16_t));
        act_arena.reg(a_d_u1,      {max_N, HIDDEN},      sizeof(uint16_t));
        act_arena.reg(a_dw_part,   {524288u},            sizeof(float));
        act_arena.reg(a_db_part,   {128u, HIDDEN},       sizeof(float));
        act_arena.reg(a_rms_part,  {64u * 3u},           sizeof(float));
        act_arena.reg(a_norm_part, {128u},               sizeof(float));
        act_arena.finalize(ctx.device, "rnd_act", private_arenas);

        rms_arena.reset();
        rms_arena.reg(rms_state, {4u});
        rms_arena.reg_bytes(dummy_met, sizeof(PpoMetricsBuf));
        rms_arena.finalize(ctx.device, "rnd_rms", false);
        rms_state.host_ptr[0] = 0.0f;
        rms_state.host_ptr[1] = 0.0f;
        rms_state.host_ptr[2] = 0.0f;
        rms_state.host_ptr[3] = 1.0f;

        pso_cast_f16     = ctx.pso("cast_f32_to_f16");
        pso_cast_obs     = ctx.pso("cast_obs_f32_to_f16_pad");
        pso_norm_obs_f16 = ctx.pso("norm_obs_f16_to_f16");
        pso_sgm_silu     = ctx.pso("sgm_64x64_bias_silu_f16");
        pso_sgm_lin_f32  = ctx.pso("sgm_64x64_linear_f32out_f16");
        pso_sgm_dx       = ctx.pso("sgm_64x64_dx_f16");
        pso_sgm_dw_db    = ctx.pso("sgm_splitk_dw_db_f16");
        pso_sgm_dw_db64  = ctx.pso("sgm_64x64_dw_db_f16");
        pso_sgm_dw_red   = ctx.pso("sgm_splitk_dw_reduce");
        pso_rnd_mse      = ctx.pso("rnd_mse_err_and_grad_f16");
        pso_rnd_rms_p1   = ctx.pso("rnd_rms_p1");
        pso_rnd_rms_p2   = ctx.pso("rnd_rms_p2");
        pso_rnd_apply    = ctx.pso("rnd_apply_bonus");
        pso_norm_p1      = ctx.pso("grad_norm_sq_p1");
        pso_adamw_f16    = ctx.pso("adamw_fused_clip_step_f16");

        Pcg32 rng_t, rng_p;
        pcg32_seed(&rng_t, seed ^ 0x524E44545247ULL, 111ULL);
        pcg32_seed(&rng_p, seed ^ 0x524E44505244ULL, 222ULL);
        fill_rand_orth(Wt1.host_ptr, HIDDEN,  obs_dim, obs_dim_pad, std::sqrt(2.0), &rng_t);
        std::memset(bt1.host_ptr, 0, bt1.byte_size());
        fill_rand_orth(Wt2.host_ptr, OUT_DIM, HIDDEN,  HIDDEN,      1.0,            &rng_t);
        std::memset(bt2.host_ptr, 0, bt2.byte_size());

        fill_rand_orth(Wp1.host_ptr, HIDDEN,  obs_dim, obs_dim_pad, std::sqrt(2.0), &rng_p);
        std::memset(bp1.host_ptr, 0, bp1.byte_size());
        fill_rand_orth(Wp2.host_ptr, OUT_DIM, HIDDEN,  HIDDEN,      1.0,            &rng_p);
        std::memset(bp2.host_ptr, 0, bp2.byte_size());

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            pred_g_arena.clear_gpu(cmd);
            pred_m_arena.clear_gpu(cmd);
            pred_v_arena.clear_gpu(cmd);
            act_arena.clear_gpu(cmd);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            uint32_t cnt = static_cast<uint32_t>(pred_w_arena.total_bytes / sizeof(float));
            [enc setBuffer:targ_w_arena.buf   offset:0 atIndex:0];
            [enc setBuffer:targ_w16_arena.buf offset:0 atIndex:1];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
            dispatch_1d(enc, pso_cast_f16, cnt, 256u);

            [enc setBuffer:pred_w_arena.buf   offset:0 atIndex:0];
            [enc setBuffer:pred_w16_arena.buf offset:0 atIndex:1];
            [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
            dispatch_1d(enc, pso_cast_f16, cnt, 256u);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }

    inline uint32_t padded_params() const {
        return static_cast<uint32_t>(pred_w_arena.total_bytes / sizeof(float));
    }

    // Encodes: Target Fwd + Predictor Fwd + MSE Error + Running RMS + Reward Bonus + Predictor Bwd + AdamW
    // All inside ONE compute encoder with ZERO dynamic allocations!
    void encode_step_and_update(
        id<MTLComputeCommandEncoder> enc,
        id<MTLBuffer> next_obs_buf, size_t next_obs_off,
        bool next_obs_is_f16,
        bool use_obs_rms,
        id<MTLBuffer> rms_mean_buf,    size_t rms_mean_off,
        id<MTLBuffer> rms_inv_std_buf, size_t rms_inv_std_off,
        id<MTLBuffer> rewards_buf,     size_t rewards_off,
        uint32_t N,
        float rnd_coef,
        float rnd_lr,
        bool apply_bonus = true,
        bool do_update   = true
    ) {
        if (!enabled || N == 0u) return;
        N = std::min(N, max_N);

        // 0. Prepare FP16 (optionally RMS-normalized) observation tensor
        id<MTLBuffer> x_buf = next_obs_buf;
        size_t        x_off = next_obs_off;
        if (!next_obs_is_f16) {
            BiasActParams bp{N, obs_dim, obs_dim_pad, use_obs_rms ? 1.0f : 0.0f};
            [enc setBuffer:next_obs_buf    offset:next_obs_off    atIndex:0];
            [enc setBuffer:a_obs_f16.buf   offset:a_obs_f16.offset_bytes atIndex:1];
            [enc setBuffer:rms_mean_buf    offset:rms_mean_off    atIndex:2];
            [enc setBuffer:rms_inv_std_buf offset:rms_inv_std_off atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, pso_cast_obs, obs_dim_pad, N, 32u, 8u);
            x_buf = a_obs_f16.buf;
            x_off = a_obs_f16.offset_bytes;
        } else if (use_obs_rms) {
            BiasActParams bp{N, obs_dim, obs_dim_pad, 1.0f};
            [enc setBuffer:next_obs_buf    offset:next_obs_off    atIndex:0];
            [enc setBuffer:a_obs_f16.buf   offset:a_obs_f16.offset_bytes atIndex:1];
            [enc setBuffer:rms_mean_buf    offset:rms_mean_off    atIndex:2];
            [enc setBuffer:rms_inv_std_buf offset:rms_inv_std_off atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, pso_norm_obs_f16, obs_dim_pad, N, 32u, 8u);
            x_buf = a_obs_f16.buf;
            x_off = a_obs_f16.offset_bytes;
        }

        // 1. Frozen Target Forward: x -> 64 (SiLU) -> 32 (FP32)
        {
            SgmGemmParams p1{N, HIDDEN, obs_dim_pad, 0u};
            [enc setBuffer:x_buf              offset:x_off                  atIndex:0];
            [enc setBuffer:targ_w16_arena.buf offset:Wt1.offset_bytes >> 1u atIndex:1];
            [enc setBuffer:bt1.buf            offset:bt1.offset_bytes       atIndex:2];
            [enc setBuffer:a_ht.buf           offset:a_ht.offset_bytes      atIndex:3];
            [enc setBuffer:a_ht.buf           offset:a_ht.offset_bytes      atIndex:4];
            [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
            dispatch_groups_2d(enc, pso_sgm_silu, (HIDDEN + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

            SgmGemmParams p2{N, OUT_DIM, HIDDEN, 1u};
            [enc setBuffer:a_ht.buf           offset:a_ht.offset_bytes      atIndex:0];
            [enc setBuffer:targ_w16_arena.buf offset:Wt2.offset_bytes >> 1u atIndex:1];
            [enc setBuffer:bt2.buf            offset:bt2.offset_bytes       atIndex:2];
            [enc setBuffer:a_out_t.buf        offset:a_out_t.offset_bytes   atIndex:3];
            [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
            dispatch_groups_2d(enc, pso_sgm_lin_f32, (OUT_DIM + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);
        }

        // 2. Predictor Forward: x -> 64 (SiLU, saving pre-act a_up) -> 32 (FP32)
        {
            SgmGemmParams p1{N, HIDDEN, obs_dim_pad, 1u};
            [enc setBuffer:x_buf              offset:x_off                  atIndex:0];
            [enc setBuffer:pred_w16_arena.buf offset:Wp1.offset_bytes >> 1u atIndex:1];
            [enc setBuffer:bp1.buf            offset:bp1.offset_bytes       atIndex:2];
            [enc setBuffer:a_hp.buf           offset:a_hp.offset_bytes      atIndex:3];
            [enc setBuffer:a_up.buf           offset:a_up.offset_bytes      atIndex:4];
            [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
            dispatch_groups_2d(enc, pso_sgm_silu, (HIDDEN + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

            SgmGemmParams p2{N, OUT_DIM, HIDDEN, 1u};
            [enc setBuffer:a_hp.buf           offset:a_hp.offset_bytes      atIndex:0];
            [enc setBuffer:pred_w16_arena.buf offset:Wp2.offset_bytes >> 1u atIndex:1];
            [enc setBuffer:bp2.buf            offset:bp2.offset_bytes       atIndex:2];
            [enc setBuffer:a_out_p.buf        offset:a_out_p.offset_bytes   atIndex:3];
            [enc setBytes:&p2 length:sizeof(p2) atIndex:4];
            dispatch_groups_2d(enc, pso_sgm_lin_f32, (OUT_DIM + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);
        }

        // 3. Per-sample MSE error + output grad -> Running RMS -> Add curiosity bonus to rewards
        RndParams rp{N, OUT_DIM, rnd_coef, 5.0f};
        [enc setBuffer:a_out_t.buf   offset:a_out_t.offset_bytes   atIndex:0];
        [enc setBuffer:a_out_p.buf   offset:a_out_p.offset_bytes   atIndex:1];
        [enc setBuffer:a_raw_err.buf offset:a_raw_err.offset_bytes atIndex:2];
        [enc setBuffer:a_d_out.buf   offset:a_d_out.offset_bytes   atIndex:3];
        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
        dispatch_1d(enc, pso_rnd_mse, N, 256u);

        if (apply_bonus && rewards_buf) {
            [enc setBuffer:a_raw_err.buf  offset:a_raw_err.offset_bytes  atIndex:0];
            [enc setBuffer:a_rms_part.buf offset:a_rms_part.offset_bytes atIndex:1];
            [enc setBytes:&rp length:sizeof(rp) atIndex:2];
            dispatch_groups(enc, pso_rnd_rms_p1, 64u, 256u);

            [enc setBuffer:a_rms_part.buf offset:a_rms_part.offset_bytes atIndex:0];
            [enc setBuffer:rms_state.buf  offset:rms_state.offset_bytes  atIndex:1];
            dispatch_groups(enc, pso_rnd_rms_p2, 1u, 64u);

            [enc setBuffer:a_raw_err.buf offset:a_raw_err.offset_bytes atIndex:0];
            [enc setBuffer:rms_state.buf offset:rms_state.offset_bytes atIndex:1];
            [enc setBuffer:rewards_buf   offset:rewards_off            atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            dispatch_1d(enc, pso_rnd_apply, N, 256u);
        }

        // 4. Predictor Backward + Global Grad Clip + AdamW (subsampled to N_upd <= 16384 like Burda et al. RND!)
        if (!do_update) return;
        const uint32_t N_upd = std::min(N, 16384u);
        const float inv_N = 1.0f / static_cast<float>(N_upd);
        auto run_dw_db = [&](id<MTLBuffer> dy_b, size_t dy_o, id<MTLBuffer> xb, size_t xo,
                             const Tensor& dW, const Tensor& db, uint32_t M, uint32_t NC) {
            const bool use64 = (M >= 64u && NC >= 64u);
            const uint32_t tile = use64 ? 64u : 32u;
            const uint32_t tg   = use64 ? 256u : 128u;
            id<MTLComputePipelineState> pso = use64 ? pso_sgm_dw_db64 : pso_sgm_dw_db;
            const uint32_t gx = (NC + tile - 1u) / tile;
            const uint32_t gy = (M  + tile - 1u) / tile;
            const uint32_t max_sk = std::min(128u, static_cast<uint32_t>(a_dw_part.numel / std::max<size_t>(1u, static_cast<size_t>(M) * NC)));
            const uint32_t sk = std::max(1u, std::min({64u, (N_upd + 31u) / 32u, max_sk}));
            SgmDwParams dp{M, NC, N_upd, M, sk, 1u, inv_N, 0u};
            [enc setBuffer:dy_b offset:dy_o atIndex:0];
            [enc setBuffer:xb   offset:xo   atIndex:1];
            if (sk == 1u) {
                [enc setBuffer:dW.buf offset:dW.offset_bytes atIndex:2];
                [enc setBuffer:db.buf offset:db.offset_bytes atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                dispatch_groups_3d(enc, pso, gx, gy, 1u, tg);
            } else {
                [enc setBuffer:a_dw_part.buf offset:a_dw_part.offset_bytes atIndex:2];
                [enc setBuffer:a_db_part.buf offset:a_db_part.offset_bytes atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                dispatch_groups_3d(enc, pso, gx, gy, sk, tg);

                [enc setBuffer:a_dw_part.buf offset:a_dw_part.offset_bytes atIndex:0];
                [enc setBuffer:a_db_part.buf offset:a_db_part.offset_bytes atIndex:1];
                [enc setBuffer:dW.buf        offset:dW.offset_bytes        atIndex:2];
                [enc setBuffer:db.buf        offset:db.offset_bytes        atIndex:3];
                [enc setBytes:&dp length:sizeof(dp) atIndex:4];
                dispatch_1d(enc, pso_sgm_dw_red, M * NC + M, 256u);
            }
        };

        run_dw_db(a_d_out.buf, a_d_out.offset_bytes, a_hp.buf, a_hp.offset_bytes, dWp2, dbp2, OUT_DIM, HIDDEN);

        SgmDxParams dxp{N_upd, HIDDEN, OUT_DIM, OUT_DIM, 2u, 0u};
        [enc setBuffer:a_d_out.buf        offset:a_d_out.offset_bytes   atIndex:0];
        [enc setBuffer:pred_w16_arena.buf offset:Wp2.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:a_d_u1.buf         offset:a_d_u1.offset_bytes    atIndex:2];
        [enc setBuffer:a_up.buf           offset:a_up.offset_bytes      atIndex:3];
        [enc setBuffer:bp1.buf            offset:bp1.offset_bytes       atIndex:4];
        [enc setBuffer:a_d_u1.buf         offset:a_d_u1.offset_bytes    atIndex:5];
        [enc setBytes:&dxp length:sizeof(dxp) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (HIDDEN + 63u) / 64u, (N_upd + 63u) / 64u, 256u, 1u);

        run_dw_db(a_d_u1.buf, a_d_u1.offset_bytes, x_buf, x_off, dWp1, dbp1, HIDDEN, obs_dim_pad);

        adam_step += 1ULL;
        const float beta1 = 0.9f, beta2 = 0.999f;
        const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(adam_step))));
        const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(adam_step))));
        const uint32_t P = padded_params();
        const AdamWParams ap{P, 128u, rnd_lr, beta1, beta2, 1e-5f, 0.0f, 1.0f, bc1_inv, bc2_inv};

        [enc setBuffer:pred_g_arena.buf offset:0 atIndex:0];
        [enc setBuffer:a_norm_part.buf  offset:a_norm_part.offset_bytes atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        dispatch_groups(enc, pso_norm_p1, 128u, 256u);

        [enc setBuffer:pred_w_arena.buf   offset:0 atIndex:0];
        [enc setBuffer:pred_w16_arena.buf offset:0 atIndex:1];
        [enc setBuffer:pred_g_arena.buf   offset:0 atIndex:2];
        [enc setBuffer:pred_m_arena.buf   offset:0 atIndex:3];
        [enc setBuffer:pred_v_arena.buf   offset:0 atIndex:4];
        [enc setBuffer:a_norm_part.buf    offset:a_norm_part.offset_bytes atIndex:5];
        [enc setBuffer:dummy_met.buf      offset:dummy_met.offset_bytes atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        dispatch_1d(enc, pso_adamw_f16, P, 256u);
    }
};

} // namespace mp
