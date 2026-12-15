#pragma once

#include "metal_ctx.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

namespace mp {

// ============================================================================
// Native Off-Policy GPU FastTD3 Network & Single-Encoder Update Engine
// Actor:        obs_pad -> H (SiLU) -> H (SiLU) -> act_pad (tanh)
// Twin Critics: [obs, act] -> H (SiLU) -> H (SiLU) -> 1 (Q1 & Q2)
// 100% Zero-MPS Simdgroup FP16 Forward/Backward + Polyak EMA Target Networks!
// ============================================================================
struct FastTd3Net {
    uint32_t obs_dim     = 0;
    uint32_t obs_dim_pad = 0;
    uint32_t act_dim     = 0;
    uint32_t act_pad     = 0;
    uint32_t sa_pad      = 0;
    uint32_t H           = 128;
    uint32_t max_B       = 0;
    uint32_t batch_size  = 0;
    uint64_t act_step    = 0;
    uint64_t q_step      = 0;

    // Static parameter/optimizer arenas (Shared FP32 master, Private FP16/grad/opt)
    Arena act_w_arena, act_w16_arena, act_g_arena, act_m_arena, act_v_arena;
    Arena targ_act_w_arena, targ_act_w16_arena;
    Arena q_w_arena, q_w16_arena, q_g_arena, q_m_arena, q_v_arena;
    Arena targ_q_w_arena, targ_q_w16_arena;
    Arena act_arena;   // Private activations + partials
    Arena stats_arena; // Shared stats [q_loss, mean_q] + dummy metrics

    // Actor + Target Actor tensors
    Tensor Wa1, ba1, Wa2, ba2, Wa3, ba3;
    Tensor dWa1, dba1, dWa2, dba2, dWa3, dba3;
    Tensor tWa1, tba1, tWa2, tba2, tWa3, tba3;

    // Twin Critics (Q1 & Q2) + Target Twin Critics tensors
    Tensor Wq1_1, bq1_1, Wq1_2, bq1_2, Wq1_3, bq1_3;
    Tensor Wq2_1, bq2_1, Wq2_2, bq2_2, Wq2_3, bq2_3;
    Tensor dWq1_1, dbq1_1, dWq1_2, dbq1_2, dWq1_3, dbq1_3;
    Tensor dWq2_1, dbq2_1, dWq2_2, dbq2_2, dWq2_3, dbq2_3;
    Tensor tWq1_1, tbq1_1, tWq1_2, tbq1_2, tWq1_3, tbq1_3;
    Tensor tWq2_1, tbq2_1, tWq2_2, tbq2_2, tWq2_3, tbq2_3;

    // Rollout & training scratch tensors (max_N = max(max_B, batch_size))
    Tensor s_a_u1, s_a_h1, s_a_u2, s_a_h2, s_a_raw;
    Tensor s_ta_h1, s_ta_h2, s_ta_raw;
    Tensor s_b_nsa, s_b_sa_pi;
    Tensor s_q1_u1, s_q1_h1, s_q1_u2, s_q1_h2, s_q1_out;
    Tensor s_q2_u1, s_q2_h1, s_q2_u2, s_q2_h2, s_q2_out;
    Tensor s_tq1_out, s_tq2_out;
    Tensor s_dq1, s_dq2, s_dq_neg1;
    Tensor s_d_u2, s_d_u1, s_d_sa, s_d_act_raw;
    Tensor s_dw_part, s_db_part, s_norm_part;

    Tensor t_stats;     // [2] float: [q_loss, mean_q]
    Tensor t_dummy_met; // PpoMetricsBuf

    // Cached PSOs
    id<MTLComputePipelineState> pso_cast_f16      = nil;
    id<MTLComputePipelineState> pso_sgm_silu      = nil;
    id<MTLComputePipelineState> pso_sgm_lin_f32   = nil;
    id<MTLComputePipelineState> pso_sgm_dx        = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db     = nil;
    id<MTLComputePipelineState> pso_sgm_dw_db64   = nil;
    id<MTLComputePipelineState> pso_sgm_dw_red    = nil;
    id<MTLComputePipelineState> pso_norm_p1       = nil;
    id<MTLComputePipelineState> pso_adamw_f16     = nil;
    id<MTLComputePipelineState> pso_target_sa     = nil;
    id<MTLComputePipelineState> pso_critic_loss   = nil;
    id<MTLComputePipelineState> pso_actor_sa      = nil;
    id<MTLComputePipelineState> pso_actor_grad    = nil;
    id<MTLComputePipelineState> pso_polyak        = nil;

    static void fill_kaiming(float* dst, uint32_t rows, uint32_t cols, uint32_t stride, double gain, Pcg32* rng) {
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

    void init(const MetalCtx& ctx, uint32_t obs_dim_, uint32_t act_dim_, uint32_t hidden_,
              uint32_t max_B_, uint32_t batch_size_, uint64_t seed, bool private_arenas = true) {
        obs_dim     = obs_dim_;
        obs_dim_pad = (obs_dim_ + 3u) & ~3u;
        act_dim     = act_dim_;
        act_pad     = (act_dim_ + 3u) & ~3u;
        sa_pad      = (obs_dim_ + act_dim_ + 3u) & ~3u;
        H           = (hidden_ + 3u) & ~3u;
        max_B       = max_B_;
        batch_size  = batch_size_;
        act_step    = 0;
        q_step      = 0;

        auto reg_actor = [&](Arena& a, Tensor& W1, Tensor& b1, Tensor& W2, Tensor& b2, Tensor& W3, Tensor& b3) {
            a.reset();
            a.reg(W1, {H,       obs_dim_pad});
            a.reg(b1, {H});
            a.reg(W2, {H,       H});
            a.reg(b2, {H});
            a.reg(W3, {act_pad, H});
            a.reg(b3, {act_pad});
        };
        auto reg_critics = [&](Arena& a,
                               Tensor& w11, Tensor& b11, Tensor& w12, Tensor& b12, Tensor& w13, Tensor& b13,
                               Tensor& w21, Tensor& b21, Tensor& w22, Tensor& b22, Tensor& w23, Tensor& b23) {
            a.reset();
            a.reg(w11, {H,  sa_pad}); a.reg(b11, {H});
            a.reg(w12, {H,  H});      a.reg(b12, {H});
            a.reg(w13, {1u, H});      a.reg(b13, {1u});
            a.reg(w21, {H,  sa_pad}); a.reg(b21, {H});
            a.reg(w22, {H,  H});      a.reg(b22, {H});
            a.reg(w23, {1u, H});      a.reg(b23, {1u});
        };

        reg_actor(act_w_arena,      Wa1,  ba1,  Wa2,  ba2,  Wa3,  ba3);
        reg_actor(act_g_arena,      dWa1, dba1, dWa2, dba2, dWa3, dba3);
        reg_actor(targ_act_w_arena, tWa1, tba1, tWa2, tba2, tWa3, tba3);

        reg_critics(q_w_arena,      Wq1_1, bq1_1, Wq1_2, bq1_2, Wq1_3, bq1_3, Wq2_1, bq2_1, Wq2_2, bq2_2, Wq2_3, bq2_3);
        reg_critics(q_g_arena,      dWq1_1, dbq1_1, dWq1_2, dbq1_2, dWq1_3, dbq1_3, dWq2_1, dbq2_1, dWq2_2, dbq2_2, dWq2_3, dbq2_3);
        reg_critics(targ_q_w_arena, tWq1_1, tbq1_1, tWq1_2, tbq1_2, tWq1_3, tbq1_3, tWq2_1, tbq2_1, tWq2_2, tbq2_2, tWq2_3, tbq2_3);

        Tensor tmp;
        act_m_arena.reset();       act_m_arena.reg_bytes(tmp, act_w_arena.total_bytes);
        act_v_arena.reset();       act_v_arena.reg_bytes(tmp, act_w_arena.total_bytes);
        act_w16_arena.reset();     act_w16_arena.reg_bytes(tmp, act_w_arena.total_bytes / 2u);
        targ_act_w16_arena.reset();targ_act_w16_arena.reg_bytes(tmp, act_w_arena.total_bytes / 2u);
        q_m_arena.reset();         q_m_arena.reg_bytes(tmp, q_w_arena.total_bytes);
        q_v_arena.reset();         q_v_arena.reg_bytes(tmp, q_w_arena.total_bytes);
        q_w16_arena.reset();       q_w16_arena.reg_bytes(tmp, q_w_arena.total_bytes / 2u);
        targ_q_w16_arena.reset();  targ_q_w16_arena.reg_bytes(tmp, q_w_arena.total_bytes / 2u);

        act_w_arena.finalize(ctx.device,        "td3_act_w",     false);
        act_w16_arena.finalize(ctx.device,      "td3_act_w16",   private_arenas);
        act_g_arena.finalize(ctx.device,        "td3_act_g",     private_arenas);
        act_m_arena.finalize(ctx.device,        "td3_act_m",     private_arenas);
        act_v_arena.finalize(ctx.device,        "td3_act_v",     private_arenas);
        targ_act_w_arena.finalize(ctx.device,   "td3_tact_w",    false);
        targ_act_w16_arena.finalize(ctx.device, "td3_tact_w16",  private_arenas);

        q_w_arena.finalize(ctx.device,          "td3_q_w",       false);
        q_w16_arena.finalize(ctx.device,        "td3_q_w16",     private_arenas);
        q_g_arena.finalize(ctx.device,          "td3_q_g",       private_arenas);
        q_m_arena.finalize(ctx.device,          "td3_q_m",       private_arenas);
        q_v_arena.finalize(ctx.device,          "td3_q_v",       private_arenas);
        targ_q_w_arena.finalize(ctx.device,     "td3_tq_w",      false);
        targ_q_w16_arena.finalize(ctx.device,   "td3_tq_w16",    private_arenas);

        const uint32_t M = std::max(max_B, batch_size);
        act_arena.reset();
        act_arena.reg(s_a_u1,      {M, H},       sizeof(uint16_t));
        act_arena.reg(s_a_h1,      {M, H},       sizeof(uint16_t));
        act_arena.reg(s_a_u2,      {M, H},       sizeof(uint16_t));
        act_arena.reg(s_a_h2,      {M, H},       sizeof(uint16_t));
        act_arena.reg(s_a_raw,     {M, act_pad}, sizeof(float));
        act_arena.reg(s_ta_h1,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_ta_h2,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_ta_raw,    {M, act_pad}, sizeof(float));
        act_arena.reg(s_b_nsa,     {M, sa_pad},  sizeof(uint16_t));
        act_arena.reg(s_b_sa_pi,   {M, sa_pad},  sizeof(uint16_t));
        act_arena.reg(s_q1_u1,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q1_h1,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q1_u2,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q1_h2,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q1_out,    {M},          sizeof(float));
        act_arena.reg(s_q2_u1,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q2_h1,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q2_u2,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q2_h2,     {M, H},       sizeof(uint16_t));
        act_arena.reg(s_q2_out,    {M},          sizeof(float));
        act_arena.reg(s_tq1_out,   {M},          sizeof(float));
        act_arena.reg(s_tq2_out,   {M},          sizeof(float));
        act_arena.reg(s_dq1,       {M, 2u},      sizeof(uint16_t));
        act_arena.reg(s_dq2,       {M, 2u},      sizeof(uint16_t));
        act_arena.reg(s_dq_neg1,   {M, 2u},      sizeof(uint16_t));
        act_arena.reg(s_d_u2,      {M, H},       sizeof(uint16_t));
        act_arena.reg(s_d_u1,      {M, H},       sizeof(uint16_t));
        act_arena.reg(s_d_sa,      {M, sa_pad},  sizeof(uint16_t));
        act_arena.reg(s_d_act_raw, {M, act_pad}, sizeof(uint16_t));
        act_arena.reg(s_dw_part,   {1048576u},   sizeof(float));
        act_arena.reg(s_db_part,   {128u, std::max(64u, H)}, sizeof(float));
        act_arena.reg(s_norm_part, {128u},       sizeof(float));
        act_arena.finalize(ctx.device, "td3_act", private_arenas);

        stats_arena.reset();
        stats_arena.reg(t_stats, {2u});
        stats_arena.reg_bytes(t_dummy_met, sizeof(PpoMetricsBuf));
        stats_arena.finalize(ctx.device, "td3_stats", false);

        pso_cast_f16    = ctx.pso("cast_f32_to_f16");
        pso_sgm_silu    = ctx.pso("sgm_64x64_bias_silu_f16");
        pso_sgm_lin_f32 = ctx.pso("sgm_64x64_linear_f32out_f16");
        pso_sgm_dx      = ctx.pso("sgm_64x64_dx_f16");
        pso_sgm_dw_db   = ctx.pso("sgm_splitk_dw_db_f16");
        pso_sgm_dw_db64 = ctx.pso("sgm_64x64_dw_db_f16");
        pso_sgm_dw_red  = ctx.pso("sgm_splitk_dw_reduce");
        pso_norm_p1     = ctx.pso("grad_norm_sq_p1");
        pso_adamw_f16   = ctx.pso("adamw_fused_clip_step_f16");
        pso_target_sa   = ctx.pso("td3_target_sa_pack_f16");
        pso_critic_loss = ctx.pso("td3_critic_loss_grad_f16");
        pso_actor_sa    = ctx.pso("td3_actor_sa_pack_f16");
        pso_actor_grad  = ctx.pso("td3_actor_grad_from_dsa_f16");
        pso_polyak      = ctx.pso("td3_polyak_update_f16");

        // Init weights
        Pcg32 rng;
        pcg32_seed(&rng, seed ^ 0x54443353454544ULL, 777ULL);
        std::memset(act_w_arena.buf.contents, 0, act_w_arena.total_bytes);
        fill_kaiming(Wa1.host_ptr, H,       obs_dim, obs_dim_pad, std::sqrt(2.0), &rng);
        fill_kaiming(Wa2.host_ptr, H,       H,       H,           std::sqrt(2.0), &rng);
        fill_kaiming(Wa3.host_ptr, act_dim, H,       H,           0.1,            &rng);

        std::memset(q_w_arena.buf.contents, 0, q_w_arena.total_bytes);
        fill_kaiming(Wq1_1.host_ptr, H,  obs_dim + act_dim, sa_pad, std::sqrt(2.0), &rng);
        fill_kaiming(Wq1_2.host_ptr, H,  H,                 H,      std::sqrt(2.0), &rng);
        fill_kaiming(Wq1_3.host_ptr, 1u, H,                 H,      0.1,            &rng);
        fill_kaiming(Wq2_1.host_ptr, H,  obs_dim + act_dim, sa_pad, std::sqrt(2.0), &rng);
        fill_kaiming(Wq2_2.host_ptr, H,  H,                 H,      std::sqrt(2.0), &rng);
        fill_kaiming(Wq2_3.host_ptr, 1u, H,                 H,      0.1,            &rng);

        // Copy exact initial weights to Target Actor & Target Critics
        std::memcpy(targ_act_w_arena.buf.contents, act_w_arena.buf.contents, act_w_arena.total_bytes);
        std::memcpy(targ_q_w_arena.buf.contents,   q_w_arena.buf.contents,   q_w_arena.total_bytes);

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            act_g_arena.clear_gpu(cmd); act_m_arena.clear_gpu(cmd); act_v_arena.clear_gpu(cmd);
            q_g_arena.clear_gpu(cmd);   q_m_arena.clear_gpu(cmd);   q_v_arena.clear_gpu(cmd);
            act_arena.clear_gpu(cmd);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            auto sync_f16 = [&](const Arena& src, const Arena& dst) {
                uint32_t cnt = static_cast<uint32_t>(src.total_bytes / sizeof(float));
                [enc setBuffer:src.buf offset:0 atIndex:0];
                [enc setBuffer:dst.buf offset:0 atIndex:1];
                [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                dispatch_1d(enc, pso_cast_f16, cnt, 256u);
            };
            sync_f16(act_w_arena,      act_w16_arena);
            sync_f16(targ_act_w_arena, targ_act_w16_arena);
            sync_f16(q_w_arena,        q_w16_arena);
            sync_f16(targ_q_w_arena,   targ_q_w16_arena);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    }

    inline uint32_t act_params() const { return static_cast<uint32_t>(act_w_arena.total_bytes / sizeof(float)); }
    inline uint32_t q_params()   const { return static_cast<uint32_t>(q_w_arena.total_bytes   / sizeof(float)); }

    void encode_dw_db(id<MTLComputeCommandEncoder> enc,
                      id<MTLBuffer> dy_b, size_t dy_o,
                      id<MTLBuffer> x_b,  size_t x_o,
                      const Tensor& dW, const Tensor& db,
                      uint32_t M, uint32_t NC, uint32_t K, uint32_t dy_s, float scale) const {
        const bool use64 = (M >= 64u && NC >= 64u && (M & 3u) == 0u && (dy_s & 3u) == 0u);
        const uint32_t tile = use64 ? 64u : 32u;
        const uint32_t tg   = use64 ? 256u : 128u;
        id<MTLComputePipelineState> pso = use64 ? pso_sgm_dw_db64 : pso_sgm_dw_db;
        const uint32_t gx = (NC + tile - 1u) / tile;
        const uint32_t gy = (M  + tile - 1u) / tile;
        const uint32_t max_sk = std::min(128u, static_cast<uint32_t>(s_dw_part.numel / std::max<size_t>(1u, static_cast<size_t>(M) * NC)));
        const uint32_t sk = std::max(1u, std::min({64u, (K + 31u) / 32u, max_sk}));
        SgmDwParams dp{M, NC, K, dy_s, sk, 1u, scale, 0u};
        [enc setBuffer:dy_b offset:dy_o atIndex:0];
        [enc setBuffer:x_b  offset:x_o  atIndex:1];
        if (sk == 1u) {
            [enc setBuffer:dW.buf offset:dW.offset_bytes atIndex:2];
            [enc setBuffer:db.buf offset:db.offset_bytes atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            dispatch_groups_3d(enc, pso, gx, gy, 1u, tg);
        } else {
            [enc setBuffer:s_dw_part.buf offset:s_dw_part.offset_bytes atIndex:2];
            [enc setBuffer:s_db_part.buf offset:s_db_part.offset_bytes atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            dispatch_groups_3d(enc, pso, gx, gy, sk, tg);

            [enc setBuffer:s_dw_part.buf offset:s_dw_part.offset_bytes atIndex:0];
            [enc setBuffer:s_db_part.buf offset:s_db_part.offset_bytes atIndex:1];
            [enc setBuffer:dW.buf        offset:dW.offset_bytes        atIndex:2];
            [enc setBuffer:db.buf        offset:db.offset_bytes        atIndex:3];
            [enc setBytes:&dp length:sizeof(dp) atIndex:4];
            dispatch_1d(enc, pso_sgm_dw_red, M * NC + M, 256u);
        }
    }

    void encode_mlp2_fwd(id<MTLComputeCommandEncoder> enc,
                         id<MTLBuffer> x_buf, size_t x_off, uint32_t N, uint32_t in_cols, uint32_t out_cols,
                         id<MTLBuffer> w16_buf,
                         const Tensor& W1, const Tensor& b1,
                         const Tensor& W2, const Tensor& b2,
                         const Tensor& W3, const Tensor& b3,
                         const Tensor& h1, const Tensor& u1,
                         const Tensor& h2, const Tensor& u2,
                         const Tensor& out_f32, uint32_t save_pre) const {
        SgmGemmParams p1{N, H, in_cols, save_pre};
        [enc setBuffer:x_buf   offset:x_off            atIndex:0];
        [enc setBuffer:w16_buf offset:W1.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:b1.buf  offset:b1.offset_bytes  atIndex:2];
        [enc setBuffer:h1.buf  offset:h1.offset_bytes  atIndex:3];
        [enc setBuffer:u1.buf  offset:u1.offset_bytes  atIndex:4];
        [enc setBytes:&p1 length:sizeof(p1) atIndex:5];
        dispatch_groups_2d(enc, pso_sgm_silu, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        SgmGemmParams p2{N, H, H, save_pre};
        [enc setBuffer:h1.buf  offset:h1.offset_bytes  atIndex:0];
        [enc setBuffer:w16_buf offset:W2.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:b2.buf  offset:b2.offset_bytes  atIndex:2];
        [enc setBuffer:h2.buf  offset:h2.offset_bytes  atIndex:3];
        [enc setBuffer:u2.buf  offset:u2.offset_bytes  atIndex:4];
        [enc setBytes:&p2 length:sizeof(p2) atIndex:5];
        dispatch_groups_2d(enc, pso_sgm_silu, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        SgmLinearParams p3{N, out_cols, H, 1u};
        [enc setBuffer:h2.buf      offset:h2.offset_bytes      atIndex:0];
        [enc setBuffer:w16_buf     offset:W3.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:b3.buf      offset:b3.offset_bytes      atIndex:2];
        [enc setBuffer:out_f32.buf offset:out_f32.offset_bytes atIndex:3];
        [enc setBytes:&p3 length:sizeof(p3) atIndex:4];
        dispatch_groups_2d(enc, pso_sgm_lin_f32, (out_cols + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);
    }

    // Critic backward (computes dW/db for one critic Qk)
    void encode_critic_bwd_one(id<MTLComputeCommandEncoder> enc,
                               id<MTLBuffer> sa_buf, size_t sa_off, uint32_t N, float inv_N,
                               const Tensor& dq,
                               const Tensor& b1, const Tensor& W2, const Tensor& b2, const Tensor& W3,
                               const Tensor& dW1, const Tensor& db1, const Tensor& dW2, const Tensor& db2, const Tensor& dW3, const Tensor& db3,
                               const Tensor& u1, const Tensor& h1, const Tensor& u2, const Tensor& h2) const {
        encode_dw_db(enc, dq.buf, dq.offset_bytes, h2.buf, h2.offset_bytes, dW3, db3, 1u, H, N, 2u, inv_N);

        SgmDxParams dx2{N, H, 1u, 2u, 2u, 0u};
        [enc setBuffer:dq.buf          offset:dq.offset_bytes       atIndex:0];
        [enc setBuffer:q_w16_arena.buf offset:W3.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:s_d_u2.buf      offset:s_d_u2.offset_bytes   atIndex:2];
        [enc setBuffer:u2.buf          offset:u2.offset_bytes       atIndex:3];
        [enc setBuffer:b2.buf          offset:b2.offset_bytes       atIndex:4];
        [enc setBuffer:s_d_u2.buf      offset:s_d_u2.offset_bytes   atIndex:5];
        [enc setBytes:&dx2 length:sizeof(dx2) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        encode_dw_db(enc, s_d_u2.buf, s_d_u2.offset_bytes, h1.buf, h1.offset_bytes, dW2, db2, H, H, N, H, inv_N);

        SgmDxParams dx1{N, H, H, H, 2u, 0u};
        [enc setBuffer:s_d_u2.buf      offset:s_d_u2.offset_bytes   atIndex:0];
        [enc setBuffer:q_w16_arena.buf offset:W2.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:s_d_u1.buf      offset:s_d_u1.offset_bytes   atIndex:2];
        [enc setBuffer:u1.buf          offset:u1.offset_bytes       atIndex:3];
        [enc setBuffer:b1.buf          offset:b1.offset_bytes       atIndex:4];
        [enc setBuffer:s_d_u1.buf      offset:s_d_u1.offset_bytes   atIndex:5];
        [enc setBytes:&dx1 length:sizeof(dx1) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        encode_dw_db(enc, s_d_u1.buf, s_d_u1.offset_bytes, sa_buf, sa_off, dW1, db1, H, sa_pad, N, H, inv_N);
    }

    // Full Critic gradient computation (without AdamW, so gradcheck can inspect q_g_arena directly!)
    void encode_critic_grads(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> b_nobs_buf, size_t b_nobs_off,
                             id<MTLBuffer> b_sa_buf,   size_t b_sa_off,
                             id<MTLBuffer> b_rew_buf,  size_t b_rew_off,
                             id<MTLBuffer> b_done_buf, size_t b_done_off,
                             const Td3Params& tp) const {
        const uint32_t N = tp.N;
        // 1. Target Actor -> smoothed a' -> b_nsa -> Target Q1', Q2'
        encode_mlp2_fwd(enc, b_nobs_buf, b_nobs_off, N, obs_dim_pad, act_pad, targ_act_w16_arena.buf,
                        tWa1, tba1, tWa2, tba2, tWa3, tba3, s_ta_h1, s_ta_h1, s_ta_h2, s_ta_h2, s_ta_raw, 0u);

        [enc setBuffer:b_nobs_buf  offset:b_nobs_off           atIndex:0];
        [enc setBuffer:s_ta_raw.buf offset:s_ta_raw.offset_bytes atIndex:1];
        [enc setBuffer:s_b_nsa.buf  offset:s_b_nsa.offset_bytes  atIndex:2];
        [enc setBytes:&tp length:sizeof(tp) atIndex:3];
        dispatch_1d(enc, pso_target_sa, N, 256u);

        encode_mlp2_fwd(enc, s_b_nsa.buf, s_b_nsa.offset_bytes, N, sa_pad, 1u, targ_q_w16_arena.buf,
                        tWq1_1, tbq1_1, tWq1_2, tbq1_2, tWq1_3, tbq1_3, s_ta_h1, s_ta_h1, s_ta_h2, s_ta_h2, s_tq1_out, 0u);
        encode_mlp2_fwd(enc, s_b_nsa.buf, s_b_nsa.offset_bytes, N, sa_pad, 1u, targ_q_w16_arena.buf,
                        tWq2_1, tbq2_1, tWq2_2, tbq2_2, tWq2_3, tbq2_3, s_ta_h1, s_ta_h1, s_ta_h2, s_ta_h2, s_tq2_out, 0u);

        // 2. Online Q1 & Q2 forward (saving pre-acts)
        encode_mlp2_fwd(enc, b_sa_buf, b_sa_off, N, sa_pad, 1u, q_w16_arena.buf,
                        Wq1_1, bq1_1, Wq1_2, bq1_2, Wq1_3, bq1_3, s_q1_h1, s_q1_u1, s_q1_h2, s_q1_u2, s_q1_out, 1u);
        encode_mlp2_fwd(enc, b_sa_buf, b_sa_off, N, sa_pad, 1u, q_w16_arena.buf,
                        Wq2_1, bq2_1, Wq2_2, bq2_2, Wq2_3, bq2_3, s_q2_h1, s_q2_u1, s_q2_h2, s_q2_u2, s_q2_out, 1u);

        // 3. Bellman MSE loss & output grads dq1, dq2
        [enc setBuffer:s_q1_out.buf  offset:s_q1_out.offset_bytes  atIndex:0];
        [enc setBuffer:s_q2_out.buf  offset:s_q2_out.offset_bytes  atIndex:1];
        [enc setBuffer:s_tq1_out.buf offset:s_tq1_out.offset_bytes atIndex:2];
        [enc setBuffer:s_tq2_out.buf offset:s_tq2_out.offset_bytes atIndex:3];
        [enc setBuffer:b_rew_buf     offset:b_rew_off              atIndex:4];
        [enc setBuffer:b_done_buf    offset:b_done_off             atIndex:5];
        [enc setBuffer:s_dq1.buf     offset:s_dq1.offset_bytes     atIndex:6];
        [enc setBuffer:s_dq2.buf     offset:s_dq2.offset_bytes     atIndex:7];
        [enc setBuffer:t_stats.buf   offset:t_stats.offset_bytes   atIndex:8];
        [enc setBytes:&tp length:sizeof(tp) atIndex:9];
        dispatch_groups(enc, pso_critic_loss, 1u, 256u);

        // 4. Backprop Q1 & Q2
        encode_critic_bwd_one(enc, b_sa_buf, b_sa_off, N, tp.inv_batch, s_dq1,
                              bq1_1, Wq1_2, bq1_2, Wq1_3,
                              dWq1_1, dbq1_1, dWq1_2, dbq1_2, dWq1_3, dbq1_3,
                              s_q1_u1, s_q1_h1, s_q1_u2, s_q1_h2);
        encode_critic_bwd_one(enc, b_sa_buf, b_sa_off, N, tp.inv_batch, s_dq2,
                              bq2_1, Wq2_2, bq2_2, Wq2_3,
                              dWq2_1, dbq2_1, dWq2_2, dbq2_2, dWq2_3, dbq2_3,
                              s_q2_u1, s_q2_h1, s_q2_u2, s_q2_h2);
    }

    // Full Actor gradient computation for L_pi = -(1/N) * sum Q1(s, tanh(pi(s)))
    void encode_actor_grads(id<MTLComputeCommandEncoder> enc,
                            id<MTLBuffer> b_obs_buf, size_t b_obs_off,
                            const Td3Params& tp) const {
        const uint32_t N = tp.N;
        // 1. Actor Fwd (saving pre-acts s_a_u1, s_a_u2)
        encode_mlp2_fwd(enc, b_obs_buf, b_obs_off, N, obs_dim_pad, act_pad, act_w16_arena.buf,
                        Wa1, ba1, Wa2, ba2, Wa3, ba3, s_a_h1, s_a_u1, s_a_h2, s_a_u2, s_a_raw, 1u);

        // 2. Pack [s, tanh(raw)] + dq_neg1 = -1.0
        [enc setBuffer:b_obs_buf     offset:b_obs_off              atIndex:0];
        [enc setBuffer:s_a_raw.buf   offset:s_a_raw.offset_bytes   atIndex:1];
        [enc setBuffer:s_b_sa_pi.buf offset:s_b_sa_pi.offset_bytes atIndex:2];
        [enc setBuffer:s_dq_neg1.buf offset:s_dq_neg1.offset_bytes atIndex:3];
        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
        dispatch_1d(enc, pso_actor_sa, N, 256u);

        // 3. Q1 Fwd on [s, pi(s)] (saving pre-acts)
        encode_mlp2_fwd(enc, s_b_sa_pi.buf, s_b_sa_pi.offset_bytes, N, sa_pad, 1u, q_w16_arena.buf,
                        Wq1_1, bq1_1, Wq1_2, bq1_2, Wq1_3, bq1_3, s_q1_h1, s_q1_u1, s_q1_h2, s_q1_u2, s_q1_out, 1u);

        // 4. Q1 Input Grad wrt [s, a] (starting from -1.0)
        SgmDxParams dx2{N, H, 1u, 2u, 2u, 0u};
        [enc setBuffer:s_dq_neg1.buf   offset:s_dq_neg1.offset_bytes   atIndex:0];
        [enc setBuffer:q_w16_arena.buf offset:Wq1_3.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:s_d_u2.buf      offset:s_d_u2.offset_bytes      atIndex:2];
        [enc setBuffer:s_q1_u2.buf     offset:s_q1_u2.offset_bytes     atIndex:3];
        [enc setBuffer:bq1_2.buf       offset:bq1_2.offset_bytes       atIndex:4];
        [enc setBuffer:s_d_u2.buf      offset:s_d_u2.offset_bytes      atIndex:5];
        [enc setBytes:&dx2 length:sizeof(dx2) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        SgmDxParams dx1{N, H, H, H, 2u, 0u};
        [enc setBuffer:s_d_u2.buf      offset:s_d_u2.offset_bytes      atIndex:0];
        [enc setBuffer:q_w16_arena.buf offset:Wq1_2.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:s_d_u1.buf      offset:s_d_u1.offset_bytes      atIndex:2];
        [enc setBuffer:s_q1_u1.buf     offset:s_q1_u1.offset_bytes     atIndex:3];
        [enc setBuffer:bq1_1.buf       offset:bq1_1.offset_bytes       atIndex:4];
        [enc setBuffer:s_d_u1.buf      offset:s_d_u1.offset_bytes      atIndex:5];
        [enc setBytes:&dx1 length:sizeof(dx1) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        SgmDxParams dx0{N, sa_pad, H, H, 0u, 0u};
        [enc setBuffer:s_d_u1.buf      offset:s_d_u1.offset_bytes      atIndex:0];
        [enc setBuffer:q_w16_arena.buf offset:Wq1_1.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:s_d_sa.buf      offset:s_d_sa.offset_bytes      atIndex:2];
        [enc setBuffer:s_d_sa.buf      offset:s_d_sa.offset_bytes      atIndex:3];
        [enc setBuffer:bq1_1.buf       offset:bq1_1.offset_bytes       atIndex:4];
        [enc setBuffer:s_d_sa.buf      offset:s_d_sa.offset_bytes      atIndex:5];
        [enc setBytes:&dx0 length:sizeof(dx0) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (sa_pad + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        // 5. Extract action slice * tanh'(act_raw) -> s_d_act_raw
        [enc setBuffer:s_d_sa.buf      offset:s_d_sa.offset_bytes      atIndex:0];
        [enc setBuffer:s_a_raw.buf     offset:s_a_raw.offset_bytes     atIndex:1];
        [enc setBuffer:s_d_act_raw.buf offset:s_d_act_raw.offset_bytes atIndex:2];
        [enc setBytes:&tp length:sizeof(tp) atIndex:3];
        dispatch_1d(enc, pso_actor_grad, N, 256u);

        // 6. Actor Backprop -> dWa3, dba3, dWa2, dba2, dWa1, dba1
        encode_dw_db(enc, s_d_act_raw.buf, s_d_act_raw.offset_bytes, s_a_h2.buf, s_a_h2.offset_bytes,
                     dWa3, dba3, act_pad, H, N, act_pad, tp.inv_batch);

        SgmDxParams adx2{N, H, act_pad, act_pad, 2u, 0u};
        [enc setBuffer:s_d_act_raw.buf   offset:s_d_act_raw.offset_bytes atIndex:0];
        [enc setBuffer:act_w16_arena.buf offset:Wa3.offset_bytes >> 1u   atIndex:1];
        [enc setBuffer:s_d_u2.buf        offset:s_d_u2.offset_bytes      atIndex:2];
        [enc setBuffer:s_a_u2.buf        offset:s_a_u2.offset_bytes      atIndex:3];
        [enc setBuffer:ba2.buf           offset:ba2.offset_bytes         atIndex:4];
        [enc setBuffer:s_d_u2.buf        offset:s_d_u2.offset_bytes      atIndex:5];
        [enc setBytes:&adx2 length:sizeof(adx2) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        encode_dw_db(enc, s_d_u2.buf, s_d_u2.offset_bytes, s_a_h1.buf, s_a_h1.offset_bytes,
                     dWa2, dba2, H, H, N, H, tp.inv_batch);

        SgmDxParams adx1{N, H, H, H, 2u, 0u};
        [enc setBuffer:s_d_u2.buf        offset:s_d_u2.offset_bytes    atIndex:0];
        [enc setBuffer:act_w16_arena.buf offset:Wa2.offset_bytes >> 1u atIndex:1];
        [enc setBuffer:s_d_u1.buf        offset:s_d_u1.offset_bytes    atIndex:2];
        [enc setBuffer:s_a_u1.buf        offset:s_a_u1.offset_bytes    atIndex:3];
        [enc setBuffer:ba1.buf           offset:ba1.offset_bytes       atIndex:4];
        [enc setBuffer:s_d_u1.buf        offset:s_d_u1.offset_bytes    atIndex:5];
        [enc setBytes:&adx1 length:sizeof(adx1) atIndex:6];
        dispatch_groups_2d(enc, pso_sgm_dx, (H + 63u) / 64u, (N + 63u) / 64u, 256u, 1u);

        encode_dw_db(enc, s_d_u1.buf, s_d_u1.offset_bytes, b_obs_buf, b_obs_off,
                     dWa1, dba1, H, obs_dim_pad, N, H, tp.inv_batch);
    }

    void encode_adamw(id<MTLComputeCommandEncoder> enc,
                      const Arena& w, const Arena& w16, const Arena& g, const Arena& m, const Arena& v,
                      uint64_t& step, float lr, float max_grad_norm, float wd = 1e-4f) const {
        step += 1ULL;
        const uint32_t P = static_cast<uint32_t>(w.total_bytes / sizeof(float));
        const float beta1 = 0.9f, beta2 = 0.999f;
        const float bc1_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta1), static_cast<double>(step))));
        const float bc2_inv = static_cast<float>(1.0 / (1.0 - std::pow(static_cast<double>(beta2), static_cast<double>(step))));
        const AdamWParams ap{P, 128u, lr, beta1, beta2, 1e-5f, wd, max_grad_norm, bc1_inv, bc2_inv};

        [enc setBuffer:g.buf           offset:0 atIndex:0];
        [enc setBuffer:s_norm_part.buf offset:s_norm_part.offset_bytes atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        dispatch_groups(enc, pso_norm_p1, 128u, 256u);

        [enc setBuffer:w.buf           offset:0 atIndex:0];
        [enc setBuffer:w16.buf         offset:0 atIndex:1];
        [enc setBuffer:g.buf           offset:0 atIndex:2];
        [enc setBuffer:m.buf           offset:0 atIndex:3];
        [enc setBuffer:v.buf           offset:0 atIndex:4];
        [enc setBuffer:s_norm_part.buf offset:s_norm_part.offset_bytes atIndex:5];
        [enc setBuffer:t_dummy_met.buf offset:t_dummy_met.offset_bytes atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        dispatch_1d(enc, pso_adamw_f16, P, 256u);
    }

    void encode_polyak(id<MTLComputeCommandEncoder> enc, float tau) const {
        Td3Params pa{}; pa.N = act_params(); pa.tau = tau;
        [enc setBuffer:act_w_arena.buf        offset:0 atIndex:0];
        [enc setBuffer:targ_act_w_arena.buf   offset:0 atIndex:1];
        [enc setBuffer:targ_act_w16_arena.buf offset:0 atIndex:2];
        [enc setBytes:&pa length:sizeof(pa) atIndex:3];
        dispatch_1d(enc, pso_polyak, pa.N, 256u);

        Td3Params pq{}; pq.N = q_params(); pq.tau = tau;
        [enc setBuffer:q_w_arena.buf        offset:0 atIndex:0];
        [enc setBuffer:targ_q_w_arena.buf   offset:0 atIndex:1];
        [enc setBuffer:targ_q_w16_arena.buf offset:0 atIndex:2];
        [enc setBytes:&pq length:sizeof(pq) atIndex:3];
        dispatch_1d(enc, pso_polyak, pq.N, 256u);
    }

    // Copy FastTD3 deterministic tanh actor into a standard PufferNet (ARCH_MLP, L=1, ACT_CONTINUOUS_TANH)
    // for zero-allocation --save / --save-best / --export-infer (.mpw/.json) / --eval / --record-eval!
    void copy_actor_to_puffernet(PufferNet& dst, bool use_rms,
                                 const Tensor* rms_c, const Tensor* rms_m,
                                 const Tensor* rms_m2, const Tensor* rms_is) const {
        std::memset(dst.weights_arena.buf.contents, 0, dst.weights_arena.total_bytes);
        std::memcpy(dst.W_enc.host_ptr,           Wa1.host_ptr, Wa1.byte_size());
        std::memcpy(dst.b_enc.host_ptr,           ba1.host_ptr, ba1.byte_size());
        std::memcpy(dst.layers[0].W_blk.host_ptr, Wa2.host_ptr, Wa2.byte_size());
        std::memcpy(dst.layers[0].b_blk.host_ptr, ba2.host_ptr, ba2.byte_size());
        std::memcpy(dst.W_actor.host_ptr,         Wa3.host_ptr, static_cast<size_t>(act_dim) * H * sizeof(float));
        std::memcpy(dst.b_actor.host_ptr,         ba3.host_ptr, static_cast<size_t>(act_dim) * sizeof(float));
        for (uint32_t d = 0; d < act_dim; ++d) dst.log_std.host_ptr[d] = -10.0f;
        dst.has_obs_rms = use_rms;
        if (use_rms && rms_c && rms_m && rms_m2 && rms_is) {
            std::memcpy(dst.rms_count.host_ptr,   rms_c->host_ptr,  obs_dim * sizeof(float));
            std::memcpy(dst.rms_mean.host_ptr,    rms_m->host_ptr,  obs_dim * sizeof(float));
            std::memcpy(dst.rms_m2.host_ptr,      rms_m2->host_ptr, obs_dim * sizeof(float));
            std::memcpy(dst.rms_inv_std.host_ptr, rms_is->host_ptr, obs_dim * sizeof(float));
        }
    }

    // Load actor weights (+ optional obs_rms) from any standard PufferNet MLP(L=1) continuous checkpoint!
    bool load_actor_from_checkpoint(const MetalCtx& ctx, const std::string& path, bool& use_rms,
                                    Tensor& rms_c, Tensor& rms_m, Tensor& rms_m2, Tensor& rms_is) {
        CheckpointHeader hdr{};
        if (!PufferNet::peek_checkpoint(path, hdr)) return false;
        if (hdr.obs_dim != obs_dim || hdr.hidden_size != H || hdr.num_layers != 1u ||
            hdr.arch_type != ARCH_MLP || !mp_is_continuous(hdr.action_type) || hdr.action_branches != act_dim) {
            std::fprintf(stderr, "[metalpuffer] ERROR: TD3 --load '%s' incompatible (expected MLP L=1 H=%u obs=%u cont(%u))\n",
                         path.c_str(), H, obs_dim, act_dim);
            return false;
        }
        PufferNet tmp;
        tmp.init(ctx, obs_dim, H, 1u, ActionSpec::continuous(act_dim, hdr.action_type == ACT_CONTINUOUS_TANH),
                 0u, 0u, 0u, 0ULL, false, false, ConvSpec{}, hdr.use_symlog != 0u, hdr.critic_obs_dim, ARCH_MLP, false);
        if (!tmp.load_checkpoint(path)) return false;

        std::memcpy(Wa1.host_ptr, tmp.W_enc.host_ptr,           Wa1.byte_size());
        std::memcpy(ba1.host_ptr, tmp.b_enc.host_ptr,           ba1.byte_size());
        std::memcpy(Wa2.host_ptr, tmp.layers[0].W_blk.host_ptr, Wa2.byte_size());
        std::memcpy(ba2.host_ptr, tmp.layers[0].b_blk.host_ptr, ba2.byte_size());
        std::memset(Wa3.host_ptr, 0, Wa3.byte_size());
        std::memset(ba3.host_ptr, 0, ba3.byte_size());
        std::memcpy(Wa3.host_ptr, tmp.W_actor.host_ptr, static_cast<size_t>(act_dim) * H * sizeof(float));
        std::memcpy(ba3.host_ptr, tmp.b_actor.host_ptr, static_cast<size_t>(act_dim) * sizeof(float));
        std::memcpy(targ_act_w_arena.buf.contents, act_w_arena.buf.contents, act_w_arena.total_bytes);

        if (tmp.has_obs_rms) {
            use_rms = true;
            std::memcpy(rms_c.host_ptr,  tmp.rms_count.host_ptr,   obs_dim * sizeof(float));
            std::memcpy(rms_m.host_ptr,  tmp.rms_mean.host_ptr,    obs_dim * sizeof(float));
            std::memcpy(rms_m2.host_ptr, tmp.rms_m2.host_ptr,      obs_dim * sizeof(float));
            std::memcpy(rms_is.host_ptr, tmp.rms_inv_std.host_ptr, obs_dim * sizeof(float));
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            auto sync_f16 = [&](const Arena& src, const Arena& dst) {
                uint32_t cnt = static_cast<uint32_t>(src.total_bytes / sizeof(float));
                [enc setBuffer:src.buf offset:0 atIndex:0];
                [enc setBuffer:dst.buf offset:0 atIndex:1];
                [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
                dispatch_1d(enc, pso_cast_f16, cnt, 256u);
            };
            sync_f16(act_w_arena,      act_w16_arena);
            sync_f16(targ_act_w_arena, targ_act_w16_arena);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        return true;
    }
};

TrainResult run_td3_training(const MetalCtx& ctx, const EngineConfig& cfg);

} // namespace mp
