#include "metal_ctx.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>

namespace mp {

static double pcg_normal(Pcg32* rng) {
    double u1 = static_cast<double>(pcg32_uniform(rng));
    double u2 = static_cast<double>(pcg32_uniform(rng));
    if (u1 < 1e-12) u1 = 1e-12;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2);
}

static void fill_orthogonal_ptr(float* dst, uint32_t rows, uint32_t cols, uint32_t col_stride, double gain, Pcg32* rng) {
    std::vector<double> a(static_cast<size_t>(rows) * cols);
    for (size_t i = 0; i < a.size(); ++i) a[i] = pcg_normal(rng);
    if (rows <= cols) {
        for (uint32_t i = 0; i < rows; ++i) {
            double* ri = &a[static_cast<size_t>(i) * cols];
            for (uint32_t j = 0; j < i; ++j) {
                const double* rj = &a[static_cast<size_t>(j) * cols];
                double dot = 0.0;
                for (uint32_t k = 0; k < cols; ++k) dot += ri[k] * rj[k];
                for (uint32_t k = 0; k < cols; ++k) ri[k] -= dot * rj[k];
            }
            double norm = 0.0;
            for (uint32_t k = 0; k < cols; ++k) norm += ri[k] * ri[k];
            norm = std::sqrt(norm);
            if (norm < 1e-12) norm = 1.0;
            for (uint32_t k = 0; k < cols; ++k) ri[k] /= norm;
        }
    } else {
        for (uint32_t j = 0; j < cols; ++j) {
            for (uint32_t i = 0; i < j; ++i) {
                double dot = 0.0;
                for (uint32_t r = 0; r < rows; ++r)
                    dot += a[static_cast<size_t>(r) * cols + j] * a[static_cast<size_t>(r) * cols + i];
                for (uint32_t r = 0; r < rows; ++r)
                    a[static_cast<size_t>(r) * cols + j] -= dot * a[static_cast<size_t>(r) * cols + i];
            }
            double norm = 0.0;
            for (uint32_t r = 0; r < rows; ++r) {
                double v = a[static_cast<size_t>(r) * cols + j];
                norm += v * v;
            }
            norm = std::sqrt(norm);
            if (norm < 1e-12) norm = 1.0;
            for (uint32_t r = 0; r < rows; ++r) a[static_cast<size_t>(r) * cols + j] /= norm;
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            dst[static_cast<size_t>(r) * col_stride + c] = static_cast<float>(a[static_cast<size_t>(r) * cols + c] * gain);
        }
        for (uint32_t c = cols; c < col_stride; ++c) {
            dst[static_cast<size_t>(r) * col_stride + c] = 0.0f;
        }
    }
}

static void register_param_layout(
    Arena& arena,
    uint32_t obs_dim_pad,
    uint32_t H,
    uint32_t L,
    uint32_t A,
    Tensor& W_enc, Tensor& b_enc,
    LayerWeights* layers,
    Tensor& W_actor, Tensor& b_actor,
    Tensor& W_critic, Tensor& b_critic
) {
    arena.reset();
    arena.reg(W_enc, {H, obs_dim_pad});
    arena.reg(b_enc, {H});
    for (uint32_t l = 0; l < L; ++l) {
        arena.reg(layers[l].W_blk, {3u * H, H});
        arena.reg(layers[l].b_blk, {3u * H});
    }
    arena.reg(W_actor,  {A, H});
    arena.reg(b_actor,  {A});
    arena.reg(W_critic, {1u, H});
    arena.reg(b_critic, {1u});
}

void PufferNet::init(
    const MetalCtx& ctx,
    uint32_t obs_dim_,
    uint32_t hidden_size_,
    uint32_t num_layers_,
    uint32_t num_actions_,
    uint32_t rollout_B_,
    uint32_t train_T_,
    uint32_t train_MB_,
    uint64_t seed,
    bool use_fp16_,
    bool need_input_grad_
) {
    obs_dim         = obs_dim_;
    obs_dim_pad     = (obs_dim_ + 3u) & ~3u;
    hidden_size     = (hidden_size_ + 3u) & ~3u; // ensure multiple of 4 for half4 scans
    num_layers      = std::min(num_layers_, MAX_LAYERS);
    num_actions     = num_actions_;
    A_pad           = (num_actions_ + 3u) & ~3u;
    rollout_B       = rollout_B_;
    train_T         = train_T_;
    train_MB        = train_MB_;
    train_N         = train_T * train_MB;
    use_fp16        = use_fp16_;
    need_input_grad = need_input_grad_;

    const uint32_t H = hidden_size;
    const uint32_t L = num_layers;
    const uint32_t A = num_actions;
    const size_t act_elem = use_fp16 ? sizeof(uint16_t) : sizeof(float);
    const MPSDataType act_dt = use_fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

    // 1. Master FP32 weights, grads, opt_m, opt_v + 1:1 FP16 shadow weights
    register_param_layout(weights_arena, obs_dim_pad, H, L, A,
                          W_enc, b_enc, layers, W_actor, b_actor, W_critic, b_critic);
    register_param_layout(grads_arena, obs_dim_pad, H, L, A,
                          dW_enc, db_enc, d_layers, dW_actor, db_actor, dW_critic, db_critic);

    opt_m_arena.reset();
    opt_v_arena.reset();
    Tensor dummy_m, dummy_v;
    opt_m_arena.reg_bytes(dummy_m, weights_arena.total_bytes);
    opt_v_arena.reg_bytes(dummy_v, weights_arena.total_bytes);

    weights_arena.finalize(ctx.device, "weights_fp32");
    grads_arena.finalize(ctx.device, "grads_fp32");
    opt_m_arena.finalize(ctx.device, "opt_m");
    opt_v_arena.finalize(ctx.device, "opt_v");

    weights_f16_arena.reset();
    if (use_fp16) {
        Tensor dummy_f16;
        weights_f16_arena.reg_bytes(dummy_f16, weights_arena.total_bytes / 2u);
        weights_f16_arena.finalize(ctx.device, "weights_fp16");
    }

    // 2. Register activation arena
    act_arena.reset();
    if (rollout_B > 0) {
        if (use_fp16) {
            act_arena.reg(r_obs_f16, {rollout_B, obs_dim_pad}, sizeof(uint16_t));
        }
        act_arena.reg(r_enc_pre,  {rollout_B, H},      act_elem);
        act_arena.reg(r_buf_a,    {rollout_B, H},      act_elem);
        act_arena.reg(r_buf_b,    {rollout_B, H},      act_elem);
        act_arena.reg(r_blk_proj, {rollout_B, 3u * H}, act_elem);
    }
    if (train_N > 0) {
        act_arena.reg(t_obs,    {train_N, obs_dim_pad}, act_elem);
        act_arena.reg(t_h0_all, {L, train_MB, H},       act_elem);
        act_arena.reg(t_enc_u,  {train_N, H},           act_elem);
        for (uint32_t l = 0; l <= L; ++l) {
            act_arena.reg(t_layer_in[l], {train_N, H}, act_elem);
        }
        for (uint32_t l = 0; l < L; ++l) {
            act_arena.reg(t_blk_proj[l], {train_N, 3u * H}, act_elem);
            act_arena.reg(t_mg_out[l],   {train_N, H},      act_elem);
        }
        act_arena.reg(t_logits,      {train_N, A}, sizeof(float));
        act_arena.reg(t_values,      {train_N, 1u}, sizeof(float));

        act_arena.reg(t_d_logits,    {train_N, use_fp16 ? A_pad : A}, act_elem);
        act_arena.reg(t_d_values,    {train_N, use_fp16 ? 2u : 1u},   act_elem);
        act_arena.reg(t_d_cur,       {train_N, H},                    act_elem);
        act_arena.reg(t_d_prev,      {train_N, H},                    act_elem);
        act_arena.reg(t_d_blk_proj,  {train_N, 3u * H},               act_elem);
        act_arena.reg(t_db_seq,      {train_MB, 3u * H},              sizeof(float));
        act_arena.reg(t_db_partials, {32u, std::max(3u * H, A_pad)},  sizeof(float));
        act_arena.reg(t_d_h0_all,    {L, train_MB, H},                sizeof(float));
        act_arena.reg(t_d_enc_u,     {train_N, H},                    act_elem);
        if (need_input_grad) {
            act_arena.reg(t_d_obs, {train_N, obs_dim_pad}, act_elem);
        }
    }
    act_arena.finalize(ctx.device, "activations");

    if (train_N > 0) {
        size_t layer_stride_elems = static_cast<size_t>(train_MB) * H;
        for (uint32_t l = 0; l < L; ++l) {
            t_h0[l] = t_h0_all;
            t_h0[l].ndim = 2;
            t_h0[l].shape[0] = train_MB;
            t_h0[l].shape[1] = H;
            t_h0[l].numel = layer_stride_elems;
            t_h0[l].offset_bytes = t_h0_all.offset_bytes + l * layer_stride_elems * act_elem;
            t_h0[l].raw_ptr = reinterpret_cast<uint8_t*>(t_h0_all.raw_ptr) + l * layer_stride_elems * act_elem;
            t_h0[l].host_ptr = reinterpret_cast<float*>(t_h0[l].raw_ptr);
        }
    }

    // 3. Cache PSOs (selected by precision mode)
    pso_cast_f32_to_f16    = ctx.pso("cast_f32_to_f16");
    pso_bias_silu_fwd      = ctx.pso(use_fp16 ? "bias_silu_fwd_f16"           : "bias_silu_fwd");
    pso_bias_silu_bwd      = ctx.pso(use_fp16 ? "bias_silu_bwd_f16"           : "bias_silu_bwd");
    pso_bias_add           = ctx.pso("bias_add_inplace");
    pso_reduce_bias_p1     = ctx.pso(use_fp16 ? "reduce_bias_p1_f16"          : "reduce_bias_p1");
    pso_reduce_bias_p1_f32 = ctx.pso("reduce_bias_p1");
    pso_reduce_bias_p2     = ctx.pso("reduce_bias_p2");
    pso_blk_step_fwd       = ctx.pso(use_fp16 ? "mingru_highway_step_fwd_f16" : "mingru_highway_step_fwd");
    pso_blk_scan_fwd       = ctx.pso(use_fp16 ? "mingru_highway_scan_fwd_f16" : "mingru_highway_scan_fwd");
    pso_blk_scan_bwd       = ctx.pso(use_fp16 ? "mingru_highway_scan_bwd_f16" : "mingru_highway_scan_bwd");
    pso_heads_sample       = ctx.pso(use_fp16 ? "heads_sample_rollout_f16"    : "heads_sample_rollout_f32");
    pso_critic_boot        = ctx.pso(use_fp16 ? "critic_boot_rollout_f16"     : "critic_boot_rollout_f32");

    // 4. Orthogonal weight init + initial FP16 shadow sync
    init_weights_orthogonal(seed);
    if (use_fp16) {
        sync_weights_to_fp16(ctx);
    }

    // 5. Pre-allocate ALL MPSMatrix views & MPSMatrixMultiplication ops
    id<MTLBuffer> w_buf = active_weights_buf();
    m_W_enc    = make_mps_matrix(w_buf, active_weight_offset(W_enc),    H,  obs_dim_pad, act_dt);
    m_W_actor  = make_mps_matrix(w_buf, active_weight_offset(W_actor),  A,  H,           act_dt);
    m_W_critic = make_mps_matrix(w_buf, active_weight_offset(W_critic), 1u, H,           act_dt);

    // Gradients ALWAYS accumulate into FP32 grads_arena!
    m_dW_enc    = make_mps_matrix(dW_enc,    H,  obs_dim_pad, 0, MPSDataTypeFloat32);
    m_dW_actor  = make_mps_matrix(dW_actor,  A,  H,           0, MPSDataTypeFloat32);
    m_dW_critic = make_mps_matrix(dW_critic, 1u, H,           0, MPSDataTypeFloat32);

    for (uint32_t l = 0; l < L; ++l) {
        m_W_blk[l]  = make_mps_matrix(w_buf, active_weight_offset(layers[l].W_blk), 3u * H, H, act_dt);
        m_dW_blk[l] = make_mps_matrix(d_layers[l].W_blk, 3u * H, H, 0, MPSDataTypeFloat32);
    }

    if (rollout_B > 0) {
        gemm_r_enc = make_mps_gemm(ctx.device, false, true, rollout_B, H,      obs_dim_pad, 1.0, 0.0);
        gemm_r_blk = make_mps_gemm(ctx.device, false, true, rollout_B, 3u * H, H,           1.0, 0.0);

        if (use_fp16) {
            m_r_obs_f16 = make_mps_matrix(r_obs_f16, rollout_B, obs_dim_pad, 0, MPSDataTypeFloat16);
        }
        m_r_enc_pre  = make_mps_matrix(r_enc_pre,  rollout_B, H,      0, act_dt);
        m_r_buf_a    = make_mps_matrix(r_buf_a,    rollout_B, H,      0, act_dt);
        m_r_buf_b    = make_mps_matrix(r_buf_b,    rollout_B, H,      0, act_dt);
        m_r_blk_proj = make_mps_matrix(r_blk_proj, rollout_B, 3u * H, 0, act_dt);
    }

    if (train_N > 0) {
        // In FP16 mode, PPO backward gradients stay at O(1) scale to avoid FP16 subnormal underflow;
        // dW GEMMs divide by N via alpha = 1/N while accumulating directly into FP32 grads!
        const double dW_alpha = use_fp16 ? (1.0 / static_cast<double>(train_N)) : 1.0;

        gemm_t_enc_fwd    = make_mps_gemm(ctx.device, false, true, train_N, H,      obs_dim_pad, 1.0, 0.0);
        gemm_t_blk_fwd    = make_mps_gemm(ctx.device, false, true, train_N, 3u * H, H,           1.0, 0.0);
        gemm_t_actor_fwd  = make_mps_gemm(ctx.device, false, true, train_N, A,      H,           1.0, 0.0);
        gemm_t_critic_fwd = make_mps_gemm(ctx.device, false, true, train_N, 1u,     H,           1.0, 0.0);

        gemm_t_actor_dW      = make_mps_gemm(ctx.device, true,  false, A,      H,           train_N, dW_alpha, 0.0);
        gemm_t_actor_dX      = make_mps_gemm(ctx.device, false, false, train_N, H,          A,       1.0,      0.0);
        gemm_t_critic_dW     = make_mps_gemm(ctx.device, true,  false, 1u,     H,           train_N, dW_alpha, 0.0);
        gemm_t_critic_dX_acc = make_mps_gemm(ctx.device, false, false, train_N, H,          1u,      1.0,      1.0);
        gemm_t_blk_dW        = make_mps_gemm(ctx.device, true,  false, 3u * H, H,           train_N, dW_alpha, 0.0);
        gemm_t_blk_dX_acc    = make_mps_gemm(ctx.device, false, false, train_N, H,          3u * H,  1.0,      1.0);
        gemm_t_enc_dW        = make_mps_gemm(ctx.device, true,  false, H,      obs_dim_pad, train_N, dW_alpha, 0.0);
        if (need_input_grad) {
            gemm_t_enc_dX    = make_mps_gemm(ctx.device, false, false, train_N, obs_dim_pad, H,      1.0,      0.0);
        }

        m_t_obs        = make_mps_matrix(t_obs,      train_N, obs_dim_pad, 0, act_dt);
        m_t_enc_u      = make_mps_matrix(t_enc_u,    train_N, H,           0, act_dt);
        for (uint32_t l = 0; l <= L; ++l) {
            m_t_layer_in[l] = make_mps_matrix(t_layer_in[l], train_N, H, 0, act_dt);
        }
        for (uint32_t l = 0; l < L; ++l) {
            m_t_blk_proj[l] = make_mps_matrix(t_blk_proj[l], train_N, 3u * H, 0, act_dt);
        }
        m_t_logits     = make_mps_matrix(t_logits, train_N, A,  0, MPSDataTypeFloat32);
        m_t_values     = make_mps_matrix(t_values, train_N, 1u, 0, MPSDataTypeFloat32);

        if (use_fp16) {
            m_t_d_logits = make_mps_matrix_dt(t_d_logits.buf, t_d_logits.offset_bytes, train_N, A,  A_pad * sizeof(uint16_t), MPSDataTypeFloat16);
            m_t_d_values = make_mps_matrix_dt(t_d_values.buf, t_d_values.offset_bytes, train_N, 1u, 2u * sizeof(uint16_t),    MPSDataTypeFloat16);
        } else {
            m_t_d_logits = make_mps_matrix(t_d_logits, train_N, A,  0, MPSDataTypeFloat32);
            m_t_d_values = make_mps_matrix(t_d_values, train_N, 1u, 0, MPSDataTypeFloat32);
        }
        m_t_d_cur      = make_mps_matrix(t_d_cur,      train_N, H,      0, act_dt);
        m_t_d_prev     = make_mps_matrix(t_d_prev,     train_N, H,      0, act_dt);
        m_t_d_blk_proj = make_mps_matrix(t_d_blk_proj, train_N, 3u * H, 0, act_dt);
        m_t_d_enc_u    = make_mps_matrix(t_d_enc_u,    train_N, H,      0, act_dt);
        if (need_input_grad) {
            m_t_d_obs  = make_mps_matrix(t_d_obs, train_N, obs_dim_pad, 0, act_dt);
        }
    }
    if (train_N > 0) {
        @autoreleasepool {
            id<MTLCommandBuffer> wcmd = [ctx.queue commandBuffer];
            [gemm_t_enc_fwd       encodeToCommandBuffer:wcmd leftMatrix:m_t_obs         rightMatrix:m_W_enc        resultMatrix:m_t_enc_u];
            [gemm_t_blk_fwd       encodeToCommandBuffer:wcmd leftMatrix:m_t_layer_in[0] rightMatrix:m_W_blk[0]     resultMatrix:m_t_blk_proj[0]];
            [gemm_t_actor_fwd     encodeToCommandBuffer:wcmd leftMatrix:m_t_layer_in[L] rightMatrix:m_W_actor      resultMatrix:m_t_logits];
            [gemm_t_critic_fwd    encodeToCommandBuffer:wcmd leftMatrix:m_t_layer_in[L] rightMatrix:m_W_critic     resultMatrix:m_t_values];
            [gemm_t_actor_dW      encodeToCommandBuffer:wcmd leftMatrix:m_t_d_logits    rightMatrix:m_t_layer_in[L] resultMatrix:m_dW_actor];
            [gemm_t_actor_dX      encodeToCommandBuffer:wcmd leftMatrix:m_t_d_logits    rightMatrix:m_W_actor      resultMatrix:m_t_d_cur];
            [gemm_t_critic_dW     encodeToCommandBuffer:wcmd leftMatrix:m_t_d_values    rightMatrix:m_t_layer_in[L] resultMatrix:m_dW_critic];
            [gemm_t_critic_dX_acc encodeToCommandBuffer:wcmd leftMatrix:m_t_d_values    rightMatrix:m_W_critic     resultMatrix:m_t_d_cur];
            [gemm_t_blk_dW        encodeToCommandBuffer:wcmd leftMatrix:m_t_d_blk_proj  rightMatrix:m_t_layer_in[0] resultMatrix:m_dW_blk[0]];
            [gemm_t_blk_dX_acc    encodeToCommandBuffer:wcmd leftMatrix:m_t_d_blk_proj  rightMatrix:m_W_blk[0]     resultMatrix:m_t_d_prev];
            [gemm_t_enc_dW        encodeToCommandBuffer:wcmd leftMatrix:m_t_d_enc_u     rightMatrix:m_t_obs        resultMatrix:m_dW_enc];
            if (rollout_B > 0) {
                if (use_fp16) {
                    [gemm_r_enc encodeToCommandBuffer:wcmd leftMatrix:m_r_obs_f16 rightMatrix:m_W_enc resultMatrix:m_r_enc_pre];
                } else if (rollout_B <= train_N) {
                    MPSMatrix* dummy_r_obs = make_mps_matrix(t_obs, rollout_B, obs_dim_pad, 0, MPSDataTypeFloat32);
                    [gemm_r_enc encodeToCommandBuffer:wcmd leftMatrix:dummy_r_obs rightMatrix:m_W_enc resultMatrix:m_r_enc_pre];
                }
                [gemm_r_blk encodeToCommandBuffer:wcmd leftMatrix:m_r_buf_a rightMatrix:m_W_blk[0] resultMatrix:m_r_blk_proj];
            }
            [wcmd commit];
            [wcmd waitUntilCompleted];
        }
        std::memset(grads_arena.buf.contents, 0, grads_arena.total_bytes);
        std::memset(act_arena.buf.contents, 0, act_arena.total_bytes);
    }
}

void PufferNet::init_weights_orthogonal(uint64_t seed) {
    Pcg32 rng;
    pcg32_seed(&rng, seed * 6364136223846793005ULL + 1442695040888963407ULL, 1234567ULL);

    const uint32_t H = hidden_size;
    fill_orthogonal_ptr(W_enc.host_ptr, H, obs_dim, obs_dim_pad, std::sqrt(2.0), &rng);
    std::memset(b_enc.host_ptr, 0, b_enc.byte_size());

    for (uint32_t l = 0; l < num_layers; ++l) {
        fill_orthogonal_ptr(layers[l].W_blk.host_ptr, 2u * H, H, H, 1.0, &rng);
        fill_orthogonal_ptr(layers[l].W_blk.host_ptr + static_cast<size_t>(2u * H) * H, H, H, H, 0.5, &rng);
        std::memset(layers[l].b_blk.host_ptr, 0, static_cast<size_t>(2u * H) * sizeof(float));
        for (uint32_t h = 0; h < H; ++h) {
            layers[l].b_blk.host_ptr[2u * H + h] = -1.0f;
        }
    }

    fill_orthogonal_ptr(W_actor.host_ptr, num_actions, H, H, 0.01, &rng);
    std::memset(b_actor.host_ptr, 0, b_actor.byte_size());

    fill_orthogonal_ptr(W_critic.host_ptr, 1u, H, H, 1.0, &rng);
    std::memset(b_critic.host_ptr, 0, b_critic.byte_size());

    std::memset(grads_arena.buf.contents, 0, grads_arena.total_bytes);
    std::memset(opt_m_arena.buf.contents, 0, opt_m_arena.total_bytes);
    std::memset(opt_v_arena.buf.contents, 0, opt_v_arena.total_bytes);
}

void PufferNet::sync_weights_to_fp16(const MetalCtx& ctx) const {
    if (!use_fp16) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t cnt = padded_param_count();
        [enc setBuffer:weights_arena.buf     offset:0 atIndex:0];
        [enc setBuffer:weights_f16_arena.buf offset:0 atIndex:1];
        [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
        dispatch_1d(enc, pso_cast_f32_to_f16, cnt, 256u);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
}

static inline void encode_coalesced_bias_reduce(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_p1,
    id<MTLComputePipelineState> pso_p2,
    const Tensor& dy,
    const Tensor& partials,
    const Tensor& db,
    uint32_t N,
    uint32_t D,
    uint32_t D_stride,
    float scale
) {
    BiasActParams bp{N, D, D_stride, scale};
    uint32_t gx = (D + 31u) / 32u;
    [enc setBuffer:dy.buf       offset:dy.offset_bytes       atIndex:0];
    [enc setBuffer:partials.buf offset:partials.offset_bytes atIndex:1];
    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
    dispatch_groups_2d(enc, pso_p1, gx, 32u, 32u, 8u);

    [enc setBuffer:partials.buf offset:partials.offset_bytes atIndex:0];
    [enc setBuffer:db.buf       offset:db.offset_bytes       atIndex:1];
    [enc setBytes:&bp length:sizeof(bp) atIndex:2];
    dispatch_1d(enc, pso_p2, D, 64u);
}

const Tensor* PufferNet::encode_rollout_body(
    id<MTLCommandBuffer> cmd,
    MPSMatrix* obs_mat,
    id<MTLBuffer> done_buf, size_t done_offset,
    id<MTLBuffer> h_in_buf, size_t h_in_base_offset, size_t h_layer_stride_bytes,
    id<MTLBuffer> h_out_buf, size_t h_out_base_offset
) const {
    const uint32_t B = rollout_B;
    const uint32_t H = hidden_size;
    const uint32_t gw_h = use_fp16 ? (H >> 2u) : H;

    // 1. Encoder: r_enc_pre = obs @ W_enc^T -> bias + SiLU -> r_buf_a
    [gemm_r_enc encodeToCommandBuffer:cmd leftMatrix:obs_mat rightMatrix:m_W_enc resultMatrix:m_r_enc_pre];
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{B, H, H, 1.0f};
        [enc setBuffer:r_enc_pre.buf offset:r_enc_pre.offset_bytes atIndex:0];
        [enc setBuffer:b_enc.buf     offset:b_enc.offset_bytes     atIndex:1];
        [enc setBuffer:r_buf_a.buf   offset:r_buf_a.offset_bytes   atIndex:2];
        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        dispatch_2d(enc, pso_bias_silu_fwd, gw_h, B, 32u, 8u);
        [enc endEncoding];
    }

    // 2. Stacked Fused [MinGRU + Highway] blocks
    const Tensor* x_in_t  = &r_buf_a;
    const Tensor* x_out_t = &r_buf_b;
    MPSMatrix*    x_in_m  = m_r_buf_a;
    MPSMatrix*    x_out_m = m_r_buf_b;

    for (uint32_t l = 0; l < num_layers; ++l) {
        size_t h_in_off  = h_in_base_offset  + static_cast<size_t>(l) * h_layer_stride_bytes;
        size_t h_out_off = h_out_base_offset + static_cast<size_t>(l) * h_layer_stride_bytes;

        [gemm_r_blk encodeToCommandBuffer:cmd leftMatrix:x_in_m rightMatrix:m_W_blk[l] resultMatrix:m_r_blk_proj];

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        MinGRUParams mp_p{1u, B, H};
        [enc setBuffer:r_blk_proj.buf      offset:r_blk_proj.offset_bytes      atIndex:0];
        [enc setBuffer:layers[l].b_blk.buf offset:layers[l].b_blk.offset_bytes atIndex:1];
        [enc setBuffer:x_in_t->buf         offset:x_in_t->offset_bytes         atIndex:2];
        [enc setBuffer:h_in_buf            offset:h_in_off                     atIndex:3];
        [enc setBuffer:done_buf            offset:done_offset                  atIndex:4];
        [enc setBuffer:h_out_buf           offset:h_out_off                    atIndex:5];
        [enc setBuffer:x_out_t->buf        offset:x_out_t->offset_bytes        atIndex:6];
        [enc setBytes:&mp_p length:sizeof(mp_p) atIndex:7];
        dispatch_2d(enc, pso_blk_step_fwd, gw_h, B, 32u, 8u);
        [enc endEncoding];

        std::swap(x_in_t, x_out_t);
        std::swap(x_in_m, x_out_m);
    }

    return x_in_t;
}

void PufferNet::encode_rollout_heads_sample(
    id<MTLComputeCommandEncoder> enc,
    const Tensor* x_final,
    id<MTLBuffer> rng_buf, size_t rng_offset,
    id<MTLBuffer> act_buf, size_t act_offset,
    id<MTLBuffer> lp_buf,  size_t lp_offset,
    id<MTLBuffer> val_buf, size_t val_offset
) const {
    const SampleParams sp{rollout_B, hidden_size, num_actions, 0u, 0u, 0u};
    id<MTLBuffer> w_buf = active_weights_buf();
    [enc setBuffer:x_final->buf offset:x_final->offset_bytes           atIndex:0];
    [enc setBuffer:w_buf        offset:active_weight_offset(W_actor)   atIndex:1];
    [enc setBuffer:b_actor.buf  offset:b_actor.offset_bytes            atIndex:2];
    [enc setBuffer:w_buf        offset:active_weight_offset(W_critic)  atIndex:3];
    [enc setBuffer:b_critic.buf offset:b_critic.offset_bytes           atIndex:4];
    [enc setBuffer:rng_buf      offset:rng_offset                      atIndex:5];
    [enc setBuffer:act_buf      offset:act_offset                      atIndex:6];
    [enc setBuffer:lp_buf       offset:lp_offset                       atIndex:7];
    [enc setBuffer:val_buf      offset:val_offset                      atIndex:8];
    [enc setBytes:&sp length:sizeof(sp) atIndex:9];
    uint32_t groups = (rollout_B + 7u) / 8u; // 8 simdgroups (envs) per 256-thread TG
    dispatch_groups(enc, pso_heads_sample, groups, 256u);
}

void PufferNet::encode_rollout_critic_boot(
    id<MTLComputeCommandEncoder> enc,
    const Tensor* x_final,
    id<MTLBuffer> out_val_buf, size_t out_val_offset
) const {
    const SampleParams sp{rollout_B, hidden_size, num_actions, 0u, 0u, 0u};
    id<MTLBuffer> w_buf = active_weights_buf();
    [enc setBuffer:x_final->buf offset:x_final->offset_bytes          atIndex:0];
    [enc setBuffer:w_buf        offset:active_weight_offset(W_critic) atIndex:1];
    [enc setBuffer:b_critic.buf offset:b_critic.offset_bytes          atIndex:2];
    [enc setBuffer:out_val_buf  offset:out_val_offset                 atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    uint32_t groups = (rollout_B + 7u) / 8u;
    dispatch_groups(enc, pso_critic_boot, groups, 256u);
}

void PufferNet::encode_train_forward(
    id<MTLCommandBuffer> cmd,
    const Tensor& mb_dones
) const {
    const uint32_t N = train_N;
    const uint32_t H = hidden_size;
    const uint32_t A = num_actions;
    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;

    // 1. Encoder
    [gemm_t_enc_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_obs rightMatrix:m_W_enc resultMatrix:m_t_enc_u];
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{N, H, H, 1.0f};
        [enc setBuffer:t_enc_u.buf       offset:t_enc_u.offset_bytes       atIndex:0];
        [enc setBuffer:b_enc.buf         offset:b_enc.offset_bytes         atIndex:1];
        [enc setBuffer:t_layer_in[0].buf offset:t_layer_in[0].offset_bytes atIndex:2];
        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        dispatch_2d(enc, pso_bias_silu_fwd, gw_silu, N, 32u, 8u);
        [enc endEncoding];
    }

    // 2. Stacked Fused [MinGRU + Highway] blocks
    for (uint32_t l = 0; l < num_layers; ++l) {
        [gemm_t_blk_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_layer_in[l] rightMatrix:m_W_blk[l] resultMatrix:m_t_blk_proj[l]];

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        MinGRUParams mp_p{train_T, train_MB, H};
        [enc setBuffer:t_blk_proj[l].buf     offset:t_blk_proj[l].offset_bytes     atIndex:0];
        [enc setBuffer:layers[l].b_blk.buf   offset:layers[l].b_blk.offset_bytes   atIndex:1];
        [enc setBuffer:t_layer_in[l].buf     offset:t_layer_in[l].offset_bytes     atIndex:2];
        [enc setBuffer:t_h0[l].buf           offset:t_h0[l].offset_bytes           atIndex:3];
        [enc setBuffer:mb_dones.buf          offset:mb_dones.offset_bytes          atIndex:4];
        [enc setBuffer:t_mg_out[l].buf       offset:t_mg_out[l].offset_bytes       atIndex:5];
        [enc setBuffer:t_layer_in[l + 1].buf offset:t_layer_in[l + 1].offset_bytes atIndex:6];
        [enc setBytes:&mp_p length:sizeof(mp_p) atIndex:7];
        dispatch_2d(enc, pso_blk_scan_fwd, gw_scan, train_MB, 32u, 8u);
        [enc endEncoding];
    }

    // 3. Actor & Critic Heads -> ALWAYS FP32 logits & values
    [gemm_t_actor_fwd  encodeToCommandBuffer:cmd leftMatrix:m_t_layer_in[num_layers] rightMatrix:m_W_actor  resultMatrix:m_t_logits];
    [gemm_t_critic_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_layer_in[num_layers] rightMatrix:m_W_critic resultMatrix:m_t_values];
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bpa{N, A, A, 1.0f};
        [enc setBuffer:t_logits.buf offset:t_logits.offset_bytes atIndex:0];
        [enc setBuffer:b_actor.buf  offset:b_actor.offset_bytes  atIndex:1];
        [enc setBytes:&bpa length:sizeof(bpa) atIndex:2];
        dispatch_2d(enc, pso_bias_add, A, N, 4u, 64u);

        BiasActParams bpc{N, 1u, 1u, 1.0f};
        [enc setBuffer:t_values.buf offset:t_values.offset_bytes atIndex:0];
        [enc setBuffer:b_critic.buf offset:b_critic.offset_bytes atIndex:1];
        [enc setBytes:&bpc length:sizeof(bpc) atIndex:2];
        dispatch_2d(enc, pso_bias_add, 1u, N, 1u, 256u);
        [enc endEncoding];
    }
}

void PufferNet::encode_train_backward(
    id<MTLCommandBuffer> cmd,
    const Tensor& mb_dones
) const {
    const uint32_t N = train_N;
    const uint32_t H = hidden_size;
    const uint32_t A = num_actions;
    const uint32_t L = num_layers;
    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;
    const float db_scale = use_fp16 ? (1.0f / static_cast<float>(N)) : 1.0f;

    // 1. Heads backward: Actor + Critic -> t_d_cur (and FP32 dW_actor, dW_critic)
    [gemm_t_actor_dW      encodeToCommandBuffer:cmd leftMatrix:m_t_d_logits rightMatrix:m_t_layer_in[L] resultMatrix:m_dW_actor];
    [gemm_t_actor_dX      encodeToCommandBuffer:cmd leftMatrix:m_t_d_logits rightMatrix:m_W_actor       resultMatrix:m_t_d_cur];
    [gemm_t_critic_dW     encodeToCommandBuffer:cmd leftMatrix:m_t_d_values rightMatrix:m_t_layer_in[L] resultMatrix:m_dW_critic];
    [gemm_t_critic_dX_acc encodeToCommandBuffer:cmd leftMatrix:m_t_d_values rightMatrix:m_W_critic      resultMatrix:m_t_d_cur];

    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                     t_d_logits, t_db_partials, db_actor, N, A, use_fp16 ? A_pad : A, db_scale);
        encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                     t_d_values, t_db_partials, db_critic, N, 1u, use_fp16 ? 2u : 1u, db_scale);
        [enc endEncoding];
    }

    // 2. Stacked Fused [Highway + MinGRU] backward
    const Tensor* cur_t  = &t_d_cur;
    const Tensor* prev_t = &t_d_prev;
    MPSMatrix*    cur_m  = m_t_d_cur;
    MPSMatrix*    prev_m = m_t_d_prev;

    const size_t h0_layer_bytes = static_cast<size_t>(train_MB) * H * sizeof(float);

    for (int li = static_cast<int>(L) - 1; li >= 0; --li) {
        const uint32_t l = static_cast<uint32_t>(li);
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

            MinGRUParams mp_p{train_T, train_MB, H};
            [enc setBuffer:cur_t->buf          offset:cur_t->offset_bytes          atIndex:0];
            [enc setBuffer:t_layer_in[l].buf   offset:t_layer_in[l].offset_bytes   atIndex:1];
            [enc setBuffer:t_mg_out[l].buf     offset:t_mg_out[l].offset_bytes     atIndex:2];
            [enc setBuffer:t_h0[l].buf         offset:t_h0[l].offset_bytes         atIndex:3];
            [enc setBuffer:t_blk_proj[l].buf   offset:t_blk_proj[l].offset_bytes   atIndex:4];
            [enc setBuffer:layers[l].b_blk.buf offset:layers[l].b_blk.offset_bytes atIndex:5];
            [enc setBuffer:mb_dones.buf        offset:mb_dones.offset_bytes        atIndex:6];
            [enc setBuffer:t_d_blk_proj.buf    offset:t_d_blk_proj.offset_bytes    atIndex:7];
            [enc setBuffer:prev_t->buf         offset:prev_t->offset_bytes         atIndex:8];
            [enc setBuffer:t_d_h0_all.buf      offset:t_d_h0_all.offset_bytes + l * h0_layer_bytes atIndex:9];
            [enc setBuffer:t_db_seq.buf        offset:t_db_seq.offset_bytes        atIndex:10];
            [enc setBytes:&mp_p length:sizeof(mp_p) atIndex:11];
            dispatch_2d(enc, pso_blk_scan_bwd, gw_scan, train_MB, 32u, 8u);

            // t_db_seq is ALWAYS FP32 -> use pso_reduce_bias_p1_f32!
            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1_f32, pso_reduce_bias_p2,
                                         t_db_seq, t_db_partials, d_layers[l].b_blk, train_MB, 3u * H, 3u * H, db_scale);
            [enc endEncoding];
        }

        [gemm_t_blk_dW     encodeToCommandBuffer:cmd leftMatrix:m_t_d_blk_proj rightMatrix:m_t_layer_in[l] resultMatrix:m_dW_blk[l]];
        [gemm_t_blk_dX_acc encodeToCommandBuffer:cmd leftMatrix:m_t_d_blk_proj rightMatrix:m_W_blk[l]      resultMatrix:prev_m];

        std::swap(cur_t, prev_t);
        std::swap(cur_m, prev_m);
    }

    // 3. Encoder backward
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{N, H, H, 1.0f};
        [enc setBuffer:cur_t->buf    offset:cur_t->offset_bytes    atIndex:0];
        [enc setBuffer:t_enc_u.buf   offset:t_enc_u.offset_bytes   atIndex:1];
        [enc setBuffer:b_enc.buf     offset:b_enc.offset_bytes     atIndex:2];
        [enc setBuffer:t_d_enc_u.buf offset:t_d_enc_u.offset_bytes atIndex:3];
        [enc setBytes:&bp length:sizeof(bp) atIndex:4];
        dispatch_2d(enc, pso_bias_silu_bwd, gw_silu, N, 32u, 8u);

        encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                     t_d_enc_u, t_db_partials, db_enc, N, H, H, db_scale);
        [enc endEncoding];
    }
    [gemm_t_enc_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_enc_u rightMatrix:m_t_obs resultMatrix:m_dW_enc];
    if (need_input_grad && gemm_t_enc_dX) {
        [gemm_t_enc_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_enc_u rightMatrix:m_W_enc resultMatrix:m_t_d_obs];
    }
}

struct CheckpointHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t obs_dim_pad;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t num_actions;
    uint64_t total_bytes;
};

bool PufferNet::save_checkpoint(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot open '%s' for writing\n", path.c_str());
        return false;
    }
    CheckpointHeader hdr{
        0x4D505546u, 3u, obs_dim_pad, hidden_size, num_layers, num_actions,
        static_cast<uint64_t>(weights_arena.total_bytes)
    };
    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1) &&
              (std::fwrite(weights_arena.buf.contents, 1, weights_arena.total_bytes, f) == weights_arena.total_bytes);
    std::fclose(f);
    return ok;
}

bool PufferNet::load_checkpoint(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot open '%s' for reading\n", path.c_str());
        return false;
    }
    CheckpointHeader hdr{};
    bool ok = (std::fread(&hdr, sizeof(hdr), 1, f) == 1) &&
              hdr.magic == 0x4D505546u && hdr.version == 3u &&
              hdr.obs_dim_pad == obs_dim_pad && hdr.hidden_size == hidden_size &&
              hdr.num_layers == num_layers && hdr.num_actions == num_actions &&
              hdr.total_bytes == static_cast<uint64_t>(weights_arena.total_bytes) &&
              (std::fread(weights_arena.buf.contents, 1, weights_arena.total_bytes, f) == weights_arena.total_bytes);
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "[metalpuffer] ERROR: checkpoint mismatch or read error for '%s'\n", path.c_str());
    }
    return ok;
}

} // namespace mp
