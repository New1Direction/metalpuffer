#include "metal_ctx.hpp"
#include "kernel_profiler.hpp"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <vector>

namespace mp {

// MP_PROFILE_KERNELS=1 only (prof set): a timed encoder for `label`. Otherwise a plain encoder, as before.
static id<MTLComputeCommandEncoder> prof_encoder(KernelProfiler* prof, id<MTLCommandBuffer> cmd, const char* label) {
    return prof ? prof->encoder(cmd, label) : [cmd computeCommandEncoder];
}

// MP_PROFILE_KERNELS=1 only: end the current encoder and open a timed one for `label`. A no-op otherwise.
static void prof_split(KernelProfiler* prof, __strong id<MTLComputeCommandEncoder>& enc, id<MTLCommandBuffer> cmd,
                       const char* label) {
    if (!prof) return;
    if (enc) [enc endEncoding];
    enc = prof->encoder(cmd, label);
}

static void prof_begin_or_split(KernelProfiler* prof, __strong id<MTLComputeCommandEncoder>& enc,
                                id<MTLCommandBuffer> cmd, const char* label) {
    if (!enc) enc = prof_encoder(prof, cmd, label);
    else prof_split(prof, enc, cmd, label);
}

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

static inline Tensor tensor_row_slice(const Tensor& base, uint32_t row, uint32_t cols) {
    Tensor s = base;
    s.ndim = 1u;
    s.shape[0] = cols;
    s.shape[1] = 0u;
    s.shape[2] = 0u;
    s.shape[3] = 0u;
    s.numel = cols;
    size_t byte_off = static_cast<size_t>(row) * cols * base.elem_bytes;
    s.offset_bytes = base.offset_bytes + byte_off;
    if (base.raw_ptr) {
        s.raw_ptr  = static_cast<uint8_t*>(base.raw_ptr) + byte_off;
        s.host_ptr = reinterpret_cast<float*>(s.raw_ptr);
    }
    return s;
}

static void register_param_layout(
    Arena& arena,
    const ConvSpec& conv,
    const EntitySpec& entity,
    uint32_t enc_in_pad,
    uint32_t critic_obs_pad,
    uint32_t H,
    uint32_t L,
    uint32_t loop_depth,
    bool is_mlp,
    uint32_t blk_out,
    uint32_t O,
    uint32_t log_std_elems,
    uint32_t critic_bins,
    Tensor& W_c1, Tensor& b_c1,
    Tensor& W_c2, Tensor& b_c2,
    Tensor& W_ent, Tensor& b_ent,
    Tensor& W_sa_qkv, Tensor& b_sa_qkv,
    Tensor& W_sa_out, Tensor& b_sa_out,
    Tensor& W_q, Tensor& b_q,
    Tensor& W_kv, Tensor& b_kv,
    Tensor& W_enc, Tensor& b_enc,
    LayerWeights* layers,
    Tensor& W_actor, Tensor& b_actor,
    Tensor& log_std,
    Tensor& W_c_fc1, Tensor& b_c_fc1,
    Tensor& W_c_fc2, Tensor& b_c_fc2,
    Tensor& W_critic, Tensor& b_critic
) {
    arena.reset();
    if (conv.enabled()) {
        arena.reg(W_c1, {conv.c1, conv.k1_pad()});
        arena.reg(b_c1, {conv.c1});
        arena.reg(W_c2, {conv.c2, conv.k2_pad()});
        arena.reg(b_c2, {conv.c2});
    }
    if (entity.enabled()) {
        arena.reg(W_ent, {entity.embed_dim, entity.ent_pad()});
        arena.reg(b_ent, {entity.embed_dim});
        if (entity.self_attn) {
            arena.reg(W_sa_qkv, {3u * entity.embed_dim, entity.embed_dim});
            arena.reg(b_sa_qkv, {3u * entity.embed_dim});
            arena.reg(W_sa_out, {entity.embed_dim,      entity.embed_dim});
            arena.reg(b_sa_out, {entity.embed_dim});
        }
        arena.reg(W_q,   {entity.embed_dim, entity.ego_pad()});
        arena.reg(b_q,   {entity.embed_dim});
        arena.reg(W_kv,  {2u * entity.embed_dim, entity.embed_dim});
        arena.reg(b_kv,  {2u * entity.embed_dim});
    }
    arena.reg(W_enc, {H, enc_in_pad});
    arena.reg(b_enc, {H});
    for (uint32_t l = 0; l < L; ++l) {
        arena.reg(layers[l].W_blk, {blk_out, H});
        arena.reg(layers[l].b_blk, {blk_out});
        if (is_mlp && loop_depth > 1u) {
            arena.reg(layers[l].b_loop, {loop_depth - 1u, H});
            arena.reg(layers[l].g_loop, {loop_depth, H});
        }
    }
    arena.reg(W_actor,  {O, H});
    arena.reg(b_actor,  {O});
    arena.reg(log_std,  {log_std_elems});
    if (critic_obs_pad > 0u) {
        arena.reg(W_c_fc1, {H, critic_obs_pad});
        arena.reg(b_c_fc1, {H});
        arena.reg(W_c_fc2, {H, H});
        arena.reg(b_c_fc2, {H});
    }
    arena.reg(W_critic, {critic_bins, H});
    arena.reg(b_critic, {critic_bins});
}

// Packing the used slots can change the order of gradient sums. Keep it opt-in.
static bool ent_live_wanted() {
    const char* v = std::getenv("MP_ENT_LIVE");
    return v && std::strcmp(v, "1") == 0;
}

// The matrix kernels with fixed inner loops give the same bits. MP_FIXED_LOOPS=0 goes back to the original loops.
static bool fixed_loops_wanted() {
    const char* v = std::getenv("MP_FIXED_LOOPS");
    return v == nullptr || v[0] != '0';
}

// Matrix kernels whose row count comes from the GPU, in the order of ent_live_args.
enum LiveSite : uint32_t { LIVE_ENT, LIVE_KV, LIVE_KV_DW, LIVE_KV_DX, LIVE_ENT_DW, LIVE_SITES };
// The rollout has a set of its own after the training one: it does not keep the values before the activation.
constexpr uint32_t LIVE_TRAIN = 0u, LIVE_ROLLOUT = LIVE_SITES;

// Binds one LiveArgs as a kernel's parameters and dispatches the number of 64-row groups the GPU wrote there.
static inline void dispatch_live_rows(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> pso,
                                      id<MTLBuffer> args, uint32_t site, uint32_t param_index) {
    const size_t at = site * sizeof(LiveArgs);
    [enc setBuffer:args offset:at atIndex:param_index];
    [enc setComputePipelineState:pso];
    [enc dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:at + offsetof(LiveArgs, groups)
                          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

// Unpacks the used object slots of `ep.N` samples into consecutive rows and runs the object layer on them.
static void encode_live_objects(id<MTLComputeCommandEncoder> enc, const PufferNet& net, const EntityParams& ep, uint32_t set,
                                id<MTLBuffer> obs_buf, size_t obs_off, const Tensor& ego_in, const Tensor& ent_in,
                                const Tensor& slots, const Tensor& ent_h, const Tensor& ent_u) {
    [enc setBuffer:obs_buf    offset:obs_off             atIndex:0];
    [enc setBuffer:ego_in.buf offset:ego_in.offset_bytes atIndex:1];
    [enc setBuffer:slots.buf  offset:slots.offset_bytes  atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    dispatch_1d(enc, net.pso_ent_live_bits, ep.N);
    [enc setBuffer:slots.buf         offset:slots.offset_bytes     atIndex:0];
    [enc setBuffer:net.ent_live_args offset:set * sizeof(LiveArgs) atIndex:1];
    [enc setBytes:&ep length:sizeof(ep) atIndex:2];
    dispatch_groups(enc, net.pso_ent_live_scan, 1u, 256u);
    [enc setBuffer:obs_buf    offset:obs_off             atIndex:0];
    [enc setBuffer:ent_in.buf offset:ent_in.offset_bytes atIndex:1];
    [enc setBuffer:slots.buf  offset:slots.offset_bytes  atIndex:2];
    [enc setBytes:&ep length:sizeof(ep) atIndex:3];
    dispatch_1d(enc, net.pso_ent_live_unpack, ep.N);

    [enc setBuffer:ent_in.buf               offset:ent_in.offset_bytes                 atIndex:0];
    [enc setBuffer:net.active_weights_buf() offset:net.active_weight_offset(net.W_ent) atIndex:1];
    [enc setBuffer:net.b_ent.buf            offset:net.b_ent.offset_bytes              atIndex:2];
    [enc setBuffer:ent_h.buf                offset:ent_h.offset_bytes                  atIndex:3];
    [enc setBuffer:ent_u.buf                offset:ent_u.offset_bytes                  atIndex:4];
    dispatch_live_rows(enc, net.pso_sgm_bias_silu, net.ent_live_args, set + LIVE_ENT, 5u);
}

static void encode_live_kv(id<MTLComputeCommandEncoder> enc, const PufferNet& net, uint32_t set, const Tensor& ent_h,
                           const Tensor& kv_raw) {
    [enc setBuffer:ent_h.buf                offset:ent_h.offset_bytes                 atIndex:0];
    [enc setBuffer:net.active_weights_buf() offset:net.active_weight_offset(net.W_kv) atIndex:1];
    [enc setBuffer:net.b_kv.buf             offset:net.b_kv.offset_bytes              atIndex:2];
    [enc setBuffer:kv_raw.buf               offset:kv_raw.offset_bytes                atIndex:3];
    dispatch_live_rows(enc, net.pso_sgm_linear, net.ent_live_args, set + LIVE_KV, 4u);
}

static inline void dispatch_sgm_bias_silu(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> A_buf,   size_t A_off,
    id<MTLBuffer> W_buf,   size_t W_off,
    id<MTLBuffer> b_buf,   size_t b_off,
    id<MTLBuffer> C_buf,   size_t C_off,
    id<MTLBuffer> Pre_buf, size_t Pre_off,
    uint32_t M, uint32_t N, uint32_t K, uint32_t write_pre
) {
    SgmGemmParams sp{M, N, K, write_pre};
    [enc setBuffer:A_buf   offset:A_off   atIndex:0];
    [enc setBuffer:W_buf   offset:W_off   atIndex:1];
    [enc setBuffer:b_buf   offset:b_off   atIndex:2];
    [enc setBuffer:C_buf   offset:C_off   atIndex:3];
    [enc setBuffer:Pre_buf offset:Pre_off atIndex:4];
    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
    dispatch_groups_2d(enc, pso, (N + 63u) / 64u, (M + 63u) / 64u, 256u, 1u);
}

static inline void dispatch_sgm_linear(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> A_buf, size_t A_off,
    id<MTLBuffer> W_buf, size_t W_off,
    id<MTLBuffer> b_buf, size_t b_off,
    id<MTLBuffer> C_buf, size_t C_off,
    uint32_t M, uint32_t N, uint32_t K, uint32_t add_bias
) {
    SgmLinearParams sp{M, N, K, add_bias};
    [enc setBuffer:A_buf offset:A_off atIndex:0];
    [enc setBuffer:W_buf offset:W_off atIndex:1];
    [enc setBuffer:b_buf offset:b_off atIndex:2];
    [enc setBuffer:C_buf offset:C_off atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    dispatch_groups_2d(enc, pso, (N + 63u) / 64u, (M + 63u) / 64u, 256u, 1u);
}

static inline void dispatch_sgm_linear_res_mask(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> A_buf,    size_t A_off,
    id<MTLBuffer> W_buf,    size_t W_off,
    id<MTLBuffer> b_buf,    size_t b_off,
    id<MTLBuffer> e0_buf,   size_t e0_off,
    id<MTLBuffer> mask_buf, size_t mask_off,
    id<MTLBuffer> C_buf,    size_t C_off,
    uint32_t M, uint32_t N, uint32_t K
) {
    SgmLinearParams sp{M, N, K, 1u};
    [enc setBuffer:A_buf    offset:A_off    atIndex:0];
    [enc setBuffer:W_buf    offset:W_off    atIndex:1];
    [enc setBuffer:b_buf    offset:b_off    atIndex:2];
    [enc setBuffer:e0_buf   offset:e0_off   atIndex:3];
    [enc setBuffer:mask_buf offset:mask_off atIndex:4];
    [enc setBuffer:C_buf    offset:C_off    atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    dispatch_groups_2d(enc, pso, (N + 63u) / 64u, (M + 63u) / 64u, 256u, 1u);
}

static inline void dispatch_sgm_dx(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    id<MTLBuffer> dY_buf,   size_t dY_off,
    id<MTLBuffer> W_buf,    size_t W_off,
    id<MTLBuffer> Acc_buf,  size_t Acc_off,
    id<MTLBuffer> Pre_buf,  size_t Pre_off,
    id<MTLBuffer> bias_buf, size_t bias_off,
    id<MTLBuffer> Out_buf,  size_t Out_off,
    uint32_t M, uint32_t N, uint32_t K, uint32_t dy_stride, uint32_t mode
) {
    SgmDxParams sp{M, N, K, dy_stride, mode, 0u};
    [enc setBuffer:dY_buf   offset:dY_off   atIndex:0];
    [enc setBuffer:W_buf    offset:W_off    atIndex:1];
    [enc setBuffer:Acc_buf  offset:Acc_off  atIndex:2];
    [enc setBuffer:Pre_buf  offset:Pre_off  atIndex:3];
    [enc setBuffer:bias_buf offset:bias_off atIndex:4];
    [enc setBuffer:Out_buf  offset:Out_off  atIndex:5];
    [enc setBytes:&sp length:sizeof(sp) atIndex:6];
    dispatch_groups_2d(enc, pso, (N + 63u) / 64u, (M + 63u) / 64u, 256u, 1u);
}

static inline void dispatch_sgm_dw_db(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_dw_db32,
    id<MTLComputePipelineState> pso_dw_db64,
    id<MTLComputePipelineState> pso_dw_red,
    const Tensor& dY,
    const Tensor& X,
    const Tensor& dW,
    const Tensor& db,
    const Tensor& dw_part,
    const Tensor& db_part,
    uint32_t M, uint32_t N, uint32_t K, uint32_t dy_stride,
    uint32_t write_db, float scale, uint32_t accum_dw = 0u,
    id<MTLBuffer> live = nil, LiveSite site = LIVE_KV_DW
) {
    const bool use64 = (M >= 64u && N >= 64u && (M & 3u) == 0u && (dy_stride & 3u) == 0u);
    const uint32_t tile = use64 ? 64u : 32u;
    const uint32_t tg   = use64 ? 256u : 128u;
    id<MTLComputePipelineState> pso = use64 ? pso_dw_db64 : pso_dw_db32;

    const uint32_t gx = (N + tile - 1u) / tile;
    const uint32_t gy = (M + tile - 1u) / tile;
    const uint32_t base_tgs = std::max(1u, gx * gy);
    const uint32_t k_tiles  = std::max(1u, (K + 31u) / 32u);
    const uint32_t max_sk_w = static_cast<uint32_t>(dw_part.numel / std::max<size_t>(1u, static_cast<size_t>(M) * N));
    const uint32_t max_sk_b = (write_db && M > 0u) ? static_cast<uint32_t>(db_part.numel / M) : 128u;
    const uint32_t want_sk  = ((use64 ? 128u : 256u) + base_tgs - 1u) / base_tgs;
    uint32_t split_k = std::min({128u, k_tiles, max_sk_w, max_sk_b, want_sk});
    if (split_k == 0u) split_k = 1u;

    SgmDwParams sp{M, N, K, dy_stride, split_k, write_db, scale, accum_dw};
    // With `live`, the GPU has already written the row count. Only the other words are set, and they never change.
    const auto bind_rows = [&]() {
        if (live == nil) { [enc setBytes:&sp length:sizeof(sp) atIndex:4]; return; }
        LiveArgs& a = static_cast<LiveArgs*>(live.contents)[site];
        uint32_t words[sizeof(sp) / sizeof(uint32_t)];
        std::memcpy(words, &sp, sizeof(sp));
        for (uint32_t w = 0u; w < sizeof(sp) / 4u; ++w) {
            if (w != a.row_word && a.params[w] != words[w]) a.params[w] = words[w];
        }
        [enc setBuffer:live offset:site * sizeof(LiveArgs) atIndex:4];
    };
    [enc setBuffer:dY.buf offset:dY.offset_bytes atIndex:0];
    [enc setBuffer:X.buf  offset:X.offset_bytes  atIndex:1];
    if (split_k == 1u) {
        [enc setBuffer:dW.buf offset:dW.offset_bytes atIndex:2];
        [enc setBuffer:db.buf offset:db.offset_bytes atIndex:3];
        bind_rows();
        dispatch_groups_3d(enc, pso, gx, gy, 1u, tg);
    } else {
        [enc setBuffer:dw_part.buf offset:dw_part.offset_bytes atIndex:2];
        [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:3];
        bind_rows();
        dispatch_groups_3d(enc, pso, gx, gy, split_k, tg);

        [enc setBuffer:dw_part.buf offset:dw_part.offset_bytes atIndex:0];
        [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:1];
        [enc setBuffer:dW.buf      offset:dW.offset_bytes      atIndex:2];
        [enc setBuffer:db.buf      offset:db.offset_bytes      atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        dispatch_1d(enc, pso_dw_red, M * N + (write_db ? M : 0u), 256u);
    }
}

static inline void dispatch_sgm_dw_db_32x128(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_dw_db,
    id<MTLComputePipelineState> pso_dw_red,
    const Tensor& dY,
    const Tensor& X,
    const Tensor& dW,
    const Tensor& db,
    const Tensor& dw_part,
    const Tensor& db_part,
    uint32_t M, uint32_t N, uint32_t K, uint32_t dy_stride,
    uint32_t write_db, float scale
) {
    const uint32_t gx       = (N + 127u) / 128u;
    const uint32_t gy       = (M + 31u) / 32u;
    const uint32_t base_tgs = std::max(1u, gx * gy);
    const uint32_t k_tiles  = std::max(1u, (K + 31u) / 32u);
    const uint32_t max_sk_w = static_cast<uint32_t>(dw_part.numel / std::max<size_t>(1u, static_cast<size_t>(M) * N));
    const uint32_t max_sk_b = (write_db && M > 0u) ? static_cast<uint32_t>(db_part.numel / M) : 128u;
    const uint32_t want_sk  = (64u + base_tgs - 1u) / base_tgs;
    uint32_t split_k        = std::min({64u, k_tiles, max_sk_w, max_sk_b, want_sk});
    if (split_k == 0u) split_k = 1u;

    SgmDwParams sp{M, N, K, dy_stride, split_k, write_db, scale, 0u};
    [enc setBuffer:dY.buf offset:dY.offset_bytes atIndex:0];
    [enc setBuffer:X.buf  offset:X.offset_bytes  atIndex:1];
    if (split_k == 1u) {
        [enc setBuffer:dW.buf offset:dW.offset_bytes atIndex:2];
        [enc setBuffer:db.buf offset:db.offset_bytes atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        dispatch_groups_3d(enc, pso_dw_db, gx, gy, 1u, 256u);
    } else {
        [enc setBuffer:dw_part.buf offset:dw_part.offset_bytes atIndex:2];
        [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        dispatch_groups_3d(enc, pso_dw_db, gx, gy, split_k, 256u);

        [enc setBuffer:dw_part.buf offset:dw_part.offset_bytes atIndex:0];
        [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:1];
        [enc setBuffer:dW.buf      offset:dW.offset_bytes      atIndex:2];
        [enc setBuffer:db.buf      offset:db.offset_bytes      atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        dispatch_1d(enc, pso_dw_red, M * N + (write_db ? M : 0u), 256u);
    }
}

static inline void dispatch_sgm_dw_db_32x128_gather(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso_dw_db_gather,
    id<MTLComputePipelineState> pso_dw_red,
    const Tensor& dY,
    id<MTLBuffer> x_src_buf, size_t x_src_off,
    id<MTLBuffer> perm_buf, size_t perm_off,
    const Tensor& dW,
    const Tensor& db,
    const Tensor& dw_part,
    const Tensor& db_part,
    uint32_t M, uint32_t N, uint32_t K, uint32_t dy_stride,
    uint32_t write_db, float scale,
    uint32_t MB, uint32_t src_envs, bool contiguous
) {
    const uint32_t gx       = (N + 127u) / 128u;
    const uint32_t gy       = (M + 31u) / 32u;
    const uint32_t base_tgs = std::max(1u, gx * gy);
    const uint32_t k_tiles  = std::max(1u, (K + 31u) / 32u);
    const uint32_t max_sk_w = static_cast<uint32_t>(dw_part.numel / std::max<size_t>(1u, static_cast<size_t>(M) * N));
    const uint32_t max_sk_b = (write_db && M > 0u) ? static_cast<uint32_t>(db_part.numel / M) : 128u;
    const uint32_t want_sk  = (64u + base_tgs - 1u) / base_tgs;
    uint32_t split_k        = std::min({64u, k_tiles, max_sk_w, max_sk_b, want_sk});
    if (split_k == 0u) split_k = 1u;

    SgmDwGatherParams gp{M, N, K, dy_stride, split_k, write_db, scale, MB, src_envs, contiguous ? 1u : 0u};
    [enc setBuffer:dY.buf    offset:dY.offset_bytes atIndex:0];
    [enc setBuffer:x_src_buf offset:x_src_off       atIndex:1];
    if (split_k == 1u) {
        [enc setBuffer:dW.buf   offset:dW.offset_bytes atIndex:2];
        [enc setBuffer:db.buf   offset:db.offset_bytes atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc setBuffer:perm_buf offset:perm_off        atIndex:5];
        dispatch_groups_3d(enc, pso_dw_db_gather, gx, gy, 1u, 256u);
    } else {
        [enc setBuffer:dw_part.buf offset:dw_part.offset_bytes atIndex:2];
        [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:3];
        [enc setBytes:&gp length:sizeof(gp) atIndex:4];
        [enc setBuffer:perm_buf offset:perm_off                atIndex:5];
        dispatch_groups_3d(enc, pso_dw_db_gather, gx, gy, split_k, 256u);

        SgmDwParams sp{M, N, K, dy_stride, split_k, write_db, scale, 0u};
        [enc setBuffer:dw_part.buf offset:dw_part.offset_bytes atIndex:0];
        [enc setBuffer:db_part.buf offset:db_part.offset_bytes atIndex:1];
        [enc setBuffer:dW.buf      offset:dW.offset_bytes      atIndex:2];
        [enc setBuffer:db.buf      offset:db.offset_bytes      atIndex:3];
        [enc setBytes:&sp length:sizeof(sp) atIndex:4];
        dispatch_1d(enc, pso_dw_red, M * N + (write_db ? M : 0u), 256u);
    }
}

static inline void dispatch_heads_train_fwd(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const Tensor& X,
    id<MTLBuffer> w_buf, size_t W_actor_off,
    const Tensor& b_actor,
    size_t W_critic_off,
    const Tensor& b_critic,
    const Tensor& logits,
    const Tensor& values,
    uint32_t N, uint32_t H, uint32_t O, uint32_t has_critic
) {
    TrainHeadsParams tp{N, H, O, O, has_critic, 0u};
    [enc setBuffer:X.buf        offset:X.offset_bytes        atIndex:0];
    [enc setBuffer:w_buf        offset:W_actor_off           atIndex:1];
    [enc setBuffer:b_actor.buf  offset:b_actor.offset_bytes  atIndex:2];
    [enc setBuffer:w_buf        offset:W_critic_off          atIndex:3];
    [enc setBuffer:b_critic.buf offset:b_critic.offset_bytes atIndex:4];
    [enc setBuffer:logits.buf   offset:logits.offset_bytes   atIndex:5];
    [enc setBuffer:values.buf   offset:values.offset_bytes   atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    dispatch_groups(enc, pso, (N + 7u) / 8u, 256u);
}

static inline void dispatch_heads_train_dx(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    const Tensor& d_logits,
    id<MTLBuffer> w_buf, size_t W_actor_off,
    const Tensor& d_values,
    size_t W_critic_off,
    const Tensor& Pre,
    const Tensor& bias,
    const Tensor& Out,
    uint32_t N, uint32_t H, uint32_t O, uint32_t dy_stride,
    uint32_t has_critic, uint32_t do_silu
) {
    TrainHeadsParams tp{N, H, O, dy_stride, has_critic, do_silu};
    [enc setBuffer:d_logits.buf offset:d_logits.offset_bytes atIndex:0];
    [enc setBuffer:w_buf        offset:W_actor_off           atIndex:1];
    [enc setBuffer:d_values.buf offset:d_values.offset_bytes atIndex:2];
    [enc setBuffer:w_buf        offset:W_critic_off          atIndex:3];
    [enc setBuffer:Pre.buf      offset:Pre.offset_bytes      atIndex:4];
    [enc setBuffer:bias.buf     offset:bias.offset_bytes     atIndex:5];
    [enc setBuffer:Out.buf      offset:Out.offset_bytes      atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    uint32_t gw = H >> 2u;
    uint32_t tx = std::min(32u, gw);
    uint32_t ty = 256u / std::max(1u, tx);
    dispatch_2d(enc, pso, gw, N, tx, ty);
}

void PufferNet::init(
    const MetalCtx& ctx,
    uint32_t obs_dim_,
    uint32_t hidden_size_,
    uint32_t num_layers_,
    const ActionSpec& act_spec_,
    uint32_t rollout_B_,
    uint32_t train_T_,
    uint32_t train_MB_,
    uint64_t seed,
    bool use_fp16_,
    bool need_input_grad_,
    const ConvSpec& conv_spec_,
    bool use_symlog_,
    uint32_t critic_obs_dim_,
    uint32_t arch_type_,
    bool private_arenas_,
    const EntitySpec& entity_spec_,
    uint32_t loop_depth_,
    bool hl_gauss_
) {
    obs_dim         = obs_dim_;
    obs_dim_pad     = (obs_dim_ + 3u) & ~3u;
    critic_obs_dim  = critic_obs_dim_;
    critic_obs_pad  = (critic_obs_dim_ > 0u) ? ((critic_obs_dim_ + 3u) & ~3u) : 0u;
    conv            = conv_spec_.enabled() ? conv_spec_ : ConvSpec::make(obs_dim_, 0u, 0u, 0u);
    entity          = (!conv.enabled() && entity_spec_.enabled()) ? entity_spec_ : EntitySpec::make(obs_dim_, 0u, 0u, 0u);
    enc_in_dim      = conv.enabled() ? conv.enc_in_dim : (entity.enabled() ? entity.enc_in_dim : obs_dim_);
    enc_in_pad      = (enc_in_dim + 3u) & ~3u;
    hidden_size     = (hidden_size_ + 3u) & ~3u;
    num_layers      = std::min(num_layers_, MAX_LAYERS);
    arch_type       = arch_type_;
    loop_depth      = (arch_type_ == ARCH_MLP) ? std::clamp(loop_depth_ == 0u ? 1u : loop_depth_, 1u, MAX_LOOP_DEPTH) : 1u;
    act_spec        = act_spec_;
    actor_out_dim   = act_spec.actor_out_dim;
    actor_out_pad   = (actor_out_dim + 3u) & ~3u;
    rollout_B       = rollout_B_;
    train_T         = train_T_;
    train_MB        = train_MB_;
    train_N         = train_T * train_MB;
    use_fp16        = use_fp16_;
    has_obs_rms     = false;
    use_symlog      = use_symlog_;
    hl_gauss        = hl_gauss_;
    need_input_grad = need_input_grad_;
    private_arenas  = private_arenas_ && !need_input_grad_;

    const uint32_t H       = hidden_size;
    const uint32_t L       = num_layers;
    const uint32_t T_steps = total_mlp_steps();
    const uint32_t blk_out = blk_out_dim();
    const uint32_t O       = actor_out_dim;
    const uint32_t LS      = std::max(1u, act_spec.log_std_dim());
    const uint32_t C_bins  = critic_bins();
    const size_t act_elem  = use_fp16 ? sizeof(uint16_t) : sizeof(float);
    const MPSDataType act_dt = use_fp16 ? MPSDataTypeFloat16 : MPSDataTypeFloat32;

    // 1. Master FP32 weights (Shared for ckpt/export) + Private GPU grads/opt/weights_f16
    register_param_layout(weights_arena, conv, entity, enc_in_pad, critic_obs_pad, H, L, loop_depth, is_mlp(), blk_out, O, LS, C_bins,
                          W_c1, b_c1, W_c2, b_c2, W_ent, b_ent, W_sa_qkv, b_sa_qkv, W_sa_out, b_sa_out,
                          W_q, b_q, W_kv, b_kv,
                          W_enc, b_enc, layers, W_actor, b_actor, log_std,
                          W_c_fc1, b_c_fc1, W_c_fc2, b_c_fc2, W_critic, b_critic);
    register_param_layout(grads_arena, conv, entity, enc_in_pad, critic_obs_pad, H, L, loop_depth, is_mlp(), blk_out, O, LS, C_bins,
                          dW_c1, db_c1, dW_c2, db_c2, dW_ent, db_ent, dW_sa_qkv, db_sa_qkv, dW_sa_out, db_sa_out,
                          dW_q, db_q, dW_kv, db_kv,
                          dW_enc, db_enc, d_layers, dW_actor, db_actor, d_log_std,
                          dW_c_fc1, db_c_fc1, dW_c_fc2, db_c_fc2, dW_critic, db_critic);

    opt_m_arena.reset();
    opt_v_arena.reset();
    Tensor dummy_m, dummy_v;
    opt_m_arena.reg_bytes(dummy_m, weights_arena.total_bytes);
    opt_v_arena.reg_bytes(dummy_v, weights_arena.total_bytes);

    weights_arena.finalize(ctx.device, "weights_fp32", false);
    grads_arena.finalize(ctx.device,   "grads_fp32",   private_arenas);
    opt_m_arena.finalize(ctx.device,   "opt_m",        private_arenas);
    opt_v_arena.finalize(ctx.device,   "opt_v",        private_arenas);

    weights_f16_arena.reset();
    w_enc_t_f16_off = 0u;
    w_blk_t_f16_off = 0u;
    if (use_fp16) {
        Tensor dummy_f16;
        size_t f16_bytes = weights_arena.total_bytes / 2u;
        if (is_mlp() && num_layers >= 1u && num_layers <= 4u && hidden_size == 64u && !conv.enabled() && !entity.enabled() && enc_in_pad <= 128u) {
            const uint32_t base_h = static_cast<uint32_t>(weights_arena.total_bytes / sizeof(float));
            const uint32_t k8     = (enc_in_pad + 7u) & ~7u;
            w_enc_t_f16_off = base_h;
            w_blk_t_f16_off = base_h + k8 * 64u;
            f16_bytes       = static_cast<size_t>(w_blk_t_f16_off + 4096u) * sizeof(uint16_t);
        }
        weights_f16_arena.reg_bytes(dummy_f16, f16_bytes);
        weights_f16_arena.finalize(ctx.device, "weights_fp16", private_arenas);
    }

    // Online GPU Welford obs_rms arena (Actor + optional Privileged Critic)
    obs_rms_arena.reset();
    obs_rms_arena.reg(rms_count,   {obs_dim});
    obs_rms_arena.reg(rms_mean,    {obs_dim});
    obs_rms_arena.reg(rms_m2,      {obs_dim});
    obs_rms_arena.reg(rms_inv_std, {obs_dim});
    if (has_critic_obs()) {
        obs_rms_arena.reg(c_rms_count,   {critic_obs_dim});
        obs_rms_arena.reg(c_rms_mean,    {critic_obs_dim});
        obs_rms_arena.reg(c_rms_m2,      {critic_obs_dim});
        obs_rms_arena.reg(c_rms_inv_std, {critic_obs_dim});
    }
    obs_rms_arena.finalize(ctx.device, "obs_rms");
    for (uint32_t d = 0; d < obs_dim; ++d) {
        rms_count.host_ptr[d]   = 0.0f;
        rms_mean.host_ptr[d]    = 0.0f;
        rms_m2.host_ptr[d]      = 0.0f;
        rms_inv_std.host_ptr[d] = 1.0f;
    }
    if (has_critic_obs()) {
        for (uint32_t d = 0; d < critic_obs_dim; ++d) {
            c_rms_count.host_ptr[d]   = 0.0f;
            c_rms_mean.host_ptr[d]    = 0.0f;
            c_rms_m2.host_ptr[d]      = 0.0f;
            c_rms_inv_std.host_ptr[d] = 1.0f;
        }
    }

    // 2. Register activation arena
    // In FP16 mode, M4 tensor-core implicit-GEMM Conv2D (conv2d_3x3_*_sgm_f16) runs zero-im2col inside single_enc;
    // MPS im2col is used only for FP32 training or when explicitly requested via MP_MPS_GEMM=1.
    conv_use_mps = (!use_fp16 || std::getenv("MP_MPS_GEMM") != nullptr) && conv.use_mps_gemm(train_N);
    mps_train    = false;
    if (std::getenv("MP_MPS_GEMM") != nullptr) {
        // The forward and input-gradient products have one row per minibatch sample, so a larger minibatch would
        // run them past MPS's fast range: those keep the SIMD-group kernels.
        mps_train = use_fp16 && train_N <= kMpsFastRows;
        if (mps_train)
            std::printf("[metalpuffer] MP_MPS_GEMM: fp16 training products in MPS\n");
        else if (use_fp16)
            std::printf("[metalpuffer] MP_MPS_GEMM: minibatches of %u samples exceed %u, where MPS GEMMs slow down: "
                        "keeping the SIMD-group kernels\n", train_N, kMpsFastRows);
        else
            std::printf("[metalpuffer] MP_MPS_GEMM: ignored, the training is not fp16\n");
    }
    act_arena.reset();
    if (rollout_B > 0) {
        act_arena.reg(r_obs_work, {rollout_B, obs_dim_pad}, act_elem);
        if (has_critic_obs()) {
            act_arena.reg(r_c_obs_work, {rollout_B, critic_obs_pad}, act_elem);
            act_arena.reg(r_c_u1,       {rollout_B, H},              act_elem);
            act_arena.reg(r_c_h1,       {rollout_B, H},              act_elem);
            act_arena.reg(r_c_u2,       {rollout_B, H},              act_elem);
            act_arena.reg(r_c_h2,       {rollout_B, H},              act_elem);
        }
        if (conv.enabled()) {
            act_arena.reg(r_c1_out, {rollout_B, conv.c1_out_elems()}, act_elem);
            act_arena.reg(r_c2_out, {rollout_B, conv.c2_out_elems()}, act_elem);
            act_arena.reg(r_enc_in, {rollout_B, enc_in_pad},          act_elem);
        } else if (entity.enabled()) {
            const uint32_t BK = rollout_B * entity.max_entities;
            act_arena.reg(r_ego_in,   {rollout_B, entity.ego_pad()},       act_elem);
            act_arena.reg(r_ent_in,   {BK,        entity.ent_pad()},       act_elem);
            act_arena.reg(r_ent_mask, {BK},                                sizeof(uint8_t));
            act_arena.reg(r_ent_u,    {BK,        entity.embed_dim},       act_elem);
            act_arena.reg(r_ent_h,    {BK,        entity.embed_dim},       act_elem);
            if (entity.self_attn) {
                act_arena.reg(r_sa_qkv, {BK, 3u * entity.embed_dim}, act_elem);
                act_arena.reg(r_sa_ctx, {BK,      entity.embed_dim}, act_elem);
                act_arena.reg(r_sa_out, {BK,      entity.embed_dim}, act_elem);
                act_arena.reg(r_ent_h1, {BK,      entity.embed_dim}, act_elem);
            }
            act_arena.reg(r_q_raw,    {rollout_B, entity.embed_dim},       act_elem);
            act_arena.reg(r_kv_raw,   {BK,        2u * entity.embed_dim},  act_elem);
            act_arena.reg(r_enc_in,   {rollout_B, enc_in_pad},             act_elem);
        }
        act_arena.reg(r_enc_pre,  {rollout_B, H},       act_elem);
        act_arena.reg(r_buf_a,    {rollout_B, H},       act_elem);
        act_arena.reg(r_buf_b,    {rollout_B, H},       act_elem);
        act_arena.reg(r_blk_proj, {rollout_B, blk_out}, act_elem);
    }
    if (train_N > 0) {
        act_arena.reg(t_obs, {train_N, obs_dim_pad}, act_elem);
        if (has_critic_obs()) {
            act_arena.reg(t_c_obs,  {train_N, critic_obs_pad}, act_elem);
            act_arena.reg(t_c_u1,   {train_N, H},              act_elem);
            act_arena.reg(t_c_h1,   {train_N, H},              act_elem);
            act_arena.reg(t_c_u2,   {train_N, H},              act_elem);
            act_arena.reg(t_c_h2,   {train_N, H},              act_elem);
            act_arena.reg(t_d_c_u2, {train_N, H},              act_elem);
            act_arena.reg(t_d_c_u1, {train_N, H},              act_elem);
            if (need_input_grad) {
                act_arena.reg(t_d_c_obs, {train_N, critic_obs_pad}, act_elem);
            }
        }
        if (conv.enabled()) {
            if (conv_use_mps) {
                uint32_t t_col_elems = std::max(train_N * conv.h1 * conv.w1 * conv.k1_pad(),
                                                train_N * conv.h2 * conv.w2 * conv.k2_pad());
                act_arena.reg(t_conv_col, {t_col_elems}, act_elem);
            }
            act_arena.reg(t_c1_pre, {train_N, conv.c1_out_elems()}, act_elem);
            act_arena.reg(t_c1_out, {train_N, conv.c1_out_elems()}, act_elem);
            act_arena.reg(t_c2_pre, {train_N, conv.c2_out_elems()}, act_elem);
            act_arena.reg(t_c2_out, {train_N, conv.c2_out_elems()}, act_elem);
            act_arena.reg(t_enc_in, {train_N, enc_in_pad},          act_elem);
        } else if (entity.enabled()) {
            const uint32_t NK = train_N * entity.max_entities;
            act_arena.reg(t_ego_in,   {train_N, entity.ego_pad()},       act_elem);
            act_arena.reg(t_ent_in,   {NK,      entity.ent_pad()},       act_elem);
            act_arena.reg(t_ent_mask, {NK},                              sizeof(uint8_t));
            act_arena.reg(t_ent_u,    {NK,      entity.embed_dim},       act_elem);
            act_arena.reg(t_ent_h,    {NK,      entity.embed_dim},       act_elem);
            if (entity.self_attn) {
                act_arena.reg(t_sa_qkv,   {NK, 3u * entity.embed_dim}, act_elem);
                act_arena.reg(t_sa_ctx,   {NK,      entity.embed_dim}, act_elem);
                act_arena.reg(t_sa_out,   {NK,      entity.embed_dim}, act_elem);
                act_arena.reg(t_ent_h1,   {NK,      entity.embed_dim}, act_elem);
                act_arena.reg(t_d_sa_ctx, {NK,      entity.embed_dim}, act_elem);
                act_arena.reg(t_d_sa_qkv, {NK, 3u * entity.embed_dim}, act_elem);
            }
            act_arena.reg(t_q_raw,    {train_N, entity.embed_dim},       act_elem);
            act_arena.reg(t_kv_raw,   {NK,      2u * entity.embed_dim},  act_elem);
            act_arena.reg(t_d_q,      {train_N, entity.embed_dim},       act_elem);
            act_arena.reg(t_d_kv,     {NK,      2u * entity.embed_dim},  act_elem);
            act_arena.reg(t_d_ent_h,  {NK,      entity.embed_dim},       act_elem);
            act_arena.reg(t_d_ent_u,  {NK,      entity.embed_dim},       act_elem);
            if (need_input_grad) {
                act_arena.reg(t_d_ego_q,  {train_N, entity.ego_pad()},   act_elem);
                act_arena.reg(t_d_ent_in, {NK,      entity.ent_pad()},   act_elem);
            }
            act_arena.reg(t_enc_in,   {train_N, enc_in_pad},             act_elem);
        }
        act_arena.reg(t_h0_all, {std::max(1u, L), train_MB, H}, act_elem);
        act_arena.reg(t_enc_u,  {train_N, H},                   act_elem);
        const size_t tile_pad_h = ((train_N & 63u) != 0u) ? (64u * static_cast<size_t>(H) * act_elem) : 0u;
        const size_t tile_pad_p = ((train_N & 63u) != 0u) ? (64u * static_cast<size_t>(blk_out) * act_elem) : 0u;
        for (uint32_t s = 0; s <= T_steps; ++s) {
            act_arena.reg(t_layer_in[s], {train_N, H}, act_elem, tile_pad_h);
        }
        for (uint32_t s = 0; s < T_steps; ++s) {
            act_arena.reg(t_blk_proj[s], {train_N, blk_out}, act_elem, tile_pad_p);
        }
        if (!is_mlp()) {
            for (uint32_t l = 0; l < L; ++l) act_arena.reg(t_mg_out[l], {train_N, H}, act_elem, tile_pad_h);
        }
        act_arena.reg(t_logits,      {train_N, O},  sizeof(float));
        act_arena.reg(t_values,      {train_N, 1u}, sizeof(float));

        act_arena.reg(t_d_logits,    {train_N, use_fp16 ? actor_out_pad : O}, act_elem);
        act_arena.reg(t_d_values,    {train_N, use_fp16 ? 2u : 1u},           act_elem);
        act_arena.reg(t_d_cur,       {train_N, H},                            act_elem, tile_pad_h);
        act_arena.reg(t_d_prev,      {train_N, H},                            act_elem, tile_pad_h);
        act_arena.reg(t_d_blk_proj,  {train_N, blk_out},                      act_elem);
        act_arena.reg(t_db_seq,      {train_MB, blk_out},                     sizeof(float));
        uint32_t db_cols = std::max({blk_out, actor_out_pad, conv.c1, conv.c2, entity.enabled() ? (3u * entity.embed_dim) : 0u});
        act_arena.reg(t_db_partials, {32u, db_cols},                          sizeof(float));
        if (use_fp16) {
            act_arena.reg(t_dw_partials,    {2097152u},                                         sizeof(float));
            act_arena.reg(t_db_sk_partials, {128u * std::max(1u, L), std::max(64u, db_cols)},   sizeof(float));
        }
        act_arena.reg(t_d_h0_all,    {std::max(1u, L), train_MB, H},          sizeof(float));
        act_arena.reg(t_d_enc_u,     {train_N, H},                            act_elem);
        if (conv.enabled()) {
            act_arena.reg(t_d_enc_in, {train_N, enc_in_pad},          act_elem);
            act_arena.reg(t_d_c2,     {train_N, conv.c2_out_elems()}, act_elem);
            act_arena.reg(t_d_c1,     {train_N, conv.c1_out_elems()}, act_elem);
            if (!conv_use_mps) {
                uint32_t max_w_elems = std::max(conv.c1 * conv.c_in * 9u, conv.c2 * conv.c1 * 9u);
                uint32_t max_b_elems = std::max(conv.c1, conv.c2);
                act_arena.reg(t_conv_dw_part, {64u, max_w_elems}, sizeof(float));
                act_arena.reg(t_conv_db_part, {64u, max_b_elems}, sizeof(float));
            }
        } else if (entity.enabled()) {
            act_arena.reg(t_d_enc_in, {train_N, enc_in_pad}, act_elem);
        }
        if (need_input_grad) {
            act_arena.reg(t_d_obs, {train_N, obs_dim_pad}, act_elem);
        }
    }
    if (rollout_B > 0 || train_N > 0) {
        act_arena.finalize(ctx.device, "activations", private_arenas);
    }

    if (train_N > 0) {
        size_t layer_stride_elems = static_cast<size_t>(train_MB) * H;
        for (uint32_t l = 0; l < L; ++l) {
            t_h0[l] = t_h0_all;
            t_h0[l].ndim = 2;
            t_h0[l].shape[0] = train_MB;
            t_h0[l].shape[1] = H;
            t_h0[l].numel = layer_stride_elems;
            t_h0[l].offset_bytes = t_h0_all.offset_bytes + l * layer_stride_elems * act_elem;
            if (!act_arena.is_private) {
                t_h0[l].raw_ptr = reinterpret_cast<uint8_t*>(t_h0_all.raw_ptr) + l * layer_stride_elems * act_elem;
                t_h0[l].host_ptr = reinterpret_cast<float*>(t_h0[l].raw_ptr);
            }
        }
    }

    // 3. Cache PSOs
    pso_cast_f32_to_f16       = ctx.pso("cast_f32_to_f16");
    pso_cast_f32_to_f16_trans = ctx.pso("cast_f32_to_f16_trans");
    pso_cast_obs           = ctx.pso("cast_obs_f32_to_f16_pad");
    pso_norm_obs_f16       = ctx.pso("norm_obs_f16_to_f16");
    pso_norm_obs_f32       = ctx.pso("norm_obs_f32_to_f32");
    pso_obs_rms_f16        = ctx.pso("obs_rms_update_f16");
    pso_obs_rms_f32        = ctx.pso("obs_rms_update_f32");
    pso_conv_fwd           = ctx.pso(use_fp16 ? "conv2d_3x3_silu_fwd_f16"       : "conv2d_3x3_silu_fwd");
    pso_conv_fwd_tiled     = ctx.pso(use_fp16 ? "conv2d_3x3_silu_fwd_tiled_f16" : "conv2d_3x3_silu_fwd_tiled");
    pso_conv_fwd_sgm       = ctx.pso("conv2d_3x3_silu_sgm_f16");
    pso_silu_bwd_inplace   = ctx.pso(use_fp16 ? "silu_bwd_inplace_f16"          : "silu_bwd_inplace");
    pso_conv_bwd_dx        = ctx.pso(use_fp16 ? "conv2d_3x3_bwd_dx_f16"         : "conv2d_3x3_bwd_dx");
    pso_conv_bwd_dx_tiled  = ctx.pso(use_fp16 ? "conv2d_3x3_bwd_dx_tiled_f16"   : "conv2d_3x3_bwd_dx_tiled");
    pso_conv_bwd_dx_sgm    = ctx.pso("conv2d_3x3_bwd_dx_sgm_f16");
    pso_conv_bwd_dw        = ctx.pso(use_fp16 ? "conv2d_3x3_bwd_dw_f16"         : "conv2d_3x3_bwd_dw");
    pso_conv_bwd_dw_part   = ctx.pso(use_fp16 ? "conv2d_3x3_bwd_dw_part_f16"    : "conv2d_3x3_bwd_dw_part");
    pso_conv_bwd_dw_sgm    = ctx.pso("conv2d_3x3_bwd_dw_db_sgm_f16");
    pso_conv_reduce_part   = ctx.pso("conv2d_reduce_partials");
    pso_conv_bwd_db        = ctx.pso(use_fp16 ? "conv2d_3x3_bwd_db_f16"         : "conv2d_3x3_bwd_db");
    pso_pack_conv_flat     = ctx.pso(use_fp16 ? "pack_conv_flat_f16"            : "pack_conv_flat");
    pso_unpack_conv_bwd    = ctx.pso(use_fp16 ? "unpack_conv_flat_bwd_f16"      : "unpack_conv_flat_bwd");
    pso_im2col_nchw        = ctx.pso(use_fp16 ? "im2col_nchw_to_rows_f16"       : "im2col_nchw_to_rows");
    pso_im2col_nhwc        = ctx.pso(use_fp16 ? "im2col_nhwc_to_rows_f16"       : "im2col_nhwc_to_rows");
    pso_col2im_nhwc        = ctx.pso(use_fp16 ? "col2im_nhwc_bwd_f16"           : "col2im_nhwc_bwd");
    pso_col2im_nchw        = ctx.pso(use_fp16 ? "col2im_nchw_bwd_f16"           : "col2im_nchw_bwd");
    pso_pack_conv_nhwc     = ctx.pso(use_fp16 ? "pack_conv_nhwc_flat_f16"       : "pack_conv_nhwc_flat");
    pso_unpack_conv_nhwc   = ctx.pso(use_fp16 ? "unpack_conv_nhwc_bwd_f16"      : "unpack_conv_nhwc_bwd");
    pso_bias_silu_fwd      = ctx.pso(use_fp16 ? "bias_silu_fwd_f16"           : "bias_silu_fwd");
    pso_bias_silu_bwd      = ctx.pso(use_fp16 ? "bias_silu_bwd_f16"           : "bias_silu_bwd");
    pso_loop_res_fwd       = ctx.pso(use_fp16 ? "loop_res_silu_fwd_f16"       : "loop_res_silu_fwd");
    pso_loop_res_bwd       = ctx.pso(use_fp16 ? "loop_res_silu_bwd_f16"       : "loop_res_silu_bwd");
    const bool fixed_loops = fixed_loops_wanted();
    pso_sgm_bias_silu      = ctx.pso(fixed_loops ? "sgm_64x64_bias_silu_fixed_f16" : "sgm_64x64_bias_silu_f16");
    pso_sgm_linear         = ctx.pso(fixed_loops ? "sgm_64x64_linear_fixed_f16"    : "sgm_64x64_linear_f16");
    pso_sgm_lin_res_mask   = ctx.pso("sgm_64x64_linear_res_mask_f16");
    pso_sgm_linear_f32     = ctx.pso("sgm_64x64_linear_f32out_f16");
    pso_sgm_dx             = ctx.pso(fixed_loops ? "sgm_64x64_dx_fixed_f16"        : "sgm_64x64_dx_f16");
    pso_sgm_dw_db          = ctx.pso("sgm_splitk_dw_db_f16");
    pso_sgm_dw_db64        = ctx.pso(fixed_loops ? "sgm_64x64_dw_db_fixed_f16"     : "sgm_64x64_dw_db_f16");
    pso_sgm_dw_red         = ctx.pso("sgm_splitk_dw_reduce");
    pso_heads_train_fwd    = ctx.pso("heads_train_fwd_f16");
    pso_heads_train_dx     = ctx.pso("heads_train_dx_f16");
    pso_ent_unpack         = ctx.pso(use_fp16 ? "entity_unpack_obs_f16"       : "entity_unpack_obs");
    const uint32_t sa_dh   = entity.enabled() ? entity.head_dim() : 0u;
    // Matrix attention rounds differently from the row kernels. MP_SA_ROWS=0 opts in.
    const char* rows = std::getenv("MP_SA_ROWS");
    const bool sa_mma = use_fp16 && (sa_dh == 8u || sa_dh == 16u || sa_dh == 32u) &&
                        rows && std::strcmp(rows, "0") == 0;
    pso_ent_sa_fwd         = ctx.pso(sa_mma ? "entity_self_attn_fwd_f16_mma" : use_fp16 ? "entity_self_attn_fwd_f16"
                                                                                       : "entity_self_attn_fwd");
    pso_ent_sa_res         = ctx.pso(use_fp16 ? "entity_sa_res_add_f16"       : "entity_sa_res_add");
    pso_ent_sa_bwd         = ctx.pso(sa_mma ? "entity_self_attn_bwd_f16_mma" : use_fp16 ? "entity_self_attn_bwd_f16"
                                                                                       : "entity_self_attn_bwd");
    pso_ent_mha_fwd        = ctx.pso(use_fp16 ? "entity_mha_fwd_f16"          : "entity_mha_fwd");
    pso_ent_mha_bwd        = ctx.pso(use_fp16 ? "entity_mha_bwd_f16"          : "entity_mha_bwd");
    pso_ent_repack_dobs    = ctx.pso(use_fp16 ? "entity_repack_dobs_f16"      : "entity_repack_dobs");
    // A packed sample uses the first eight mask bytes and one bit per slot.
    if (use_fp16 && entity.enabled() && !entity.self_attn && !need_input_grad &&
        entity.max_entities >= 8u && entity.max_entities <= 32u &&
        ent_live_wanted()) {
        pso_ent_live_bits    = ctx.pso("entity_live_bits_f16");
        pso_ent_live_scan    = ctx.pso("entity_live_scan");
        pso_ent_live_unpack  = ctx.pso("entity_live_unpack_f16");
        pso_ent_mha_fwd_live = ctx.pso("entity_mha_fwd_live_f16");
        pso_ent_mha_bwd_live = ctx.pso("entity_mha_bwd_live_f16");
        ent_live_args        = [ctx.device newBufferWithLength:2u * LIVE_SITES * sizeof(LiveArgs) options:MTLResourceStorageModeShared];
        if (!ent_live_args) {
            std::fprintf(stderr, "[metalpuffer] FATAL: cannot allocate packed entity dispatch parameters\n");
            std::exit(1);
        }
        const uint32_t Dm = entity.embed_dim;
        const auto fill = [&](uint32_t site, const auto& sp, uint32_t cols, uint32_t row_word) {
            LiveArgs& a = static_cast<LiveArgs*>(ent_live_args.contents)[site];
            a = LiveArgs{};
            static_assert(sizeof(sp) <= sizeof(a.params));
            std::memcpy(a.params, &sp, sizeof(sp));
            a.groups[0] = (cols + 63u) / 64u;
            a.groups[2] = 1u;
            a.row_word  = row_word;
        };
        fill(LIVE_ENT,   SgmGemmParams{0u, Dm, entity.ent_pad(), 1u}, Dm, 0u);
        fill(LIVE_KV,    SgmLinearParams{0u, 2u * Dm, Dm, 0u}, 2u * Dm, 0u);
        fill(LIVE_KV_DX, SgmDxParams{0u, Dm, 2u * Dm, 2u * Dm, 3u, 0u}, Dm, 0u);
        // The weight gradients depend on how the host splits the rows, so dispatch_sgm_dw_db fills these in when it encodes.
        fill(LIVE_KV_DW,  SgmDwParams{}, 0u, 2u);
        fill(LIVE_ENT_DW, SgmDwParams{}, 0u, 2u);
        fill(LIVE_ROLLOUT + LIVE_ENT, SgmGemmParams{0u, Dm, entity.ent_pad(), 0u}, Dm, 0u);
        fill(LIVE_ROLLOUT + LIVE_KV,  SgmLinearParams{0u, 2u * Dm, Dm, 0u}, 2u * Dm, 0u);
    }
    pso_bias_add           = ctx.pso("bias_add_inplace");
    pso_reduce_bias_p1     = ctx.pso(use_fp16 ? "reduce_bias_p1_f16"          : "reduce_bias_p1");
    pso_reduce_bias_p1_f32 = ctx.pso("reduce_bias_p1");
    pso_reduce_bias_p2     = ctx.pso("reduce_bias_p2");
    pso_blk_step_fwd       = ctx.pso(use_fp16 ? "mingru_highway_step_fwd_f16" : "mingru_highway_step_fwd");
    pso_blk_scan_fwd       = ctx.pso(use_fp16 ? "mingru_highway_scan_fwd_f16" : "mingru_highway_scan_fwd");
    pso_blk_scan_bwd       = ctx.pso(use_fp16 ? "mingru_highway_scan_bwd_f16" : "mingru_highway_scan_bwd");
    pso_heads_sample       = ctx.pso(use_fp16 ? "heads_sample_rollout_f16"    : "heads_sample_rollout_f32");
    pso_critic_boot        = ctx.pso(use_fp16 ? "critic_boot_rollout_f16"     : "critic_boot_rollout_f32");
    pso_mlp_fused_h64      = ctx.pso("sgm_mlp_fused_rollout_h64_f16");
    pso_mlp_dual_h64       = ctx.pso("sgm_mlp_dual_rollout_h64_f16");
    pso_mlp_fused_h128     = ctx.pso("sgm_mlp_fused_rollout_h128_f16");
    pso_mingru_fused_h32    = ctx.pso("mingru_fused_rollout_h32_f16");
    pso_mingru_fused_sample = ctx.pso("mingru_fused_rollout_sample_h32_f16");
    pso_mingru_fused_fwd    = ctx.pso("mingru_fused_train_fwd_h32_f16");
    pso_mingru_fused_bwd    = ctx.pso("mingru_fused_train_bwd_h32_f16");
    pso_mingru_fast_fwd          = ctx.pso("mingru_fast_train_fwd_h32_f16");
    pso_mingru_flash_fwd_heads   = ctx.pso("mingru_flash_fwd_heads_h32_f16");
    pso_mingru_fast_bwd_all      = ctx.pso("mingru_flash_bwd_all_h32_f16");
    pso_mingru_fast_bwd_all_512  = ctx.pso("mingru_flash_bwd_all_512_h32_f16");
    pso_mingru_bwd_red_all       = ctx.pso("mingru_bwd_reduce_all");
    pso_mingru_heads_loss_bwd    = ctx.pso("mingru_heads_ppo_loss_bwd_h32_f16");
    pso_mingru_heads_finalize    = ctx.pso("mingru_heads_ppo_finalize");
    pso_mingru_heads_loss_bwd_hl = ctx.pso("mingru_heads_ppo_loss_bwd_hl_h32_f16");
    pso_mingru_heads_finalize_hl = ctx.pso("mingru_heads_ppo_finalize_hl");
    pso_sgm_dw_db_32x128         = ctx.pso("sgm_32x128_dw_db_f16");
    pso_sgm_dw_db_32x128_gather  = ctx.pso("sgm_32x128_dw_db_gather_f16");

    // 4. Orthogonal weight init + FP16 shadow sync
    init_weights_orthogonal(seed);
    if (use_fp16) {
        sync_weights_to_fp16(ctx);
    }

    // 5. Pre-allocate MPSMatrix views & ops
    if (rollout_B > 0 || train_N > 0) {
        id<MTLBuffer> w_buf = active_weights_buf();
        if (conv_use_mps) {
            m_W_c1  = make_mps_matrix(w_buf, active_weight_offset(W_c1), conv.c1, conv.k1_pad(), act_dt);
            m_W_c2  = make_mps_matrix(w_buf, active_weight_offset(W_c2), conv.c2, conv.k2_pad(), act_dt);
            m_dW_c1 = make_mps_matrix(dW_c1, conv.c1, conv.k1_pad(), 0, MPSDataTypeFloat32);
            m_dW_c2 = make_mps_matrix(dW_c2, conv.c2, conv.k2_pad(), 0, MPSDataTypeFloat32);
        }
        if (entity.enabled()) {
            const uint32_t Dm = entity.embed_dim;
            m_W_ent  = make_mps_matrix(w_buf, active_weight_offset(W_ent), Dm,      entity.ent_pad(), act_dt);
            if (entity.self_attn) {
                m_W_sa_qkv  = make_mps_matrix(w_buf, active_weight_offset(W_sa_qkv), 3u * Dm, Dm, act_dt);
                m_W_sa_out  = make_mps_matrix(w_buf, active_weight_offset(W_sa_out), Dm,      Dm, act_dt);
                m_dW_sa_qkv = make_mps_matrix(dW_sa_qkv, 3u * Dm, Dm, 0, MPSDataTypeFloat32);
                m_dW_sa_out = make_mps_matrix(dW_sa_out, Dm,      Dm, 0, MPSDataTypeFloat32);
            }
            m_W_q    = make_mps_matrix(w_buf, active_weight_offset(W_q),   Dm,      entity.ego_pad(), act_dt);
            m_W_kv   = make_mps_matrix(w_buf, active_weight_offset(W_kv),  2u * Dm, Dm,               act_dt);
            m_dW_ent = make_mps_matrix(dW_ent, Dm,      entity.ent_pad(), 0, MPSDataTypeFloat32);
            m_dW_q   = make_mps_matrix(dW_q,   Dm,      entity.ego_pad(), 0, MPSDataTypeFloat32);
            m_dW_kv  = make_mps_matrix(dW_kv,  2u * Dm, Dm,               0, MPSDataTypeFloat32);
        }
        m_W_enc    = make_mps_matrix(w_buf, active_weight_offset(W_enc),    H,  enc_in_pad, act_dt);
        m_W_actor  = make_mps_matrix(w_buf, active_weight_offset(W_actor),  O,  H,          act_dt);
        m_W_critic = make_mps_matrix(w_buf, active_weight_offset(W_critic), 1u, H,          act_dt);
        if (has_critic_obs()) {
            m_W_c_fc1  = make_mps_matrix(w_buf, active_weight_offset(W_c_fc1), H, critic_obs_pad, act_dt);
            m_W_c_fc2  = make_mps_matrix(w_buf, active_weight_offset(W_c_fc2), H, H,              act_dt);
            m_dW_c_fc1 = make_mps_matrix(dW_c_fc1, H, critic_obs_pad, 0, MPSDataTypeFloat32);
            m_dW_c_fc2 = make_mps_matrix(dW_c_fc2, H, H,              0, MPSDataTypeFloat32);
        }

        m_dW_enc    = make_mps_matrix(dW_enc,    H,  enc_in_pad, 0, MPSDataTypeFloat32);
        m_dW_actor  = make_mps_matrix(dW_actor,  O,  H,          0, MPSDataTypeFloat32);
        m_dW_critic = make_mps_matrix(dW_critic, 1u, H,          0, MPSDataTypeFloat32);

        for (uint32_t l = 0; l < L; ++l) {
            m_W_blk[l]  = make_mps_matrix(w_buf, active_weight_offset(layers[l].W_blk), blk_out, H, act_dt);
            m_dW_blk[l] = make_mps_matrix(d_layers[l].W_blk, blk_out, H, 0, MPSDataTypeFloat32);
        }
    }

    if (rollout_B > 0) {
        gemm_r_enc = make_mps_gemm(ctx.device, false, true, rollout_B, H,       enc_in_pad, 1.0, 0.0);
        gemm_r_blk = make_mps_gemm(ctx.device, false, true, rollout_B, blk_out, H,          1.0, 0.0);

        m_r_obs_work = make_mps_matrix(r_obs_work, rollout_B, obs_dim_pad, 0, act_dt);
        if (has_critic_obs()) {
            gemm_r_c_fc1   = make_mps_gemm(ctx.device, false, true, rollout_B, H, critic_obs_pad, 1.0, 0.0);
            gemm_r_c_fc2   = make_mps_gemm(ctx.device, false, true, rollout_B, H, H,              1.0, 0.0);
            m_r_c_obs_work = make_mps_matrix(r_c_obs_work, rollout_B, critic_obs_pad, 0, act_dt);
            m_r_c_u1       = make_mps_matrix(r_c_u1,       rollout_B, H,              0, act_dt);
            m_r_c_h1       = make_mps_matrix(r_c_h1,       rollout_B, H,              0, act_dt);
            m_r_c_u2       = make_mps_matrix(r_c_u2,       rollout_B, H,              0, act_dt);
            m_r_c_h2       = make_mps_matrix(r_c_h2,       rollout_B, H,              0, act_dt);
        }
        if (conv.enabled()) {
            m_r_enc_in = make_mps_matrix(r_enc_in, rollout_B, enc_in_pad, 0, act_dt);
        } else if (entity.enabled()) {
            const uint32_t BK = rollout_B * entity.max_entities;
            const uint32_t Dm = entity.embed_dim;
            gemm_r_ent = make_mps_gemm(ctx.device, false, true, BK,        Dm,      entity.ent_pad(), 1.0, 0.0);
            if (entity.self_attn) {
                gemm_r_sa_qkv = make_mps_gemm(ctx.device, false, true, BK, 3u * Dm, Dm, 1.0, 0.0);
                gemm_r_sa_out = make_mps_gemm(ctx.device, false, true, BK, Dm,      Dm, 1.0, 0.0);
                m_r_sa_qkv = make_mps_matrix(r_sa_qkv, BK, 3u * Dm, 0, act_dt);
                m_r_sa_ctx = make_mps_matrix(r_sa_ctx, BK, Dm,      0, act_dt);
                m_r_sa_out = make_mps_matrix(r_sa_out, BK, Dm,      0, act_dt);
                m_r_ent_h1 = make_mps_matrix(r_ent_h1, BK, Dm,      0, act_dt);
            }
            gemm_r_q   = make_mps_gemm(ctx.device, false, true, rollout_B, Dm,      entity.ego_pad(), 1.0, 0.0);
            gemm_r_kv  = make_mps_gemm(ctx.device, false, true, BK,        2u * Dm, Dm,               1.0, 0.0);
            m_r_ego_in = make_mps_matrix(r_ego_in, rollout_B, entity.ego_pad(), 0, act_dt);
            m_r_ent_in = make_mps_matrix(r_ent_in, BK,        entity.ent_pad(), 0, act_dt);
            m_r_ent_u  = make_mps_matrix(r_ent_u,  BK,        Dm,               0, act_dt);
            m_r_ent_h  = make_mps_matrix(r_ent_h,  BK,        Dm,               0, act_dt);
            m_r_q_raw  = make_mps_matrix(r_q_raw,  rollout_B, Dm,               0, act_dt);
            m_r_kv_raw = make_mps_matrix(r_kv_raw, BK,        2u * Dm,          0, act_dt);
            m_r_enc_in = make_mps_matrix(r_enc_in, rollout_B, enc_in_pad,       0, act_dt);
        }
        m_r_enc_pre  = make_mps_matrix(r_enc_pre,  rollout_B, H,       0, act_dt);
        m_r_buf_a    = make_mps_matrix(r_buf_a,    rollout_B, H,       0, act_dt);
        m_r_buf_b    = make_mps_matrix(r_buf_b,    rollout_B, H,       0, act_dt);
        m_r_blk_proj = make_mps_matrix(r_blk_proj, rollout_B, blk_out, 0, act_dt);
    }

    if (train_N > 0) {
        const double dW_alpha = use_fp16 ? (1.0 / static_cast<double>(train_N)) : 1.0;

        gemm_t_enc_fwd    = make_mps_gemm(ctx.device, false, true, train_N, H,       enc_in_pad, 1.0, 0.0);
        gemm_t_blk_fwd    = make_mps_gemm(ctx.device, false, true, train_N, blk_out, H,          1.0, 0.0);
        gemm_t_actor_fwd  = make_mps_gemm(ctx.device, false, true, train_N, O,       H,          1.0, 0.0);
        gemm_t_critic_fwd = make_mps_gemm(ctx.device, false, true, train_N, 1u,      H,          1.0, 0.0);

        gemm_t_actor_dW      = make_mps_gemm(ctx.device, true,  false, O,       H,          train_N, dW_alpha, 0.0);
        gemm_t_actor_dX      = make_mps_gemm(ctx.device, false, false, train_N, H,          O,       1.0,      0.0);
        gemm_t_critic_dW     = make_mps_gemm(ctx.device, true,  false, 1u,      H,          train_N, dW_alpha, 0.0);
        gemm_t_critic_dX_acc = make_mps_gemm(ctx.device, false, false, train_N, H,          1u,      1.0,      1.0);
        gemm_t_blk_dW        = make_mps_gemm(ctx.device, true,  false, blk_out, H,          train_N, dW_alpha, 0.0);
        gemm_t_blk_dW_acc    = make_mps_gemm(ctx.device, true,  false, blk_out, H,          train_N, dW_alpha, 1.0);
        gemm_t_blk_dX_acc    = make_mps_gemm(ctx.device, false, false, train_N, H,          blk_out, 1.0,      (is_mlp() && !is_looped_mlp()) ? 0.0 : 1.0);
        gemm_t_enc_dW        = make_mps_gemm(ctx.device, true,  false, H,       enc_in_pad, train_N, dW_alpha, 0.0);
        if (conv.enabled() || entity.enabled() || need_input_grad) {
            gemm_t_enc_dX    = make_mps_gemm(ctx.device, false, false, train_N, enc_in_pad, H,      1.0,      0.0);
        }

        if (entity.enabled()) {
            const uint32_t NK = train_N * entity.max_entities;
            const uint32_t Dm = entity.embed_dim;
            gemm_t_ent_fwd    = make_mps_gemm(ctx.device, false, true,  NK,      Dm,               entity.ent_pad(), 1.0,      0.0);
            if (entity.self_attn) {
                gemm_t_sa_qkv_fwd    = make_mps_gemm(ctx.device, false, true,  NK,      3u * Dm, Dm,      1.0,      0.0);
                gemm_t_sa_out_fwd    = make_mps_gemm(ctx.device, false, true,  NK,      Dm,      Dm,      1.0,      0.0);
                gemm_t_sa_out_dW     = make_mps_gemm(ctx.device, true,  false, Dm,      Dm,      NK,      dW_alpha, 0.0);
                gemm_t_sa_out_dX     = make_mps_gemm(ctx.device, false, false, NK,      Dm,      Dm,      1.0,      0.0);
                gemm_t_sa_qkv_dW     = make_mps_gemm(ctx.device, true,  false, 3u * Dm, Dm,      NK,      dW_alpha, 0.0);
                gemm_t_sa_qkv_dX_acc = make_mps_gemm(ctx.device, false, false, NK,      Dm,      3u * Dm, 1.0,      1.0);
                m_t_sa_qkv   = make_mps_matrix(t_sa_qkv,   NK, 3u * Dm, 0, act_dt);
                m_t_sa_ctx   = make_mps_matrix(t_sa_ctx,   NK, Dm,      0, act_dt);
                m_t_sa_out   = make_mps_matrix(t_sa_out,   NK, Dm,      0, act_dt);
                m_t_ent_h1   = make_mps_matrix(t_ent_h1,   NK, Dm,      0, act_dt);
                m_t_d_sa_ctx = make_mps_matrix(t_d_sa_ctx, NK, Dm,      0, act_dt);
                m_t_d_sa_qkv = make_mps_matrix(t_d_sa_qkv, NK, 3u * Dm, 0, act_dt);
            }
            gemm_t_q_fwd      = make_mps_gemm(ctx.device, false, true,  train_N, Dm,               entity.ego_pad(), 1.0,      0.0);
            gemm_t_kv_fwd     = make_mps_gemm(ctx.device, false, true,  NK,      2u * Dm,          Dm,               1.0,      0.0);
            gemm_t_q_dW       = make_mps_gemm(ctx.device, true,  false, Dm,      entity.ego_pad(), train_N,          dW_alpha, 0.0);
            gemm_t_kv_dW      = make_mps_gemm(ctx.device, true,  false, 2u * Dm, Dm,               NK,               dW_alpha, 0.0);
            gemm_t_kv_dX_acc  = make_mps_gemm(ctx.device, false, false, NK,      Dm,               2u * Dm,          1.0,      1.0);
            gemm_t_ent_dW     = make_mps_gemm(ctx.device, true,  false, Dm,      entity.ent_pad(), NK,               dW_alpha, 0.0);
            if (need_input_grad) {
                gemm_t_q_dX   = make_mps_gemm(ctx.device, false, false, train_N, entity.ego_pad(), Dm,               1.0,      0.0);
                gemm_t_ent_dX = make_mps_gemm(ctx.device, false, false, NK,      entity.ent_pad(), Dm,               1.0,      0.0);
            }
            m_t_ego_in   = make_mps_matrix(t_ego_in,   train_N, entity.ego_pad(), 0, act_dt);
            m_t_ent_in   = make_mps_matrix(t_ent_in,   NK,      entity.ent_pad(), 0, act_dt);
            m_t_ent_u    = make_mps_matrix(t_ent_u,    NK,      Dm,               0, act_dt);
            m_t_ent_h    = make_mps_matrix(t_ent_h,    NK,      Dm,               0, act_dt);
            m_t_q_raw    = make_mps_matrix(t_q_raw,    train_N, Dm,               0, act_dt);
            m_t_kv_raw   = make_mps_matrix(t_kv_raw,   NK,      2u * Dm,          0, act_dt);
            m_t_d_q      = make_mps_matrix(t_d_q,      train_N, Dm,               0, act_dt);
            m_t_d_kv     = make_mps_matrix(t_d_kv,     NK,      2u * Dm,          0, act_dt);
            m_t_d_ent_h  = make_mps_matrix(t_d_ent_h,  NK,      Dm,               0, act_dt);
            m_t_d_ent_u  = make_mps_matrix(t_d_ent_u,  NK,      Dm,               0, act_dt);
            if (need_input_grad) {
                m_t_d_ego_q  = make_mps_matrix(t_d_ego_q,  train_N, entity.ego_pad(), 0, act_dt);
                m_t_d_ent_in = make_mps_matrix(t_d_ent_in, NK,      entity.ent_pad(), 0, act_dt);
            }
        }

        if (conv_use_mps) {
            uint32_t tM1 = train_N * conv.h1 * conv.w1;
            uint32_t tM2 = train_N * conv.h2 * conv.w2;
            gemm_t_c1_fwd = make_mps_gemm(ctx.device, false, true,  tM1,     conv.c1,       conv.k1_pad(), 1.0,      0.0);
            gemm_t_c2_fwd = make_mps_gemm(ctx.device, false, true,  tM2,     conv.c2,       conv.k2_pad(), 1.0,      0.0);
            gemm_t_c2_dW  = make_mps_gemm(ctx.device, true,  false, conv.c2, conv.k2_pad(), tM2,           dW_alpha, 0.0);
            gemm_t_c2_dX  = make_mps_gemm(ctx.device, false, false, tM2,     conv.k2_pad(), conv.c2,       1.0,      0.0);
            gemm_t_c1_dW  = make_mps_gemm(ctx.device, true,  false, conv.c1, conv.k1_pad(), tM1,           dW_alpha, 0.0);
            if (need_input_grad) {
                gemm_t_c1_dX = make_mps_gemm(ctx.device, false, false, tM1, conv.k1_pad(), conv.c1, 1.0, 0.0);
            }
            m_t_col1   = make_mps_matrix(t_conv_col, tM1, conv.k1_pad(), 0, act_dt);
            m_t_col2   = make_mps_matrix(t_conv_col, tM2, conv.k2_pad(), 0, act_dt);
            m_t_c1_pre = make_mps_matrix(t_c1_pre,   tM1, conv.c1,       0, act_dt);
            m_t_c2_pre = make_mps_matrix(t_c2_pre,   tM2, conv.c2,       0, act_dt);
            m_t_d_c1   = make_mps_matrix(t_d_c1,     tM1, conv.c1,       0, act_dt);
            m_t_d_c2   = make_mps_matrix(t_d_c2,     tM2, conv.c2,       0, act_dt);
        }
        if (has_critic_obs()) {
            gemm_t_c_fc1_fwd      = make_mps_gemm(ctx.device, false, true,  train_N, H,              critic_obs_pad, 1.0,      0.0);
            gemm_t_c_fc2_fwd      = make_mps_gemm(ctx.device, false, true,  train_N, H,              H,              1.0,      0.0);
            gemm_t_critic_dX_ctde = make_mps_gemm(ctx.device, false, false, train_N, H,              1u,             1.0,      0.0);
            gemm_t_c_fc2_dW       = make_mps_gemm(ctx.device, true,  false, H,       H,              train_N,        dW_alpha, 0.0);
            gemm_t_c_fc2_dX       = make_mps_gemm(ctx.device, false, false, train_N, H,              H,              1.0,      0.0);
            gemm_t_c_fc1_dW       = make_mps_gemm(ctx.device, true,  false, H,       critic_obs_pad, train_N,        dW_alpha, 0.0);
            if (need_input_grad) {
                gemm_t_c_fc1_dX   = make_mps_gemm(ctx.device, false, false, train_N, critic_obs_pad, H,              1.0,      0.0);
            }
            m_t_c_obs  = make_mps_matrix(t_c_obs,  train_N, critic_obs_pad, 0, act_dt);
            m_t_c_u1   = make_mps_matrix(t_c_u1,   train_N, H,              0, act_dt);
            m_t_c_h1   = make_mps_matrix(t_c_h1,   train_N, H,              0, act_dt);
            m_t_c_u2   = make_mps_matrix(t_c_u2,   train_N, H,              0, act_dt);
            m_t_c_h2   = make_mps_matrix(t_c_h2,   train_N, H,              0, act_dt);
            m_t_d_c_u2 = make_mps_matrix(t_d_c_u2, train_N, H,              0, act_dt);
            m_t_d_c_u1 = make_mps_matrix(t_d_c_u1, train_N, H,              0, act_dt);
            if (need_input_grad) {
                m_t_d_c_obs = make_mps_matrix(t_d_c_obs, train_N, critic_obs_pad, 0, act_dt);
            }
        }
        m_t_obs        = make_mps_matrix(t_obs, train_N, obs_dim_pad, 0, act_dt);
        if (conv.enabled() || entity.enabled()) {
            m_t_enc_in   = make_mps_matrix(t_enc_in,   train_N, enc_in_pad, 0, act_dt);
            m_t_d_enc_in = make_mps_matrix(t_d_enc_in, train_N, enc_in_pad, 0, act_dt);
        }
        m_t_enc_u      = make_mps_matrix(t_enc_u, train_N, H, 0, act_dt);
        for (uint32_t s = 0; s <= T_steps; ++s) {
            m_t_layer_in[s] = make_mps_matrix(t_layer_in[s], train_N, H, 0, act_dt);
        }
        for (uint32_t s = 0; s < T_steps; ++s) {
            m_t_blk_proj[s] = make_mps_matrix(t_blk_proj[s], train_N, blk_out, 0, act_dt);
        }
        m_t_logits     = make_mps_matrix(t_logits, train_N, O,  0, MPSDataTypeFloat32);
        m_t_values     = make_mps_matrix(t_values, train_N, 1u, 0, MPSDataTypeFloat32);

        if (use_fp16) {
            m_t_d_logits = make_mps_matrix_dt(t_d_logits.buf, t_d_logits.offset_bytes, train_N, O,  actor_out_pad * sizeof(uint16_t), MPSDataTypeFloat16);
            m_t_d_values = make_mps_matrix_dt(t_d_values.buf, t_d_values.offset_bytes, train_N, 1u, 2u * sizeof(uint16_t),            MPSDataTypeFloat16);
        } else {
            m_t_d_logits = make_mps_matrix(t_d_logits, train_N, O,  0, MPSDataTypeFloat32);
            m_t_d_values = make_mps_matrix(t_d_values, train_N, 1u, 0, MPSDataTypeFloat32);
        }
        m_t_d_cur      = make_mps_matrix(t_d_cur,      train_N, H,       0, act_dt);
        m_t_d_prev     = make_mps_matrix(t_d_prev,     train_N, H,       0, act_dt);
        m_t_d_blk_proj = make_mps_matrix(t_d_blk_proj, train_N, blk_out, 0, act_dt);
        m_t_d_enc_u    = make_mps_matrix(t_d_enc_u,    train_N, H,       0, act_dt);
        if (need_input_grad) {
            m_t_d_obs  = make_mps_matrix(t_d_obs, train_N, obs_dim_pad, 0, act_dt);
        }
    }

    // Zero Private GPU arenas + Pre-warm MPS kernels once before timing begins
    @autoreleasepool {
        id<MTLCommandBuffer> wcmd = [ctx.queue commandBuffer];
        grads_arena.clear_gpu(wcmd);
        opt_m_arena.clear_gpu(wcmd);
        opt_v_arena.clear_gpu(wcmd);
        if (rollout_B > 0 || train_N > 0) {
            act_arena.clear_gpu(wcmd);
            if (train_N > 0 && (!use_fp16 || conv_use_mps)) {
                if (conv_use_mps) {
                    [gemm_t_c1_fwd encodeToCommandBuffer:wcmd leftMatrix:m_t_col1 rightMatrix:m_W_c1 resultMatrix:m_t_c1_pre];
                    [gemm_t_c2_fwd encodeToCommandBuffer:wcmd leftMatrix:m_t_col2 rightMatrix:m_W_c2 resultMatrix:m_t_c2_pre];
                    [gemm_t_c2_dW  encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c2 rightMatrix:m_t_col2 resultMatrix:m_dW_c2];
                    [gemm_t_c2_dX  encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c2 rightMatrix:m_W_c2   resultMatrix:m_t_col2];
                    [gemm_t_c1_dW  encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c1 rightMatrix:m_t_col1 resultMatrix:m_dW_c1];
                    if (gemm_t_c1_dX) [gemm_t_c1_dX encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c1 rightMatrix:m_W_c1 resultMatrix:m_t_col1];
                }
                if (!use_fp16) {
                    MPSMatrix* enc_in_m = (conv.enabled() || entity.enabled()) ? m_t_enc_in : m_t_obs;
                    if (entity.enabled()) {
                        [gemm_t_q_fwd     encodeToCommandBuffer:wcmd leftMatrix:m_t_ego_in  rightMatrix:m_W_q      resultMatrix:m_t_q_raw];
                        [gemm_t_kv_fwd    encodeToCommandBuffer:wcmd leftMatrix:m_t_ent_h   rightMatrix:m_W_kv     resultMatrix:m_t_kv_raw];
                        [gemm_t_q_dW      encodeToCommandBuffer:wcmd leftMatrix:m_t_d_q     rightMatrix:m_t_ego_in resultMatrix:m_dW_q];
                        [gemm_t_kv_dW     encodeToCommandBuffer:wcmd leftMatrix:m_t_d_kv    rightMatrix:m_t_ent_h  resultMatrix:m_dW_kv];
                        [gemm_t_kv_dX_acc encodeToCommandBuffer:wcmd leftMatrix:m_t_d_kv    rightMatrix:m_W_kv     resultMatrix:m_t_d_ent_h];
                        [gemm_t_ent_dW    encodeToCommandBuffer:wcmd leftMatrix:m_t_d_ent_u rightMatrix:m_t_ent_in resultMatrix:m_dW_ent];
                    }
                    [gemm_t_enc_fwd       encodeToCommandBuffer:wcmd leftMatrix:enc_in_m              rightMatrix:m_W_enc         resultMatrix:m_t_enc_u];
                    if (L > 0) [gemm_t_blk_fwd encodeToCommandBuffer:wcmd leftMatrix:m_t_layer_in[0]  rightMatrix:m_W_blk[0]      resultMatrix:m_t_blk_proj[0]];
                    [gemm_t_actor_fwd     encodeToCommandBuffer:wcmd leftMatrix:m_t_layer_in[T_steps] rightMatrix:m_W_actor       resultMatrix:m_t_logits];
                    if (has_critic_obs()) {
                        [gemm_t_c_fc1_fwd      encodeToCommandBuffer:wcmd leftMatrix:m_t_c_obs   rightMatrix:m_W_c_fc1  resultMatrix:m_t_c_u1];
                        [gemm_t_c_fc2_fwd      encodeToCommandBuffer:wcmd leftMatrix:m_t_c_h1    rightMatrix:m_W_c_fc2  resultMatrix:m_t_c_u2];
                        [gemm_t_critic_fwd     encodeToCommandBuffer:wcmd leftMatrix:m_t_c_h2    rightMatrix:m_W_critic resultMatrix:m_t_values];
                        [gemm_t_critic_dW      encodeToCommandBuffer:wcmd leftMatrix:m_t_d_values rightMatrix:m_t_c_h2  resultMatrix:m_dW_critic];
                        [gemm_t_critic_dX_ctde encodeToCommandBuffer:wcmd leftMatrix:m_t_d_values rightMatrix:m_W_critic resultMatrix:m_t_d_c_u2];
                        [gemm_t_c_fc2_dW       encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c_u2  rightMatrix:m_t_c_h1   resultMatrix:m_dW_c_fc2];
                        [gemm_t_c_fc2_dX       encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c_u2  rightMatrix:m_W_c_fc2  resultMatrix:m_t_d_c_u1];
                        [gemm_t_c_fc1_dW       encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c_u1  rightMatrix:m_t_c_obs  resultMatrix:m_dW_c_fc1];
                        if (gemm_t_c_fc1_dX) [gemm_t_c_fc1_dX encodeToCommandBuffer:wcmd leftMatrix:m_t_d_c_u1 rightMatrix:m_W_c_fc1 resultMatrix:m_t_d_c_obs];
                    } else {
                        [gemm_t_critic_fwd    encodeToCommandBuffer:wcmd leftMatrix:m_t_layer_in[T_steps] rightMatrix:m_W_critic      resultMatrix:m_t_values];
                        [gemm_t_critic_dW     encodeToCommandBuffer:wcmd leftMatrix:m_t_d_values          rightMatrix:m_t_layer_in[T_steps] resultMatrix:m_dW_critic];
                        [gemm_t_critic_dX_acc encodeToCommandBuffer:wcmd leftMatrix:m_t_d_values          rightMatrix:m_W_critic      resultMatrix:m_t_d_cur];
                    }
                    [gemm_t_actor_dW      encodeToCommandBuffer:wcmd leftMatrix:m_t_d_logits          rightMatrix:m_t_layer_in[T_steps] resultMatrix:m_dW_actor];
                    [gemm_t_actor_dX      encodeToCommandBuffer:wcmd leftMatrix:m_t_d_logits          rightMatrix:m_W_actor       resultMatrix:m_t_d_cur];
                    if (L > 0) {
                        [gemm_t_blk_dW     encodeToCommandBuffer:wcmd leftMatrix:m_t_d_blk_proj rightMatrix:m_t_layer_in[0] resultMatrix:m_dW_blk[0]];
                        if (is_looped_mlp()) [gemm_t_blk_dW_acc encodeToCommandBuffer:wcmd leftMatrix:m_t_d_blk_proj rightMatrix:m_t_layer_in[0] resultMatrix:m_dW_blk[0]];
                        [gemm_t_blk_dX_acc encodeToCommandBuffer:wcmd leftMatrix:m_t_d_blk_proj rightMatrix:m_W_blk[0]      resultMatrix:m_t_d_prev];
                    }
                    [gemm_t_enc_dW        encodeToCommandBuffer:wcmd leftMatrix:m_t_d_enc_u     rightMatrix:enc_in_m        resultMatrix:m_dW_enc];
                    if ((conv.enabled() || entity.enabled()) && gemm_t_enc_dX) {
                        [gemm_t_enc_dX encodeToCommandBuffer:wcmd leftMatrix:m_t_d_enc_u rightMatrix:m_W_enc resultMatrix:m_t_d_enc_in];
                    }
                }
            }
            if (rollout_B > 0 && !use_fp16) {
                if (entity.enabled()) {
                    [gemm_r_q  encodeToCommandBuffer:wcmd leftMatrix:m_r_ego_in rightMatrix:m_W_q  resultMatrix:m_r_q_raw];
                    [gemm_r_kv encodeToCommandBuffer:wcmd leftMatrix:m_r_ent_h  rightMatrix:m_W_kv resultMatrix:m_r_kv_raw];
                }
                MPSMatrix* r_in_m = (conv.enabled() || entity.enabled()) ? m_r_enc_in : m_r_obs_work;
                [gemm_r_enc encodeToCommandBuffer:wcmd leftMatrix:r_in_m rightMatrix:m_W_enc resultMatrix:m_r_enc_pre];
                if (L > 0) [gemm_r_blk encodeToCommandBuffer:wcmd leftMatrix:m_r_buf_a rightMatrix:m_W_blk[0] resultMatrix:m_r_blk_proj];
                if (has_critic_obs()) {
                    [gemm_r_c_fc1 encodeToCommandBuffer:wcmd leftMatrix:m_r_c_obs_work rightMatrix:m_W_c_fc1 resultMatrix:m_r_c_u1];
                    [gemm_r_c_fc2 encodeToCommandBuffer:wcmd leftMatrix:m_r_c_h1       rightMatrix:m_W_c_fc2 resultMatrix:m_r_c_u2];
                }
            }
            grads_arena.clear_gpu(wcmd);
            act_arena.clear_gpu(wcmd);
        }
        [wcmd commit];
        [wcmd waitUntilCompleted];
    }
}

void PufferNet::init_weights_orthogonal(uint64_t seed) {
    Pcg32 rng;
    pcg32_seed(&rng, seed * 6364136223846793005ULL + 1442695040888963407ULL, 1234567ULL);

    if (conv.enabled()) {
        fill_orthogonal_ptr(W_c1.host_ptr, conv.c1, conv.k1(), conv.k1_pad(), std::sqrt(2.0), &rng);
        std::memset(b_c1.host_ptr, 0, b_c1.byte_size());
        fill_orthogonal_ptr(W_c2.host_ptr, conv.c2, conv.k2(), conv.k2_pad(), std::sqrt(2.0), &rng);
        std::memset(b_c2.host_ptr, 0, b_c2.byte_size());
    }
    if (entity.enabled()) {
        const uint32_t Dm = entity.embed_dim;
        fill_orthogonal_ptr(W_ent.host_ptr, Dm,      entity.ent_dim, entity.ent_pad(), std::sqrt(2.0), &rng);
        std::memset(b_ent.host_ptr, 0, b_ent.byte_size());
        if (entity.self_attn) {
            fill_orthogonal_ptr(W_sa_qkv.host_ptr, 3u * Dm, Dm, Dm, 1.0, &rng);
            std::memset(b_sa_qkv.host_ptr, 0, b_sa_qkv.byte_size());
            fill_orthogonal_ptr(W_sa_out.host_ptr, Dm,      Dm, Dm, 0.5, &rng);
            std::memset(b_sa_out.host_ptr, 0, b_sa_out.byte_size());
        }
        fill_orthogonal_ptr(W_q.host_ptr,   Dm,      entity.ego_dim, entity.ego_pad(), 1.0,            &rng);
        std::memset(b_q.host_ptr,   0, b_q.byte_size());
        fill_orthogonal_ptr(W_kv.host_ptr,  2u * Dm, Dm,             Dm,               1.0,            &rng);
        std::memset(b_kv.host_ptr,  0, b_kv.byte_size());
    }

    const uint32_t H = hidden_size;
    fill_orthogonal_ptr(W_enc.host_ptr, H, enc_in_dim, enc_in_pad, std::sqrt(2.0), &rng);
    std::memset(b_enc.host_ptr, 0, b_enc.byte_size());

    for (uint32_t l = 0; l < num_layers; ++l) {
        if (is_mlp()) {
            fill_orthogonal_ptr(layers[l].W_blk.host_ptr, H, H, H, std::sqrt(2.0), &rng);
            std::memset(layers[l].b_blk.host_ptr, 0, static_cast<size_t>(H) * sizeof(float));
            if (loop_depth > 1u) {
                std::memset(layers[l].b_loop.host_ptr, 0, layers[l].b_loop.byte_size());
                const float g_init = 1.0f / std::sqrt(static_cast<float>(loop_depth));
                for (size_t i = 0; i < layers[l].g_loop.numel; ++i) layers[l].g_loop.host_ptr[i] = g_init;
            }
        } else {
            fill_orthogonal_ptr(layers[l].W_blk.host_ptr, 2u * H, H, H, 1.0, &rng);
            fill_orthogonal_ptr(layers[l].W_blk.host_ptr + static_cast<size_t>(2u * H) * H, H, H, H, 0.5, &rng);
            std::memset(layers[l].b_blk.host_ptr, 0, static_cast<size_t>(2u * H) * sizeof(float));
            for (uint32_t h = 0; h < H; ++h) {
                layers[l].b_blk.host_ptr[2u * H + h] = -1.0f;
            }
        }
    }

    fill_orthogonal_ptr(W_actor.host_ptr, actor_out_dim, H, H, 0.01, &rng);
    std::memset(b_actor.host_ptr, 0, b_actor.byte_size());
    std::memset(log_std.host_ptr, 0, log_std.byte_size());

    if (has_critic_obs()) {
        fill_orthogonal_ptr(W_c_fc1.host_ptr, H, critic_obs_dim, critic_obs_pad, std::sqrt(2.0), &rng);
        std::memset(b_c_fc1.host_ptr, 0, b_c_fc1.byte_size());
        fill_orthogonal_ptr(W_c_fc2.host_ptr, H, H, H, std::sqrt(2.0), &rng);
        std::memset(b_c_fc2.host_ptr, 0, b_c_fc2.byte_size());
    }

    fill_orthogonal_ptr(W_critic.host_ptr, critic_bins(), H, H, hl_gauss ? 0.1 : 1.0, &rng);
    std::memset(b_critic.host_ptr, 0, b_critic.byte_size());

    if (!grads_arena.is_private) std::memset(grads_arena.buf.contents, 0, grads_arena.total_bytes);
    if (!opt_m_arena.is_private) std::memset(opt_m_arena.buf.contents, 0, opt_m_arena.total_bytes);
    if (!opt_v_arena.is_private) std::memset(opt_v_arena.buf.contents, 0, opt_v_arena.total_bytes);
}

// U(+-gain / sqrt(cols)) in the logical columns; the padding stays zero.
static void fill_uniform_ptr(float* dst, uint32_t rows, uint32_t cols, uint32_t col_stride, double gain, Pcg32* rng) {
    const double bound = gain / std::sqrt(static_cast<double>(cols));
    for (uint32_t r = 0; r < rows; ++r) {
        float* row = dst + static_cast<size_t>(r) * col_stride;
        for (uint32_t c = 0; c < cols; ++c) {
            row[c] = static_cast<float>((2.0 * static_cast<double>(pcg32_uniform(rng)) - 1.0) * bound);
        }
        for (uint32_t c = cols; c < col_stride; ++c) row[c] = 0.0f;
    }
}

// --init uniform: PufferLib 5.0's rule (puf_kaiming_init), U(+-gain / sqrt(fan_in)) with gain sqrt(2) on the encoder
// and 1 on every other matrix. PufferLib has no biases; here they start at zero, the highway's included. Returns
// false, changing nothing, for networks the rule is not written for (conv, entity or critic-observation encoders).
bool PufferNet::init_weights_uniform(uint64_t seed) {
    if (conv.enabled() || entity.enabled() || has_critic_obs()) return false;
    Pcg32 rng;
    pcg32_seed(&rng, seed * 6364136223846793005ULL + 1442695040888963407ULL, 1234567ULL);
    const uint32_t H = hidden_size;
    const uint32_t blk_out = is_mlp() ? H : 3u * H;
    fill_uniform_ptr(W_enc.host_ptr, H, enc_in_dim, W_enc.shape[1], std::sqrt(2.0), &rng);
    std::memset(b_enc.host_ptr, 0, b_enc.byte_size());
    for (uint32_t l = 0; l < num_layers; ++l) {
        fill_uniform_ptr(layers[l].W_blk.host_ptr, blk_out, H, H, 1.0, &rng);
        std::memset(layers[l].b_blk.host_ptr, 0, layers[l].b_blk.byte_size());
    }
    fill_uniform_ptr(W_actor.host_ptr, actor_out_dim, H, H, 1.0, &rng);
    std::memset(b_actor.host_ptr, 0, b_actor.byte_size());
    fill_uniform_ptr(W_critic.host_ptr, critic_bins(), H, H, hl_gauss ? 0.1 : 1.0, &rng);
    std::memset(b_critic.host_ptr, 0, b_critic.byte_size());
    return true;
}

// Both scopes include the encoder, layer blocks and any entity projection and attention weights.
// All also includes the decoder. The distributional critic stays on scaled AdamW.
// Keep the encoder first for plain networks with input gains. Leave out untouched on failure.
bool PufferNet::muon_matrices(MuonScope scope, std::vector<MuonMat>* out) const {
    if (conv.enabled() || has_critic_obs()) return false;
    const auto first = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(float)); };
    const auto one = [&first](const Tensor& w, uint32_t rows, uint32_t cols) {
        return MuonMat{{first(w), 0u}, {rows, 0u}, rows, cols, w.shape[1], 0u, 0u, 0u};
    };
    const uint32_t H = hidden_size;
    std::vector<MuonMat> mats;
    mats.push_back(one(W_enc, H, enc_in_dim));
    for (uint32_t l = 0; l < num_layers; ++l) mats.push_back(one(layers[l].W_blk, blk_out_dim(), H));
    if (scope == MuonScope::All) {
        if (hl_gauss) {
            mats.push_back(one(W_actor, actor_out_dim, H));
        } else {
            mats.push_back(MuonMat{{first(W_actor), first(W_critic)}, {actor_out_dim, 1u}, actor_out_dim + 1u, H,
                                   W_actor.shape[1], 0u, 0u, 0u});
        }
    }
    if (entity.enabled()) {
        const uint32_t Dm = entity.embed_dim;
        mats.push_back(one(W_ent, Dm, entity.ent_dim));
        if (entity.self_attn) {
            mats.push_back(one(W_sa_qkv, 3u * Dm, Dm));
            mats.push_back(one(W_sa_out, Dm, Dm));
        }
        mats.push_back(one(W_q, Dm, entity.ego_dim));
        mats.push_back(one(W_kv, 2u * Dm, Dm));
    }
    *out = mats;
    return true;
}

void PufferNet::encode_sync_weights_to_fp16(id<MTLComputeCommandEncoder> enc) const {
    if (!use_fp16) return;
    uint32_t cnt = padded_param_count();
    if (w_enc_t_f16_off != 0u && !use_bf16 && pso_cast_f32_to_f16_trans != nil) {
        const FlashTransParams tp{
            cnt,
            static_cast<uint32_t>(W_enc.offset_bytes >> 2u),
            enc_in_pad,
            static_cast<uint32_t>(layers[0].W_blk.offset_bytes >> 2u),
            w_enc_t_f16_off,
            w_blk_t_f16_off
        };
        [enc setBuffer:weights_arena.buf     offset:0 atIndex:0];
        [enc setBuffer:weights_f16_arena.buf offset:0 atIndex:1];
        [enc setBytes:&tp length:sizeof(tp) atIndex:2];
        dispatch_1d(enc, pso_cast_f32_to_f16_trans, std::max(cnt, 512u), 256u);
        return;
    }
    [enc setBuffer:weights_arena.buf     offset:0 atIndex:0];
    [enc setBuffer:weights_f16_arena.buf offset:0 atIndex:1];
    [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
    dispatch_1d(enc, pso_cast_f32_to_f16, cnt, 256u);
}

void PufferNet::sync_weights_to_fp16(const MetalCtx& ctx) const {
    if (!use_fp16) return;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode_sync_weights_to_fp16(enc);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
}

bool PufferNet::enable_bf16(const MetalCtx& ctx) {
    if (!use_fp16 || !ctx.lib_bf16) return false;
    use_bf16                    = true;
    w_enc_t_f16_off             = 0u;
    w_blk_t_f16_off             = 0u;
    pso_cast_f32_to_f16         = ctx.pso("cast_f32_to_bf16");
    pso_mingru_fused_sample     = ctx.pso("mingru_fused_rollout_sample_h32_bf16");
    pso_mingru_fast_fwd         = ctx.pso("mingru_fast_train_fwd_h32_bf16");
    pso_mingru_flash_fwd_heads  = nil;
    pso_mingru_fast_bwd_all     = ctx.pso("mingru_flash_bwd_all_h32_bf16");
    pso_mingru_fast_bwd_all_512 = nil;
    pso_mingru_heads_loss_bwd   = ctx.pso("mingru_heads_ppo_loss_bwd_h32_bf16");
    pso_sgm_dw_db_32x128        = ctx.pso("sgm_32x128_dw_db_bf16");
    pso_sgm_dw_db_32x128_gather = nil;
    sync_weights_to_fp16(ctx);
    return true;
}

void PufferNet::encode_obs_rms_update(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> obs_buf, size_t obs_offset,
    uint32_t N, bool obs_is_f16
) const {
    ObsRmsParams rp{N, obs_dim, obs_dim_pad, entity.enabled() ? entity.ego_dim : 0u};
    [enc setBuffer:obs_buf         offset:obs_offset               atIndex:0];
    [enc setBuffer:rms_count.buf   offset:rms_count.offset_bytes   atIndex:1];
    [enc setBuffer:rms_mean.buf    offset:rms_mean.offset_bytes    atIndex:2];
    [enc setBuffer:rms_m2.buf      offset:rms_m2.offset_bytes      atIndex:3];
    [enc setBuffer:rms_inv_std.buf offset:rms_inv_std.offset_bytes atIndex:4];
    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
    dispatch_groups(enc, obs_is_f16 ? pso_obs_rms_f16 : pso_obs_rms_f32, obs_dim, 256u);
}

void PufferNet::encode_c_obs_rms_update(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> c_obs_buf, size_t c_obs_offset,
    uint32_t N, bool obs_is_f16
) const {
    if (!has_critic_obs()) return;
    ObsRmsParams rp{N, critic_obs_dim, critic_obs_pad, 0u};
    [enc setBuffer:c_obs_buf         offset:c_obs_offset               atIndex:0];
    [enc setBuffer:c_rms_count.buf   offset:c_rms_count.offset_bytes   atIndex:1];
    [enc setBuffer:c_rms_mean.buf    offset:c_rms_mean.offset_bytes    atIndex:2];
    [enc setBuffer:c_rms_m2.buf      offset:c_rms_m2.offset_bytes      atIndex:3];
    [enc setBuffer:c_rms_inv_std.buf offset:c_rms_inv_std.offset_bytes atIndex:4];
    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
    dispatch_groups(enc, obs_is_f16 ? pso_obs_rms_f16 : pso_obs_rms_f32, critic_obs_dim, 256u);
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
    id<MTLBuffer> obs_buf, size_t obs_offset, uint32_t obs_row_stride,
    MPSMatrix* obs_mat,
    id<MTLBuffer> done_buf, size_t done_offset,
    id<MTLBuffer> h_in_buf, size_t h_in_base_offset, size_t h_layer_stride_bytes,
    id<MTLBuffer> h_out_buf, size_t h_out_base_offset
) const {
    const uint32_t B = rollout_B;
    const uint32_t H = hidden_size;
    const uint32_t gw_h = use_fp16 ? (H >> 2u) : H;

    // ZERO-MPS SINGLE-ENCODER FP16 ROLLOUT BODY (Conv2D / EntityAttn / Plain -> Enc -> MLP or MinGRU)
    if (use_fp16) {
        id<MTLComputeCommandEncoder> enc = prof_encoder(kprof, cmd, "roll_body");
        id<MTLBuffer> w_buf = active_weights_buf();

        if (conv.enabled()) {
            ConvParams cp1{B, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_row_stride, 0u, 1.0f, 0u};
            [enc setBuffer:obs_buf      offset:obs_offset                 atIndex:0];
            [enc setBuffer:w_buf        offset:active_weight_offset(W_c1) atIndex:1];
            [enc setBuffer:b_c1.buf     offset:b_c1.offset_bytes          atIndex:2];
            [enc setBuffer:r_c1_out.buf offset:r_c1_out.offset_bytes      atIndex:3];
            [enc setBuffer:r_c1_out.buf offset:r_c1_out.offset_bytes      atIndex:4];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
            dispatch_groups_2d(enc, pso_conv_fwd_sgm, (conv.c1 + 31u) / 32u, (B * conv.h1 * conv.w1 + 63u) / 64u, 256u, 1u);

            ConvParams cp2{B, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 0u, 1.0f, 0u};
            [enc setBuffer:r_c1_out.buf offset:r_c1_out.offset_bytes      atIndex:0];
            [enc setBuffer:w_buf        offset:active_weight_offset(W_c2) atIndex:1];
            [enc setBuffer:b_c2.buf     offset:b_c2.offset_bytes          atIndex:2];
            [enc setBuffer:r_c2_out.buf offset:r_c2_out.offset_bytes      atIndex:3];
            [enc setBuffer:r_c2_out.buf offset:r_c2_out.offset_bytes      atIndex:4];
            [enc setBytes:&cp2 length:sizeof(cp2) atIndex:5];
            dispatch_groups_2d(enc, pso_conv_fwd_sgm, (conv.c2 + 31u) / 32u, (B * conv.h2 * conv.w2 + 63u) / 64u, 256u, 1u);

            PackConvParams pcp{B, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in, obs_row_stride, enc_in_pad, 0u, 0u};
            [enc setBuffer:r_c2_out.buf offset:r_c2_out.offset_bytes atIndex:0];
            [enc setBuffer:obs_buf      offset:obs_offset            atIndex:1];
            [enc setBuffer:r_enc_in.buf offset:r_enc_in.offset_bytes atIndex:2];
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
            dispatch_2d(enc, pso_pack_conv_flat, enc_in_pad, B, 32u, 8u);
        } else if (entity.enabled()) {
            const uint32_t K  = entity.max_entities;
            const uint32_t Dm = entity.embed_dim;
            const uint32_t BK = B * K;
            EntityParams ep{B, entity.ego_dim, entity.ego_pad(), K, entity.ent_dim, entity.ent_pad(),
                            Dm, entity.num_heads, entity.head_dim(), obs_row_stride, enc_in_pad,
                            1.0f / std::sqrt(static_cast<float>(entity.head_dim()))};
            const bool live = ent_live_args != nil;
            if (live) {
                encode_live_objects(enc, *this, ep, LIVE_ROLLOUT, obs_buf, obs_offset, r_ego_in, r_ent_in, r_ent_mask,
                                    r_ent_h, r_ent_h);
            } else {
                [enc setBuffer:obs_buf        offset:obs_offset              atIndex:0];
                [enc setBuffer:r_ego_in.buf   offset:r_ego_in.offset_bytes   atIndex:1];
                [enc setBuffer:r_ent_in.buf   offset:r_ent_in.offset_bytes   atIndex:2];
                [enc setBuffer:r_ent_mask.buf offset:r_ent_mask.offset_bytes atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                dispatch_1d(enc, pso_ent_unpack, BK);

                dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                       r_ent_in.buf, r_ent_in.offset_bytes,
                                       w_buf, active_weight_offset(W_ent),
                                       b_ent.buf, b_ent.offset_bytes,
                                       r_ent_h.buf, r_ent_h.offset_bytes,
                                       r_ent_h.buf, r_ent_h.offset_bytes,
                                       BK, Dm, entity.ent_pad(), 0u);
            }
            const Tensor& r_eh = entity.self_attn ? r_ent_h1 : r_ent_h;
            if (entity.self_attn) {
                dispatch_sgm_linear(enc, pso_sgm_linear,
                                    r_ent_h.buf, r_ent_h.offset_bytes,
                                    w_buf, active_weight_offset(W_sa_qkv),
                                    b_sa_qkv.buf, b_sa_qkv.offset_bytes,
                                    r_sa_qkv.buf, r_sa_qkv.offset_bytes,
                                    BK, 3u * Dm, Dm, 0u);
                [enc setBuffer:r_sa_qkv.buf   offset:r_sa_qkv.offset_bytes   atIndex:0];
                [enc setBuffer:b_sa_qkv.buf   offset:b_sa_qkv.offset_bytes   atIndex:1];
                [enc setBuffer:r_ent_mask.buf offset:r_ent_mask.offset_bytes atIndex:2];
                [enc setBuffer:r_sa_ctx.buf   offset:r_sa_ctx.offset_bytes   atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                dispatch_groups(enc, pso_ent_sa_fwd, (B * entity.num_heads + 7u) / 8u, 256u);

                dispatch_sgm_linear_res_mask(enc, pso_sgm_lin_res_mask,
                                             r_sa_ctx.buf, r_sa_ctx.offset_bytes,
                                             w_buf, active_weight_offset(W_sa_out),
                                             b_sa_out.buf, b_sa_out.offset_bytes,
                                             r_ent_h.buf, r_ent_h.offset_bytes,
                                             r_ent_mask.buf, r_ent_mask.offset_bytes,
                                             r_ent_h1.buf, r_ent_h1.offset_bytes,
                                             BK, Dm, Dm);
            }
            dispatch_sgm_linear(enc, pso_sgm_linear,
                                r_ego_in.buf, r_ego_in.offset_bytes,
                                w_buf, active_weight_offset(W_q),
                                b_q.buf, b_q.offset_bytes,
                                r_q_raw.buf, r_q_raw.offset_bytes,
                                B, Dm, entity.ego_pad(), 0u);
            if (live) {
                encode_live_kv(enc, *this, LIVE_ROLLOUT, r_eh, r_kv_raw);
            } else {
                dispatch_sgm_linear(enc, pso_sgm_linear,
                                    r_eh.buf, r_eh.offset_bytes,
                                    w_buf, active_weight_offset(W_kv),
                                    b_kv.buf, b_kv.offset_bytes,
                                    r_kv_raw.buf, r_kv_raw.offset_bytes,
                                    BK, 2u * Dm, Dm, 0u);
            }

            [enc setBuffer:r_ego_in.buf   offset:r_ego_in.offset_bytes   atIndex:0];
            [enc setBuffer:r_eh.buf       offset:r_eh.offset_bytes       atIndex:1];
            [enc setBuffer:r_q_raw.buf    offset:r_q_raw.offset_bytes    atIndex:2];
            [enc setBuffer:b_q.buf        offset:b_q.offset_bytes        atIndex:3];
            [enc setBuffer:r_kv_raw.buf   offset:r_kv_raw.offset_bytes   atIndex:4];
            [enc setBuffer:b_kv.buf       offset:b_kv.offset_bytes       atIndex:5];
            [enc setBuffer:r_ent_mask.buf offset:r_ent_mask.offset_bytes atIndex:6];
            [enc setBuffer:r_enc_in.buf   offset:r_enc_in.offset_bytes   atIndex:7];
            [enc setBytes:&ep length:sizeof(ep) atIndex:8];
            dispatch_1d(enc, live ? pso_ent_mha_fwd_live : pso_ent_mha_fwd, B * (Dm >> 2u));
        }

        id<MTLBuffer> enc_src_buf = (conv.enabled() || entity.enabled()) ? r_enc_in.buf          : obs_buf;
        size_t        enc_src_off = (conv.enabled() || entity.enabled()) ? r_enc_in.offset_bytes : obs_offset;

        if (is_mlp()) {
            const Tensor* xf = encode_rollout_mlp_in_enc(enc, enc_src_buf, enc_src_off);
            [enc endEncoding];
            return xf;
        }

        if (fused_rollout && can_fuse_rollout()) {
            FusedMinGRUParams fp{};
            fp.B              = B;
            fp.K              = enc_in_pad;
            fp.num_layers     = num_layers;
            fp.h_layer_stride = static_cast<uint32_t>(h_layer_stride_bytes / sizeof(uint16_t));
            fp.w_enc_off      = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
            fp.b_enc_off      = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
            for (uint32_t l = 0; l < num_layers; ++l) {
                fp.w_blk_off[l] = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
                fp.b_blk_off[l] = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
            }
            fp.rms_norm = rms_norm ? 1u : 0u;
            [enc setBuffer:enc_src_buf           offset:enc_src_off          atIndex:0];
            [enc setBuffer:weights_f16_arena.buf offset:0                    atIndex:1];
            [enc setBuffer:weights_arena.buf     offset:0                    atIndex:2];
            [enc setBuffer:done_buf              offset:done_offset          atIndex:3];
            [enc setBuffer:h_in_buf              offset:h_in_base_offset     atIndex:4];
            [enc setBuffer:h_out_buf             offset:h_out_base_offset    atIndex:5];
            [enc setBuffer:r_buf_a.buf           offset:r_buf_a.offset_bytes atIndex:6];
            [enc setBytes:&fp length:sizeof(fp) atIndex:7];
            dispatch_groups(enc, pso_mingru_fused_h32, (B + 63u) / 64u, 256u);
            [enc endEncoding];
            return &r_buf_a;
        }
        dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                               enc_src_buf, enc_src_off,
                               w_buf, active_weight_offset(W_enc),
                               b_enc.buf, b_enc.offset_bytes,
                               r_buf_a.buf, r_buf_a.offset_bytes,
                               r_buf_a.buf, r_buf_a.offset_bytes,
                               B, H, enc_in_pad, 0u);

        const Tensor* x_in_t  = &r_buf_a;
        const Tensor* x_out_t = &r_buf_b;
        for (uint32_t l = 0; l < num_layers; ++l) {
            size_t h_in_off  = h_in_base_offset  + static_cast<size_t>(l) * h_layer_stride_bytes;
            size_t h_out_off = h_out_base_offset + static_cast<size_t>(l) * h_layer_stride_bytes;

            dispatch_sgm_linear(enc, pso_sgm_linear,
                                x_in_t->buf, x_in_t->offset_bytes,
                                w_buf, active_weight_offset(layers[l].W_blk),
                                layers[l].b_blk.buf, layers[l].b_blk.offset_bytes,
                                r_blk_proj.buf, r_blk_proj.offset_bytes,
                                B, 3u * H, H, 0u);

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
            std::swap(x_in_t, x_out_t);
        }
        [enc endEncoding];
        return x_in_t;
    }

    // FP32 Path (MPS GEMMs)
    // 0. Optional Spatial Conv2D Front-End (Rollout: zero-im2col SRAM tiled kernel is fastest at B=4096)
    MPSMatrix* enc_in_mat = obs_mat;
    if (conv.enabled()) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLBuffer> w_buf = active_weights_buf();

        ConvParams cp1{B, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_row_stride, 0u, 1.0f, 0u};
        [enc setBuffer:obs_buf      offset:obs_offset                 atIndex:0];
        [enc setBuffer:w_buf        offset:active_weight_offset(W_c1) atIndex:1];
        [enc setBuffer:b_c1.buf     offset:b_c1.offset_bytes          atIndex:2];
        [enc setBuffer:r_c1_out.buf offset:r_c1_out.offset_bytes      atIndex:3];
        [enc setBuffer:r_c1_out.buf offset:r_c1_out.offset_bytes      atIndex:4];
        [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
        if (conv.c_in * (conv.h_in + 2u) * (conv.w_in + 2u) <= 4096u) {
            dispatch_groups(enc, pso_conv_fwd_tiled, B, 128u);
        } else {
            dispatch_1d(enc, pso_conv_fwd, B * conv.c1_out_elems());
        }

        ConvParams cp2{B, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 0u, 1.0f, 0u};
        [enc setBuffer:r_c1_out.buf offset:r_c1_out.offset_bytes      atIndex:0];
        [enc setBuffer:w_buf        offset:active_weight_offset(W_c2) atIndex:1];
        [enc setBuffer:b_c2.buf     offset:b_c2.offset_bytes          atIndex:2];
        [enc setBuffer:r_c2_out.buf offset:r_c2_out.offset_bytes      atIndex:3];
        [enc setBuffer:r_c2_out.buf offset:r_c2_out.offset_bytes      atIndex:4];
        [enc setBytes:&cp2 length:sizeof(cp2) atIndex:5];
        if (conv.c1 * (conv.h1 + 2u) * (conv.w1 + 2u) <= 4096u) {
            dispatch_groups(enc, pso_conv_fwd_tiled, B, 128u);
        } else {
            dispatch_1d(enc, pso_conv_fwd, B * conv.c2_out_elems());
        }

        PackConvParams pcp{B, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in, obs_row_stride, enc_in_pad, 0u, 0u};
        [enc setBuffer:r_c2_out.buf offset:r_c2_out.offset_bytes atIndex:0];
        [enc setBuffer:obs_buf      offset:obs_offset            atIndex:1];
        [enc setBuffer:r_enc_in.buf offset:r_enc_in.offset_bytes atIndex:2];
        [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
        dispatch_2d(enc, pso_pack_conv_flat, enc_in_pad, B, 32u, 8u);
        [enc endEncoding];
        enc_in_mat = m_r_enc_in;
    } else if (entity.enabled()) {
        const uint32_t K  = entity.max_entities;
        const uint32_t Dm = entity.embed_dim;
        const uint32_t BK = B * K;
        EntityParams ep{B, entity.ego_dim, entity.ego_pad(), K, entity.ent_dim, entity.ent_pad(),
                        Dm, entity.num_heads, entity.head_dim(), obs_row_stride, enc_in_pad,
                        1.0f / std::sqrt(static_cast<float>(entity.head_dim()))};
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:obs_buf        offset:obs_offset              atIndex:0];
            [enc setBuffer:r_ego_in.buf   offset:r_ego_in.offset_bytes   atIndex:1];
            [enc setBuffer:r_ent_in.buf   offset:r_ent_in.offset_bytes   atIndex:2];
            [enc setBuffer:r_ent_mask.buf offset:r_ent_mask.offset_bytes atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            dispatch_1d(enc, pso_ent_unpack, BK);
            [enc endEncoding];
        }
        [gemm_r_ent encodeToCommandBuffer:cmd leftMatrix:m_r_ent_in rightMatrix:m_W_ent resultMatrix:m_r_ent_u];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{BK, Dm, Dm, 1.0f};
            [enc setBuffer:r_ent_u.buf offset:r_ent_u.offset_bytes atIndex:0];
            [enc setBuffer:b_ent.buf   offset:b_ent.offset_bytes   atIndex:1];
            [enc setBuffer:r_ent_h.buf offset:r_ent_h.offset_bytes atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            uint32_t tx = std::min(32u, Dm), ty = 256u / std::max(1u, tx);
            dispatch_2d(enc, pso_bias_silu_fwd, Dm, BK, tx, ty);
            [enc endEncoding];
        }
        if (entity.self_attn) {
            [gemm_r_sa_qkv encodeToCommandBuffer:cmd leftMatrix:m_r_ent_h rightMatrix:m_W_sa_qkv resultMatrix:m_r_sa_qkv];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:r_sa_qkv.buf   offset:r_sa_qkv.offset_bytes   atIndex:0];
                [enc setBuffer:b_sa_qkv.buf   offset:b_sa_qkv.offset_bytes   atIndex:1];
                [enc setBuffer:r_ent_mask.buf offset:r_ent_mask.offset_bytes atIndex:2];
                [enc setBuffer:r_sa_ctx.buf   offset:r_sa_ctx.offset_bytes   atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                dispatch_groups(enc, pso_ent_sa_fwd, (B * entity.num_heads + 7u) / 8u, 256u);
                [enc endEncoding];
            }
            [gemm_r_sa_out encodeToCommandBuffer:cmd leftMatrix:m_r_sa_ctx rightMatrix:m_W_sa_out resultMatrix:m_r_sa_out];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:r_ent_h.buf    offset:r_ent_h.offset_bytes    atIndex:0];
                [enc setBuffer:r_sa_out.buf   offset:r_sa_out.offset_bytes   atIndex:1];
                [enc setBuffer:b_sa_out.buf   offset:b_sa_out.offset_bytes   atIndex:2];
                [enc setBuffer:r_ent_mask.buf offset:r_ent_mask.offset_bytes atIndex:3];
                [enc setBuffer:r_ent_h1.buf   offset:r_ent_h1.offset_bytes   atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                dispatch_1d(enc, pso_ent_sa_res, BK * (Dm >> 2u));
                [enc endEncoding];
            }
        }
        const Tensor& r_eh = entity.self_attn ? r_ent_h1 : r_ent_h;
        MPSMatrix*    m_eh = entity.self_attn ? m_r_ent_h1 : m_r_ent_h;
        [gemm_r_q  encodeToCommandBuffer:cmd leftMatrix:m_r_ego_in rightMatrix:m_W_q  resultMatrix:m_r_q_raw];
        [gemm_r_kv encodeToCommandBuffer:cmd leftMatrix:m_eh       rightMatrix:m_W_kv resultMatrix:m_r_kv_raw];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:r_ego_in.buf   offset:r_ego_in.offset_bytes   atIndex:0];
            [enc setBuffer:r_eh.buf       offset:r_eh.offset_bytes       atIndex:1];
            [enc setBuffer:r_q_raw.buf    offset:r_q_raw.offset_bytes    atIndex:2];
            [enc setBuffer:b_q.buf        offset:b_q.offset_bytes        atIndex:3];
            [enc setBuffer:r_kv_raw.buf   offset:r_kv_raw.offset_bytes   atIndex:4];
            [enc setBuffer:b_kv.buf       offset:b_kv.offset_bytes       atIndex:5];
            [enc setBuffer:r_ent_mask.buf offset:r_ent_mask.offset_bytes atIndex:6];
            [enc setBuffer:r_enc_in.buf   offset:r_enc_in.offset_bytes   atIndex:7];
            [enc setBytes:&ep length:sizeof(ep) atIndex:8];
            dispatch_1d(enc, pso_ent_mha_fwd, B * (Dm >> 2u));
            [enc endEncoding];
        }
        enc_in_mat = m_r_enc_in;
    }

    const Tensor* x_in_t  = &r_buf_a;
    const Tensor* x_out_t = &r_buf_b;
    MPSMatrix*    x_in_m  = m_r_buf_a;
    MPSMatrix*    x_out_m = m_r_buf_b;

    [gemm_r_enc encodeToCommandBuffer:cmd leftMatrix:enc_in_mat rightMatrix:m_W_enc resultMatrix:m_r_enc_pre];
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

    for (uint32_t l = 0; l < num_layers; ++l) {
        if (is_mlp()) {
            if (is_looped_mlp()) {
                for (uint32_t r = 0; r < loop_depth; ++r) {
                    const Tensor b_r = (r == 0u) ? layers[l].b_blk : tensor_row_slice(layers[l].b_loop, r - 1u, H);
                    const Tensor g_r = tensor_row_slice(layers[l].g_loop, r, H);
                    [gemm_r_blk encodeToCommandBuffer:cmd leftMatrix:x_in_m rightMatrix:m_W_blk[l] resultMatrix:m_r_blk_proj];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    BiasActParams bp{B, H, H, 1.0f};
                    [enc setBuffer:x_in_t->buf     offset:x_in_t->offset_bytes     atIndex:0];
                    [enc setBuffer:r_blk_proj.buf  offset:r_blk_proj.offset_bytes  atIndex:1];
                    [enc setBuffer:b_r.buf         offset:b_r.offset_bytes         atIndex:2];
                    [enc setBuffer:g_r.buf         offset:g_r.offset_bytes         atIndex:3];
                    [enc setBuffer:x_out_t->buf    offset:x_out_t->offset_bytes    atIndex:4];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                    dispatch_2d(enc, pso_loop_res_fwd, gw_h, B, 32u, 8u);
                    [enc endEncoding];
                    std::swap(x_in_t, x_out_t);
                    std::swap(x_in_m, x_out_m);
                }
                continue;
            }
            [gemm_r_blk encodeToCommandBuffer:cmd leftMatrix:x_in_m rightMatrix:m_W_blk[l] resultMatrix:m_r_blk_proj];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{B, H, H, 1.0f};
            [enc setBuffer:r_blk_proj.buf      offset:r_blk_proj.offset_bytes      atIndex:0];
            [enc setBuffer:layers[l].b_blk.buf offset:layers[l].b_blk.offset_bytes atIndex:1];
            [enc setBuffer:x_out_t->buf        offset:x_out_t->offset_bytes        atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            dispatch_2d(enc, pso_bias_silu_fwd, gw_h, B, 32u, 8u);
            [enc endEncoding];
        } else {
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
        }
        std::swap(x_in_t, x_out_t);
        std::swap(x_in_m, x_out_m);
    }

    return x_in_t;
}

const Tensor* PufferNet::encode_rollout_mlp_in_enc(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> obs_buf, size_t obs_offset
) const {
    const uint32_t B = rollout_B;
    const uint32_t H = hidden_size;
    id<MTLBuffer> w_buf = active_weights_buf();

    dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                           obs_buf, obs_offset,
                           w_buf, active_weight_offset(W_enc),
                           b_enc.buf, b_enc.offset_bytes,
                           r_buf_a.buf, r_buf_a.offset_bytes,
                           r_buf_a.buf, r_buf_a.offset_bytes,
                           B, H, enc_in_pad, 0u);

    const Tensor* x_in_t  = &r_buf_a;
    const Tensor* x_out_t = &r_buf_b;
    if (is_looped_mlp()) {
        const uint32_t gw_h = H >> 2u;
        for (uint32_t l = 0; l < num_layers; ++l) {
            for (uint32_t r = 0; r < loop_depth; ++r) {
                const Tensor b_r = (r == 0u) ? layers[l].b_blk : tensor_row_slice(layers[l].b_loop, r - 1u, H);
                const Tensor g_r = tensor_row_slice(layers[l].g_loop, r, H);
                dispatch_sgm_linear(enc, pso_sgm_linear,
                                    x_in_t->buf, x_in_t->offset_bytes,
                                    w_buf, active_weight_offset(layers[l].W_blk),
                                    b_r.buf, b_r.offset_bytes,
                                    r_blk_proj.buf, r_blk_proj.offset_bytes,
                                    B, H, H, 0u);
                BiasActParams bp{B, H, H, 1.0f};
                [enc setBuffer:x_in_t->buf    offset:x_in_t->offset_bytes    atIndex:0];
                [enc setBuffer:r_blk_proj.buf offset:r_blk_proj.offset_bytes atIndex:1];
                [enc setBuffer:b_r.buf        offset:b_r.offset_bytes        atIndex:2];
                [enc setBuffer:g_r.buf        offset:g_r.offset_bytes        atIndex:3];
                [enc setBuffer:x_out_t->buf   offset:x_out_t->offset_bytes   atIndex:4];
                [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                dispatch_2d(enc, pso_loop_res_fwd, gw_h, B, 32u, 8u);
                std::swap(x_in_t, x_out_t);
            }
        }
        return x_in_t;
    }
    for (uint32_t l = 0; l < num_layers; ++l) {
        dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                               x_in_t->buf, x_in_t->offset_bytes,
                               w_buf, active_weight_offset(layers[l].W_blk),
                               layers[l].b_blk.buf, layers[l].b_blk.offset_bytes,
                               x_out_t->buf, x_out_t->offset_bytes,
                               x_out_t->buf, x_out_t->offset_bytes,
                               B, H, H, 0u);
        std::swap(x_in_t, x_out_t);
    }
    return x_in_t;
}

void PufferNet::encode_rollout_mlp_fused_sample(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> obs_buf,  size_t obs_offset,
    id<MTLBuffer> rng_buf,  size_t rng_offset,
    id<MTLBuffer> act_buf,  size_t act_offset,
    id<MTLBuffer> lp_buf,   size_t lp_offset,
    id<MTLBuffer> val_buf,  size_t val_offset,
    id<MTLBuffer> mask_buf, size_t mask_offset,
    bool apply_obs_rms,
    bool use_action_mask,
    bool deterministic
) const {
    FusedRolloutParams fp{};
    fp.B           = rollout_B;
    fp.obs_dim     = obs_dim;
    fp.obs_dim_pad = obs_dim_pad;
    fp.num_layers  = num_layers;
    fp.loop_depth  = loop_depth;
    fp.use_obs_rms = apply_obs_rms ? 1u : 0u;
    fp.boot_only   = 0u;
    fp.w_enc_off   = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
    fp.b_enc_off   = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    for (uint32_t l = 0; l < num_layers && l < MAX_LAYERS; ++l) {
        fp.w_blk_off[l]  = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.b_blk_off[l]  = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
        fp.b_loop_off[l] = is_looped_mlp() ? static_cast<uint32_t>(layers[l].b_loop.offset_bytes >> 2u) : 0u;
        fp.g_loop_off[l] = is_looped_mlp() ? static_cast<uint32_t>(layers[l].g_loop.offset_bytes >> 2u) : 0u;
    }
    fp.w_act_off   = static_cast<uint32_t>(W_actor.offset_bytes  >> 2u);
    fp.b_act_off   = static_cast<uint32_t>(b_actor.offset_bytes  >> 2u);
    fp.w_crt_off   = static_cast<uint32_t>(W_critic.offset_bytes >> 2u);
    fp.b_crt_off   = static_cast<uint32_t>(b_critic.offset_bytes >> 2u);
    fp.log_std_off = static_cast<uint32_t>(log_std.offset_bytes  >> 2u);
    fp.w_enc_t_off = ext_w_f16_buf ? 0u : w_enc_t_f16_off;
    fp.w_blk_t_off = ext_w_f16_buf ? 0u : w_blk_t_f16_off;

    SampleParams sp{};
    sp.B               = rollout_B;
    sp.H               = hidden_size;
    sp.actor_out_dim   = actor_out_dim;
    sp.action_type     = act_spec.action_type;
    sp.action_branches = act_spec.action_branches;
    sp.deterministic   = deterministic ? 1u : 0u;
    sp.use_action_mask = use_action_mask ? 1u : 0u;
    sp.use_symlog      = use_symlog ? 1u : 0u;
    sp.skip_value      = has_critic_obs() ? 1u : 0u;
    for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) sp.branch_sizes[i] = act_spec.branch_sizes[i];

    [enc setBuffer:obs_buf                                            offset:obs_offset                                            atIndex:0];
    [enc setBuffer:(ext_w_f16_buf ? ext_w_f16_buf : weights_f16_arena.buf) offset:(ext_w_f16_buf ? ext_w_f16_off : 0u)             atIndex:1];
    [enc setBuffer:(ext_w_f32_buf ? ext_w_f32_buf : weights_arena.buf)     offset:(ext_w_f32_buf ? ext_w_f32_off : 0u)             atIndex:2];
    [enc setBuffer:(ext_rms_buf   ? ext_rms_buf   : rms_mean.buf)          offset:(ext_rms_buf   ? ext_rms_mean_off : rms_mean.offset_bytes)    atIndex:3];
    [enc setBuffer:(ext_rms_buf   ? ext_rms_buf   : rms_inv_std.buf)       offset:(ext_rms_buf   ? ext_rms_inv_off  : rms_inv_std.offset_bytes) atIndex:4];
    [enc setBuffer:rng_buf               offset:rng_offset               atIndex:5];
    [enc setBuffer:act_buf               offset:act_offset               atIndex:6];
    [enc setBuffer:lp_buf                offset:lp_offset                atIndex:7];
    [enc setBuffer:val_buf               offset:val_offset               atIndex:8];
    [enc setBuffer:mask_buf              offset:mask_offset              atIndex:9];
    [enc setBytes:&fp length:sizeof(fp) atIndex:10];
    [enc setBytes:&sp length:sizeof(sp) atIndex:11];
    if (hidden_size == 64u) {
        id<MTLComputePipelineState> pso = (!deterministic && !ext_w_f16_buf && pso_mlp_fused_h64_spec != nil)
                                              ? pso_mlp_fused_h64_spec
                                              : pso_mlp_fused_h64;
        dispatch_groups(enc, pso, (rollout_B + 63u) / 64u, 256u);
    } else {
        dispatch_groups(enc, pso_mlp_fused_h128, (rollout_B + 31u) / 32u, 256u);
    }
}

void PufferNet::encode_rollout_mlp_dual_sample(
    id<MTLComputeCommandEncoder> enc,
    const PufferNet& opp,
    id<MTLBuffer> obs_buf,  size_t obs_offset,
    id<MTLBuffer> rng_buf,  size_t rng_offset,
    id<MTLBuffer> act_buf,  size_t act_offset,
    id<MTLBuffer> lp_buf,   size_t lp_offset,
    id<MTLBuffer> val_buf,  size_t val_offset,
    id<MTLBuffer> mask_buf, size_t mask_offset,
    bool use_action_mask
) const {
    auto make_fp = [](const PufferNet& n) {
        FusedRolloutParams fp{};
        fp.B           = n.rollout_B;
        fp.obs_dim     = n.obs_dim;
        fp.obs_dim_pad = n.obs_dim_pad;
        fp.num_layers  = n.num_layers;
        fp.use_obs_rms = n.has_obs_rms ? 1u : 0u;
        fp.boot_only   = 0u;
        fp.w_enc_off   = static_cast<uint32_t>(n.W_enc.offset_bytes >> 2u);
        fp.b_enc_off   = static_cast<uint32_t>(n.b_enc.offset_bytes >> 2u);
        for (uint32_t l = 0; l < n.num_layers && l < MAX_LAYERS; ++l) {
            fp.w_blk_off[l] = static_cast<uint32_t>(n.layers[l].W_blk.offset_bytes >> 2u);
            fp.b_blk_off[l] = static_cast<uint32_t>(n.layers[l].b_blk.offset_bytes >> 2u);
        }
        fp.w_act_off   = static_cast<uint32_t>(n.W_actor.offset_bytes  >> 2u);
        fp.b_act_off   = static_cast<uint32_t>(n.b_actor.offset_bytes  >> 2u);
        fp.w_crt_off   = static_cast<uint32_t>(n.W_critic.offset_bytes >> 2u);
        fp.b_crt_off   = static_cast<uint32_t>(n.b_critic.offset_bytes >> 2u);
        fp.log_std_off = static_cast<uint32_t>(n.log_std.offset_bytes  >> 2u);
        return fp;
    };
    const FusedRolloutParams fp_net = make_fp(*this);
    const FusedRolloutParams fp_opp = make_fp(opp);

    SampleParams sp{};
    sp.B               = rollout_B;
    sp.H               = hidden_size;
    sp.actor_out_dim   = actor_out_dim;
    sp.action_type     = act_spec.action_type;
    sp.action_branches = act_spec.action_branches;
    sp.deterministic   = 0u;
    sp.use_action_mask = use_action_mask ? 1u : 0u;
    sp.use_symlog      = use_symlog ? 1u : 0u;
    sp.skip_value      = has_critic_obs() ? 1u : 0u;
    for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) sp.branch_sizes[i] = act_spec.branch_sizes[i];

    [enc setBuffer:obs_buf                                                        offset:obs_offset                                                        atIndex:0];
    [enc setBuffer:(ext_w_f16_buf     ? ext_w_f16_buf     : weights_f16_arena.buf) offset:(ext_w_f16_buf     ? ext_w_f16_off     : 0u)                     atIndex:1];
    [enc setBuffer:(ext_w_f32_buf     ? ext_w_f32_buf     : weights_arena.buf)     offset:(ext_w_f32_buf     ? ext_w_f32_off     : 0u)                     atIndex:2];
    [enc setBuffer:(ext_rms_buf       ? ext_rms_buf       : rms_mean.buf)          offset:(ext_rms_buf       ? ext_rms_mean_off  : rms_mean.offset_bytes)    atIndex:3];
    [enc setBuffer:(ext_rms_buf       ? ext_rms_buf       : rms_inv_std.buf)       offset:(ext_rms_buf       ? ext_rms_inv_off   : rms_inv_std.offset_bytes) atIndex:4];
    [enc setBuffer:rng_buf                                                        offset:rng_offset                                                        atIndex:5];
    [enc setBuffer:act_buf                                                        offset:act_offset                                                        atIndex:6];
    [enc setBuffer:lp_buf                                                         offset:lp_offset                                                         atIndex:7];
    [enc setBuffer:val_buf                                                        offset:val_offset                                                        atIndex:8];
    [enc setBuffer:mask_buf                                                       offset:mask_offset                                                       atIndex:9];
    [enc setBytes:&fp_net length:sizeof(fp_net) atIndex:10];
    [enc setBytes:&sp     length:sizeof(sp)     atIndex:11];
    [enc setBuffer:(opp.ext_w_f16_buf ? opp.ext_w_f16_buf : opp.weights_f16_arena.buf) offset:(opp.ext_w_f16_buf ? opp.ext_w_f16_off : 0u)                         atIndex:12];
    [enc setBuffer:(opp.ext_w_f32_buf ? opp.ext_w_f32_buf : opp.weights_arena.buf)     offset:(opp.ext_w_f32_buf ? opp.ext_w_f32_off : 0u)                         atIndex:13];
    [enc setBuffer:(opp.ext_rms_buf   ? opp.ext_rms_buf   : opp.rms_mean.buf)          offset:(opp.ext_rms_buf   ? opp.ext_rms_mean_off : opp.rms_mean.offset_bytes)    atIndex:14];
    [enc setBuffer:(opp.ext_rms_buf   ? opp.ext_rms_buf   : opp.rms_inv_std.buf)       offset:(opp.ext_rms_buf   ? opp.ext_rms_inv_off  : opp.rms_inv_std.offset_bytes) atIndex:15];
    [enc setBytes:&fp_opp length:sizeof(fp_opp) atIndex:16];

    const bool spec_ok = (pso_mlp_dual_h64_spec != nil) && (has_obs_rms == opp.has_obs_rms) &&
                         (num_layers == opp.num_layers) && (use_symlog == opp.use_symlog);
    id<MTLComputePipelineState> pso = spec_ok ? pso_mlp_dual_h64_spec : pso_mlp_dual_h64;
    dispatch_groups(enc, pso, 2u * ((rollout_B + 63u) / 64u), 256u);
}

void PufferNet::encode_rollout_mlp_fused_boot(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> obs_buf,     size_t obs_offset,
    id<MTLBuffer> out_val_buf, size_t out_val_offset,
    bool apply_obs_rms
) const {
    FusedRolloutParams fp{};
    fp.B           = rollout_B;
    fp.obs_dim     = obs_dim;
    fp.obs_dim_pad = obs_dim_pad;
    fp.num_layers  = num_layers;
    fp.loop_depth  = loop_depth;
    fp.use_obs_rms = apply_obs_rms ? 1u : 0u;
    fp.boot_only   = 1u;
    fp.w_enc_off   = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
    fp.b_enc_off   = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    for (uint32_t l = 0; l < num_layers && l < MAX_LAYERS; ++l) {
        fp.w_blk_off[l]  = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.b_blk_off[l]  = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
        fp.b_loop_off[l] = is_looped_mlp() ? static_cast<uint32_t>(layers[l].b_loop.offset_bytes >> 2u) : 0u;
        fp.g_loop_off[l] = is_looped_mlp() ? static_cast<uint32_t>(layers[l].g_loop.offset_bytes >> 2u) : 0u;
    }
    fp.w_act_off   = static_cast<uint32_t>(W_actor.offset_bytes  >> 2u);
    fp.b_act_off   = static_cast<uint32_t>(b_actor.offset_bytes  >> 2u);
    fp.w_crt_off   = static_cast<uint32_t>(W_critic.offset_bytes >> 2u);
    fp.b_crt_off   = static_cast<uint32_t>(b_critic.offset_bytes >> 2u);
    fp.log_std_off = static_cast<uint32_t>(log_std.offset_bytes  >> 2u);
    fp.w_enc_t_off = w_enc_t_f16_off;
    fp.w_blk_t_off = w_blk_t_f16_off;

    SampleParams sp{};
    sp.B             = rollout_B;
    sp.H             = hidden_size;
    sp.actor_out_dim = actor_out_dim;
    sp.use_symlog    = use_symlog ? 1u : 0u;

    [enc setBuffer:obs_buf               offset:obs_offset               atIndex:0];
    [enc setBuffer:weights_f16_arena.buf offset:0                        atIndex:1];
    [enc setBuffer:weights_arena.buf     offset:0                        atIndex:2];
    [enc setBuffer:rms_mean.buf          offset:rms_mean.offset_bytes    atIndex:3];
    [enc setBuffer:rms_inv_std.buf       offset:rms_inv_std.offset_bytes atIndex:4];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:5];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:6];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:7];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:8];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:9];
    [enc setBytes:&fp length:sizeof(fp) atIndex:10];
    [enc setBytes:&sp length:sizeof(sp) atIndex:11];
    if (hidden_size == 64u) {
        id<MTLComputePipelineState> pso = (pso_mlp_fused_h64_boot != nil) ? pso_mlp_fused_h64_boot : pso_mlp_fused_h64;
        dispatch_groups(enc, pso, (rollout_B + 63u) / 64u, 256u);
    } else {
        dispatch_groups(enc, pso_mlp_fused_h128, (rollout_B + 31u) / 32u, 256u);
    }
}

void PufferNet::encode_rollout_mingru_fused_sample(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> obs_buf,  size_t obs_offset,
    id<MTLBuffer> done_buf, size_t done_offset,
    id<MTLBuffer> h_in_buf, size_t h_in_base_offset, size_t h_layer_stride_bytes,
    id<MTLBuffer> h_out_buf, size_t h_out_base_offset,
    id<MTLBuffer> rng_buf,  size_t rng_offset,
    id<MTLBuffer> act_buf,  size_t act_offset,
    id<MTLBuffer> lp_buf,   size_t lp_offset,
    id<MTLBuffer> val_buf,  size_t val_offset,
    id<MTLBuffer> mask_buf, size_t mask_offset,
    bool apply_obs_rms,
    bool use_action_mask,
    bool deterministic
) const {
    FusedMinGRUParams fp{};
    fp.B              = rollout_B;
    fp.K              = enc_in_pad;
    fp.num_layers     = num_layers;
    fp.h_layer_stride = static_cast<uint32_t>(h_layer_stride_bytes / sizeof(uint16_t));
    fp.w_enc_off      = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
    fp.b_enc_off      = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    for (uint32_t l = 0; l < num_layers && l < MAX_LAYERS; ++l) {
        fp.w_blk_off[l] = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.b_blk_off[l] = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
    }
    fp.obs_dim     = obs_dim;
    fp.use_obs_rms = apply_obs_rms ? 1u : 0u;
    fp.boot_only   = 0u;
    fp.w_act_off   = static_cast<uint32_t>(W_actor.offset_bytes  >> 2u);
    fp.b_act_off   = static_cast<uint32_t>(b_actor.offset_bytes  >> 2u);
    fp.w_crt_off   = static_cast<uint32_t>(W_critic.offset_bytes >> 2u);
    fp.b_crt_off   = static_cast<uint32_t>(b_critic.offset_bytes >> 2u);
    fp.log_std_off = static_cast<uint32_t>(log_std.offset_bytes  >> 2u);
    fp.rms_norm    = rms_norm ? 1u : 0u;

    SampleParams sp{};
    sp.B               = rollout_B;
    sp.H               = hidden_size;
    sp.actor_out_dim   = actor_out_dim;
    sp.action_type     = act_spec.action_type;
    sp.action_branches = act_spec.action_branches;
    sp.deterministic   = deterministic ? 1u : 0u;
    sp.use_action_mask = use_action_mask ? 1u : 0u;
    sp.use_symlog      = use_symlog ? 1u : 0u;
    sp.skip_value      = has_critic_obs() ? 1u : 0u;
    sp.hl_gauss        = hl_gauss ? 1u : 0u;
    for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) sp.branch_sizes[i] = act_spec.branch_sizes[i];

    [enc setBuffer:obs_buf                                            offset:obs_offset                                            atIndex:0];
    [enc setBuffer:(ext_w_f16_buf ? ext_w_f16_buf : weights_f16_arena.buf) offset:(ext_w_f16_buf ? ext_w_f16_off : 0u)             atIndex:1];
    [enc setBuffer:(ext_w_f32_buf ? ext_w_f32_buf : weights_arena.buf)     offset:(ext_w_f32_buf ? ext_w_f32_off : 0u)             atIndex:2];
    [enc setBuffer:done_buf              offset:done_offset              atIndex:3];
    [enc setBuffer:h_in_buf              offset:h_in_base_offset         atIndex:4];
    [enc setBuffer:h_out_buf             offset:h_out_base_offset        atIndex:5];
    [enc setBuffer:(ext_rms_buf   ? ext_rms_buf   : rms_mean.buf)          offset:(ext_rms_buf   ? ext_rms_mean_off : rms_mean.offset_bytes)    atIndex:6];
    [enc setBuffer:(ext_rms_buf   ? ext_rms_buf   : rms_inv_std.buf)       offset:(ext_rms_buf   ? ext_rms_inv_off  : rms_inv_std.offset_bytes) atIndex:7];
    [enc setBuffer:rng_buf               offset:rng_offset               atIndex:8];
    [enc setBuffer:act_buf               offset:act_offset               atIndex:9];
    [enc setBuffer:lp_buf                offset:lp_offset                atIndex:10];
    [enc setBuffer:val_buf               offset:val_offset               atIndex:11];
    [enc setBuffer:mask_buf              offset:mask_offset              atIndex:12];
    [enc setBytes:&fp length:sizeof(fp) atIndex:13];
    [enc setBytes:&sp length:sizeof(sp) atIndex:14];
    dispatch_groups(enc, pso_mingru_fused_sample, (rollout_B + 63u) / 64u, 256u);
}

void PufferNet::encode_rollout_mingru_fused_boot(
    id<MTLComputeCommandEncoder> enc,
    id<MTLBuffer> obs_buf,     size_t obs_offset,
    id<MTLBuffer> done_buf,    size_t done_offset,
    id<MTLBuffer> h_in_buf,    size_t h_in_base_offset, size_t h_layer_stride_bytes,
    id<MTLBuffer> h_out_buf,   size_t h_out_base_offset,
    id<MTLBuffer> out_val_buf, size_t out_val_offset,
    bool apply_obs_rms
) const {
    FusedMinGRUParams fp{};
    fp.B              = rollout_B;
    fp.K              = enc_in_pad;
    fp.num_layers     = num_layers;
    fp.h_layer_stride = static_cast<uint32_t>(h_layer_stride_bytes / sizeof(uint16_t));
    fp.w_enc_off      = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
    fp.b_enc_off      = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    for (uint32_t l = 0; l < num_layers && l < MAX_LAYERS; ++l) {
        fp.w_blk_off[l] = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.b_blk_off[l] = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
    }
    fp.obs_dim     = obs_dim;
    fp.use_obs_rms = apply_obs_rms ? 1u : 0u;
    fp.boot_only   = 1u;
    fp.w_act_off   = static_cast<uint32_t>(W_actor.offset_bytes  >> 2u);
    fp.b_act_off   = static_cast<uint32_t>(b_actor.offset_bytes  >> 2u);
    fp.w_crt_off   = static_cast<uint32_t>(W_critic.offset_bytes >> 2u);
    fp.b_crt_off   = static_cast<uint32_t>(b_critic.offset_bytes >> 2u);
    fp.log_std_off = static_cast<uint32_t>(log_std.offset_bytes  >> 2u);
    fp.rms_norm    = rms_norm ? 1u : 0u;

    SampleParams sp{};
    sp.B             = rollout_B;
    sp.H             = hidden_size;
    sp.actor_out_dim = actor_out_dim;
    sp.use_symlog    = use_symlog ? 1u : 0u;
    sp.hl_gauss      = hl_gauss ? 1u : 0u;

    [enc setBuffer:obs_buf               offset:obs_offset               atIndex:0];
    [enc setBuffer:weights_f16_arena.buf offset:0                        atIndex:1];
    [enc setBuffer:weights_arena.buf     offset:0                        atIndex:2];
    [enc setBuffer:done_buf              offset:done_offset              atIndex:3];
    [enc setBuffer:h_in_buf              offset:h_in_base_offset         atIndex:4];
    [enc setBuffer:h_out_buf             offset:h_out_base_offset        atIndex:5];
    [enc setBuffer:rms_mean.buf          offset:rms_mean.offset_bytes    atIndex:6];
    [enc setBuffer:rms_inv_std.buf       offset:rms_inv_std.offset_bytes atIndex:7];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:8];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:9];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:10];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:11];
    [enc setBuffer:out_val_buf           offset:out_val_offset           atIndex:12];
    [enc setBytes:&fp length:sizeof(fp) atIndex:13];
    [enc setBytes:&sp length:sizeof(sp) atIndex:14];
    dispatch_groups(enc, pso_mingru_fused_sample, (rollout_B + 63u) / 64u, 256u);
}

void PufferNet::encode_rollout_heads_sample(
    id<MTLComputeCommandEncoder> enc,
    const Tensor* x_final,
    id<MTLBuffer> rng_buf,  size_t rng_offset,
    id<MTLBuffer> act_buf,  size_t act_offset,
    id<MTLBuffer> lp_buf,   size_t lp_offset,
    id<MTLBuffer> val_buf,  size_t val_offset,
    id<MTLBuffer> mask_buf, size_t mask_offset,
    bool use_action_mask,
    bool deterministic
) const {
    SampleParams sp{};
    sp.B               = rollout_B;
    sp.H               = hidden_size;
    sp.actor_out_dim   = actor_out_dim;
    sp.action_type     = act_spec.action_type;
    sp.action_branches = act_spec.action_branches;
    sp.deterministic   = deterministic ? 1u : 0u;
    sp.use_action_mask = use_action_mask ? 1u : 0u;
    sp.use_symlog      = use_symlog ? 1u : 0u;
    sp.skip_value      = has_critic_obs() ? 1u : 0u;
    for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) sp.branch_sizes[i] = act_spec.branch_sizes[i];

    id<MTLBuffer> w_buf = active_weights_buf();
    [enc setBuffer:x_final->buf offset:x_final->offset_bytes           atIndex:0];
    [enc setBuffer:w_buf        offset:active_weight_offset(W_actor)   atIndex:1];
    [enc setBuffer:b_actor.buf  offset:b_actor.offset_bytes            atIndex:2];
    [enc setBuffer:w_buf        offset:active_weight_offset(W_critic)  atIndex:3];
    [enc setBuffer:b_critic.buf offset:b_critic.offset_bytes           atIndex:4];
    [enc setBuffer:log_std.buf  offset:log_std.offset_bytes            atIndex:5];
    [enc setBuffer:rng_buf      offset:rng_offset                      atIndex:6];
    [enc setBuffer:act_buf      offset:act_offset                      atIndex:7];
    [enc setBuffer:lp_buf       offset:lp_offset                       atIndex:8];
    [enc setBuffer:val_buf      offset:val_offset                      atIndex:9];
    [enc setBytes:&sp length:sizeof(sp) atIndex:10];
    [enc setBuffer:mask_buf     offset:mask_offset                     atIndex:11];
    uint32_t groups = (rollout_B + 7u) / 8u;
    dispatch_groups(enc, pso_heads_sample, groups, 256u);
}

void PufferNet::encode_rollout_critic_boot(
    id<MTLComputeCommandEncoder> enc,
    const Tensor* x_final,
    id<MTLBuffer> out_val_buf, size_t out_val_offset
) const {
    SampleParams sp{};
    sp.B             = rollout_B;
    sp.H             = hidden_size;
    sp.actor_out_dim = actor_out_dim;
    sp.use_symlog    = use_symlog ? 1u : 0u;
    id<MTLBuffer> w_buf = active_weights_buf();
    [enc setBuffer:x_final->buf offset:x_final->offset_bytes          atIndex:0];
    [enc setBuffer:w_buf        offset:active_weight_offset(W_critic) atIndex:1];
    [enc setBuffer:b_critic.buf offset:b_critic.offset_bytes          atIndex:2];
    [enc setBuffer:out_val_buf  offset:out_val_offset                 atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    uint32_t groups = (rollout_B + 7u) / 8u;
    dispatch_groups(enc, pso_critic_boot, groups, 256u);
}

void PufferNet::encode_rollout_critic_ctde(
    id<MTLCommandBuffer> cmd,
    MPSMatrix* c_obs_mat,
    id<MTLBuffer> out_val_buf, size_t out_val_offset
) const {
    if (!has_critic_obs()) return;
    const uint32_t B = rollout_B;
    const uint32_t H = hidden_size;
    const uint32_t gw_h = use_fp16 ? (H >> 2u) : H;

    if (use_fp16) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLBuffer> w_buf = active_weights_buf();
        dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                               c_obs_mat.data, c_obs_mat.offset,
                               w_buf, active_weight_offset(W_c_fc1),
                               b_c_fc1.buf, b_c_fc1.offset_bytes,
                               r_c_h1.buf, r_c_h1.offset_bytes,
                               r_c_h1.buf, r_c_h1.offset_bytes,
                               B, H, critic_obs_pad, 0u);
        dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                               r_c_h1.buf, r_c_h1.offset_bytes,
                               w_buf, active_weight_offset(W_c_fc2),
                               b_c_fc2.buf, b_c_fc2.offset_bytes,
                               r_c_h2.buf, r_c_h2.offset_bytes,
                               r_c_h2.buf, r_c_h2.offset_bytes,
                               B, H, H, 0u);
        encode_rollout_critic_boot(enc, &r_c_h2, out_val_buf, out_val_offset);
        [enc endEncoding];
        return;
    }

    [gemm_r_c_fc1 encodeToCommandBuffer:cmd leftMatrix:c_obs_mat rightMatrix:m_W_c_fc1 resultMatrix:m_r_c_u1];
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{B, H, H, 1.0f};
        [enc setBuffer:r_c_u1.buf  offset:r_c_u1.offset_bytes  atIndex:0];
        [enc setBuffer:b_c_fc1.buf offset:b_c_fc1.offset_bytes atIndex:1];
        [enc setBuffer:r_c_h1.buf  offset:r_c_h1.offset_bytes  atIndex:2];
        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        dispatch_2d(enc, pso_bias_silu_fwd, gw_h, B, 32u, 8u);
        [enc endEncoding];
    }
    [gemm_r_c_fc2 encodeToCommandBuffer:cmd leftMatrix:m_r_c_h1 rightMatrix:m_W_c_fc2 resultMatrix:m_r_c_u2];
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bp{B, H, H, 1.0f};
        [enc setBuffer:r_c_u2.buf  offset:r_c_u2.offset_bytes  atIndex:0];
        [enc setBuffer:b_c_fc2.buf offset:b_c_fc2.offset_bytes atIndex:1];
        [enc setBuffer:r_c_h2.buf  offset:r_c_h2.offset_bytes  atIndex:2];
        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        dispatch_2d(enc, pso_bias_silu_fwd, gw_h, B, 32u, 8u);

        encode_rollout_critic_boot(enc, &r_c_h2, out_val_buf, out_val_offset);
        [enc endEncoding];
    }
}

// The training forward up to the heads as one dispatch (mingru_fused_train_fwd_h32_f16). Every tensor it reads or
// writes but the weights and the done flags is in the activation arena, so one buffer binding covers them.
void PufferNet::encode_fused_train_fwd(id<MTLComputeCommandEncoder> enc, const Tensor& mb_dones, bool do_critic) const {
    const auto halves = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(uint16_t)); };
    const uint32_t cur_MB  = cur_train_mb();
    const uint32_t h0_base = halves(t_h0_all);
    FusedTrainFwdParams fp{};
    fp.MB         = cur_MB;
    fp.T          = train_T;
    fp.K          = enc_in_pad;
    fp.num_layers = num_layers;
    fp.w_enc_off  = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
    fp.b_enc_off  = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    fp.obs_off    = halves(t_obs);
    fp.enc_u_off  = halves(t_enc_u);
    fp.do_critic  = do_critic ? 1u : 0u;
    fp.w_crt_off  = static_cast<uint32_t>(W_critic.offset_bytes >> 2u);
    fp.b_crt_off  = static_cast<uint32_t>(b_critic.offset_bytes >> 2u);
    fp.hl_gauss   = hl_gauss ? 1u : 0u;
    for (uint32_t l = 0; l <= num_layers; ++l) fp.x_off[l] = halves(t_layer_in[l]);
    for (uint32_t l = 0; l < num_layers; ++l) {
        fp.w_blk_off[l] = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.b_blk_off[l] = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
        fp.proj_off[l]  = halves(t_blk_proj[l]);
        fp.mg_off[l]    = halves(t_mg_out[l]);
        fp.h0_off[l]    = h0_base + l * cur_MB * hidden_size;
    }
    const ObsSource& src    = fused_obs_source;
    const bool       gather = src.obs != nil;
    fp.gather   = gather ? 1u : 0u;
    fp.src_envs = src.envs;
    const uint32_t seqs_per_group = 64u / train_T;
    [enc setBuffer:t_obs.buf             offset:0                     atIndex:0];
    [enc setBuffer:weights_f16_arena.buf offset:0                     atIndex:1];
    [enc setBuffer:weights_arena.buf     offset:0                     atIndex:2];
    [enc setBuffer:mb_dones.buf          offset:mb_dones.offset_bytes atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    // The kernel reads buffers 5 and 6 only when fp.gather is set; without a source they are bound to t_obs.
    [enc setBuffer:(gather ? src.obs : t_obs.buf)  offset:(gather ? src.obs_offset : 0)  atIndex:5];
    [enc setBuffer:(gather ? src.perm : t_obs.buf) offset:(gather ? src.perm_offset : 0) atIndex:6];
    [enc setBuffer:t_values.buf          offset:t_values.offset_bytes atIndex:7];
    dispatch_groups(enc, pso_mingru_fused_fwd, (cur_MB + seqs_per_group - 1u) / seqs_per_group, 256u);
    ++fused_dispatches;
}

// --fused-train-bwd: layer `layer`'s backward pass as one dispatch, then the sum of its threadgroups' partials into
// the layer's weight and bias gradients. `dy` is the gradient of the layer's output; `out` receives the gradient of
// its input (for layer 0, of the encoder's pre-activation).
void PufferNet::encode_fused_train_bwd(id<MTLComputeCommandEncoder> enc, uint32_t layer, const Tensor& dy,
                                       const Tensor& out, const Tensor& mb_dones, float scale) const {
    constexpr uint32_t kMaxPartials = 128u;  // what t_db_sk_partials holds, and plenty to keep every GPU core busy
    constexpr uint32_t kRowsPerTile = 64u;
    const auto halves = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(uint16_t)); };
    const uint32_t H             = hidden_size;
    const uint32_t cur_MB        = cur_train_mb();
    const uint32_t cur_N         = cur_train_n();
    const uint32_t seqs_per_tile = kRowsPerTile / train_T;
    const uint32_t tiles         = (cur_MB + seqs_per_tile - 1u) / seqs_per_tile;
    const uint32_t groups        = std::min(kMaxPartials, tiles);
    FusedTrainBwdParams fp{};
    fp.MB              = cur_MB;
    fp.T               = train_T;
    fp.tiles_per_group = (tiles + groups - 1u) / groups;
    fp.to_encoder      = (layer == 0u) ? 1u : 0u;
    fp.keep_d_proj     = fused_bwd_keep_d_proj ? 1u : 0u;
    fp.w_blk_off       = static_cast<uint32_t>(layers[layer].W_blk.offset_bytes >> 2u);
    fp.b_blk_off       = static_cast<uint32_t>(layers[layer].b_blk.offset_bytes >> 2u);
    fp.b_enc_off       = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    fp.dy_off          = halves(dy);
    fp.x_off           = halves(t_layer_in[layer]);
    fp.mg_off          = halves(t_mg_out[layer]);
    fp.proj_off        = halves(t_blk_proj[layer]);
    fp.h0_off          = halves(t_h0_all) + layer * cur_MB * H;
    fp.enc_u_off       = halves(t_enc_u);
    fp.out_off         = halves(out);
    fp.d_proj_off      = halves(t_d_blk_proj);
    const size_t h0_layer_bytes = static_cast<size_t>(cur_MB) * H * sizeof(float);
    [enc setBuffer:t_obs.buf             offset:0                             atIndex:0];
    [enc setBuffer:weights_f16_arena.buf offset:0                             atIndex:1];
    [enc setBuffer:weights_arena.buf     offset:0                             atIndex:2];
    [enc setBuffer:mb_dones.buf          offset:mb_dones.offset_bytes         atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc setBuffer:t_d_h0_all.buf        offset:t_d_h0_all.offset_bytes + layer * h0_layer_bytes atIndex:5];
    [enc setBuffer:t_dw_partials.buf     offset:t_dw_partials.offset_bytes    atIndex:6];
    [enc setBuffer:t_db_sk_partials.buf  offset:t_db_sk_partials.offset_bytes atIndex:7];
    dispatch_groups(enc, pso_mingru_fused_bwd, groups, 256u);

    const Tensor& dW = d_layers[layer].W_blk;
    const Tensor& db = d_layers[layer].b_blk;
    SgmDwParams sp{3u * H, H, cur_N, 3u * H, groups, 1u, scale, 0u};
    [enc setBuffer:t_dw_partials.buf    offset:t_dw_partials.offset_bytes    atIndex:0];
    [enc setBuffer:t_db_sk_partials.buf offset:t_db_sk_partials.offset_bytes atIndex:1];
    [enc setBuffer:dW.buf               offset:dW.offset_bytes               atIndex:2];
    [enc setBuffer:db.buf               offset:db.offset_bytes               atIndex:3];
    [enc setBytes:&sp length:sizeof(sp) atIndex:4];
    dispatch_1d(enc, pso_sgm_dw_red, 3u * H * H + 3u * H, 256u);
    ++fused_dispatches;
}

void PufferNet::encode_fast_train_fwd(id<MTLComputeCommandEncoder> enc, const Tensor& mb_dones, bool store_gates,
                                      bool do_critic, bool tile_top_x) const {
    const auto halves = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(uint16_t)); };
    const uint32_t cur_MB  = cur_train_mb();
    const uint32_t h0_base = halves(t_h0_all);
    FusedTrainFwdParams fp{};
    fp.MB          = cur_MB;
    fp.T           = train_T;
    fp.K           = enc_in_pad;
    fp.num_layers  = num_layers;
    fp.w_enc_off   = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
    fp.b_enc_off   = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    fp.obs_off     = halves(t_obs);
    fp.enc_u_off   = halves(t_enc_u);
    fp.store_gates = store_gates ? 1u : 0u;
    fp.do_critic   = do_critic ? 1u : 0u;
    fp.tile_top_x  = tile_top_x ? 1u : 0u;
    fp.w_crt_off   = static_cast<uint32_t>(W_critic.offset_bytes >> 2u);
    fp.b_crt_off   = static_cast<uint32_t>(b_critic.offset_bytes >> 2u);
    fp.hl_gauss    = hl_gauss ? 1u : 0u;
    for (uint32_t l = 0; l <= num_layers; ++l) fp.x_off[l] = halves(t_layer_in[l]);
    for (uint32_t l = 0; l < num_layers; ++l) {
        fp.w_blk_off[l] = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.b_blk_off[l] = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
        fp.proj_off[l]  = halves(t_blk_proj[l]);
        fp.mg_off[l]    = halves(t_mg_out[l]);
        fp.h0_off[l]    = h0_base + l * cur_MB * hidden_size;
    }
    const ObsSource& src    = fused_obs_source;
    const GaeSource& gsrc   = fused_gae_source;
    const bool       gather = src.obs != nil;
    const bool       do_gae = (gsrc.rewards != nil) && do_critic;
    fp.gather         = gather ? 1u : 0u;
    fp.src_envs       = gather ? src.envs : (do_gae ? gsrc.src_envs : 0u);
    fp.do_gae         = do_gae ? 1u : 0u;
    fp.gae_contiguous = gsrc.contiguous ? 1u : 0u;
    fp.clamp_rewards  = gsrc.clamp_rewards ? 1u : 0u;
    fp.gamma          = gsrc.gamma;
    fp.gae_lambda     = gsrc.gae_lambda;
    fp.rms_norm       = rms_norm ? 1u : 0u;
    const bool need_perm    = gather || (do_gae && !gsrc.contiguous);
    id<MTLBuffer> perm_buf  = gather ? src.perm        : (need_perm ? gsrc.perm        : t_obs.buf);
    const size_t  perm_off  = gather ? src.perm_offset : (need_perm ? gsrc.perm_offset : 0);
    const uint32_t seqs_per_group = 64u / train_T;
    [enc setBuffer:t_obs.buf             offset:0                     atIndex:0];
    [enc setBuffer:weights_f16_arena.buf offset:0                     atIndex:1];
    [enc setBuffer:weights_arena.buf     offset:0                     atIndex:2];
    [enc setBuffer:mb_dones.buf          offset:mb_dones.offset_bytes atIndex:3];
    [enc setBytes:&fp length:sizeof(fp) atIndex:4];
    [enc setBuffer:(gather ? src.obs : t_obs.buf) offset:(gather ? src.obs_offset : 0) atIndex:5];
    [enc setBuffer:perm_buf              offset:perm_off              atIndex:6];
    [enc setBuffer:t_values.buf          offset:t_values.offset_bytes atIndex:7];
    [enc setBuffer:(do_gae ? gsrc.rewards : t_values.buf) offset:(do_gae ? gsrc.rewards_offset : t_values.offset_bytes) atIndex:8];
    [enc setBuffer:(do_gae ? gsrc.adv     : t_values.buf) offset:(do_gae ? gsrc.adv_offset     : t_values.offset_bytes) atIndex:9];
    [enc setBuffer:(do_gae ? gsrc.ret     : t_values.buf) offset:(do_gae ? gsrc.ret_offset     : t_values.offset_bytes) atIndex:10];
    dispatch_groups(enc, pso_mingru_fast_fwd, (cur_MB + seqs_per_group - 1u) / seqs_per_group, 256u);
    ++fused_dispatches;
}

void PufferNet::encode_flash_fwd_heads_ppo(
    id<MTLComputeCommandEncoder> enc,
    const Tensor& sl_dones,
    const Tensor& sl_rewards,
    const Tensor& sl_h0,
    const Tensor& sl_actions,
    const Tensor& sl_logprobs,
    const Tensor& sl_values,
    const Tensor& sl_masks,
    const Tensor& sl_adv,
    const Tensor& sl_ret,
    id<MTLBuffer> metrics_buf,
    size_t metrics_off,
    const PpoLossParams& pp,
    bool gae_recompute,
    bool clamp_rewards,
    float gamma,
    float gae_lambda
) const {
    const auto halves = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(uint16_t)); };
    const uint32_t cur_MB        = cur_train_mb();
    const uint32_t seqs_per_tile = 64u / train_T;
    const uint32_t total_tiles   = (cur_MB + seqs_per_tile - 1u) / seqs_per_tile;
    const uint32_t groups        = std::min(80u, std::max(1u, total_tiles));
    const ZeroGatherSource& zg   = fused_zero_gather;
    const bool has_zg            = zg.obs != nil;

    FusedTrainFwdParams fp{};
    fp.MB              = cur_MB;
    fp.T               = train_T;
    fp.K               = enc_in_pad;
    fp.num_layers      = num_layers;
    fp.w_enc_off       = static_cast<uint32_t>(W_enc.offset_bytes >> 2u);
    fp.b_enc_off       = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    fp.obs_off         = halves(t_obs);
    fp.enc_u_off       = halves(t_enc_u);
    fp.store_gates     = 1u;
    fp.do_critic       = 1u;
    fp.tile_top_x      = 1u;
    fp.w_crt_off       = static_cast<uint32_t>(W_critic.offset_bytes >> 2u);
    fp.b_crt_off       = static_cast<uint32_t>(b_critic.offset_bytes >> 2u);
    fp.hl_gauss        = 0u;
    fp.gather          = has_zg ? 1u : 0u;
    fp.src_envs        = zg.src_envs;
    fp.do_gae          = gae_recompute ? 1u : 0u;
    fp.gae_contiguous  = zg.contiguous ? 1u : 0u;
    fp.clamp_rewards   = clamp_rewards ? 1u : 0u;
    fp.gamma           = gamma;
    fp.gae_lambda      = gae_lambda;
    fp.rms_norm        = rms_norm ? 1u : 0u;
    fp.skip_obs_write  = (has_zg && pso_sgm_dw_db_32x128_gather != nil && (enc_in_pad & 3u) == 0u) ? 1u : 0u;
    fp.perm_dones_h0   = 1u;
    fp.h0_src_stride   = zg.src_envs * hidden_size;
    fp.fuse_heads_loss = 1u;
    fp.d_cur_off       = halves((num_layers > 0u) ? t_d_cur : t_d_enc_u);
    fp.w_act_off       = static_cast<uint32_t>(W_actor.offset_bytes >> 2u);
    fp.b_act_off       = static_cast<uint32_t>(b_actor.offset_bytes >> 2u);
    fp.heads_groups    = groups;
    for (uint32_t l = 0; l <= num_layers; ++l) fp.x_off[l] = halves(t_layer_in[l]);
    for (uint32_t l = 0; l < num_layers; ++l) {
        fp.w_blk_off[l] = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.b_blk_off[l] = static_cast<uint32_t>(layers[l].b_blk.offset_bytes >> 2u);
        fp.proj_off[l]  = halves(t_blk_proj[l]);
        fp.mg_off[l]    = halves(t_mg_out[l]);
        fp.h0_off[l]    = halves(t_h0_all) + l * cur_MB * hidden_size;
    }

    id<MTLBuffer> perm_buf = (zg.perm != nil) ? zg.perm : t_obs.buf;
    const size_t  perm_off = (zg.perm != nil) ? zg.perm_offset : 0u;

    [enc setBuffer:t_obs.buf                 offset:0                         atIndex:0];
    [enc setBuffer:weights_f16_arena.buf     offset:0                         atIndex:1];
    [enc setBuffer:weights_arena.buf         offset:0                         atIndex:2];
    [enc setBuffer:sl_dones.buf              offset:sl_dones.offset_bytes     atIndex:3];
    [enc setBytes:&fp length:sizeof(fp)      atIndex:4];
    [enc setBuffer:(has_zg ? zg.obs : t_obs.buf) offset:(has_zg ? zg.obs_offset : 0u) atIndex:5];
    [enc setBuffer:perm_buf                  offset:perm_off                  atIndex:6];
    [enc setBuffer:sl_rewards.buf            offset:sl_rewards.offset_bytes   atIndex:7];
    [enc setBuffer:sl_h0.buf                 offset:sl_h0.offset_bytes        atIndex:8];
    [enc setBuffer:sl_actions.buf            offset:sl_actions.offset_bytes   atIndex:9];
    [enc setBuffer:sl_logprobs.buf           offset:sl_logprobs.offset_bytes  atIndex:10];
    [enc setBuffer:sl_values.buf             offset:sl_values.offset_bytes    atIndex:11];
    [enc setBuffer:sl_masks.buf              offset:sl_masks.offset_bytes     atIndex:12];
    [enc setBuffer:t_dw_partials.buf         offset:t_dw_partials.offset_bytes atIndex:13];
    [enc setBytes:&pp length:sizeof(pp)      atIndex:14];
    [enc setBuffer:sl_adv.buf                offset:sl_adv.offset_bytes       atIndex:15];
    [enc setBuffer:sl_ret.buf                offset:sl_ret.offset_bytes       atIndex:16];
    [enc setBuffer:metrics_buf               offset:metrics_off               atIndex:17];
    dispatch_groups(enc, pso_mingru_flash_fwd_heads, groups, 256u);

    FusedHeadsPpoParams fhp{};
    fhp.MB         = cur_MB;
    fhp.T          = train_T;
    fhp.groups     = groups;
    fhp.dw_act_off = static_cast<uint32_t>(dW_actor.offset_bytes  >> 2u);
    fhp.db_act_off = static_cast<uint32_t>(db_actor.offset_bytes  >> 2u);
    fhp.dw_crt_off = static_cast<uint32_t>(dW_critic.offset_bytes >> 2u);
    fhp.db_crt_off = static_cast<uint32_t>(db_critic.offset_bytes >> 2u);
    fhp.db_scale   = use_fp16 ? (1.0f / static_cast<float>(eff_train_n())) : 1.0f;
    [enc setBuffer:t_dw_partials.buf offset:t_dw_partials.offset_bytes atIndex:0];
    [enc setBuffer:grads_arena.buf   offset:0                          atIndex:1];
    [enc setBuffer:metrics_buf       offset:metrics_off                atIndex:2];
    [enc setBytes:&fhp length:sizeof(fhp) atIndex:3];
    [enc setBytes:&pp  length:sizeof(pp)  atIndex:4];
    dispatch_groups(enc, pso_mingru_heads_finalize, 1u, 256u);
    ++fused_dispatches;
}

void PufferNet::encode_fast_train_bwd_all(id<MTLComputeCommandEncoder> enc, const Tensor& mb_dones, float scale,
                                          bool /*gates_stored*/, bool dy_tiled) const {
    constexpr uint32_t kMaxPartials = 128u;
    constexpr uint32_t kRowsPerTile = 64u;
    const auto halves = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(uint16_t)); };
    const uint32_t H             = hidden_size;
    const uint32_t cur_MB        = cur_train_mb();
    const uint32_t h0_base       = halves(t_h0_all);
    const uint32_t seqs_per_tile = kRowsPerTile / train_T;
    const uint32_t tiles         = (cur_MB + seqs_per_tile - 1u) / seqs_per_tile;
    const ZeroGatherSource& zg   = fused_zero_gather;
    const bool     want_512      = (zg.dones != nil) || (std::getenv("MP_BWD_512") != nullptr);
    const bool     use_512       = want_512 && !use_bf16 && num_layers >= 1u && num_layers <= 4u &&
                                   pso_mingru_fast_bwd_all_512 != nil &&
                                   pso_mingru_fast_bwd_all_512.maxTotalThreadsPerThreadgroup >= 512u;
    const uint32_t groups        = use_512 ? std::min(20u, std::max(1u, (tiles + 1u) / 2u))
                                           : std::min(kMaxPartials, std::max(1u, tiles));
    const bool     perm_dh       = use_512 && (zg.dones != nil);

    FusedFlashBwdAllParams fp{};
    fp.MB             = cur_MB;
    fp.T              = train_T;
    fp.num_layers     = num_layers;
    fp.groups         = groups;
    fp.tiles          = tiles;
    fp.dy_time_major  = dy_tiled ? 0u : 1u;
    fp.dy_off         = halves(t_d_cur);
    fp.enc_u_off      = halves(t_enc_u);
    fp.out_off        = halves(t_d_enc_u);
    fp.b_enc_off      = static_cast<uint32_t>(b_enc.offset_bytes >> 2u);
    fp.rms_norm       = rms_norm ? 1u : 0u;
    fp.perm_dones_h0  = perm_dh ? 1u : 0u;
    fp.src_envs       = zg.src_envs;
    fp.h0_src_stride  = zg.src_envs * H;
    fp.gae_contiguous = zg.contiguous ? 1u : 0u;
    for (uint32_t l = 0; l < num_layers; ++l) {
        fp.w_blk_off[l] = static_cast<uint32_t>(layers[l].W_blk.offset_bytes >> 2u);
        fp.x_off[l]     = halves(t_layer_in[l]);
        fp.mg_off[l]    = halves(t_mg_out[l]);
        fp.proj_off[l]  = halves(t_blk_proj[l]);
        fp.h0_off[l]    = h0_base + l * cur_MB * H;
    }
    [enc setBuffer:t_obs.buf              offset:0                             atIndex:0];
    [enc setBuffer:weights_f16_arena.buf  offset:0                             atIndex:1];
    [enc setBuffer:weights_arena.buf      offset:0                             atIndex:2];
    [enc setBuffer:(perm_dh ? zg.dones : mb_dones.buf) offset:(perm_dh ? zg.dones_offset : mb_dones.offset_bytes) atIndex:3];
    [enc setBytes:&fp length:sizeof(fp)   atIndex:4];
    [enc setBuffer:t_d_h0_all.buf         offset:t_d_h0_all.offset_bytes       atIndex:5];
    [enc setBuffer:t_dw_partials.buf      offset:t_dw_partials.offset_bytes    atIndex:6];
    [enc setBuffer:t_db_sk_partials.buf   offset:t_db_sk_partials.offset_bytes atIndex:7];
    if (use_512) {
        id<MTLBuffer> pbuf = (zg.perm != nil) ? zg.perm : t_obs.buf;
        const size_t  poff = (zg.perm != nil) ? zg.perm_offset : 0u;
        id<MTLBuffer> hbuf = perm_dh ? zg.h0 : t_obs.buf;
        const size_t  hoff = perm_dh ? zg.h0_offset : 0u;
        [enc setBuffer:pbuf offset:poff atIndex:8];
        [enc setBuffer:hbuf offset:hoff atIndex:9];
        dispatch_groups(enc, pso_mingru_fast_bwd_all_512, groups, 512u);
    } else {
        dispatch_groups(enc, pso_mingru_fast_bwd_all, groups, 256u);
    }

    FusedBwdReduceAllParams rp{};
    rp.num_layers = num_layers;
    rp.groups     = groups;
    rp.scale      = scale;
    for (uint32_t l = 0; l < num_layers; ++l) {
        rp.d_w_off[l] = static_cast<uint32_t>(d_layers[l].W_blk.offset_bytes >> 2u);
        rp.d_b_off[l] = static_cast<uint32_t>(d_layers[l].b_blk.offset_bytes >> 2u);
    }
    [enc setBuffer:t_dw_partials.buf    offset:t_dw_partials.offset_bytes    atIndex:0];
    [enc setBuffer:t_db_sk_partials.buf offset:t_db_sk_partials.offset_bytes atIndex:1];
    [enc setBuffer:grads_arena.buf      offset:0                             atIndex:2];
    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
    dispatch_1d(enc, pso_mingru_bwd_red_all, num_layers * (3072u + 96u), 256u);
    ++fused_dispatches;
}

void PufferNet::encode_fused_heads_ppo_loss_bwd(
    id<MTLComputeCommandEncoder> enc,
    const Tensor& u_actions, const Tensor& u_logprobs, const Tensor& u_values,
    const Tensor& u_adv, const Tensor& u_ret, const Tensor& u_masks,
    id<MTLBuffer> metrics_buf, size_t metrics_off,
    const PpoLossParams& pp, bool write_logits
) const {
    constexpr uint32_t kMaxPartials = 128u;
    constexpr uint32_t kRowsPerTile = 64u;
    const auto halves = [](const Tensor& t) { return static_cast<uint32_t>(t.offset_bytes / sizeof(uint16_t)); };
    const uint32_t cur_MB        = cur_train_mb();
    const uint32_t seqs_per_tile = kRowsPerTile / train_T;
    const uint32_t tiles         = (cur_MB + seqs_per_tile - 1u) / seqs_per_tile;
    const uint32_t groups        = std::min(kMaxPartials, tiles);
    const bool     fast_scan     = fused_scan && can_fuse_fast_scan();

    FusedHeadsPpoParams fp{};
    fp.MB              = cur_MB;
    fp.T               = train_T;
    fp.groups          = groups;
    fp.tiles_per_group = (tiles + groups - 1u) / groups;
    fp.tile_x          = fast_scan ? 1u : 0u;
    fp.tile_dy         = (fast_scan && num_layers > 0u) ? 1u : 0u;
    fp.do_silu         = (num_layers == 0u) ? 1u : 0u;
    fp.write_logits    = write_logits ? 1u : 0u;
    fp.x_top_off       = halves(t_layer_in[num_layers]);
    fp.d_cur_off       = halves((num_layers == 0u) ? t_d_enc_u : t_d_cur);
    fp.enc_u_off       = halves(t_enc_u);
    fp.w_act_off       = static_cast<uint32_t>(W_actor.offset_bytes   >> 2u);
    fp.b_act_off       = static_cast<uint32_t>(b_actor.offset_bytes   >> 2u);
    fp.w_crt_off       = static_cast<uint32_t>(W_critic.offset_bytes  >> 2u);
    fp.b_crt_off       = static_cast<uint32_t>(b_critic.offset_bytes  >> 2u);
    fp.b_enc_off       = static_cast<uint32_t>(b_enc.offset_bytes     >> 2u);
    fp.dw_act_off      = static_cast<uint32_t>(dW_actor.offset_bytes  >> 2u);
    fp.db_act_off      = static_cast<uint32_t>(db_actor.offset_bytes  >> 2u);
    fp.dw_crt_off      = static_cast<uint32_t>(dW_critic.offset_bytes >> 2u);
    fp.db_crt_off      = static_cast<uint32_t>(db_critic.offset_bytes >> 2u);
    fp.db_scale        = use_fp16 ? (1.0f / static_cast<float>(eff_train_n())) : 1.0f;
    fp.hl_gauss        = hl_gauss ? 1u : 0u;

    [enc setBuffer:t_obs.buf             offset:0                         atIndex:0];
    [enc setBuffer:weights_f16_arena.buf offset:0                         atIndex:1];
    [enc setBuffer:weights_arena.buf     offset:0                         atIndex:2];
    [enc setBuffer:t_values.buf          offset:t_values.offset_bytes     atIndex:3];
    [enc setBuffer:u_actions.buf         offset:u_actions.offset_bytes    atIndex:4];
    [enc setBuffer:u_logprobs.buf        offset:u_logprobs.offset_bytes   atIndex:5];
    [enc setBuffer:u_values.buf          offset:u_values.offset_bytes     atIndex:6];
    [enc setBuffer:u_adv.buf             offset:u_adv.offset_bytes        atIndex:7];
    [enc setBuffer:u_ret.buf             offset:u_ret.offset_bytes        atIndex:8];
    [enc setBuffer:metrics_buf           offset:metrics_off               atIndex:9];
    [enc setBuffer:u_masks.buf           offset:u_masks.offset_bytes      atIndex:10];
    [enc setBuffer:t_dw_partials.buf     offset:t_dw_partials.offset_bytes atIndex:11];
    [enc setBuffer:t_logits.buf          offset:t_logits.offset_bytes     atIndex:12];
    [enc setBytes:&fp length:sizeof(fp) atIndex:13];
    [enc setBytes:&pp length:sizeof(pp) atIndex:14];
    dispatch_groups(enc, hl_gauss ? pso_mingru_heads_loss_bwd_hl : pso_mingru_heads_loss_bwd, groups, 256u);

    [enc setBuffer:t_dw_partials.buf offset:t_dw_partials.offset_bytes atIndex:0];
    [enc setBuffer:grads_arena.buf   offset:0                          atIndex:1];
    [enc setBuffer:metrics_buf       offset:metrics_off                atIndex:2];
    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
    [enc setBytes:&pp length:sizeof(pp) atIndex:4];
    dispatch_groups(enc, hl_gauss ? pso_mingru_heads_finalize_hl : pso_mingru_heads_finalize, 1u, 256u);
    ++fused_dispatches;
}

void PufferNet::encode_train_forward_in_enc(
    __strong id<MTLComputeCommandEncoder>& enc,
    id<MTLCommandBuffer> cmd,
    const Tensor& mb_dones,
    bool skip_heads
) const {
    const uint32_t N = cur_train_n();
    const uint32_t H = hidden_size;
    const uint32_t O = actor_out_dim;
    const uint32_t T_steps = total_mlp_steps();
    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;

    prof_begin_or_split(kprof, enc, cmd, "fwd_in");
    id<MTLBuffer> w_buf = active_weights_buf();

        if (conv.enabled()) {
            ConvParams cp1{N, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_dim_pad, 1u, 1.0f, 0u};
            [enc setBuffer:t_obs.buf    offset:t_obs.offset_bytes         atIndex:0];
            [enc setBuffer:w_buf        offset:active_weight_offset(W_c1) atIndex:1];
            [enc setBuffer:b_c1.buf     offset:b_c1.offset_bytes          atIndex:2];
            [enc setBuffer:t_c1_pre.buf offset:t_c1_pre.offset_bytes      atIndex:3];
            [enc setBuffer:t_c1_out.buf offset:t_c1_out.offset_bytes      atIndex:4];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
            dispatch_groups_2d(enc, pso_conv_fwd_sgm, (conv.c1 + 31u) / 32u, (N * conv.h1 * conv.w1 + 63u) / 64u, 256u, 1u);

            ConvParams cp2{N, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 1u, 1.0f, 0u};
            [enc setBuffer:t_c1_out.buf offset:t_c1_out.offset_bytes      atIndex:0];
            [enc setBuffer:w_buf        offset:active_weight_offset(W_c2) atIndex:1];
            [enc setBuffer:b_c2.buf     offset:b_c2.offset_bytes          atIndex:2];
            [enc setBuffer:t_c2_pre.buf offset:t_c2_pre.offset_bytes      atIndex:3];
            [enc setBuffer:t_c2_out.buf offset:t_c2_out.offset_bytes      atIndex:4];
            [enc setBytes:&cp2 length:sizeof(cp2) atIndex:5];
            dispatch_groups_2d(enc, pso_conv_fwd_sgm, (conv.c2 + 31u) / 32u, (N * conv.h2 * conv.w2 + 63u) / 64u, 256u, 1u);

            PackConvParams pcp{N, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in, obs_dim_pad, enc_in_pad, 0u, 0u};
            [enc setBuffer:t_c2_out.buf offset:t_c2_out.offset_bytes atIndex:0];
            [enc setBuffer:t_obs.buf    offset:t_obs.offset_bytes    atIndex:1];
            [enc setBuffer:t_enc_in.buf offset:t_enc_in.offset_bytes atIndex:2];
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
            dispatch_2d(enc, pso_pack_conv_flat, enc_in_pad, N, 32u, 8u);
        } else if (entity.enabled()) {
            const uint32_t K  = entity.max_entities;
            const uint32_t Dm = entity.embed_dim;
            const uint32_t NK = N * K;
            EntityParams ep{N, entity.ego_dim, entity.ego_pad(), K, entity.ent_dim, entity.ent_pad(),
                            Dm, entity.num_heads, entity.head_dim(), obs_dim_pad, enc_in_pad,
                            1.0f / std::sqrt(static_cast<float>(entity.head_dim()))};
            const bool live = ent_live_args != nil;
            if (live) {
                encode_live_objects(enc, *this, ep, LIVE_TRAIN, t_obs.buf, t_obs.offset_bytes, t_ego_in, t_ent_in, t_ent_mask,
                                    t_ent_h, t_ent_u);
            } else {
                [enc setBuffer:t_obs.buf      offset:t_obs.offset_bytes      atIndex:0];
                [enc setBuffer:t_ego_in.buf   offset:t_ego_in.offset_bytes   atIndex:1];
                [enc setBuffer:t_ent_in.buf   offset:t_ent_in.offset_bytes   atIndex:2];
                [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                dispatch_1d(enc, pso_ent_unpack, NK);

                dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                       t_ent_in.buf, t_ent_in.offset_bytes,
                                       w_buf, active_weight_offset(W_ent),
                                       b_ent.buf, b_ent.offset_bytes,
                                       t_ent_h.buf, t_ent_h.offset_bytes,
                                       t_ent_u.buf, t_ent_u.offset_bytes,
                                       NK, Dm, entity.ent_pad(), 1u);
            }
            const Tensor& t_eh = entity.self_attn ? t_ent_h1 : t_ent_h;
            if (entity.self_attn) {
                dispatch_sgm_linear(enc, pso_sgm_linear,
                                    t_ent_h.buf, t_ent_h.offset_bytes,
                                    w_buf, active_weight_offset(W_sa_qkv),
                                    b_sa_qkv.buf, b_sa_qkv.offset_bytes,
                                    t_sa_qkv.buf, t_sa_qkv.offset_bytes,
                                    NK, 3u * Dm, Dm, 0u);
                [enc setBuffer:t_sa_qkv.buf   offset:t_sa_qkv.offset_bytes   atIndex:0];
                [enc setBuffer:b_sa_qkv.buf   offset:b_sa_qkv.offset_bytes   atIndex:1];
                [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:2];
                [enc setBuffer:t_sa_ctx.buf   offset:t_sa_ctx.offset_bytes   atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                dispatch_groups(enc, pso_ent_sa_fwd, (N * entity.num_heads + 7u) / 8u, 256u);

                dispatch_sgm_linear_res_mask(enc, pso_sgm_lin_res_mask,
                                             t_sa_ctx.buf, t_sa_ctx.offset_bytes,
                                             w_buf, active_weight_offset(W_sa_out),
                                             b_sa_out.buf, b_sa_out.offset_bytes,
                                             t_ent_h.buf, t_ent_h.offset_bytes,
                                             t_ent_mask.buf, t_ent_mask.offset_bytes,
                                             t_ent_h1.buf, t_ent_h1.offset_bytes,
                                             NK, Dm, Dm);
            }
            dispatch_sgm_linear(enc, pso_sgm_linear,
                                t_ego_in.buf, t_ego_in.offset_bytes,
                                w_buf, active_weight_offset(W_q),
                                b_q.buf, b_q.offset_bytes,
                                t_q_raw.buf, t_q_raw.offset_bytes,
                                N, Dm, entity.ego_pad(), 0u);
            if (live) {
                encode_live_kv(enc, *this, LIVE_TRAIN, t_eh, t_kv_raw);
            } else {
                dispatch_sgm_linear(enc, pso_sgm_linear,
                                    t_eh.buf, t_eh.offset_bytes,
                                    w_buf, active_weight_offset(W_kv),
                                    b_kv.buf, b_kv.offset_bytes,
                                    t_kv_raw.buf, t_kv_raw.offset_bytes,
                                    NK, 2u * Dm, Dm, 0u);
            }

            [enc setBuffer:t_ego_in.buf   offset:t_ego_in.offset_bytes   atIndex:0];
            [enc setBuffer:t_eh.buf       offset:t_eh.offset_bytes       atIndex:1];
            [enc setBuffer:t_q_raw.buf    offset:t_q_raw.offset_bytes    atIndex:2];
            [enc setBuffer:b_q.buf        offset:b_q.offset_bytes        atIndex:3];
            [enc setBuffer:t_kv_raw.buf   offset:t_kv_raw.offset_bytes   atIndex:4];
            [enc setBuffer:b_kv.buf       offset:b_kv.offset_bytes       atIndex:5];
            [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:6];
            [enc setBuffer:t_enc_in.buf   offset:t_enc_in.offset_bytes   atIndex:7];
            [enc setBytes:&ep length:sizeof(ep) atIndex:8];
            dispatch_1d(enc, live ? pso_ent_mha_fwd_live : pso_ent_mha_fwd, N * (Dm >> 2u));
        }

        // --fused-scan / --fused-train-fwd: the encoder and every layer in one dispatch.
        const bool fast_scan = fused_scan && can_fuse_fast_scan();
        const bool fused_fwd = fast_scan || (fused_train_fwd && can_fuse_train_fwd());
        if (fast_scan) encode_fast_train_fwd(enc, mb_dones, true, skip_heads, skip_heads);
        else if (fused_fwd) encode_fused_train_fwd(enc, mb_dones, skip_heads);

        const Tensor& enc_in_t = (conv.enabled() || entity.enabled()) ? t_enc_in : t_obs;
        if (!fused_fwd) {
            dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                   enc_in_t.buf, enc_in_t.offset_bytes,
                                   w_buf, active_weight_offset(W_enc),
                                   b_enc.buf, b_enc.offset_bytes,
                                   t_layer_in[0].buf, t_layer_in[0].offset_bytes,
                                   t_enc_u.buf, t_enc_u.offset_bytes,
                                   N, H, enc_in_pad, 1u);
        }

        for (uint32_t l = 0; l < (fused_fwd ? 0u : num_layers); ++l) {
            if (is_mlp()) {
                if (is_looped_mlp()) {
                    for (uint32_t r = 0; r < loop_depth; ++r) {
                        const uint32_t s = l * loop_depth + r;
                        const Tensor b_r = (r == 0u) ? layers[l].b_blk : tensor_row_slice(layers[l].b_loop, r - 1u, H);
                        const Tensor g_r = tensor_row_slice(layers[l].g_loop, r, H);
                        dispatch_sgm_linear(enc, pso_sgm_linear,
                                            t_layer_in[s].buf, t_layer_in[s].offset_bytes,
                                            w_buf, active_weight_offset(layers[l].W_blk),
                                            b_r.buf, b_r.offset_bytes,
                                            t_blk_proj[s].buf, t_blk_proj[s].offset_bytes,
                                            N, H, H, 0u);
                        BiasActParams bp{N, H, H, 1.0f};
                        [enc setBuffer:t_layer_in[s].buf     offset:t_layer_in[s].offset_bytes     atIndex:0];
                        [enc setBuffer:t_blk_proj[s].buf     offset:t_blk_proj[s].offset_bytes     atIndex:1];
                        [enc setBuffer:b_r.buf               offset:b_r.offset_bytes               atIndex:2];
                        [enc setBuffer:g_r.buf               offset:g_r.offset_bytes               atIndex:3];
                        [enc setBuffer:t_layer_in[s + 1].buf offset:t_layer_in[s + 1].offset_bytes atIndex:4];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                        dispatch_2d(enc, pso_loop_res_fwd, gw_silu, N, 32u, 8u);
                    }
                } else {
                    dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                           t_layer_in[l].buf, t_layer_in[l].offset_bytes,
                                           w_buf, active_weight_offset(layers[l].W_blk),
                                           layers[l].b_blk.buf, layers[l].b_blk.offset_bytes,
                                           t_layer_in[l + 1].buf, t_layer_in[l + 1].offset_bytes,
                                           t_blk_proj[l].buf, t_blk_proj[l].offset_bytes,
                                           N, H, H, 1u);
                }
            } else {
                prof_split(kprof, enc, cmd, "fwd_gemm");
                dispatch_sgm_linear(enc, pso_sgm_linear,
                                    t_layer_in[l].buf, t_layer_in[l].offset_bytes,
                                    w_buf, active_weight_offset(layers[l].W_blk),
                                    layers[l].b_blk.buf, layers[l].b_blk.offset_bytes,
                                    t_blk_proj[l].buf, t_blk_proj[l].offset_bytes,
                                    N, 3u * H, H, 0u);

                prof_split(kprof, enc, cmd, "fwd_scan");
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
            }
        }

        // Actor & Critic Heads (+ optional CTDE MLP) -> FP32 logits & values with fused bias in ONE DRAM pass!
        if (!skip_heads) {
            prof_split(kprof, enc, cmd, "fwd_heads");
            if (has_critic_obs()) {
                dispatch_heads_train_fwd(enc, pso_heads_train_fwd,
                                         t_layer_in[T_steps], w_buf, active_weight_offset(W_actor), b_actor,
                                         active_weight_offset(W_critic), b_critic, t_logits, t_values,
                                         N, H, O, 0u);
                dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                       t_c_obs.buf, t_c_obs.offset_bytes,
                                       w_buf, active_weight_offset(W_c_fc1),
                                       b_c_fc1.buf, b_c_fc1.offset_bytes,
                                       t_c_h1.buf, t_c_h1.offset_bytes,
                                       t_c_u1.buf, t_c_u1.offset_bytes,
                                       N, H, critic_obs_pad, 1u);
                dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                       t_c_h1.buf, t_c_h1.offset_bytes,
                                       w_buf, active_weight_offset(W_c_fc2),
                                       b_c_fc2.buf, b_c_fc2.offset_bytes,
                                       t_c_h2.buf, t_c_h2.offset_bytes,
                                       t_c_u2.buf, t_c_u2.offset_bytes,
                                       N, H, H, 1u);
                dispatch_heads_train_fwd(enc, pso_heads_train_fwd,
                                         t_c_h2, w_buf, active_weight_offset(W_actor), b_actor,
                                         active_weight_offset(W_critic), b_critic, t_logits, t_values,
                                         N, H, 0u, 1u);
            } else {
                dispatch_heads_train_fwd(enc, pso_heads_train_fwd,
                                         t_layer_in[T_steps], w_buf, active_weight_offset(W_actor), b_actor,
                                         active_weight_offset(W_critic), b_critic, t_logits, t_values,
                                         N, H, O, 1u);
            }
        }
}

void PufferNet::encode_train_forward(
    id<MTLCommandBuffer> cmd,
    const Tensor& mb_dones
) const {
    if (can_single_enc_train()) {
        id<MTLComputeCommandEncoder> enc = nil;
        encode_train_forward_in_enc(enc, cmd, mb_dones, false);
        [enc endEncoding];
        return;
    }
    const uint32_t N = train_N;
    const uint32_t H = hidden_size;
    const uint32_t O = actor_out_dim;
    const uint32_t T_steps = total_mlp_steps();
    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;

    // 0. Optional Spatial Conv2D Front-End (Training: write_pre = 1)
    MPSMatrix* enc_in_mat = m_t_obs;
    if (conv.enabled() && conv_use_mps) {
        const uint32_t tM1 = N * conv.h1 * conv.w1;
        const uint32_t tM2 = N * conv.h2 * conv.w2;
        const uint32_t gw_c1 = use_fp16 ? (conv.c1 >> 2u) : conv.c1;
        const uint32_t gw_c2 = use_fp16 ? (conv.c2 >> 2u) : conv.c2;
        const uint32_t tx_c1 = std::min(32u, gw_c1), ty_c1 = 256u / std::max(1u, tx_c1);
        const uint32_t tx_c2 = std::min(32u, gw_c2), ty_c2 = 256u / std::max(1u, tx_c2);
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            ConvParams cp1{N, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_dim_pad, 1u, 1.0f, conv.k1_pad()};
            [enc setBuffer:t_obs.buf      offset:t_obs.offset_bytes      atIndex:0];
            [enc setBuffer:t_conv_col.buf offset:t_conv_col.offset_bytes atIndex:1];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:2];
            uint32_t tx = std::min(32u, conv.k1_pad()), ty = 256u / std::max(1u, tx);
            dispatch_2d(enc, pso_im2col_nchw, conv.k1_pad(), tM1, tx, ty);
            [enc endEncoding];
        }
        [gemm_t_c1_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_col1 rightMatrix:m_W_c1 resultMatrix:m_t_c1_pre];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp1{tM1, conv.c1, conv.c1, 1.0f};
            [enc setBuffer:t_c1_pre.buf offset:t_c1_pre.offset_bytes atIndex:0];
            [enc setBuffer:b_c1.buf     offset:b_c1.offset_bytes     atIndex:1];
            [enc setBuffer:t_c1_out.buf offset:t_c1_out.offset_bytes atIndex:2];
            [enc setBytes:&bp1 length:sizeof(bp1) atIndex:3];
            dispatch_2d(enc, pso_bias_silu_fwd, gw_c1, tM1, tx_c1, ty_c1);

            ConvParams cp2{N, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 1u, 1.0f, conv.k2_pad()};
            [enc setBuffer:t_c1_out.buf   offset:t_c1_out.offset_bytes   atIndex:0];
            [enc setBuffer:t_conv_col.buf offset:t_conv_col.offset_bytes atIndex:1];
            [enc setBytes:&cp2 length:sizeof(cp2) atIndex:2];
            dispatch_2d(enc, pso_im2col_nhwc, conv.k2_pad(), tM2, 32u, 8u);
            [enc endEncoding];
        }
        [gemm_t_c2_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_col2 rightMatrix:m_W_c2 resultMatrix:m_t_c2_pre];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp2{tM2, conv.c2, conv.c2, 1.0f};
            [enc setBuffer:t_c2_pre.buf offset:t_c2_pre.offset_bytes atIndex:0];
            [enc setBuffer:b_c2.buf     offset:b_c2.offset_bytes     atIndex:1];
            [enc setBuffer:t_c2_out.buf offset:t_c2_out.offset_bytes atIndex:2];
            [enc setBytes:&bp2 length:sizeof(bp2) atIndex:3];
            dispatch_2d(enc, pso_bias_silu_fwd, gw_c2, tM2, tx_c2, ty_c2);

            PackConvParams pcp{N, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in,
                               obs_dim_pad, enc_in_pad, conv.c2 << 1u, conv.h2 * conv.w2};
            [enc setBuffer:t_c2_out.buf offset:t_c2_out.offset_bytes atIndex:0];
            [enc setBuffer:t_obs.buf    offset:t_obs.offset_bytes    atIndex:1];
            [enc setBuffer:t_enc_in.buf offset:t_enc_in.offset_bytes atIndex:2];
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
            dispatch_2d(enc, pso_pack_conv_nhwc, enc_in_pad, N, 32u, 8u);
            [enc endEncoding];
        }
        enc_in_mat = m_t_enc_in;
    } else if (conv.enabled()) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLBuffer> w_buf = active_weights_buf();

        ConvParams cp1{N, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_dim_pad, 1u, 1.0f, 0u};
        [enc setBuffer:t_obs.buf    offset:t_obs.offset_bytes         atIndex:0];
        [enc setBuffer:w_buf        offset:active_weight_offset(W_c1) atIndex:1];
        [enc setBuffer:b_c1.buf     offset:b_c1.offset_bytes          atIndex:2];
        [enc setBuffer:t_c1_pre.buf offset:t_c1_pre.offset_bytes      atIndex:3];
        [enc setBuffer:t_c1_out.buf offset:t_c1_out.offset_bytes      atIndex:4];
        [enc setBytes:&cp1 length:sizeof(cp1) atIndex:5];
        if (conv.c_in * (conv.h_in + 2u) * (conv.w_in + 2u) <= 4096u) {
            dispatch_groups(enc, pso_conv_fwd_tiled, N, 128u);
        } else {
            dispatch_1d(enc, pso_conv_fwd, N * conv.c1_out_elems());
        }

        ConvParams cp2{N, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 1u, 1.0f, 0u};
        [enc setBuffer:t_c1_out.buf offset:t_c1_out.offset_bytes      atIndex:0];
        [enc setBuffer:w_buf        offset:active_weight_offset(W_c2) atIndex:1];
        [enc setBuffer:b_c2.buf     offset:b_c2.offset_bytes          atIndex:2];
        [enc setBuffer:t_c2_pre.buf offset:t_c2_pre.offset_bytes      atIndex:3];
        [enc setBuffer:t_c2_out.buf offset:t_c2_out.offset_bytes      atIndex:4];
        [enc setBytes:&cp2 length:sizeof(cp2) atIndex:5];
        if (conv.c1 * (conv.h1 + 2u) * (conv.w1 + 2u) <= 4096u) {
            dispatch_groups(enc, pso_conv_fwd_tiled, N, 128u);
        } else {
            dispatch_1d(enc, pso_conv_fwd, N * conv.c2_out_elems());
        }

        PackConvParams pcp{N, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in, obs_dim_pad, enc_in_pad, 0u, 0u};
        [enc setBuffer:t_c2_out.buf offset:t_c2_out.offset_bytes atIndex:0];
        [enc setBuffer:t_obs.buf    offset:t_obs.offset_bytes    atIndex:1];
        [enc setBuffer:t_enc_in.buf offset:t_enc_in.offset_bytes atIndex:2];
        [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
        dispatch_2d(enc, pso_pack_conv_flat, enc_in_pad, N, 32u, 8u);
        [enc endEncoding];
        enc_in_mat = m_t_enc_in;
    } else if (entity.enabled()) {
        const uint32_t K  = entity.max_entities;
        const uint32_t Dm = entity.embed_dim;
        const uint32_t NK = N * K;
        EntityParams ep{N, entity.ego_dim, entity.ego_pad(), K, entity.ent_dim, entity.ent_pad(),
                        Dm, entity.num_heads, entity.head_dim(), obs_dim_pad, enc_in_pad,
                        1.0f / std::sqrt(static_cast<float>(entity.head_dim()))};
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:t_obs.buf      offset:t_obs.offset_bytes      atIndex:0];
            [enc setBuffer:t_ego_in.buf   offset:t_ego_in.offset_bytes   atIndex:1];
            [enc setBuffer:t_ent_in.buf   offset:t_ent_in.offset_bytes   atIndex:2];
            [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            dispatch_1d(enc, pso_ent_unpack, NK);
            if (use_fp16) {
                dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                       t_ent_in.buf, t_ent_in.offset_bytes,
                                       active_weights_buf(), active_weight_offset(W_ent),
                                       b_ent.buf, b_ent.offset_bytes,
                                       t_ent_h.buf, t_ent_h.offset_bytes,
                                       t_ent_u.buf, t_ent_u.offset_bytes,
                                       NK, Dm, entity.ent_pad(), 1u);
            }
            [enc endEncoding];
        }
        if (!use_fp16) {
            [gemm_t_ent_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_ent_in rightMatrix:m_W_ent resultMatrix:m_t_ent_u];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{NK, Dm, Dm, 1.0f};
            [enc setBuffer:t_ent_u.buf offset:t_ent_u.offset_bytes atIndex:0];
            [enc setBuffer:b_ent.buf   offset:b_ent.offset_bytes   atIndex:1];
            [enc setBuffer:t_ent_h.buf offset:t_ent_h.offset_bytes atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            uint32_t tx = std::min(32u, Dm), ty = 256u / std::max(1u, tx);
            dispatch_2d(enc, pso_bias_silu_fwd, Dm, NK, tx, ty);
            [enc endEncoding];
        }
        if (entity.self_attn) {
            [gemm_t_sa_qkv_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_ent_h rightMatrix:m_W_sa_qkv resultMatrix:m_t_sa_qkv];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:t_sa_qkv.buf   offset:t_sa_qkv.offset_bytes   atIndex:0];
                [enc setBuffer:b_sa_qkv.buf   offset:b_sa_qkv.offset_bytes   atIndex:1];
                [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:2];
                [enc setBuffer:t_sa_ctx.buf   offset:t_sa_ctx.offset_bytes   atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                dispatch_groups(enc, pso_ent_sa_fwd, (N * entity.num_heads + 7u) / 8u, 256u);
                [enc endEncoding];
            }
            [gemm_t_sa_out_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_sa_ctx rightMatrix:m_W_sa_out resultMatrix:m_t_sa_out];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:t_ent_h.buf    offset:t_ent_h.offset_bytes    atIndex:0];
                [enc setBuffer:t_sa_out.buf   offset:t_sa_out.offset_bytes   atIndex:1];
                [enc setBuffer:b_sa_out.buf   offset:b_sa_out.offset_bytes   atIndex:2];
                [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:3];
                [enc setBuffer:t_ent_h1.buf   offset:t_ent_h1.offset_bytes   atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                dispatch_1d(enc, pso_ent_sa_res, NK * (Dm >> 2u));
                [enc endEncoding];
            }
        }
        const Tensor& t_eh = entity.self_attn ? t_ent_h1 : t_ent_h;
        MPSMatrix*    m_eh = entity.self_attn ? m_t_ent_h1 : m_t_ent_h;
        [gemm_t_q_fwd  encodeToCommandBuffer:cmd leftMatrix:m_t_ego_in rightMatrix:m_W_q  resultMatrix:m_t_q_raw];
        [gemm_t_kv_fwd encodeToCommandBuffer:cmd leftMatrix:m_eh       rightMatrix:m_W_kv resultMatrix:m_t_kv_raw];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:t_ego_in.buf   offset:t_ego_in.offset_bytes   atIndex:0];
            [enc setBuffer:t_eh.buf       offset:t_eh.offset_bytes       atIndex:1];
            [enc setBuffer:t_q_raw.buf    offset:t_q_raw.offset_bytes    atIndex:2];
            [enc setBuffer:b_q.buf        offset:b_q.offset_bytes        atIndex:3];
            [enc setBuffer:t_kv_raw.buf   offset:t_kv_raw.offset_bytes   atIndex:4];
            [enc setBuffer:b_kv.buf       offset:b_kv.offset_bytes       atIndex:5];
            [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:6];
            [enc setBuffer:t_enc_in.buf   offset:t_enc_in.offset_bytes   atIndex:7];
            [enc setBytes:&ep length:sizeof(ep) atIndex:8];
            dispatch_1d(enc, pso_ent_mha_fwd, N * (Dm >> 2u));
            [enc endEncoding];
        }
        enc_in_mat = m_t_enc_in;
    }

    // 1. Encoder + 2. Stacked Blocks (MLP / Looped-MLP or MinGRU+Highway)
    if (use_fp16 && is_mlp()) {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLBuffer> w_buf = active_weights_buf();
        const Tensor& enc_in_t = (conv.enabled() || entity.enabled()) ? t_enc_in : t_obs;
        dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                               enc_in_t.buf, enc_in_t.offset_bytes,
                               w_buf, active_weight_offset(W_enc),
                               b_enc.buf, b_enc.offset_bytes,
                               t_layer_in[0].buf, t_layer_in[0].offset_bytes,
                               t_enc_u.buf, t_enc_u.offset_bytes,
                               N, H, enc_in_pad, 1u);
        if (is_looped_mlp()) {
            for (uint32_t l = 0; l < num_layers; ++l) {
                for (uint32_t r = 0; r < loop_depth; ++r) {
                    const uint32_t s = l * loop_depth + r;
                    const Tensor b_r = (r == 0u) ? layers[l].b_blk : tensor_row_slice(layers[l].b_loop, r - 1u, H);
                    const Tensor g_r = tensor_row_slice(layers[l].g_loop, r, H);
                    dispatch_sgm_linear(enc, pso_sgm_linear,
                                        t_layer_in[s].buf, t_layer_in[s].offset_bytes,
                                        w_buf, active_weight_offset(layers[l].W_blk),
                                        b_r.buf, b_r.offset_bytes,
                                        t_blk_proj[s].buf, t_blk_proj[s].offset_bytes,
                                        N, H, H, 0u);
                    BiasActParams bp{N, H, H, 1.0f};
                    [enc setBuffer:t_layer_in[s].buf     offset:t_layer_in[s].offset_bytes     atIndex:0];
                    [enc setBuffer:t_blk_proj[s].buf     offset:t_blk_proj[s].offset_bytes     atIndex:1];
                    [enc setBuffer:b_r.buf               offset:b_r.offset_bytes               atIndex:2];
                    [enc setBuffer:g_r.buf               offset:g_r.offset_bytes               atIndex:3];
                    [enc setBuffer:t_layer_in[s + 1].buf offset:t_layer_in[s + 1].offset_bytes atIndex:4];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                    dispatch_2d(enc, pso_loop_res_fwd, gw_silu, N, 32u, 8u);
                }
            }
        } else {
            for (uint32_t l = 0; l < num_layers; ++l) {
                dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                       t_layer_in[l].buf, t_layer_in[l].offset_bytes,
                                       w_buf, active_weight_offset(layers[l].W_blk),
                                       layers[l].b_blk.buf, layers[l].b_blk.offset_bytes,
                                       t_layer_in[l + 1].buf, t_layer_in[l + 1].offset_bytes,
                                       t_blk_proj[l].buf, t_blk_proj[l].offset_bytes,
                                       N, H, H, 1u);
            }
        }
        [enc endEncoding];
    } else {
        if (use_fp16) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            const Tensor& enc_in_t = (conv.enabled() || entity.enabled()) ? t_enc_in : t_obs;
            dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                   enc_in_t.buf, enc_in_t.offset_bytes,
                                   active_weights_buf(), active_weight_offset(W_enc),
                                   b_enc.buf, b_enc.offset_bytes,
                                   t_layer_in[0].buf, t_layer_in[0].offset_bytes,
                                   t_enc_u.buf, t_enc_u.offset_bytes,
                                   N, H, enc_in_pad, 1u);
            [enc endEncoding];
        } else {
            [gemm_t_enc_fwd encodeToCommandBuffer:cmd leftMatrix:enc_in_mat rightMatrix:m_W_enc resultMatrix:m_t_enc_u];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{N, H, H, 1.0f};
            [enc setBuffer:t_enc_u.buf       offset:t_enc_u.offset_bytes       atIndex:0];
            [enc setBuffer:b_enc.buf         offset:b_enc.offset_bytes         atIndex:1];
            [enc setBuffer:t_layer_in[0].buf offset:t_layer_in[0].offset_bytes atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            dispatch_2d(enc, pso_bias_silu_fwd, gw_silu, N, 32u, 8u);
            [enc endEncoding];
        }

        for (uint32_t l = 0; l < num_layers; ++l) {
            if (is_looped_mlp()) {
                for (uint32_t r = 0; r < loop_depth; ++r) {
                    const uint32_t s = l * loop_depth + r;
                    const Tensor b_r = (r == 0u) ? layers[l].b_blk : tensor_row_slice(layers[l].b_loop, r - 1u, H);
                    const Tensor g_r = tensor_row_slice(layers[l].g_loop, r, H);
                    [gemm_t_blk_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_layer_in[s] rightMatrix:m_W_blk[l] resultMatrix:m_t_blk_proj[s]];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    BiasActParams bp{N, H, H, 1.0f};
                    [enc setBuffer:t_layer_in[s].buf     offset:t_layer_in[s].offset_bytes     atIndex:0];
                    [enc setBuffer:t_blk_proj[s].buf     offset:t_blk_proj[s].offset_bytes     atIndex:1];
                    [enc setBuffer:b_r.buf               offset:b_r.offset_bytes               atIndex:2];
                    [enc setBuffer:g_r.buf               offset:g_r.offset_bytes               atIndex:3];
                    [enc setBuffer:t_layer_in[s + 1].buf offset:t_layer_in[s + 1].offset_bytes atIndex:4];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:5];
                    dispatch_2d(enc, pso_loop_res_fwd, gw_silu, N, 32u, 8u);
                    [enc endEncoding];
                }
                continue;
            }
            [gemm_t_blk_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_layer_in[l] rightMatrix:m_W_blk[l] resultMatrix:m_t_blk_proj[l]];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (is_mlp()) {
                BiasActParams bp{N, H, H, 1.0f};
                [enc setBuffer:t_blk_proj[l].buf     offset:t_blk_proj[l].offset_bytes     atIndex:0];
                [enc setBuffer:layers[l].b_blk.buf   offset:layers[l].b_blk.offset_bytes   atIndex:1];
                [enc setBuffer:t_layer_in[l + 1].buf offset:t_layer_in[l + 1].offset_bytes atIndex:2];
                [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                dispatch_2d(enc, pso_bias_silu_fwd, gw_silu, N, 32u, 8u);
            } else {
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
            }
            [enc endEncoding];
        }
    }

    // 3. Actor & Critic Heads -> ALWAYS FP32 logits/means & raw values (symlog space if use_symlog)
    [gemm_t_actor_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_layer_in[T_steps] rightMatrix:m_W_actor resultMatrix:m_t_logits];
    if (has_critic_obs()) {
        if (use_fp16) {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            id<MTLBuffer> w_buf = active_weights_buf();
            dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                   t_c_obs.buf, t_c_obs.offset_bytes,
                                   w_buf, active_weight_offset(W_c_fc1),
                                   b_c_fc1.buf, b_c_fc1.offset_bytes,
                                   t_c_h1.buf, t_c_h1.offset_bytes,
                                   t_c_u1.buf, t_c_u1.offset_bytes,
                                   N, H, critic_obs_pad, 1u);
            dispatch_sgm_bias_silu(enc, pso_sgm_bias_silu,
                                   t_c_h1.buf, t_c_h1.offset_bytes,
                                   w_buf, active_weight_offset(W_c_fc2),
                                   b_c_fc2.buf, b_c_fc2.offset_bytes,
                                   t_c_h2.buf, t_c_h2.offset_bytes,
                                   t_c_u2.buf, t_c_u2.offset_bytes,
                                   N, H, H, 1u);
            [enc endEncoding];
        } else {
            [gemm_t_c_fc1_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_c_obs rightMatrix:m_W_c_fc1 resultMatrix:m_t_c_u1];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                BiasActParams bp{N, H, H, 1.0f};
                [enc setBuffer:t_c_u1.buf  offset:t_c_u1.offset_bytes  atIndex:0];
                [enc setBuffer:b_c_fc1.buf offset:b_c_fc1.offset_bytes atIndex:1];
                [enc setBuffer:t_c_h1.buf  offset:t_c_h1.offset_bytes  atIndex:2];
                [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                dispatch_2d(enc, pso_bias_silu_fwd, gw_silu, N, 32u, 8u);
                [enc endEncoding];
            }
            [gemm_t_c_fc2_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_c_h1 rightMatrix:m_W_c_fc2 resultMatrix:m_t_c_u2];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                BiasActParams bp{N, H, H, 1.0f};
                [enc setBuffer:t_c_u2.buf  offset:t_c_u2.offset_bytes  atIndex:0];
                [enc setBuffer:b_c_fc2.buf offset:b_c_fc2.offset_bytes atIndex:1];
                [enc setBuffer:t_c_h2.buf  offset:t_c_h2.offset_bytes  atIndex:2];
                [enc setBytes:&bp length:sizeof(bp) atIndex:3];
                dispatch_2d(enc, pso_bias_silu_fwd, gw_silu, N, 32u, 8u);
                [enc endEncoding];
            }
        }
        [gemm_t_critic_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_c_h2 rightMatrix:m_W_critic resultMatrix:m_t_values];
    } else {
        [gemm_t_critic_fwd encodeToCommandBuffer:cmd leftMatrix:m_t_layer_in[T_steps] rightMatrix:m_W_critic resultMatrix:m_t_values];
    }
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        BiasActParams bpa{N, O, O, 1.0f};
        [enc setBuffer:t_logits.buf offset:t_logits.offset_bytes atIndex:0];
        [enc setBuffer:b_actor.buf  offset:b_actor.offset_bytes  atIndex:1];
        [enc setBytes:&bpa length:sizeof(bpa) atIndex:2];
        dispatch_2d(enc, pso_bias_add, O, N, 4u, 64u);

        BiasActParams bpc{N, 1u, 1u, 1.0f};
        [enc setBuffer:t_values.buf offset:t_values.offset_bytes atIndex:0];
        [enc setBuffer:b_critic.buf offset:b_critic.offset_bytes atIndex:1];
        [enc setBytes:&bpc length:sizeof(bpc) atIndex:2];
        dispatch_2d(enc, pso_bias_add, 1u, N, 1u, 256u);
        [enc endEncoding];
    }
}

void PufferNet::encode_train_backward_in_enc(
    __strong id<MTLComputeCommandEncoder>& enc,
    id<MTLCommandBuffer> cmd,
    const Tensor& mb_dones,
    bool skip_heads
) const {
    const uint32_t cur_MB = cur_train_mb();
    const uint32_t N = cur_train_n();
    const uint32_t H = hidden_size;
    const uint32_t O = actor_out_dim;
    const uint32_t L = num_layers;
    const uint32_t T_steps = total_mlp_steps();
    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;
    const float db_scale = use_fp16 ? (1.0f / static_cast<float>(eff_train_n())) : 1.0f;

    id<MTLBuffer> w_buf = active_weights_buf();
    const size_t h0_layer_bytes = static_cast<size_t>(cur_MB) * H * sizeof(float);

    if (!skip_heads) {
        prof_begin_or_split(kprof, enc, cmd, "bwd_heads");
        // 1. Actor Head dW + db
        dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                           t_d_logits, t_layer_in[T_steps], dW_actor, db_actor,
                           t_dw_partials, t_db_sk_partials,
                           O, H, N, actor_out_pad, 1u, db_scale);

        // 2. Critic Head (+ optional Asymmetric CTDE Critic MLP) & Trunk Entry dX (+ Fused SiLU_bwd in ONE pass!)
        if (has_critic_obs()) {
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_values, t_c_h2, dW_critic, db_critic,
                               t_dw_partials, t_db_sk_partials,
                               1u, H, N, 2u, 1u, db_scale);
            dispatch_heads_train_dx(enc, pso_heads_train_dx,
                                    t_d_logits, w_buf, active_weight_offset(W_actor),
                                    t_d_values, active_weight_offset(W_critic),
                                    t_c_u2, b_c_fc2, t_d_c_u2,
                                    N, H, 0u, actor_out_pad, 1u, 1u);
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_c_u2, t_c_h1, dW_c_fc2, db_c_fc2,
                               t_dw_partials, t_db_sk_partials,
                               H, H, N, H, 1u, db_scale);
            dispatch_sgm_dx(enc, pso_sgm_dx,
                            t_d_c_u2.buf, t_d_c_u2.offset_bytes,
                            w_buf, active_weight_offset(W_c_fc2),
                            t_d_c_u1.buf, t_d_c_u1.offset_bytes,
                            t_c_u1.buf, t_c_u1.offset_bytes,
                            b_c_fc1.buf, b_c_fc1.offset_bytes,
                            t_d_c_u1.buf, t_d_c_u1.offset_bytes,
                            N, H, H, H, 2u);
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_c_u1, t_c_obs, dW_c_fc1, db_c_fc1,
                               t_dw_partials, t_db_sk_partials,
                               H, critic_obs_pad, N, H, 1u, db_scale);
            if (need_input_grad) {
                dispatch_sgm_dx(enc, pso_sgm_dx,
                                t_d_c_u1.buf, t_d_c_u1.offset_bytes,
                                w_buf, active_weight_offset(W_c_fc1),
                                t_d_c_obs.buf, t_d_c_obs.offset_bytes,
                                t_d_c_obs.buf, t_d_c_obs.offset_bytes,
                                b_c_fc1.buf, b_c_fc1.offset_bytes,
                                t_d_c_obs.buf, t_d_c_obs.offset_bytes,
                                N, critic_obs_pad, H, H, 0u);
            }

            if (L == 0u) {
                dispatch_heads_train_dx(enc, pso_heads_train_dx,
                                        t_d_logits, w_buf, active_weight_offset(W_actor),
                                        t_d_values, active_weight_offset(W_critic),
                                        t_enc_u, b_enc, t_d_enc_u,
                                        N, H, O, actor_out_pad, 0u, 1u);
            } else if (is_mlp() && !is_looped_mlp()) {
                dispatch_heads_train_dx(enc, pso_heads_train_dx,
                                        t_d_logits, w_buf, active_weight_offset(W_actor),
                                        t_d_values, active_weight_offset(W_critic),
                                        t_blk_proj[L - 1u], layers[L - 1u].b_blk, t_d_blk_proj,
                                        N, H, O, actor_out_pad, 0u, 1u);
            } else {
                dispatch_heads_train_dx(enc, pso_heads_train_dx,
                                        t_d_logits, w_buf, active_weight_offset(W_actor),
                                        t_d_values, active_weight_offset(W_critic),
                                        t_d_cur, b_enc, t_d_cur,
                                        N, H, O, actor_out_pad, 0u, 0u);
            }
        } else {
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_values, t_layer_in[T_steps], dW_critic, db_critic,
                               t_dw_partials, t_db_sk_partials,
                               1u, H, N, 2u, 1u, db_scale);
            if (L == 0u) {
                dispatch_heads_train_dx(enc, pso_heads_train_dx,
                                        t_d_logits, w_buf, active_weight_offset(W_actor),
                                        t_d_values, active_weight_offset(W_critic),
                                        t_enc_u, b_enc, t_d_enc_u,
                                        N, H, O, actor_out_pad, 1u, 1u);
            } else if (is_mlp() && !is_looped_mlp()) {
                dispatch_heads_train_dx(enc, pso_heads_train_dx,
                                        t_d_logits, w_buf, active_weight_offset(W_actor),
                                        t_d_values, active_weight_offset(W_critic),
                                        t_blk_proj[L - 1u], layers[L - 1u].b_blk, t_d_blk_proj,
                                        N, H, O, actor_out_pad, 1u, 1u);
            } else {
                dispatch_heads_train_dx(enc, pso_heads_train_dx,
                                        t_d_logits, w_buf, active_weight_offset(W_actor),
                                        t_d_values, active_weight_offset(W_critic),
                                        t_d_cur, b_enc, t_d_cur,
                                        N, H, O, actor_out_pad, 1u, 0u);
            }
        }
    }

        // 3. Stacked Blocks Backward (MLP / Looped-MLP or MinGRU+Highway)
        if (L > 0u) {
            if (is_looped_mlp()) {
                const Tensor* cur_h  = &t_d_cur;
                const Tensor* prev_h = &t_d_prev;
                for (int li = static_cast<int>(L) - 1; li >= 0; --li) {
                    const uint32_t l = static_cast<uint32_t>(li);
                    for (int ri = static_cast<int>(loop_depth) - 1; ri >= 0; --ri) {
                        const uint32_t r = static_cast<uint32_t>(ri);
                        const uint32_t s = l * loop_depth + r;
                        const Tensor b_r  = (r == 0u) ? layers[l].b_blk   : tensor_row_slice(layers[l].b_loop,   r - 1u, H);
                        const Tensor g_r  = tensor_row_slice(layers[l].g_loop,   r, H);
                        const Tensor db_r = (r == 0u) ? d_layers[l].b_blk : tensor_row_slice(d_layers[l].b_loop, r - 1u, H);
                        const Tensor dg_r = tensor_row_slice(d_layers[l].g_loop, r, H);

                        BiasActParams bp{N, H, H, 1.0f};
                        [enc setBuffer:cur_h->buf         offset:cur_h->offset_bytes         atIndex:0];
                        [enc setBuffer:t_blk_proj[s].buf  offset:t_blk_proj[s].offset_bytes  atIndex:1];
                        [enc setBuffer:b_r.buf            offset:b_r.offset_bytes            atIndex:2];
                        [enc setBuffer:g_r.buf            offset:g_r.offset_bytes            atIndex:3];
                        [enc setBuffer:t_d_blk_proj.buf   offset:t_d_blk_proj.offset_bytes   atIndex:4];
                        [enc setBuffer:t_d_enc_u.buf      offset:t_d_enc_u.offset_bytes      atIndex:5];
                        [enc setBuffer:prev_h->buf        offset:prev_h->offset_bytes        atIndex:6];
                        [enc setBytes:&bp length:sizeof(bp) atIndex:7];
                        dispatch_2d(enc, pso_loop_res_bwd, gw_silu, N, 32u, 8u);

                        encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                                     t_d_enc_u, t_db_partials, dg_r, N, H, H, db_scale);

                        const uint32_t acc_dw = (r + 1u < loop_depth) ? 1u : 0u;
                        dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                                           t_d_blk_proj, t_layer_in[s], d_layers[l].W_blk, db_r,
                                           t_dw_partials, t_db_sk_partials,
                                           H, H, N, H, 1u, db_scale, acc_dw);
                        if (s > 0u) {
                            dispatch_sgm_dx(enc, pso_sgm_dx,
                                            t_d_blk_proj.buf, t_d_blk_proj.offset_bytes,
                                            w_buf, active_weight_offset(layers[l].W_blk),
                                            cur_h->buf, cur_h->offset_bytes,
                                            cur_h->buf, cur_h->offset_bytes,
                                            b_enc.buf, b_enc.offset_bytes,
                                            prev_h->buf, prev_h->offset_bytes,
                                            N, H, H, H, 1u);
                            std::swap(cur_h, prev_h);
                        } else {
                            dispatch_sgm_dx(enc, pso_sgm_dx,
                                            t_d_blk_proj.buf, t_d_blk_proj.offset_bytes,
                                            w_buf, active_weight_offset(layers[0].W_blk),
                                            cur_h->buf, cur_h->offset_bytes,
                                            t_enc_u.buf, t_enc_u.offset_bytes,
                                            b_enc.buf, b_enc.offset_bytes,
                                            t_d_enc_u.buf, t_d_enc_u.offset_bytes,
                                            N, H, H, H, 3u);
                        }
                    }
                }
            } else if (is_mlp()) {
                const Tensor* cur_dp = &t_d_blk_proj;
                const Tensor* nxt_dp = &t_d_prev;
                for (int li = static_cast<int>(L) - 1; li >= 0; --li) {
                    const uint32_t l = static_cast<uint32_t>(li);
                    dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                                       *cur_dp, t_layer_in[l], d_layers[l].W_blk, d_layers[l].b_blk,
                                       t_dw_partials, t_db_sk_partials,
                                       H, H, N, H, 1u, db_scale);
                    if (l > 0u) {
                        dispatch_sgm_dx(enc, pso_sgm_dx,
                                        cur_dp->buf, cur_dp->offset_bytes,
                                        w_buf, active_weight_offset(layers[l].W_blk),
                                        nxt_dp->buf, nxt_dp->offset_bytes,
                                        t_blk_proj[l - 1u].buf, t_blk_proj[l - 1u].offset_bytes,
                                        layers[l - 1u].b_blk.buf, layers[l - 1u].b_blk.offset_bytes,
                                        nxt_dp->buf, nxt_dp->offset_bytes,
                                        N, H, H, H, 2u);
                        std::swap(cur_dp, nxt_dp);
                    } else {
                        dispatch_sgm_dx(enc, pso_sgm_dx,
                                        cur_dp->buf, cur_dp->offset_bytes,
                                        w_buf, active_weight_offset(layers[0].W_blk),
                                        t_d_enc_u.buf, t_d_enc_u.offset_bytes,
                                        t_enc_u.buf, t_enc_u.offset_bytes,
                                        b_enc.buf, b_enc.offset_bytes,
                                        t_d_enc_u.buf, t_d_enc_u.offset_bytes,
                                        N, H, H, H, 2u);
                    }
                }
            } else {
                const Tensor* cur_t  = &t_d_cur;
                const Tensor* prev_t = &t_d_prev;
                const bool fast_scan = fused_scan && can_fuse_fast_scan();
                const bool fused_bwd = fused_train_bwd && can_fuse_train_bwd();
                if (fast_scan) {
                    prof_begin_or_split(kprof, enc, cmd, "bwd_fused");
                    encode_fast_train_bwd_all(enc, mb_dones, db_scale, true, skip_heads);
                }
                for (int li = fast_scan ? -1 : static_cast<int>(L) - 1; li >= 0; --li) {
                    const uint32_t l = static_cast<uint32_t>(li);
                    if (fused_bwd) {  // one dispatch for what follows in this loop
                        prof_begin_or_split(kprof, enc, cmd, "bwd_fused");
                        encode_fused_train_bwd(enc, l, *cur_t, (l > 0u) ? *prev_t : t_d_enc_u, mb_dones, db_scale);
                        if (l > 0u) std::swap(cur_t, prev_t);
                        continue;
                    }
                    prof_begin_or_split(kprof, enc, cmd, "bwd_scan");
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

                    encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1_f32, pso_reduce_bias_p2,
                                                 t_db_seq, t_db_partials, d_layers[l].b_blk, train_MB, 3u * H, 3u * H, db_scale);

                    prof_split(kprof, enc, cmd, "bwd_dw");
                    dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                                       t_d_blk_proj, t_layer_in[l], d_layers[l].W_blk, d_layers[l].b_blk,
                                       t_dw_partials, t_db_sk_partials,
                                       3u * H, H, N, 3u * H, 0u, db_scale);
                    prof_split(kprof, enc, cmd, "bwd_dx");
                    if (l > 0u) {
                        dispatch_sgm_dx(enc, pso_sgm_dx,
                                        t_d_blk_proj.buf, t_d_blk_proj.offset_bytes,
                                        w_buf, active_weight_offset(layers[l].W_blk),
                                        prev_t->buf, prev_t->offset_bytes,
                                        prev_t->buf, prev_t->offset_bytes,
                                        b_enc.buf, b_enc.offset_bytes,
                                        prev_t->buf, prev_t->offset_bytes,
                                        N, H, 3u * H, 3u * H, 1u);
                        std::swap(cur_t, prev_t);
                    } else {
                        dispatch_sgm_dx(enc, pso_sgm_dx,
                                        t_d_blk_proj.buf, t_d_blk_proj.offset_bytes,
                                        w_buf, active_weight_offset(layers[0].W_blk),
                                        prev_t->buf, prev_t->offset_bytes,
                                        t_enc_u.buf, t_enc_u.offset_bytes,
                                        b_enc.buf, b_enc.offset_bytes,
                                        t_d_enc_u.buf, t_d_enc_u.offset_bytes,
                                        N, H, 3u * H, 3u * H, 3u);
                    }
                }
            }
        }

        // 4. Encoder Backward (t_d_enc_u already has SiLU_bwd applied!)
        prof_begin_or_split(kprof, enc, cmd, "bwd_enc");
        const Tensor& enc_in_t = (conv.enabled() || entity.enabled()) ? t_enc_in : t_obs;
        if (fused_zero_gather.obs != nil && pso_sgm_dw_db_32x128_gather != nil &&
            !conv.enabled() && !entity.enabled() && H == 32u && (enc_in_pad & 3u) == 0u) {
            id<MTLBuffer> pbuf = (fused_zero_gather.perm != nil) ? fused_zero_gather.perm : t_obs.buf;
            const size_t  poff = (fused_zero_gather.perm != nil) ? fused_zero_gather.perm_offset : 0u;
            dispatch_sgm_dw_db_32x128_gather(
                enc, pso_sgm_dw_db_32x128_gather, pso_sgm_dw_red,
                t_d_enc_u, fused_zero_gather.obs, fused_zero_gather.obs_offset, pbuf, poff,
                dW_enc, db_enc, t_dw_partials, t_db_sk_partials,
                H, enc_in_pad, N, H, 1u, db_scale,
                cur_train_mb(), fused_zero_gather.src_envs, fused_zero_gather.contiguous);
        } else if ((fused_train_bwd || fused_scan || fused_heads) && H == 32u && (enc_in_pad & 3u) == 0u) {
            dispatch_sgm_dw_db_32x128(enc, pso_sgm_dw_db_32x128, pso_sgm_dw_red,
                                      t_d_enc_u, enc_in_t, dW_enc, db_enc,
                                      t_dw_partials, t_db_sk_partials,
                                      H, enc_in_pad, N, H, 1u, db_scale);
        } else {
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_enc_u, enc_in_t, dW_enc, db_enc,
                               t_dw_partials, t_db_sk_partials,
                               H, enc_in_pad, N, H, 1u, db_scale);
        }

        // 5. Optional Front-End Backward (Entity Cross-Attention or Tiled Conv2D) — still in the SAME encoder!
        if (entity.enabled()) {
            prof_split(kprof, enc, cmd, "bwd_enc_dx");
            dispatch_sgm_dx(enc, pso_sgm_dx,
                            t_d_enc_u.buf, t_d_enc_u.offset_bytes,
                            w_buf, active_weight_offset(W_enc),
                            t_d_enc_in.buf, t_d_enc_in.offset_bytes,
                            t_d_enc_in.buf, t_d_enc_in.offset_bytes,
                            b_enc.buf, b_enc.offset_bytes,
                            t_d_enc_in.buf, t_d_enc_in.offset_bytes,
                            N, enc_in_pad, H, H, 0u);

            const uint32_t K  = entity.max_entities;
            const uint32_t Dm = entity.embed_dim;
            const uint32_t NK = N * K;
            EntityParams ep{N, entity.ego_dim, entity.ego_pad(), K, entity.ent_dim, entity.ent_pad(),
                            Dm, entity.num_heads, entity.head_dim(), obs_dim_pad, enc_in_pad,
                            1.0f / std::sqrt(static_cast<float>(entity.head_dim()))};

            prof_split(kprof, enc, cmd, "bwd_attention");
            [enc setBuffer:t_d_enc_in.buf offset:t_d_enc_in.offset_bytes atIndex:0];
            [enc setBuffer:t_q_raw.buf    offset:t_q_raw.offset_bytes    atIndex:1];
            [enc setBuffer:b_q.buf        offset:b_q.offset_bytes        atIndex:2];
            [enc setBuffer:t_kv_raw.buf   offset:t_kv_raw.offset_bytes   atIndex:3];
            [enc setBuffer:b_kv.buf       offset:b_kv.offset_bytes       atIndex:4];
            [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:5];
            [enc setBuffer:t_d_q.buf      offset:t_d_q.offset_bytes      atIndex:6];
            [enc setBuffer:t_d_kv.buf     offset:t_d_kv.offset_bytes     atIndex:7];
            [enc setBuffer:t_d_ent_h.buf  offset:t_d_ent_h.offset_bytes  atIndex:8];
            [enc setBytes:&ep length:sizeof(ep) atIndex:9];
            const bool live = ent_live_args != nil;
            dispatch_1d(enc, live ? pso_ent_mha_bwd_live : pso_ent_mha_bwd, N * (Dm >> 2u));

            const Tensor& t_eh = entity.self_attn ? t_ent_h1 : t_ent_h;
            prof_split(kprof, enc, cmd, "bwd_q_dw");
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_q, t_ego_in, dW_q, db_q,
                               t_dw_partials, t_db_sk_partials,
                               Dm, entity.ego_pad(), N, Dm, 1u, db_scale);
            prof_split(kprof, enc, cmd, "bwd_kv_dw");
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_kv, t_eh, dW_kv, db_kv,
                               t_dw_partials, t_db_sk_partials,
                               2u * Dm, Dm, NK, 2u * Dm, 1u, db_scale, 0u, ent_live_args, LIVE_KV_DW);
            prof_split(kprof, enc, cmd, "bwd_objects");
            if (entity.self_attn) {
                // Accumulate d_E1 = d_ent_h(pool) + d_kv @ W_kv (mode=1)
                dispatch_sgm_dx(enc, pso_sgm_dx,
                                t_d_kv.buf, t_d_kv.offset_bytes,
                                w_buf, active_weight_offset(W_kv),
                                t_d_ent_h.buf, t_d_ent_h.offset_bytes,
                                t_d_ent_h.buf, t_d_ent_h.offset_bytes,
                                b_ent.buf, b_ent.offset_bytes,
                                t_d_ent_h.buf, t_d_ent_h.offset_bytes,
                                NK, Dm, 2u * Dm, 2u * Dm, 1u);
                // Residual self-attention out proj bwd: dW_sa_out, db_sa_out, d_sa_ctx
                dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                                   t_d_ent_h, t_sa_ctx, dW_sa_out, db_sa_out,
                                   t_dw_partials, t_db_sk_partials,
                                   Dm, Dm, NK, Dm, 1u, db_scale);
                dispatch_sgm_dx(enc, pso_sgm_dx,
                                t_d_ent_h.buf, t_d_ent_h.offset_bytes,
                                w_buf, active_weight_offset(W_sa_out),
                                t_d_sa_ctx.buf, t_d_sa_ctx.offset_bytes,
                                t_d_sa_ctx.buf, t_d_sa_ctx.offset_bytes,
                                b_sa_out.buf, b_sa_out.offset_bytes,
                                t_d_sa_ctx.buf, t_d_sa_ctx.offset_bytes,
                                NK, Dm, Dm, Dm, 0u);
                // Self-attention bwd -> t_d_sa_qkv
                [enc setBuffer:t_d_sa_ctx.buf offset:t_d_sa_ctx.offset_bytes atIndex:0];
                [enc setBuffer:t_sa_qkv.buf   offset:t_sa_qkv.offset_bytes   atIndex:1];
                [enc setBuffer:b_sa_qkv.buf   offset:b_sa_qkv.offset_bytes   atIndex:2];
                [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:3];
                [enc setBuffer:t_d_sa_qkv.buf offset:t_d_sa_qkv.offset_bytes atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                uint32_t sa_sgs = (K <= 16u) ? 4u : 1u;
                dispatch_groups(enc, pso_ent_sa_bwd, (N * entity.num_heads + sa_sgs - 1u) / sa_sgs, sa_sgs * 32u);
                // QKV proj bwd + fused residual d_E1 + SiLU'(u_ent) -> t_d_ent_u (mode=3!)
                dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                                   t_d_sa_qkv, t_ent_h, dW_sa_qkv, db_sa_qkv,
                                   t_dw_partials, t_db_sk_partials,
                                   3u * Dm, Dm, NK, 3u * Dm, 1u, db_scale);
                dispatch_sgm_dx(enc, pso_sgm_dx,
                                t_d_sa_qkv.buf, t_d_sa_qkv.offset_bytes,
                                w_buf, active_weight_offset(W_sa_qkv),
                                t_d_ent_h.buf, t_d_ent_h.offset_bytes,
                                t_ent_u.buf, t_ent_u.offset_bytes,
                                b_ent.buf, b_ent.offset_bytes,
                                t_d_ent_u.buf, t_d_ent_u.offset_bytes,
                                NK, Dm, 3u * Dm, 3u * Dm, 3u);
            } else if (live) {
                [enc setBuffer:t_d_kv.buf    offset:t_d_kv.offset_bytes        atIndex:0];
                [enc setBuffer:w_buf         offset:active_weight_offset(W_kv) atIndex:1];
                [enc setBuffer:t_d_ent_h.buf offset:t_d_ent_h.offset_bytes     atIndex:2];
                [enc setBuffer:t_ent_u.buf   offset:t_ent_u.offset_bytes       atIndex:3];
                [enc setBuffer:b_ent.buf     offset:b_ent.offset_bytes         atIndex:4];
                [enc setBuffer:t_d_ent_u.buf offset:t_d_ent_u.offset_bytes     atIndex:5];
                dispatch_live_rows(enc, pso_sgm_dx, ent_live_args, LIVE_KV_DX, 6u);
            } else {
                dispatch_sgm_dx(enc, pso_sgm_dx,
                                t_d_kv.buf, t_d_kv.offset_bytes,
                                w_buf, active_weight_offset(W_kv),
                                t_d_ent_h.buf, t_d_ent_h.offset_bytes,
                                t_ent_u.buf, t_ent_u.offset_bytes,
                                b_ent.buf, b_ent.offset_bytes,
                                t_d_ent_u.buf, t_d_ent_u.offset_bytes,
                                NK, Dm, 2u * Dm, 2u * Dm, 3u);
            }
            prof_split(kprof, enc, cmd, "bwd_object_dw");
            dispatch_sgm_dw_db(enc, pso_sgm_dw_db, pso_sgm_dw_db64, pso_sgm_dw_red,
                               t_d_ent_u, t_ent_in, dW_ent, db_ent,
                               t_dw_partials, t_db_sk_partials,
                               Dm, entity.ent_pad(), NK, Dm, 1u, db_scale, 0u, ent_live_args, LIVE_ENT_DW);
            if (need_input_grad) {
                dispatch_sgm_dx(enc, pso_sgm_dx,
                                t_d_q.buf, t_d_q.offset_bytes,
                                w_buf, active_weight_offset(W_q),
                                t_d_ego_q.buf, t_d_ego_q.offset_bytes,
                                t_d_ego_q.buf, t_d_ego_q.offset_bytes,
                                b_q.buf, b_q.offset_bytes,
                                t_d_ego_q.buf, t_d_ego_q.offset_bytes,
                                N, entity.ego_pad(), Dm, Dm, 0u);
                dispatch_sgm_dx(enc, pso_sgm_dx,
                                t_d_ent_u.buf, t_d_ent_u.offset_bytes,
                                w_buf, active_weight_offset(W_ent),
                                t_d_ent_in.buf, t_d_ent_in.offset_bytes,
                                t_d_ent_in.buf, t_d_ent_in.offset_bytes,
                                b_ent.buf, b_ent.offset_bytes,
                                t_d_ent_in.buf, t_d_ent_in.offset_bytes,
                                NK, entity.ent_pad(), Dm, Dm, 0u);
                [enc setBuffer:t_d_enc_in.buf offset:t_d_enc_in.offset_bytes atIndex:0];
                [enc setBuffer:t_d_ego_q.buf  offset:t_d_ego_q.offset_bytes  atIndex:1];
                [enc setBuffer:t_d_ent_in.buf offset:t_d_ent_in.offset_bytes atIndex:2];
                [enc setBuffer:t_d_obs.buf    offset:t_d_obs.offset_bytes    atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                dispatch_1d(enc, pso_ent_repack_dobs, NK);
            }
        } else if (conv.enabled()) {
            dispatch_sgm_dx(enc, pso_sgm_dx,
                            t_d_enc_u.buf, t_d_enc_u.offset_bytes,
                            w_buf, active_weight_offset(W_enc),
                            t_d_enc_in.buf, t_d_enc_in.offset_bytes,
                            t_d_enc_in.buf, t_d_enc_in.offset_bytes,
                            b_enc.buf, b_enc.offset_bytes,
                            t_d_enc_in.buf, t_d_enc_in.offset_bytes,
                            N, enc_in_pad, H, H, 0u);

            PackConvParams pcp{N, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in,
                               obs_dim_pad, enc_in_pad, need_input_grad ? 1u : 0u, 0u};
            [enc setBuffer:t_d_enc_in.buf offset:t_d_enc_in.offset_bytes atIndex:0];
            [enc setBuffer:t_d_c2.buf     offset:t_d_c2.offset_bytes     atIndex:1];
            [enc setBuffer:(need_input_grad ? t_d_obs.buf : t_d_enc_in.buf)
                    offset:(need_input_grad ? t_d_obs.offset_bytes : t_d_enc_in.offset_bytes) atIndex:2];
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
            dispatch_2d(enc, pso_unpack_conv_bwd, enc_in_dim, N, 32u, 8u);

            uint32_t c2_tot = N * conv.c2_out_elems();
            [enc setBuffer:t_d_c2.buf   offset:t_d_c2.offset_bytes   atIndex:0];
            [enc setBuffer:t_c2_pre.buf offset:t_c2_pre.offset_bytes atIndex:1];
            [enc setBytes:&c2_tot length:sizeof(c2_tot) atIndex:2];
            dispatch_1d(enc, pso_silu_bwd_inplace, c2_tot);

            auto encode_conv_dw_db = [&](const Tensor& x_t, const Tensor& d_pre_t, const Tensor& dW_t, const Tensor& db_t, ConvParams cp) {
                const uint32_t M_out    = cp.N * cp.H_out * cp.W_out;
                const uint32_t k_tiles  = (cp.C_in * 9u + 31u) / 32u;
                const uint32_t oc_tiles = (cp.C_out + 31u) / 32u;
                const uint32_t base_tgs = std::max(1u, k_tiles * oc_tiles);
                const uint32_t m_tiles  = std::max(1u, (M_out + 31u) / 32u);
                const uint32_t want_sn  = std::max(1u, (64u + base_tgs - 1u) / base_tgs);
                const uint32_t split_n  = std::min({64u, m_tiles, want_sn});
                cp.split_n = split_n;
                [enc setBuffer:x_t.buf            offset:x_t.offset_bytes            atIndex:0];
                [enc setBuffer:d_pre_t.buf        offset:d_pre_t.offset_bytes        atIndex:1];
                [enc setBuffer:t_conv_dw_part.buf offset:t_conv_dw_part.offset_bytes atIndex:2];
                [enc setBuffer:t_conv_db_part.buf offset:t_conv_db_part.offset_bytes atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                dispatch_groups_3d(enc, pso_conv_bwd_dw_sgm, k_tiles, oc_tiles, split_n, 256u);

                [enc setBuffer:t_conv_dw_part.buf offset:t_conv_dw_part.offset_bytes atIndex:0];
                [enc setBuffer:t_conv_db_part.buf offset:t_conv_db_part.offset_bytes atIndex:1];
                [enc setBuffer:dW_t.buf           offset:dW_t.offset_bytes           atIndex:2];
                [enc setBuffer:db_t.buf           offset:db_t.offset_bytes           atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                dispatch_1d(enc, pso_conv_reduce_part, cp.C_out * cp.C_in * 9u + cp.C_out);
            };
            auto encode_conv_dx = [&](const Tensor& d_pre_t, const Tensor& W_t, const Tensor& d_x_t, const ConvParams& cp) {
                [enc setBuffer:d_pre_t.buf offset:d_pre_t.offset_bytes       atIndex:0];
                [enc setBuffer:w_buf       offset:active_weight_offset(W_t)  atIndex:1];
                [enc setBuffer:d_x_t.buf   offset:d_x_t.offset_bytes         atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                dispatch_groups_2d(enc, pso_conv_bwd_dx_sgm, (cp.C_in + 31u) / 32u,
                                   (cp.N * cp.H_in * cp.W_in + 63u) / 64u, 256u, 1u);
            };

            ConvParams cp2{N, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 0u, db_scale, 0u};
            encode_conv_dw_db(t_c1_out, t_d_c2, dW_c2, db_c2, cp2);
            encode_conv_dx(t_d_c2, W_c2, t_d_c1, cp2);

            uint32_t c1_tot = N * conv.c1_out_elems();
            [enc setBuffer:t_d_c1.buf   offset:t_d_c1.offset_bytes   atIndex:0];
            [enc setBuffer:t_c1_pre.buf offset:t_c1_pre.offset_bytes atIndex:1];
            [enc setBytes:&c1_tot length:sizeof(c1_tot) atIndex:2];
            dispatch_1d(enc, pso_silu_bwd_inplace, c1_tot);

            ConvParams cp1{N, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_dim_pad, 0u, db_scale, 0u};
            encode_conv_dw_db(t_obs, t_d_c1, dW_c1, db_c1, cp1);
            if (need_input_grad) encode_conv_dx(t_d_c1, W_c1, t_d_obs, cp1);
        } else if (need_input_grad) {
            dispatch_sgm_dx(enc, pso_sgm_dx,
                            t_d_enc_u.buf, t_d_enc_u.offset_bytes,
                            w_buf, active_weight_offset(W_enc),
                            t_d_obs.buf, t_d_obs.offset_bytes,
                            t_d_obs.buf, t_d_obs.offset_bytes,
                            b_enc.buf, b_enc.offset_bytes,
                            t_d_obs.buf, t_d_obs.offset_bytes,
                            N, obs_dim_pad, H, H, 0u);
        }
}

void PufferNet::encode_train_backward(
    id<MTLCommandBuffer> cmd,
    const Tensor& mb_dones
) const {
    if (can_single_enc_train()) {
        id<MTLComputeCommandEncoder> enc = nil;
        encode_train_backward_in_enc(enc, cmd, mb_dones, false);
        [enc endEncoding];
        return;
    }
    const uint32_t N = train_N;
    const uint32_t H = hidden_size;
    const uint32_t O = actor_out_dim;
    const uint32_t L = num_layers;
    const uint32_t T_steps = total_mlp_steps();
    const uint32_t gw_silu = use_fp16 ? (H >> 2u) : H;
    const uint32_t gw_scan = use_fp16 ? (H >> 1u) : H;
    const float db_scale = use_fp16 ? (1.0f / static_cast<float>(N)) : 1.0f;

    // 1. Heads backward (+ decoupled Asymmetric CTDE Critic MLP backward if critic_obs_dim > 0)
    [gemm_t_actor_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_logits rightMatrix:m_t_layer_in[T_steps] resultMatrix:m_dW_actor];
    [gemm_t_actor_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_logits rightMatrix:m_W_actor             resultMatrix:m_t_d_cur];
    if (has_critic_obs()) {
        [gemm_t_critic_dW      encodeToCommandBuffer:cmd leftMatrix:m_t_d_values rightMatrix:m_t_c_h2   resultMatrix:m_dW_critic];
        [gemm_t_critic_dX_ctde encodeToCommandBuffer:cmd leftMatrix:m_t_d_values rightMatrix:m_W_critic resultMatrix:m_t_d_c_u2];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{N, H, H, 1.0f};
            [enc setBuffer:t_d_c_u2.buf offset:t_d_c_u2.offset_bytes atIndex:0];
            [enc setBuffer:t_c_u2.buf   offset:t_c_u2.offset_bytes   atIndex:1];
            [enc setBuffer:b_c_fc2.buf  offset:b_c_fc2.offset_bytes  atIndex:2];
            [enc setBuffer:t_d_c_u2.buf offset:t_d_c_u2.offset_bytes atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, pso_bias_silu_bwd, gw_silu, N, 32u, 8u);

            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                         t_d_c_u2, t_db_partials, db_c_fc2, N, H, H, db_scale);
            [enc endEncoding];
        }
        [gemm_t_c_fc2_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_c_u2 rightMatrix:m_t_c_h1  resultMatrix:m_dW_c_fc2];
        [gemm_t_c_fc2_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_c_u2 rightMatrix:m_W_c_fc2 resultMatrix:m_t_d_c_u1];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            BiasActParams bp{N, H, H, 1.0f};
            [enc setBuffer:t_d_c_u1.buf offset:t_d_c_u1.offset_bytes atIndex:0];
            [enc setBuffer:t_c_u1.buf   offset:t_c_u1.offset_bytes   atIndex:1];
            [enc setBuffer:b_c_fc1.buf  offset:b_c_fc1.offset_bytes  atIndex:2];
            [enc setBuffer:t_d_c_u1.buf offset:t_d_c_u1.offset_bytes atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, pso_bias_silu_bwd, gw_silu, N, 32u, 8u);

            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                         t_d_c_u1, t_db_partials, db_c_fc1, N, H, H, db_scale);
            [enc endEncoding];
        }
        [gemm_t_c_fc1_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_c_u1 rightMatrix:m_t_c_obs resultMatrix:m_dW_c_fc1];
        if (need_input_grad && gemm_t_c_fc1_dX) {
            [gemm_t_c_fc1_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_c_u1 rightMatrix:m_W_c_fc1 resultMatrix:m_t_d_c_obs];
        }
    } else {
        [gemm_t_critic_dW     encodeToCommandBuffer:cmd leftMatrix:m_t_d_values rightMatrix:m_t_layer_in[T_steps] resultMatrix:m_dW_critic];
        [gemm_t_critic_dX_acc encodeToCommandBuffer:cmd leftMatrix:m_t_d_values rightMatrix:m_W_critic            resultMatrix:m_t_d_cur];
    }

    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                     t_d_logits, t_db_partials, db_actor, N, O, use_fp16 ? actor_out_pad : O, db_scale);
        encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                     t_d_values, t_db_partials, db_critic, N, 1u, use_fp16 ? 2u : 1u, db_scale);
        [enc endEncoding];
    }

    // 2. Stacked Fused [Highway + MinGRU] or MLP / Looped-MLP backward
    const Tensor* cur_t  = &t_d_cur;
    const Tensor* prev_t = &t_d_prev;
    MPSMatrix*    cur_m  = m_t_d_cur;
    MPSMatrix*    prev_m = m_t_d_prev;

    const size_t h0_layer_bytes = static_cast<size_t>(train_MB) * H * sizeof(float);

    for (int li = static_cast<int>(L) - 1; li >= 0; --li) {
        const uint32_t l = static_cast<uint32_t>(li);
        if (is_looped_mlp()) {
            for (int ri = static_cast<int>(loop_depth) - 1; ri >= 0; --ri) {
                const uint32_t r = static_cast<uint32_t>(ri);
                const uint32_t s = l * loop_depth + r;
                const Tensor b_r  = (r == 0u) ? layers[l].b_blk   : tensor_row_slice(layers[l].b_loop,   r - 1u, H);
                const Tensor g_r  = tensor_row_slice(layers[l].g_loop,   r, H);
                const Tensor db_r = (r == 0u) ? d_layers[l].b_blk : tensor_row_slice(d_layers[l].b_loop, r - 1u, H);
                const Tensor dg_r = tensor_row_slice(d_layers[l].g_loop, r, H);
                {
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    BiasActParams bp{N, H, H, 1.0f};
                    [enc setBuffer:cur_t->buf         offset:cur_t->offset_bytes         atIndex:0];
                    [enc setBuffer:t_blk_proj[s].buf  offset:t_blk_proj[s].offset_bytes  atIndex:1];
                    [enc setBuffer:b_r.buf            offset:b_r.offset_bytes            atIndex:2];
                    [enc setBuffer:g_r.buf            offset:g_r.offset_bytes            atIndex:3];
                    [enc setBuffer:t_d_blk_proj.buf   offset:t_d_blk_proj.offset_bytes   atIndex:4];
                    [enc setBuffer:t_d_enc_u.buf      offset:t_d_enc_u.offset_bytes      atIndex:5];
                    [enc setBuffer:prev_t->buf        offset:prev_t->offset_bytes        atIndex:6];
                    [enc setBytes:&bp length:sizeof(bp) atIndex:7];
                    dispatch_2d(enc, pso_loop_res_bwd, gw_silu, N, 32u, 8u);

                    encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                                 t_d_blk_proj, t_db_partials, db_r, N, H, H, db_scale);
                    encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                                 t_d_enc_u, t_db_partials, dg_r, N, H, H, db_scale);
                    [enc endEncoding];
                }
                MPSMatrixMultiplication* dw_op = (r + 1u < loop_depth) ? gemm_t_blk_dW_acc : gemm_t_blk_dW;
                [dw_op             encodeToCommandBuffer:cmd leftMatrix:m_t_d_blk_proj rightMatrix:m_t_layer_in[s] resultMatrix:m_dW_blk[l]];
                [gemm_t_blk_dX_acc encodeToCommandBuffer:cmd leftMatrix:m_t_d_blk_proj rightMatrix:m_W_blk[l]      resultMatrix:prev_m];
                std::swap(cur_t, prev_t);
                std::swap(cur_m, prev_m);
            }
            continue;
        }
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (is_mlp()) {
                BiasActParams bp{N, H, H, 1.0f};
                [enc setBuffer:cur_t->buf          offset:cur_t->offset_bytes          atIndex:0];
                [enc setBuffer:t_blk_proj[l].buf   offset:t_blk_proj[l].offset_bytes   atIndex:1];
                [enc setBuffer:layers[l].b_blk.buf offset:layers[l].b_blk.offset_bytes atIndex:2];
                [enc setBuffer:t_d_blk_proj.buf    offset:t_d_blk_proj.offset_bytes    atIndex:3];
                [enc setBytes:&bp length:sizeof(bp) atIndex:4];
                dispatch_2d(enc, pso_bias_silu_bwd, gw_silu, N, 32u, 8u);

                encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                             t_d_blk_proj, t_db_partials, d_layers[l].b_blk, N, H, H, db_scale);
            } else {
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

                encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1_f32, pso_reduce_bias_p2,
                                             t_db_seq, t_db_partials, d_layers[l].b_blk, train_MB, 3u * H, 3u * H, db_scale);
            }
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

    MPSMatrix* enc_in_m = (conv.enabled() || entity.enabled()) ? m_t_enc_in : m_t_obs;
    [gemm_t_enc_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_enc_u rightMatrix:enc_in_m resultMatrix:m_dW_enc];

    if (conv.enabled() && conv_use_mps) {
        [gemm_t_enc_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_enc_u rightMatrix:m_W_enc resultMatrix:m_t_d_enc_in];
        const uint32_t tM1 = N * conv.h1 * conv.w1;
        const uint32_t tM2 = N * conv.h2 * conv.w2;
        const uint32_t gw_c1 = use_fp16 ? (conv.c1 >> 2u) : conv.c1;
        const uint32_t gw_c2 = use_fp16 ? (conv.c2 >> 2u) : conv.c2;
        const uint32_t tx_c1 = std::min(32u, gw_c1), ty_c1 = 256u / std::max(1u, tx_c1);
        const uint32_t tx_c2 = std::min(32u, gw_c2), ty_c2 = 256u / std::max(1u, tx_c2);
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            PackConvParams pcp{N, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in,
                               obs_dim_pad, enc_in_pad, (conv.c2 << 1u) | (need_input_grad ? 1u : 0u), conv.h2 * conv.w2};
            [enc setBuffer:t_d_enc_in.buf offset:t_d_enc_in.offset_bytes atIndex:0];
            [enc setBuffer:t_d_c2.buf     offset:t_d_c2.offset_bytes     atIndex:1];
            [enc setBuffer:(need_input_grad ? t_d_obs.buf : t_d_enc_in.buf)
                    offset:(need_input_grad ? t_d_obs.offset_bytes : t_d_enc_in.offset_bytes) atIndex:2];
            [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
            dispatch_2d(enc, pso_unpack_conv_nhwc, enc_in_dim, N, 32u, 8u);

            BiasActParams bp2{tM2, conv.c2, conv.c2, 1.0f};
            [enc setBuffer:t_d_c2.buf   offset:t_d_c2.offset_bytes   atIndex:0];
            [enc setBuffer:t_c2_pre.buf offset:t_c2_pre.offset_bytes atIndex:1];
            [enc setBuffer:b_c2.buf     offset:b_c2.offset_bytes     atIndex:2];
            [enc setBuffer:t_d_c2.buf   offset:t_d_c2.offset_bytes   atIndex:3];
            [enc setBytes:&bp2 length:sizeof(bp2) atIndex:4];
            dispatch_2d(enc, pso_bias_silu_bwd, gw_c2, tM2, tx_c2, ty_c2);

            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                         t_d_c2, t_db_partials, db_c2, tM2, conv.c2, conv.c2, db_scale);

            ConvParams cp2{N, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 0u, db_scale, conv.k2_pad()};
            [enc setBuffer:t_c1_out.buf   offset:t_c1_out.offset_bytes   atIndex:0];
            [enc setBuffer:t_conv_col.buf offset:t_conv_col.offset_bytes atIndex:1];
            [enc setBytes:&cp2 length:sizeof(cp2) atIndex:2];
            dispatch_2d(enc, pso_im2col_nhwc, conv.k2_pad(), tM2, 32u, 8u);
            [enc endEncoding];
        }
        [gemm_t_c2_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_c2 rightMatrix:m_t_col2 resultMatrix:m_dW_c2];
        [gemm_t_c2_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_c2 rightMatrix:m_W_c2   resultMatrix:m_t_col2];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            ConvParams cp2{N, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 0u, db_scale, conv.k2_pad()};
            [enc setBuffer:t_conv_col.buf offset:t_conv_col.offset_bytes atIndex:0];
            [enc setBuffer:t_d_c1.buf     offset:t_d_c1.offset_bytes     atIndex:1];
            [enc setBytes:&cp2 length:sizeof(cp2) atIndex:2];
            uint32_t tx_c = std::min(32u, conv.c1), ty_c = 256u / std::max(1u, tx_c);
            dispatch_2d(enc, pso_col2im_nhwc, conv.c1, tM1, tx_c, ty_c);

            BiasActParams bp1{tM1, conv.c1, conv.c1, 1.0f};
            [enc setBuffer:t_d_c1.buf   offset:t_d_c1.offset_bytes   atIndex:0];
            [enc setBuffer:t_c1_pre.buf offset:t_c1_pre.offset_bytes atIndex:1];
            [enc setBuffer:b_c1.buf     offset:b_c1.offset_bytes     atIndex:2];
            [enc setBuffer:t_d_c1.buf   offset:t_d_c1.offset_bytes   atIndex:3];
            [enc setBytes:&bp1 length:sizeof(bp1) atIndex:4];
            dispatch_2d(enc, pso_bias_silu_bwd, gw_c1, tM1, tx_c1, ty_c1);

            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                         t_d_c1, t_db_partials, db_c1, tM1, conv.c1, conv.c1, db_scale);

            ConvParams cp1{N, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_dim_pad, 0u, db_scale, conv.k1_pad()};
            [enc setBuffer:t_obs.buf      offset:t_obs.offset_bytes      atIndex:0];
            [enc setBuffer:t_conv_col.buf offset:t_conv_col.offset_bytes atIndex:1];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:2];
            uint32_t tx_k = std::min(32u, conv.k1_pad()), ty_k = 256u / std::max(1u, tx_k);
            dispatch_2d(enc, pso_im2col_nchw, conv.k1_pad(), tM1, tx_k, ty_k);
            [enc endEncoding];
        }
        [gemm_t_c1_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_c1 rightMatrix:m_t_col1 resultMatrix:m_dW_c1];
        if (need_input_grad && gemm_t_c1_dX) {
            [gemm_t_c1_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_c1 rightMatrix:m_W_c1 resultMatrix:m_t_col1];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            ConvParams cp1{N, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_dim_pad, 0u, db_scale, conv.k1_pad()};
            [enc setBuffer:t_conv_col.buf offset:t_conv_col.offset_bytes atIndex:0];
            [enc setBuffer:t_d_obs.buf    offset:t_d_obs.offset_bytes    atIndex:1];
            [enc setBytes:&cp1 length:sizeof(cp1) atIndex:2];
            dispatch_1d(enc, pso_col2im_nchw, N * conv.c_in * conv.h_in * conv.w_in);
            [enc endEncoding];
        }
    } else if (conv.enabled()) {
        [gemm_t_enc_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_enc_u rightMatrix:m_W_enc resultMatrix:m_t_d_enc_in];

        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        id<MTLBuffer> w_buf = active_weights_buf();

        // Unpack d_enc_in -> t_d_c2 (+ trailing flat d_obs if need_input_grad)
        PackConvParams pcp{N, conv.c2_out_elems(), conv.flat_dim, conv.c_in * conv.h_in * conv.w_in,
                           obs_dim_pad, enc_in_pad, need_input_grad ? 1u : 0u, 0u};
        [enc setBuffer:t_d_enc_in.buf offset:t_d_enc_in.offset_bytes atIndex:0];
        [enc setBuffer:t_d_c2.buf     offset:t_d_c2.offset_bytes     atIndex:1];
        [enc setBuffer:(need_input_grad ? t_d_obs.buf : t_d_enc_in.buf)
                offset:(need_input_grad ? t_d_obs.offset_bytes : t_d_enc_in.offset_bytes) atIndex:2];
        [enc setBytes:&pcp length:sizeof(pcp) atIndex:3];
        dispatch_2d(enc, pso_unpack_conv_bwd, enc_in_dim, N, 32u, 8u);

        // Conv2 SiLU backward (in-place t_d_c2 -> d_c2_pre)
        uint32_t c2_tot = N * conv.c2_out_elems();
        [enc setBuffer:t_d_c2.buf   offset:t_d_c2.offset_bytes   atIndex:0];
        [enc setBuffer:t_c2_pre.buf offset:t_c2_pre.offset_bytes atIndex:1];
        [enc setBytes:&c2_tot length:sizeof(c2_tot) atIndex:2];
        dispatch_1d(enc, pso_silu_bwd_inplace, c2_tot);

        auto encode_conv_dw_db = [&](const Tensor& x_t, const Tensor& d_pre_t, const Tensor& dW_t, const Tensor& db_t, ConvParams cp) {
            const bool can_tile = (std::min(16u, cp.C_in) * (cp.H_in + 2u) * (cp.W_in + 2u) <= 3072u) &&
                                  (std::min(8u, cp.C_out) * cp.H_out * cp.W_out <= 1024u);
            if (can_tile) {
                const uint32_t split_n  = std::min(64u, std::max(1u, cp.N / 16u));
                const uint32_t ic_tiles = (cp.C_in  + 15u) / 16u;
                const uint32_t oc_tiles = (cp.C_out + 7u)  / 8u;
                cp.split_n = split_n;
                [enc setBuffer:x_t.buf            offset:x_t.offset_bytes            atIndex:0];
                [enc setBuffer:d_pre_t.buf        offset:d_pre_t.offset_bytes        atIndex:1];
                [enc setBuffer:t_conv_dw_part.buf offset:t_conv_dw_part.offset_bytes atIndex:2];
                [enc setBuffer:t_conv_db_part.buf offset:t_conv_db_part.offset_bytes atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                dispatch_groups_3d(enc, pso_conv_bwd_dw_part, ic_tiles, oc_tiles, split_n, 128u);

                [enc setBuffer:t_conv_dw_part.buf offset:t_conv_dw_part.offset_bytes atIndex:0];
                [enc setBuffer:t_conv_db_part.buf offset:t_conv_db_part.offset_bytes atIndex:1];
                [enc setBuffer:dW_t.buf           offset:dW_t.offset_bytes           atIndex:2];
                [enc setBuffer:db_t.buf           offset:db_t.offset_bytes           atIndex:3];
                [enc setBytes:&cp length:sizeof(cp) atIndex:4];
                dispatch_1d(enc, pso_conv_reduce_part, cp.C_out * cp.C_in * 9u + cp.C_out);
            } else {
                [enc setBuffer:x_t.buf     offset:x_t.offset_bytes     atIndex:0];
                [enc setBuffer:d_pre_t.buf offset:d_pre_t.offset_bytes atIndex:1];
                [enc setBuffer:dW_t.buf    offset:dW_t.offset_bytes    atIndex:2];
                [enc setBytes:&cp length:sizeof(cp) atIndex:3];
                dispatch_groups(enc, pso_conv_bwd_dw, cp.C_out * cp.C_in * 9u, 256u);

                [enc setBuffer:d_pre_t.buf offset:d_pre_t.offset_bytes atIndex:0];
                [enc setBuffer:db_t.buf    offset:db_t.offset_bytes    atIndex:1];
                [enc setBytes:&cp length:sizeof(cp) atIndex:2];
                dispatch_groups(enc, pso_conv_bwd_db, cp.C_out, 256u);
            }
        };

        auto encode_conv_dx = [&](const Tensor& d_pre_t, const Tensor& W_t, const Tensor& d_x_t, const ConvParams& cp) {
            [enc setBuffer:d_pre_t.buf offset:d_pre_t.offset_bytes       atIndex:0];
            [enc setBuffer:w_buf       offset:active_weight_offset(W_t)  atIndex:1];
            [enc setBuffer:d_x_t.buf   offset:d_x_t.offset_bytes         atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            if (cp.C_out * cp.H_out * cp.W_out <= 4096u) {
                dispatch_groups(enc, pso_conv_bwd_dx_tiled, cp.N, 128u);
            } else {
                dispatch_1d(enc, pso_conv_bwd_dx, cp.N * cp.C_in * cp.H_in * cp.W_in);
            }
        };

        // Conv2 dW, db, dX -> t_d_c1
        ConvParams cp2{N, conv.c1, conv.h1, conv.w1, conv.c2, conv.h2, conv.w2, conv.s2, conv.c1_out_elems(), 0u, db_scale, 0u};
        encode_conv_dw_db(t_c1_out, t_d_c2, dW_c2, db_c2, cp2);
        encode_conv_dx(t_d_c2, W_c2, t_d_c1, cp2);

        // Conv1 SiLU backward (in-place t_d_c1 -> d_c1_pre)
        uint32_t c1_tot = N * conv.c1_out_elems();
        [enc setBuffer:t_d_c1.buf   offset:t_d_c1.offset_bytes   atIndex:0];
        [enc setBuffer:t_c1_pre.buf offset:t_c1_pre.offset_bytes atIndex:1];
        [enc setBytes:&c1_tot length:sizeof(c1_tot) atIndex:2];
        dispatch_1d(enc, pso_silu_bwd_inplace, c1_tot);

        // Conv1 dW, db (+ dX -> t_d_obs if need_input_grad)
        ConvParams cp1{N, conv.c_in, conv.h_in, conv.w_in, conv.c1, conv.h1, conv.w1, conv.s1, obs_dim_pad, 0u, db_scale, 0u};
        encode_conv_dw_db(t_obs, t_d_c1, dW_c1, db_c1, cp1);
        if (need_input_grad) {
            encode_conv_dx(t_d_c1, W_c1, t_d_obs, cp1);
        }
        [enc endEncoding];
    } else if (entity.enabled()) {
        [gemm_t_enc_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_enc_u rightMatrix:m_W_enc resultMatrix:m_t_d_enc_in];

        const uint32_t K  = entity.max_entities;
        const uint32_t Dm = entity.embed_dim;
        const uint32_t NK = N * K;
        EntityParams ep{N, entity.ego_dim, entity.ego_pad(), K, entity.ent_dim, entity.ent_pad(),
                        Dm, entity.num_heads, entity.head_dim(), obs_dim_pad, enc_in_pad,
                        1.0f / std::sqrt(static_cast<float>(entity.head_dim()))};
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:t_d_enc_in.buf offset:t_d_enc_in.offset_bytes atIndex:0];
            [enc setBuffer:t_q_raw.buf    offset:t_q_raw.offset_bytes    atIndex:1];
            [enc setBuffer:b_q.buf        offset:b_q.offset_bytes        atIndex:2];
            [enc setBuffer:t_kv_raw.buf   offset:t_kv_raw.offset_bytes   atIndex:3];
            [enc setBuffer:b_kv.buf       offset:b_kv.offset_bytes       atIndex:4];
            [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:5];
            [enc setBuffer:t_d_q.buf      offset:t_d_q.offset_bytes      atIndex:6];
            [enc setBuffer:t_d_kv.buf     offset:t_d_kv.offset_bytes     atIndex:7];
            [enc setBuffer:t_d_ent_h.buf  offset:t_d_ent_h.offset_bytes  atIndex:8];
            [enc setBytes:&ep length:sizeof(ep) atIndex:9];
            dispatch_1d(enc, pso_ent_mha_bwd, N * (Dm >> 2u));

            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                         t_d_q, t_db_partials, db_q, N, Dm, Dm, db_scale);
            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                         t_d_kv, t_db_partials, db_kv, NK, 2u * Dm, 2u * Dm, db_scale);
            [enc endEncoding];
        }
        MPSMatrix* m_eh = entity.self_attn ? m_t_ent_h1 : m_t_ent_h;
        [gemm_t_q_dW      encodeToCommandBuffer:cmd leftMatrix:m_t_d_q  rightMatrix:m_t_ego_in resultMatrix:m_dW_q];
        [gemm_t_kv_dW     encodeToCommandBuffer:cmd leftMatrix:m_t_d_kv rightMatrix:m_eh       resultMatrix:m_dW_kv];
        [gemm_t_kv_dX_acc encodeToCommandBuffer:cmd leftMatrix:m_t_d_kv rightMatrix:m_W_kv     resultMatrix:m_t_d_ent_h];
        if (entity.self_attn) {
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                             t_d_ent_h, t_db_partials, db_sa_out, NK, Dm, Dm, db_scale);
                [enc endEncoding];
            }
            [gemm_t_sa_out_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_ent_h rightMatrix:m_t_sa_ctx resultMatrix:m_dW_sa_out];
            [gemm_t_sa_out_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_ent_h rightMatrix:m_W_sa_out resultMatrix:m_t_d_sa_ctx];
            {
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:t_d_sa_ctx.buf offset:t_d_sa_ctx.offset_bytes atIndex:0];
                [enc setBuffer:t_sa_qkv.buf   offset:t_sa_qkv.offset_bytes   atIndex:1];
                [enc setBuffer:b_sa_qkv.buf   offset:b_sa_qkv.offset_bytes   atIndex:2];
                [enc setBuffer:t_ent_mask.buf offset:t_ent_mask.offset_bytes atIndex:3];
                [enc setBuffer:t_d_sa_qkv.buf offset:t_d_sa_qkv.offset_bytes atIndex:4];
                [enc setBytes:&ep length:sizeof(ep) atIndex:5];
                uint32_t sa_sgs = (K <= 16u) ? 4u : 1u;
                dispatch_groups(enc, pso_ent_sa_bwd, (N * entity.num_heads + sa_sgs - 1u) / sa_sgs, sa_sgs * 32u);

                encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                             t_d_sa_qkv, t_db_partials, db_sa_qkv, NK, 3u * Dm, 3u * Dm, db_scale);
                [enc endEncoding];
            }
            [gemm_t_sa_qkv_dW     encodeToCommandBuffer:cmd leftMatrix:m_t_d_sa_qkv rightMatrix:m_t_ent_h  resultMatrix:m_dW_sa_qkv];
            [gemm_t_sa_qkv_dX_acc encodeToCommandBuffer:cmd leftMatrix:m_t_d_sa_qkv rightMatrix:m_W_sa_qkv resultMatrix:m_t_d_ent_h];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            const uint32_t gw_dm = use_fp16 ? (Dm >> 2u) : Dm;
            const uint32_t tx = std::min(32u, gw_dm), ty = 256u / std::max(1u, tx);
            BiasActParams bp{NK, Dm, Dm, 1.0f};
            [enc setBuffer:t_d_ent_h.buf offset:t_d_ent_h.offset_bytes atIndex:0];
            [enc setBuffer:t_ent_u.buf   offset:t_ent_u.offset_bytes   atIndex:1];
            [enc setBuffer:b_ent.buf     offset:b_ent.offset_bytes     atIndex:2];
            [enc setBuffer:t_d_ent_u.buf offset:t_d_ent_u.offset_bytes atIndex:3];
            [enc setBytes:&bp length:sizeof(bp) atIndex:4];
            dispatch_2d(enc, pso_bias_silu_bwd, gw_dm, NK, tx, ty);

            encode_coalesced_bias_reduce(enc, pso_reduce_bias_p1, pso_reduce_bias_p2,
                                         t_d_ent_u, t_db_partials, db_ent, NK, Dm, Dm, db_scale);
            [enc endEncoding];
        }
        [gemm_t_ent_dW encodeToCommandBuffer:cmd leftMatrix:m_t_d_ent_u rightMatrix:m_t_ent_in resultMatrix:m_dW_ent];
        if (need_input_grad) {
            [gemm_t_q_dX   encodeToCommandBuffer:cmd leftMatrix:m_t_d_q     rightMatrix:m_W_q   resultMatrix:m_t_d_ego_q];
            [gemm_t_ent_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_ent_u rightMatrix:m_W_ent resultMatrix:m_t_d_ent_in];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:t_d_enc_in.buf offset:t_d_enc_in.offset_bytes atIndex:0];
            [enc setBuffer:t_d_ego_q.buf  offset:t_d_ego_q.offset_bytes  atIndex:1];
            [enc setBuffer:t_d_ent_in.buf offset:t_d_ent_in.offset_bytes atIndex:2];
            [enc setBuffer:t_d_obs.buf    offset:t_d_obs.offset_bytes    atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            dispatch_1d(enc, pso_ent_repack_dobs, NK);
            [enc endEncoding];
        }
    } else if (need_input_grad && gemm_t_enc_dX) {
        [gemm_t_enc_dX encodeToCommandBuffer:cmd leftMatrix:m_t_d_enc_u rightMatrix:m_W_enc resultMatrix:m_t_d_obs];
    }
}

struct CheckpointHeaderV7 {
    uint32_t magic;
    uint32_t version;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t critic_obs_dim;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t arch_type;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t use_obs_rms;
    uint32_t use_symlog;
    uint32_t conv_c_in;
    uint32_t conv_h_in;
    uint32_t conv_w_in;
    uint32_t conv_c1;
    uint32_t conv_c2;
    uint64_t weights_bytes;
};

struct CheckpointHeaderV9 {
    uint32_t magic;
    uint32_t version;
    uint32_t obs_dim;
    uint32_t obs_dim_pad;
    uint32_t critic_obs_dim;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t arch_type;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t use_obs_rms;
    uint32_t use_symlog;
    uint32_t conv_c_in;
    uint32_t conv_h_in;
    uint32_t conv_w_in;
    uint32_t conv_c1;
    uint32_t conv_c2;
    uint32_t entity_ego;
    uint32_t entity_max;
    uint32_t entity_dim;
    uint32_t entity_embed;
    uint32_t entity_heads;
    uint32_t entity_self_attn;
    uint64_t weights_bytes;
};

static bool read_checkpoint_header(FILE* f, CheckpointHeader& hdr) {
    uint32_t mv[2] = {0u, 0u};
    if (std::fread(mv, sizeof(uint32_t), 2, f) != 2 || mv[0] != 0x4D505546u) return false;
    std::fseek(f, 0, SEEK_SET);
    if (mv[1] == 10u) {
        bool ok = (std::fread(&hdr, sizeof(hdr), 1, f) == 1);
        if (ok && hdr.loop_depth == 0u) hdr.loop_depth = 1u;
        return ok;
    } else if (mv[1] == 8u || mv[1] == 9u) {
        CheckpointHeaderV9 v9{};
        if (std::fread(&v9, sizeof(v9), 1, f) != 1) return false;
        hdr = CheckpointHeader{};
        hdr.magic            = v9.magic;
        hdr.version          = v9.version;
        hdr.obs_dim          = v9.obs_dim;
        hdr.obs_dim_pad      = v9.obs_dim_pad;
        hdr.critic_obs_dim   = v9.critic_obs_dim;
        hdr.hidden_size      = v9.hidden_size;
        hdr.num_layers       = v9.num_layers;
        hdr.arch_type        = v9.arch_type;
        hdr.action_type      = v9.action_type;
        hdr.action_branches  = v9.action_branches;
        for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) hdr.branch_sizes[i] = v9.branch_sizes[i];
        hdr.actor_out_dim    = v9.actor_out_dim;
        hdr.use_obs_rms      = v9.use_obs_rms;
        hdr.use_symlog       = v9.use_symlog;
        hdr.conv_c_in        = v9.conv_c_in;
        hdr.conv_h_in        = v9.conv_h_in;
        hdr.conv_w_in        = v9.conv_w_in;
        hdr.conv_c1          = v9.conv_c1;
        hdr.conv_c2          = v9.conv_c2;
        hdr.entity_ego       = v9.entity_ego;
        hdr.entity_max       = v9.entity_max;
        hdr.entity_dim       = v9.entity_dim;
        hdr.entity_embed     = v9.entity_embed;
        hdr.entity_heads     = v9.entity_heads;
        hdr.entity_self_attn = (mv[1] == 8u) ? 0u : v9.entity_self_attn;
        hdr.loop_depth       = 1u;
        hdr.weights_bytes    = v9.weights_bytes;
        return true;
    } else if (mv[1] == 7u) {
        CheckpointHeaderV7 v7{};
        if (std::fread(&v7, sizeof(v7), 1, f) != 1) return false;
        hdr = CheckpointHeader{};
        hdr.magic           = v7.magic;
        hdr.version         = v7.version;
        hdr.obs_dim         = v7.obs_dim;
        hdr.obs_dim_pad     = v7.obs_dim_pad;
        hdr.critic_obs_dim  = v7.critic_obs_dim;
        hdr.hidden_size     = v7.hidden_size;
        hdr.num_layers      = v7.num_layers;
        hdr.arch_type       = v7.arch_type;
        hdr.action_type     = v7.action_type;
        hdr.action_branches = v7.action_branches;
        for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) hdr.branch_sizes[i] = v7.branch_sizes[i];
        hdr.actor_out_dim   = v7.actor_out_dim;
        hdr.use_obs_rms     = v7.use_obs_rms;
        hdr.use_symlog      = v7.use_symlog;
        hdr.conv_c_in       = v7.conv_c_in;
        hdr.conv_h_in       = v7.conv_h_in;
        hdr.conv_w_in       = v7.conv_w_in;
        hdr.conv_c1         = v7.conv_c1;
        hdr.conv_c2         = v7.conv_c2;
        hdr.loop_depth      = 1u;
        hdr.weights_bytes   = v7.weights_bytes;
        return true;
    }
    return false;
}

bool PufferNet::peek_checkpoint(const std::string& path, CheckpointHeader& hdr) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = read_checkpoint_header(f, hdr);
    std::fclose(f);
    return ok;
}

bool PufferNet::save_checkpoint(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot open '%s' for writing\n", path.c_str());
        return false;
    }
    CheckpointHeader hdr{};
    hdr.magic            = 0x4D505546u;
    hdr.version          = (loop_depth > 1u) ? 10u : 9u;
    hdr.obs_dim          = obs_dim;
    hdr.obs_dim_pad      = obs_dim_pad;
    hdr.critic_obs_dim   = critic_obs_dim;
    hdr.hidden_size      = hidden_size;
    hdr.num_layers       = num_layers;
    hdr.arch_type        = arch_type;
    hdr.action_type      = act_spec.action_type;
    hdr.action_branches  = act_spec.action_branches;
    for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) hdr.branch_sizes[i] = act_spec.branch_sizes[i];
    hdr.actor_out_dim    = actor_out_dim;
    hdr.use_obs_rms      = has_obs_rms ? 1u : 0u;
    hdr.use_symlog       = use_symlog ? 1u : 0u;
    hdr.conv_c_in        = conv.c_in;
    hdr.conv_h_in        = conv.h_in;
    hdr.conv_w_in        = conv.w_in;
    hdr.conv_c1          = conv.c1;
    hdr.conv_c2          = conv.c2;
    hdr.entity_ego       = entity.ego_dim;
    hdr.entity_max       = entity.max_entities;
    hdr.entity_dim       = entity.ent_dim;
    hdr.entity_embed     = entity.embed_dim;
    hdr.entity_heads     = entity.num_heads;
    hdr.entity_self_attn = entity.self_attn ? 1u : 0u;
    hdr.loop_depth       = loop_depth;
    hdr.weights_bytes    = static_cast<uint64_t>(weights_arena.total_bytes);

    bool hdr_ok = false;
    if (loop_depth > 1u) {
        hdr_ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    } else {
        CheckpointHeaderV9 v9{};
        v9.magic            = hdr.magic;
        v9.version          = 9u;
        v9.obs_dim          = hdr.obs_dim;
        v9.obs_dim_pad      = hdr.obs_dim_pad;
        v9.critic_obs_dim   = hdr.critic_obs_dim;
        v9.hidden_size      = hdr.hidden_size;
        v9.num_layers       = hdr.num_layers;
        v9.arch_type        = hdr.arch_type;
        v9.action_type      = hdr.action_type;
        v9.action_branches  = hdr.action_branches;
        for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) v9.branch_sizes[i] = hdr.branch_sizes[i];
        v9.actor_out_dim    = hdr.actor_out_dim;
        v9.use_obs_rms      = hdr.use_obs_rms;
        v9.use_symlog       = hdr.use_symlog;
        v9.conv_c_in        = hdr.conv_c_in;
        v9.conv_h_in        = hdr.conv_h_in;
        v9.conv_w_in        = hdr.conv_w_in;
        v9.conv_c1          = hdr.conv_c1;
        v9.conv_c2          = hdr.conv_c2;
        v9.entity_ego       = hdr.entity_ego;
        v9.entity_max       = hdr.entity_max;
        v9.entity_dim       = hdr.entity_dim;
        v9.entity_embed     = hdr.entity_embed;
        v9.entity_heads     = hdr.entity_heads;
        v9.entity_self_attn = hdr.entity_self_attn;
        v9.weights_bytes    = hdr.weights_bytes;
        hdr_ok = (std::fwrite(&v9, sizeof(v9), 1, f) == 1);
    }
    bool ok = hdr_ok &&
              (std::fwrite(weights_arena.buf.contents, 1, weights_arena.total_bytes, f) == weights_arena.total_bytes);
    if (ok && has_obs_rms) {
        ok = (std::fwrite(rms_count.host_ptr,   sizeof(float), obs_dim, f) == obs_dim) &&
             (std::fwrite(rms_mean.host_ptr,    sizeof(float), obs_dim, f) == obs_dim) &&
             (std::fwrite(rms_m2.host_ptr,      sizeof(float), obs_dim, f) == obs_dim) &&
             (std::fwrite(rms_inv_std.host_ptr, sizeof(float), obs_dim, f) == obs_dim);
        if (ok && has_critic_obs()) {
            ok = (std::fwrite(c_rms_count.host_ptr,   sizeof(float), critic_obs_dim, f) == critic_obs_dim) &&
                 (std::fwrite(c_rms_mean.host_ptr,    sizeof(float), critic_obs_dim, f) == critic_obs_dim) &&
                 (std::fwrite(c_rms_m2.host_ptr,      sizeof(float), critic_obs_dim, f) == critic_obs_dim) &&
                 (std::fwrite(c_rms_inv_std.host_ptr, sizeof(float), critic_obs_dim, f) == critic_obs_dim);
        }
    }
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
    bool ok = read_checkpoint_header(f, hdr) &&
              hdr.obs_dim == obs_dim && hdr.obs_dim_pad == obs_dim_pad &&
              hdr.hidden_size == hidden_size && hdr.num_layers == num_layers &&
              hdr.arch_type == arch_type &&
              hdr.action_type == act_spec.action_type &&
              hdr.action_branches == act_spec.action_branches &&
              hdr.actor_out_dim == actor_out_dim &&
              hdr.conv_c_in == conv.c_in && hdr.conv_h_in == conv.h_in && hdr.conv_w_in == conv.w_in &&
              hdr.conv_c1 == conv.c1 && hdr.conv_c2 == conv.c2 &&
              hdr.entity_ego == entity.ego_dim && hdr.entity_max == entity.max_entities &&
              hdr.entity_dim == entity.ent_dim && hdr.entity_embed == entity.embed_dim &&
              hdr.entity_heads == entity.num_heads &&
              hdr.entity_self_attn == (entity.self_attn ? 1u : 0u) &&
              hdr.loop_depth == loop_depth;
    if (ok && !mp_is_continuous(act_spec.action_type)) {
        for (uint32_t i = 0; i < act_spec.action_branches; ++i) {
            if (hdr.branch_sizes[i] != act_spec.branch_sizes[i]) ok = false;
        }
    }
    const bool exact_critic = (hdr.critic_obs_dim == critic_obs_dim) &&
                              (hdr.weights_bytes == static_cast<uint64_t>(weights_arena.total_bytes));
    const bool actor_transfer = (!exact_critic) && (hdr.critic_obs_dim == 0u || critic_obs_dim == 0u);
    if (ok && !exact_critic && !actor_transfer) ok = false;

    if (ok && exact_critic) {
        ok = (std::fread(weights_arena.buf.contents, 1, weights_arena.total_bytes, f) == weights_arena.total_bytes);
    } else if (ok && actor_transfer) {
        // Seamless BC <-> CTDE-PPO / Eval actor weight transfer (actor prefix has identical byte layout)
        std::vector<uint8_t> tmp(hdr.weights_bytes);
        ok = (std::fread(tmp.data(), 1, hdr.weights_bytes, f) == hdr.weights_bytes);
        if (ok) {
            size_t actor_end = log_std.offset_bytes + log_std.byte_size();
            size_t copy_n = std::min<size_t>(actor_end, std::min<size_t>(tmp.size(), weights_arena.total_bytes));
            std::memcpy(weights_arena.buf.contents, tmp.data(), copy_n);
        }
    }
    if (ok) {
        if (exact_critic) use_symlog = (hdr.use_symlog != 0u);
        if (hdr.use_obs_rms != 0u) {
            has_obs_rms = true;
            ok = (std::fread(rms_count.host_ptr,   sizeof(float), obs_dim, f) == obs_dim) &&
                 (std::fread(rms_mean.host_ptr,    sizeof(float), obs_dim, f) == obs_dim) &&
                 (std::fread(rms_m2.host_ptr,      sizeof(float), obs_dim, f) == obs_dim) &&
                 (std::fread(rms_inv_std.host_ptr, sizeof(float), obs_dim, f) == obs_dim);
            if (ok && exact_critic && has_critic_obs()) {
                ok = (std::fread(c_rms_count.host_ptr,   sizeof(float), critic_obs_dim, f) == critic_obs_dim) &&
                     (std::fread(c_rms_mean.host_ptr,    sizeof(float), critic_obs_dim, f) == critic_obs_dim) &&
                     (std::fread(c_rms_m2.host_ptr,      sizeof(float), critic_obs_dim, f) == critic_obs_dim) &&
                     (std::fread(c_rms_inv_std.host_ptr, sizeof(float), critic_obs_dim, f) == critic_obs_dim);
            }
        } else {
            has_obs_rms = false;
            for (uint32_t d = 0; d < obs_dim; ++d) {
                rms_count.host_ptr[d]   = 0.0f;
                rms_mean.host_ptr[d]    = 0.0f;
                rms_m2.host_ptr[d]      = 0.0f;
                rms_inv_std.host_ptr[d] = 1.0f;
            }
        }
    }
    std::fclose(f);
    if (!ok) {
        std::fprintf(stderr, "[metalpuffer] ERROR: checkpoint mismatch or read error for '%s'\n", path.c_str());
    }
    return ok;
}

// ============================================================================
// Zero-Padding Standalone Inference Export (v5: Conv2D, Entity Cross+Self-Attn, Symlog, MinGRU/MLP)
// ============================================================================
struct MpwHeaderV5 {
    uint32_t magic;            // 0x3157504Du ("MPW1")
    uint32_t version;          // 5u (v4 + Entity Self-Attention Transformer)
    uint32_t obs_dim;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t action_type;
    uint32_t action_branches;
    uint32_t branch_sizes[MAX_ACT_BRANCHES];
    uint32_t actor_out_dim;
    uint32_t has_obs_rms;
    uint32_t use_symlog;
    uint32_t conv_c_in;
    uint32_t conv_h_in;
    uint32_t conv_w_in;
    uint32_t conv_c1;
    uint32_t conv_c2;
    uint32_t conv_s1;
    uint32_t conv_s2;
    uint32_t arch_type;        // v3+: ARCH_MINGRU (0) or ARCH_MLP (1)
    uint32_t entity_ego;       // v4+: ego_dim (0 if disabled)
    uint32_t entity_max;       // v4+: max_entities
    uint32_t entity_dim;       // v4+: ent_dim
    uint32_t entity_embed;     // v4+: embed_dim
    uint32_t entity_heads;     // v4+: num_heads
    uint32_t entity_self_attn; // v5+: 1 if masked entity-to-entity self-attention is enabled
};

struct MpwHeaderV6 {
    MpwHeaderV5 v5;
    uint32_t    loop_depth;    // v6+: 2..MAX_LOOP_DEPTH for looped-depth residual MLP
};

static void write_json_f32_array(FILE* f, const float* data, size_t n) {
    std::fputc('[', f);
    for (size_t i = 0; i < n; ++i) {
        if (i > 0) std::fputc(',', f);
        std::fprintf(f, "%.9g", data[i]);  // 9 digits: the fewest that give every float back
    }
    std::fputc(']', f);
}

bool PufferNet::export_infer_json(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot open '%s' for writing\n", path.c_str());
        return false;
    }

    const char* atype_str = (act_spec.action_type == ACT_CONTINUOUS_TANH) ? "continuous_tanh"
                          : ((act_spec.action_type == ACT_CONTINUOUS) ? "continuous"
                          : ((act_spec.action_type == ACT_MULTIDISCRETE) ? "multidiscrete" : "discrete"));

    // Strip enc_in_pad trailing columns from W_enc -> exact [H, enc_in_dim]
    std::vector<float> w_enc_packed(static_cast<size_t>(hidden_size) * enc_in_dim);
    for (uint32_t h = 0; h < hidden_size; ++h) {
        for (uint32_t d = 0; d < enc_in_dim; ++d) {
            w_enc_packed[static_cast<size_t>(h) * enc_in_dim + d] =
                W_enc.host_ptr[static_cast<size_t>(h) * enc_in_pad + d];
        }
    }

    std::fprintf(f, "{\n");
    std::fprintf(f, "  \"format\": \"metalpuffer-infer-v2\",\n");
    std::fprintf(f, "  \"arch\": \"%s\",\n", is_mlp() ? "mlp" : "mingru");
    std::fprintf(f, "  \"obs_dim\": %u,\n", obs_dim);
    std::fprintf(f, "  \"hidden_size\": %u,\n", hidden_size);
    std::fprintf(f, "  \"num_layers\": %u,\n", num_layers);
    std::fprintf(f, "  \"loop_depth\": %u,\n", loop_depth);
    std::fprintf(f, "  \"action_type\": \"%s\",\n", atype_str);
    std::fprintf(f, "  \"action_branches\": %u,\n", act_spec.action_branches);
    std::fprintf(f, "  \"branch_sizes\": [");
    if (mp_is_continuous(act_spec.action_type)) {
        std::fprintf(f, "%u", act_spec.action_branches);
    } else {
        for (uint32_t i = 0; i < act_spec.action_branches; ++i) {
            if (i > 0) std::fputc(',', f);
            std::fprintf(f, "%u", act_spec.branch_sizes[i]);
        }
    }
    std::fprintf(f, "],\n");
    std::fprintf(f, "  \"actor_out_dim\": %u,\n", actor_out_dim);
    std::fprintf(f, "  \"has_obs_rms\": %s,\n", has_obs_rms ? "true" : "false");
    std::fprintf(f, "  \"use_symlog\": %s,\n", use_symlog ? "true" : "false");
    if (has_obs_rms) {
        std::fprintf(f, "  \"obs_rms\": {\"mean\": ");
        write_json_f32_array(f, rms_mean.host_ptr, obs_dim);
        std::fprintf(f, ", \"inv_std\": ");
        write_json_f32_array(f, rms_inv_std.host_ptr, obs_dim);
        std::fprintf(f, "},\n");
    } else {
        std::fprintf(f, "  \"obs_rms\": null,\n");
    }
    if (conv.enabled()) {
        std::vector<float> w_c1_p(static_cast<size_t>(conv.c1) * conv.k1());
        std::vector<float> w_c2_p(static_cast<size_t>(conv.c2) * conv.k2());
        for (uint32_t oc = 0; oc < conv.c1; ++oc)
            std::memcpy(&w_c1_p[oc * conv.k1()], &W_c1.host_ptr[oc * conv.k1_pad()], conv.k1() * sizeof(float));
        for (uint32_t oc = 0; oc < conv.c2; ++oc)
            std::memcpy(&w_c2_p[oc * conv.k2()], &W_c2.host_ptr[oc * conv.k2_pad()], conv.k2() * sizeof(float));
        std::fprintf(f, "  \"conv\": {\n");
        std::fprintf(f, "    \"c_in\": %u, \"h_in\": %u, \"w_in\": %u,\n", conv.c_in, conv.h_in, conv.w_in);
        std::fprintf(f, "    \"c1\": %u, \"h1\": %u, \"w1\": %u, \"s1\": %u,\n", conv.c1, conv.h1, conv.w1, conv.s1);
        std::fprintf(f, "    \"c2\": %u, \"h2\": %u, \"w2\": %u, \"s2\": %u,\n", conv.c2, conv.h2, conv.w2, conv.s2);
        std::fprintf(f, "    \"flat_dim\": %u,\n", conv.flat_dim);
        std::fprintf(f, "    \"W_c1\": ");
        write_json_f32_array(f, w_c1_p.data(), w_c1_p.size());
        std::fprintf(f, ",\n    \"b_c1\": ");
        write_json_f32_array(f, b_c1.host_ptr, b_c1.numel);
        std::fprintf(f, ",\n    \"W_c2\": ");
        write_json_f32_array(f, w_c2_p.data(), w_c2_p.size());
        std::fprintf(f, ",\n    \"b_c2\": ");
        write_json_f32_array(f, b_c2.host_ptr, b_c2.numel);
        std::fprintf(f, "\n  },\n");
    } else {
        std::fprintf(f, "  \"conv\": null,\n");
    }
    if (entity.enabled()) {
        const uint32_t Dm = entity.embed_dim;
        std::vector<float> w_ent_p(static_cast<size_t>(Dm) * entity.ent_dim);
        std::vector<float> w_q_p(static_cast<size_t>(Dm) * entity.ego_dim);
        for (uint32_t r = 0; r < Dm; ++r) {
            std::memcpy(&w_ent_p[static_cast<size_t>(r) * entity.ent_dim],
                        &W_ent.host_ptr[static_cast<size_t>(r) * entity.ent_pad()],
                        entity.ent_dim * sizeof(float));
            std::memcpy(&w_q_p[static_cast<size_t>(r) * entity.ego_dim],
                        &W_q.host_ptr[static_cast<size_t>(r) * entity.ego_pad()],
                        entity.ego_dim * sizeof(float));
        }
        std::fprintf(f, "  \"entity\": {\n");
        std::fprintf(f, "    \"ego_dim\": %u, \"max_entities\": %u, \"ent_dim\": %u, \"embed_dim\": %u, \"num_heads\": %u, \"self_attn\": %s,\n",
                     entity.ego_dim, entity.max_entities, entity.ent_dim, entity.embed_dim, entity.num_heads,
                     entity.self_attn ? "true" : "false");
        std::fprintf(f, "    \"W_ent\": ");
        write_json_f32_array(f, w_ent_p.data(), w_ent_p.size());
        std::fprintf(f, ",\n    \"b_ent\": ");
        write_json_f32_array(f, b_ent.host_ptr, Dm);
        if (entity.self_attn) {
            std::fprintf(f, ",\n    \"W_sa_qkv\": ");
            write_json_f32_array(f, W_sa_qkv.host_ptr, static_cast<size_t>(3u * Dm) * Dm);
            std::fprintf(f, ",\n    \"b_sa_qkv\": ");
            write_json_f32_array(f, b_sa_qkv.host_ptr, 3u * Dm);
            std::fprintf(f, ",\n    \"W_sa_out\": ");
            write_json_f32_array(f, W_sa_out.host_ptr, static_cast<size_t>(Dm) * Dm);
            std::fprintf(f, ",\n    \"b_sa_out\": ");
            write_json_f32_array(f, b_sa_out.host_ptr, Dm);
        }
        std::fprintf(f, ",\n    \"W_q\": ");
        write_json_f32_array(f, w_q_p.data(), w_q_p.size());
        std::fprintf(f, ",\n    \"b_q\": ");
        write_json_f32_array(f, b_q.host_ptr, Dm);
        std::fprintf(f, ",\n    \"W_kv\": ");
        write_json_f32_array(f, W_kv.host_ptr, static_cast<size_t>(2u * Dm) * Dm);
        std::fprintf(f, ",\n    \"b_kv\": ");
        write_json_f32_array(f, b_kv.host_ptr, 2u * Dm);
        std::fprintf(f, "\n  },\n");
    } else {
        std::fprintf(f, "  \"entity\": null,\n");
    }
    std::fprintf(f, "  \"W_enc\": ");
    write_json_f32_array(f, w_enc_packed.data(), w_enc_packed.size());
    std::fprintf(f, ",\n  \"b_enc\": ");
    write_json_f32_array(f, b_enc.host_ptr, hidden_size);
    std::fprintf(f, ",\n  \"layers\": [\n");
    const uint32_t blk_out = blk_out_dim();
    for (uint32_t l = 0; l < num_layers; ++l) {
        std::fprintf(f, "    {\"W_blk\": ");
        write_json_f32_array(f, layers[l].W_blk.host_ptr, static_cast<size_t>(blk_out) * hidden_size);
        std::fprintf(f, ", \"b_blk\": ");
        write_json_f32_array(f, layers[l].b_blk.host_ptr, blk_out);
        if (is_looped_mlp()) {
            std::fprintf(f, ", \"b_loop\": ");
            write_json_f32_array(f, layers[l].b_loop.host_ptr, layers[l].b_loop.numel);
            std::fprintf(f, ", \"g_loop\": ");
            write_json_f32_array(f, layers[l].g_loop.host_ptr, layers[l].g_loop.numel);
        }
        std::fprintf(f, "}%s\n", (l + 1u < num_layers) ? "," : "");
    }
    std::fprintf(f, "  ],\n  \"W_actor\": ");
    write_json_f32_array(f, W_actor.host_ptr, static_cast<size_t>(actor_out_dim) * hidden_size);
    std::fprintf(f, ",\n  \"b_actor\": ");
    write_json_f32_array(f, b_actor.host_ptr, actor_out_dim);
    std::fprintf(f, ",\n  \"log_std\": ");
    if (mp_is_continuous(act_spec.action_type)) {
        write_json_f32_array(f, log_std.host_ptr, act_spec.action_branches);
    } else {
        std::fprintf(f, "null");
    }
    std::vector<float> zeros_h(hidden_size, 0.0f);
    float zero_b = 0.0f;
    const bool zero_scalar_crt = has_critic_obs() || hl_gauss;
    std::fprintf(f, ",\n  \"W_critic\": ");
    write_json_f32_array(f, zero_scalar_crt ? zeros_h.data() : W_critic.host_ptr, hidden_size);
    std::fprintf(f, ",\n  \"b_critic\": ");
    write_json_f32_array(f, zero_scalar_crt ? &zero_b : b_critic.host_ptr, 1u);
    std::fprintf(f, "\n}\n");
    std::fclose(f);
    return true;
}

bool PufferNet::export_infer_mpw(const std::string& path) const {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "[metalpuffer] ERROR: cannot open '%s' for writing\n", path.c_str());
        return false;
    }
    const bool looped_v6 = is_looped_mlp();
    MpwHeaderV5 hdr{};
    hdr.magic            = 0x3157504Du; // "MPW1"
    hdr.version          = looped_v6 ? 6u : 5u;
    hdr.obs_dim          = obs_dim;
    hdr.hidden_size      = hidden_size;
    hdr.num_layers       = num_layers;
    hdr.action_type      = act_spec.action_type;
    hdr.action_branches  = act_spec.action_branches;
    for (uint32_t i = 0; i < MAX_ACT_BRANCHES; ++i) hdr.branch_sizes[i] = act_spec.branch_sizes[i];
    hdr.actor_out_dim    = actor_out_dim;
    hdr.has_obs_rms      = has_obs_rms ? 1u : 0u;
    hdr.use_symlog       = use_symlog ? 1u : 0u;
    hdr.conv_c_in        = conv.c_in;
    hdr.conv_h_in        = conv.h_in;
    hdr.conv_w_in        = conv.w_in;
    hdr.conv_c1          = conv.c1;
    hdr.conv_c2          = conv.c2;
    hdr.conv_s1          = conv.s1;
    hdr.conv_s2          = conv.s2;
    hdr.arch_type        = arch_type;
    hdr.entity_ego       = entity.ego_dim;
    hdr.entity_max       = entity.max_entities;
    hdr.entity_dim       = entity.ent_dim;
    hdr.entity_embed     = entity.embed_dim;
    hdr.entity_heads     = entity.num_heads;
    hdr.entity_self_attn = entity.self_attn ? 1u : 0u;

    std::vector<float> w_enc_packed(static_cast<size_t>(hidden_size) * enc_in_dim);
    for (uint32_t h = 0; h < hidden_size; ++h) {
        for (uint32_t d = 0; d < enc_in_dim; ++d) {
            w_enc_packed[static_cast<size_t>(h) * enc_in_dim + d] =
                W_enc.host_ptr[static_cast<size_t>(h) * enc_in_pad + d];
        }
    }

    bool ok = false;
    if (looped_v6) {
        MpwHeaderV6 hdr6{hdr, loop_depth};
        ok = (std::fwrite(&hdr6, sizeof(hdr6), 1, f) == 1);
    } else {
        ok = (std::fwrite(&hdr, sizeof(hdr), 1, f) == 1);
    }
    if (ok && has_obs_rms) {
        ok = (std::fwrite(rms_mean.host_ptr,    sizeof(float), obs_dim, f) == obs_dim) &&
             (std::fwrite(rms_inv_std.host_ptr, sizeof(float), obs_dim, f) == obs_dim);
    }
    if (ok && conv.enabled()) {
        std::vector<float> w_c1_p(static_cast<size_t>(conv.c1) * conv.k1());
        std::vector<float> w_c2_p(static_cast<size_t>(conv.c2) * conv.k2());
        for (uint32_t oc = 0; oc < conv.c1; ++oc)
            std::memcpy(&w_c1_p[oc * conv.k1()], &W_c1.host_ptr[oc * conv.k1_pad()], conv.k1() * sizeof(float));
        for (uint32_t oc = 0; oc < conv.c2; ++oc)
            std::memcpy(&w_c2_p[oc * conv.k2()], &W_c2.host_ptr[oc * conv.k2_pad()], conv.k2() * sizeof(float));
        ok = (std::fwrite(w_c1_p.data(), sizeof(float), w_c1_p.size(), f) == w_c1_p.size()) &&
             (std::fwrite(b_c1.host_ptr, sizeof(float), b_c1.numel, f) == b_c1.numel) &&
             (std::fwrite(w_c2_p.data(), sizeof(float), w_c2_p.size(), f) == w_c2_p.size()) &&
             (std::fwrite(b_c2.host_ptr, sizeof(float), b_c2.numel, f) == b_c2.numel);
    }
    if (ok && entity.enabled()) {
        const uint32_t Dm = entity.embed_dim;
        std::vector<float> w_ent_p(static_cast<size_t>(Dm) * entity.ent_dim);
        std::vector<float> w_q_p(static_cast<size_t>(Dm) * entity.ego_dim);
        for (uint32_t r = 0; r < Dm; ++r) {
            std::memcpy(&w_ent_p[static_cast<size_t>(r) * entity.ent_dim],
                        &W_ent.host_ptr[static_cast<size_t>(r) * entity.ent_pad()],
                        entity.ent_dim * sizeof(float));
            std::memcpy(&w_q_p[static_cast<size_t>(r) * entity.ego_dim],
                        &W_q.host_ptr[static_cast<size_t>(r) * entity.ego_pad()],
                        entity.ego_dim * sizeof(float));
        }
        size_t kv_cnt = static_cast<size_t>(2u * Dm) * Dm;
        ok = (std::fwrite(w_ent_p.data(), sizeof(float), w_ent_p.size(), f) == w_ent_p.size()) &&
             (std::fwrite(b_ent.host_ptr, sizeof(float), Dm,             f) == Dm);
        if (ok && entity.self_attn) {
            size_t sa_qkv_cnt = static_cast<size_t>(3u * Dm) * Dm;
            size_t sa_out_cnt = static_cast<size_t>(Dm) * Dm;
            ok = (std::fwrite(W_sa_qkv.host_ptr, sizeof(float), sa_qkv_cnt, f) == sa_qkv_cnt) &&
                 (std::fwrite(b_sa_qkv.host_ptr, sizeof(float), 3u * Dm,    f) == 3u * Dm) &&
                 (std::fwrite(W_sa_out.host_ptr, sizeof(float), sa_out_cnt, f) == sa_out_cnt) &&
                 (std::fwrite(b_sa_out.host_ptr, sizeof(float), Dm,         f) == Dm);
        }
        if (ok) {
            ok = (std::fwrite(w_q_p.data(),   sizeof(float), w_q_p.size(),   f) == w_q_p.size()) &&
                 (std::fwrite(b_q.host_ptr,   sizeof(float), Dm,             f) == Dm) &&
                 (std::fwrite(W_kv.host_ptr,  sizeof(float), kv_cnt,         f) == kv_cnt) &&
                 (std::fwrite(b_kv.host_ptr,  sizeof(float), 2u * Dm,        f) == 2u * Dm);
        }
    }
    if (ok) {
        ok = (std::fwrite(w_enc_packed.data(), sizeof(float), w_enc_packed.size(), f) == w_enc_packed.size()) &&
             (std::fwrite(b_enc.host_ptr,      sizeof(float), hidden_size,         f) == hidden_size);
    }
    const uint32_t blk_out = blk_out_dim();
    for (uint32_t l = 0; ok && l < num_layers; ++l) {
        size_t wcnt = static_cast<size_t>(blk_out) * hidden_size;
        ok = (std::fwrite(layers[l].W_blk.host_ptr, sizeof(float), wcnt,    f) == wcnt) &&
             (std::fwrite(layers[l].b_blk.host_ptr, sizeof(float), blk_out, f) == blk_out);
        if (ok && looped_v6) {
            ok = (std::fwrite(layers[l].b_loop.host_ptr, sizeof(float), layers[l].b_loop.numel, f) == layers[l].b_loop.numel) &&
                 (std::fwrite(layers[l].g_loop.host_ptr, sizeof(float), layers[l].g_loop.numel, f) == layers[l].g_loop.numel);
        }
    }
    if (ok) {
        size_t acnt = static_cast<size_t>(actor_out_dim) * hidden_size;
        ok = (std::fwrite(W_actor.host_ptr, sizeof(float), acnt,          f) == acnt) &&
             (std::fwrite(b_actor.host_ptr, sizeof(float), actor_out_dim, f) == actor_out_dim);
    }
    if (ok && mp_is_continuous(act_spec.action_type)) {
        ok = (std::fwrite(log_std.host_ptr, sizeof(float), act_spec.action_branches, f) == act_spec.action_branches);
    }
    if (ok) {
        std::vector<float> zeros_h(hidden_size, 0.0f);
        float zero_b = 0.0f;
        const bool zero_scalar_crt = has_critic_obs() || hl_gauss;
        ok = (std::fwrite(zero_scalar_crt ? zeros_h.data() : W_critic.host_ptr, sizeof(float), hidden_size, f) == hidden_size) &&
             (std::fwrite(zero_scalar_crt ? &zero_b : b_critic.host_ptr,        sizeof(float), 1u,          f) == 1u);
    }
    std::fclose(f);
    return ok;
}

bool PufferNet::export_infer(const std::string& path) const {
    if (path.size() >= 4 && path.compare(path.size() - 4, 4, ".mpw") == 0) {
        return export_infer_mpw(path);
    }
    return export_infer_json(path);
}

} // namespace mp
