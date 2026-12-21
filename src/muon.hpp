#pragma once
// Muon for PufferNet's weight matrices, as PufferLib 5.0's muon_step (bench/v2/PLAN.md, Task 4): a global L2 clip,
// Nesterov momentum, then each matrix's update orthogonalised by five Newton-Schulz steps. Every parameter outside
// the matrices takes the AdamW step. The kernels are in shaders/opt.metal.
#include "metal_ctx.hpp"

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mp {

// One optimizer step's rates: Muon's for the matrices, AdamW's for every other parameter.
struct MuonStepArgs {
    float       muon_lr;
    float       momentum;
    AdamWParams adamw;
};

// Expand contiguous COUNTxGAIN groups without allocating from untrusted counts.
// The plain encoder has one column per input, excluding row padding.
inline bool parse_muon_gains(const std::string& spec, uint32_t inputs, std::vector<float>* out) {
    out->clear();
    if (spec.empty()) return true;
    const char* p = spec.c_str();
    const char* end = p + spec.size();
    std::vector<float> gains;
    while (p < end) {
        uint32_t count = 0;
        const auto part = std::from_chars(p, end, count);
        if (part.ec != std::errc{} || !count || count > inputs - gains.size() ||
            part.ptr == end || *part.ptr != 'x') return false;
        p = part.ptr + 1;
        if (p == end || ((*p < '0' || *p > '9') && *p != '.')) return false;
        char* next = nullptr;
        const float value = std::strtof(p, &next);
        if (!(value > 0.0f && value <= 4096.0f)) return false;
        gains.insert(gains.end(), count, value);
        if (next == end) break;
        if (*next != ',' || next + 1 == end) return false;
        p = next + 1;
    }
    if (gains.size() != inputs) return false;
    gains.swap(*out);
    return true;
}

struct MuonOpt {
    static constexpr uint32_t kThreads = 256u;  // muon_step runs one threadgroup of this size per matrix
    Arena    arena;
    Tensor   mats_t, mask_t, scratch_t, gains_t;
    uint32_t num_mats = 0;

    // The table with each matrix's 8x8-padded scratch regions assigned; `scratch_floats` gets their total size.
    static std::vector<MuonMat> with_scratch(const std::vector<MuonMat>& geometry, uint32_t* scratch_floats) {
        std::vector<MuonMat> mats;
        uint32_t next = 0u;
        for (const MuonMat& g : geometry) {
            const uint32_t n     = std::min(g.rows, g.cols);
            const uint32_t mc    = std::max(g.rows, g.cols);
            const uint32_t n_pad = (n + 7u) & ~7u;
            const uint32_t m_pad = (mc + 7u) & ~7u;
            MuonMat m = g;
            m.x_off = next;
            m.a_off = m.x_off + 2u * n_pad * m_pad;
            m.m_off = m.a_off + n_pad * n_pad;
            next    = m.m_off + n_pad * n_pad;
            mats.push_back(m);
        }
        *scratch_floats = next;
        return mats;
    }

    // False when the network has no matrix table for `scope`.
    bool init(const MetalCtx& ctx, const PufferNet& net, MuonScope scope,
              const std::vector<float>& gains = {}) {
        std::vector<MuonMat> geometry;
        if (!net.muon_matrices(scope, &geometry) || geometry.empty()) return false;
        uint32_t scratch_floats = 0u;
        const std::vector<MuonMat> mats = with_scratch(geometry, &scratch_floats);
        if (!gains.empty() && gains.size() != mats.front().cols) return false;
        const size_t padded = net.padded_param_count();
        num_mats = static_cast<uint32_t>(mats.size());
        arena.reg_bytes(mats_t, mats.size() * sizeof(MuonMat));
        arena.reg_bytes(mask_t, padded);
        arena.reg(gains_t, {mats.front().cols});
        arena.reg(scratch_t, {scratch_floats});
        arena.finalize(ctx.device, "muon");
        if (gains.empty()) std::fill_n(gains_t.host_ptr, mats.front().cols, 1.0f);
        else std::copy(gains.begin(), gains.end(), gains_t.host_ptr);
        std::memcpy(mats_t.raw_ptr, mats.data(), mats.size() * sizeof(MuonMat));
        // The mask marks every float of a matrix's rows, padding included: AdamW leaves them alone.
        uint8_t* mask = mask_t.u8_ptr();
        std::memset(mask, 0, padded);
        for (const MuonMat& m : mats) {
            for (uint32_t s = 0; s < 2u; ++s) {
                std::memset(mask + m.seg_off[s], 1, static_cast<size_t>(m.seg_rows[s]) * m.stride);
            }
        }
        // Under Muon, the 32-bin HL-Gauss softmax weight matrix W_critic uses AdamW with 1/sqrt(H) RMS step scaling.
        if (net.hl_gauss) {
            const size_t crt_off = net.W_critic.offset_bytes / sizeof(float);
            const size_t crt_len = static_cast<size_t>(net.critic_bins()) * net.W_critic.shape[1];
            std::memset(mask + crt_off, 2, crt_len);
        }
        return true;
    }

    // Encodes one step in a single fused dispatch (TGs 0..num_mats-1 run Newton-Schulz on Muon matrices while
    // TGs num_mats..num_mats+1 concurrently update non-Muon biases/heads on idle M4 GPU cores).
    void encode(id<MTLComputeCommandEncoder> enc, const MetalCtx& ctx, const PufferNet& net,
                const Tensor& norm_partials, id<MTLBuffer> metrics_buf, size_t metrics_off,
                const MuonStepArgs& a) const {
        const MuonFusedParams mfp{num_mats, net.use_bf16 ? 2u : (net.use_fp16 ? 1u : 0u), a.muon_lr, a.momentum};
        id<MTLBuffer> mirror = net.use_fp16 ? net.weights_f16_arena.buf : net.weights_arena.buf;
        [enc setBuffer:net.weights_arena.buf offset:0                          atIndex:0];
        [enc setBuffer:mirror                offset:0                          atIndex:1];
        [enc setBuffer:net.grads_arena.buf   offset:0                          atIndex:2];
        [enc setBuffer:net.opt_m_arena.buf   offset:0                          atIndex:3];
        [enc setBuffer:net.opt_v_arena.buf   offset:0                          atIndex:4];
        [enc setBuffer:norm_partials.buf     offset:norm_partials.offset_bytes atIndex:5];
        [enc setBuffer:metrics_buf           offset:metrics_off                atIndex:6];
        [enc setBuffer:scratch_t.buf         offset:scratch_t.offset_bytes     atIndex:7];
        [enc setBuffer:mats_t.buf            offset:mats_t.offset_bytes        atIndex:8];
        [enc setBuffer:mask_t.buf            offset:mask_t.offset_bytes        atIndex:9];
        [enc setBytes:&a.adamw length:sizeof(a.adamw) atIndex:10];
        [enc setBytes:&mfp     length:sizeof(mfp)     atIndex:11];
        [enc setBuffer:gains_t.buf offset:gains_t.offset_bytes atIndex:12];
        dispatch_groups(enc, ctx.pso("muon_and_adamw_step"), num_mats + 2u, kThreads);
        if (net.w_enc_t_f16_off != 0u && !net.use_bf16) net.encode_sync_weights_to_fp16(enc);
    }
};

}  // namespace mp
