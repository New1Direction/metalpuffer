#pragma once
// Muon for PufferNet's weight matrices, as PufferLib 5.0's muon_step (bench/v2/PLAN.md, Task 4): a global L2 clip,
// Nesterov momentum, then each matrix's update orthogonalised by five Newton-Schulz steps. Every parameter outside
// the matrices takes the AdamW step. The kernels are in shaders/opt.metal.
#include "metal_ctx.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace mp {

// One optimizer step's rates: Muon's for the matrices, AdamW's for every other parameter.
struct MuonStepArgs {
    float       muon_lr;
    float       momentum;
    AdamWParams adamw;
};

struct MuonOpt {
    static constexpr uint32_t kThreads = 256u;  // muon_step runs one threadgroup of this size per matrix
    Arena    arena;
    Tensor   mats_t, mask_t, scratch_t;
    uint32_t num_mats = 0;

    // The table with each matrix's scratch regions assigned; `scratch_floats` gets their total size.
    static std::vector<MuonMat> with_scratch(const std::vector<MuonMat>& geometry, uint32_t* scratch_floats) {
        std::vector<MuonMat> mats;
        uint32_t next = 0u;
        for (const MuonMat& g : geometry) {
            const uint32_t n = std::min(g.rows, g.cols);
            MuonMat m = g;
            m.x_off = next;
            m.a_off = m.x_off + 2u * g.rows * g.cols;
            m.m_off = m.a_off + n * n;
            next    = m.m_off + n * n;
            mats.push_back(m);
        }
        *scratch_floats = next;
        return mats;
    }

    // False when the network has no matrix table for `scope`.
    bool init(const MetalCtx& ctx, const PufferNet& net, MuonScope scope) {
        std::vector<MuonMat> geometry;
        if (!net.muon_matrices(scope, &geometry) || geometry.empty()) return false;
        uint32_t scratch_floats = 0u;
        const std::vector<MuonMat> mats = with_scratch(geometry, &scratch_floats);
        const size_t padded = net.padded_param_count();
        num_mats = static_cast<uint32_t>(mats.size());
        arena.reg_bytes(mats_t, mats.size() * sizeof(MuonMat));
        arena.reg_bytes(mask_t, padded);
        arena.reg(scratch_t, {scratch_floats});
        arena.finalize(ctx.device, "muon");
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

    // Encodes one step. `norm_partials` holds grad_norm_sq_p1's 128 partial sums of this step's gradient.
    void encode(id<MTLComputeCommandEncoder> enc, const MetalCtx& ctx, const PufferNet& net,
                const Tensor& norm_partials, id<MTLBuffer> metrics_buf, size_t metrics_off,
                const MuonStepArgs& a) const {
        const MuonParams mp{net.use_bf16 ? 2u : (net.use_fp16 ? 1u : 0u), a.muon_lr, a.momentum, a.adamw.weight_decay,
                            a.adamw.max_grad_norm};
        // Without an fp16 mirror the kernels never touch buffer 1; it still needs a buffer bound.
        id<MTLBuffer> mirror = net.use_fp16 ? net.weights_f16_arena.buf : net.weights_arena.buf;
        [enc setBuffer:net.weights_arena.buf offset:0                          atIndex:0];
        [enc setBuffer:mirror                offset:0                          atIndex:1];
        [enc setBuffer:net.grads_arena.buf   offset:0                          atIndex:2];
        [enc setBuffer:net.opt_m_arena.buf   offset:0                          atIndex:3];
        [enc setBuffer:norm_partials.buf     offset:norm_partials.offset_bytes atIndex:4];
        [enc setBuffer:scratch_t.buf         offset:scratch_t.offset_bytes     atIndex:5];
        [enc setBuffer:mats_t.buf            offset:mats_t.offset_bytes        atIndex:6];
        [enc setBytes:&mp length:sizeof(mp) atIndex:7];
        dispatch_groups(enc, ctx.pso("muon_step"), num_mats, kThreads);

        // After Muon has read the gradient: AdamW on the rest, which also zeroes the whole gradient.
        [enc setBuffer:net.opt_v_arena.buf   offset:0                          atIndex:4];
        [enc setBuffer:norm_partials.buf     offset:norm_partials.offset_bytes atIndex:5];
        [enc setBuffer:metrics_buf           offset:metrics_off                atIndex:6];
        [enc setBuffer:mask_t.buf            offset:mask_t.offset_bytes        atIndex:7];
        [enc setBytes:&a.adamw length:sizeof(a.adamw) atIndex:8];
        [enc setBytes:&mp      length:sizeof(mp)      atIndex:9];
        dispatch_1d(enc, ctx.pso("adamw_masked_clip_step"), a.adamw.total_params, 256u);
    }
};

}  // namespace mp
