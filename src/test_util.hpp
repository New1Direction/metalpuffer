#pragma once
// Helpers shared by the v2 checks (tests_algo.mm, tests_muon.mm).
#include "metal_ctx.hpp"

#include <cstdio>

namespace mp {

inline void run_kernels(const MetalCtx& ctx, void (^encode)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode(enc);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
}

inline bool report(const char* name, bool ok, const char* detail) {
    std::printf("  %-22s %s  %s\n", name, ok ? "PASS" : "FAIL", detail);
    return ok;
}

// A weight matrix of the network: `cols` logical columns in rows of `stride` floats.
struct MatView {
    const float* w;
    uint32_t     rows, cols, stride;
    double at(uint32_t r, uint32_t c) const { return w[static_cast<size_t>(r) * stride + c]; }
};

// The matched workload's network: 118 observations, hidden 32, 4 MinGRU layers, 3 actions.
struct InitCase {
    static constexpr uint32_t obs = 118u, H = 32u, L = 4u, O = 3u;
    PufferNet net;
    explicit InitCase(const MetalCtx& ctx) {
        net.init(ctx, obs, H, L, ActionSpec::discrete(O), 0u, 8u, 64u, 2026ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false);
    }
    MatView enc() const { return {net.W_enc.host_ptr, H, obs, net.W_enc.shape[1]}; }
    MatView blk(uint32_t l, uint32_t row0, uint32_t rows) const {
        return {net.layers[l].W_blk.host_ptr + static_cast<size_t>(row0) * H, rows, H, H};
    }
    MatView actor() const { return {net.W_actor.host_ptr, O, H, H}; }
    MatView critic() const { return {net.W_critic.host_ptr, 1u, H, H}; }
    bool padding_is_zero() const {
        const MatView e = enc();
        for (uint32_t r = 0; r < e.rows; ++r) {
            for (uint32_t c = e.cols; c < e.stride; ++c) {
                if (e.at(r, c) != 0.0) return false;
            }
        }
        return true;
    }
};

// tests_muon.mm
bool test_cosine_lr();
bool test_muon_step(const MetalCtx& ctx, MuonScope scope);
bool test_muon_h64_h128(const MetalCtx& ctx);
bool test_muon_input_gains(const MetalCtx& ctx);
bool test_muon_entity(const MetalCtx& ctx);
bool test_muon_entity_run(const MetalCtx& ctx);
bool test_muon_split(const MetalCtx& ctx);
bool test_matmul_fixed(const MetalCtx& ctx);
bool test_muon_nonfinite(const MetalCtx& ctx);

// tests_fused.mm
bool test_fused_rollout(const MetalCtx& ctx);
bool test_fused_rollout_sample(const MetalCtx& ctx);
bool test_fused_flags(const MetalCtx& ctx);
bool test_fused_train_fwd(const MetalCtx& ctx);
bool test_fused_train_bwd(const MetalCtx& ctx);
bool test_fused_gather(const MetalCtx& ctx);
bool test_fused_fast_scan(const MetalCtx& ctx);
bool test_fused_heads_loss(const MetalCtx& ctx);
bool test_cpu_mingru_parity(const MetalCtx& ctx);
bool test_flash_rollout_spec(const MetalCtx& ctx);
bool test_pso_binary_archive(const MetalCtx& ctx);
bool test_native_bf16(const MetalCtx& ctx);
bool test_live_render_offscreen(const MetalCtx& ctx);
bool test_jit_megakernel_rollout(const MetalCtx& ctx);
bool test_hl_gauss_critic(const MetalCtx& ctx);
bool test_flash_reduce_norm(const MetalCtx& ctx);
bool test_flash_mingru_fwd_gae(const MetalCtx& ctx);
bool test_tensor_core_cnn_and_flash_entity(const MetalCtx& ctx);
bool test_entity_live_slots(const MetalCtx& ctx);
bool test_vtrace_and_rmsnorm(const MetalCtx& ctx);
bool test_round4_flash_zero_gather(const MetalCtx& ctx);

}  // namespace mp
