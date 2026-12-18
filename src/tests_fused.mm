// Checks of the fused kernels (shaders/fused.metal) against the kernels they replace.
#include "algo_opts.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace mp {
namespace {

using half_t = _Float16;

// The matched workload's network with a batch that does not fill its last threadgroup (200 = 3 * 64 + 8), random
// biases, random recurrent state and some finished episodes.
struct RolloutCase {
    static constexpr uint32_t obs = 118u, H = 32u, L = 4u, O = 3u, B = 200u;
    PufferNet net;
    Arena     arena;
    Tensor    obs_t, done_t, h_layers, h_fused;
    uint32_t  K = 0u;

    explicit RolloutCase(const MetalCtx& ctx) {
        net.init(ctx, obs, H, L, ActionSpec::discrete(O), B, 8u, 64u, 2026ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false);
        K = net.W_enc.shape[1];
        Pcg32 rng;
        pcg32_seed(&rng, 20261218ULL, 11ULL);
        auto fill = [&rng](float* p, size_t n, float scale) {
            for (size_t i = 0; i < n; ++i) p[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * scale;
        };
        fill(net.b_enc.host_ptr, H, 0.5f);
        for (uint32_t l = 0; l < L; ++l) fill(net.layers[l].b_blk.host_ptr, 3u * H, 0.5f);
        net.sync_weights_to_fp16(ctx);

        // Tensors are registered in floats and hold halves: twice the room they need.
        arena.reg(obs_t,    {B, K});
        arena.reg(done_t,   {B});
        arena.reg(h_layers, {L, B, H});
        arena.reg(h_fused,  {L, B, H});
        arena.finalize(ctx.device, "fused_rollout");
        half_t* o = reinterpret_cast<half_t*>(obs_t.host_ptr);
        for (uint32_t b = 0; b < B; ++b) {
            for (uint32_t k = 0; k < K; ++k) {
                o[static_cast<size_t>(b) * K + k] = k < obs ? static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f)
                                                             : static_cast<half_t>(0.0f);
            }
        }
        half_t* h = reinterpret_cast<half_t*>(h_layers.host_ptr);
        for (size_t i = 0; i < static_cast<size_t>(L) * B * H; ++i) {
            h[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
        }
        std::memcpy(h_fused.host_ptr, h_layers.host_ptr, static_cast<size_t>(L) * B * H * sizeof(half_t));
        for (uint32_t b = 0; b < B; ++b) done_t.host_ptr[b] = (pcg32_uniform(&rng) < 0.2f) ? 1.0f : 0.0f;
    }

    // The unfused path writes every layer's projection to r_blk_proj; the fused kernel keeps it in registers.
    static constexpr uint16_t kUntouched = 0x7B7Bu;
    size_t proj_halves() const { return static_cast<size_t>(B) * 3u * H; }
    bool proj_untouched() const {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(net.r_blk_proj.host_ptr);
        for (size_t i = 0; i < proj_halves(); ++i) {
            if (p[i] != kUntouched) return false;
        }
        return true;
    }

    // One policy step; returns the last layer's output [B, H].
    std::vector<half_t> step(const MetalCtx& ctx, bool fused, const Tensor& h) {
        net.fused_rollout = fused;
        uint16_t* proj = reinterpret_cast<uint16_t*>(net.r_blk_proj.host_ptr);
        for (size_t i = 0; i < proj_halves(); ++i) proj[i] = kUntouched;
        std::vector<half_t> out(static_cast<size_t>(B) * H);
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            const Tensor* x = net.encode_rollout_body(cmd, obs_t.buf, obs_t.offset_bytes, K, nil,
                                                      done_t.buf, done_t.offset_bytes,
                                                      h.buf, h.offset_bytes, static_cast<size_t>(B) * H * sizeof(half_t),
                                                      h.buf, h.offset_bytes);
            [cmd commit];
            [cmd waitUntilCompleted];
            std::memcpy(out.data(), x->host_ptr, out.size() * sizeof(half_t));
        }
        return out;
    }
};

struct Diff {
    size_t differing = 0;
    double worst = 0.0, largest = 0.0;
};

Diff compare(const half_t* a, const half_t* b, size_t n) {
    Diff d;
    for (size_t i = 0; i < n; ++i) {
        const double x = static_cast<double>(a[i]), y = static_cast<double>(b[i]);
        if (std::memcmp(&a[i], &b[i], sizeof(half_t)) != 0) ++d.differing;
        d.worst = std::max(d.worst, std::fabs(x - y));
        d.largest = std::max(d.largest, std::fabs(x));
    }
    return d;
}

}  // namespace

// --fused-rollout is refused where it is not implemented: other modes, the CPU backend, other network shapes.
bool test_fused_flags(const MetalCtx& ctx) {
    EngineConfig plain;
    EngineConfig fused = plain;
    fused.fused_rollout = true;
    EngineConfig td3 = fused;
    td3.algo = "td3";
    EngineConfig eval = fused;
    eval.eval_mode = true;
    EngineConfig cpu = fused;
    cpu.backend = BackendType::CPU;
    std::string why;
    const bool modes_ok = v2_speed_flags_supported(plain, &why) && v2_speed_flags_supported(fused, &why) &&
                          !v2_speed_flags_supported(td3, &why) && !why.empty() &&
                          !v2_speed_flags_supported(eval, &why) && !v2_speed_flags_supported(cpu, &why);
    PufferNet wide, mlp;
    wide.init(ctx, 118u, 64u, 4u, ActionSpec::discrete(3u), 64u, 8u, 64u, 1ULL, true, false, ConvSpec{}, false, 0u,
              ARCH_MINGRU, false);
    mlp.init(ctx, 118u, 32u, 4u, ActionSpec::discrete(3u), 64u, 8u, 64u, 1ULL, true, false, ConvSpec{}, false, 0u,
             ARCH_MLP, false);
    const bool shapes_ok = !wide.can_fuse_rollout() && !mlp.can_fuse_rollout() && !fused_rollout_shape_note().empty();
    char detail[160];
    std::snprintf(detail, sizeof(detail), "modes %s, shapes %s; says: %s", modes_ok ? "ok" : "WRONG",
                  shapes_ok ? "ok" : "WRONG", why.c_str());
    return report("fused_flags", modes_ok && shapes_ok, detail);
}

// --fused-rollout: one dispatch gives the same layer output and the same recurrent state, bit for bit, as the
// encoder kernel and the two kernels per layer it replaces, over two consecutive steps.
bool test_fused_rollout(const MetalCtx& ctx) {
    RolloutCase c(ctx);
    if (!c.net.can_fuse_rollout()) return report("fused_rollout", false, "the matched network cannot use the fused kernel");
    Diff x_diff, h_diff;
    bool one_dispatch = true;
    for (int step = 0; step < 2; ++step) {
        const std::vector<half_t> want = c.step(ctx, false, c.h_layers);
        if (c.proj_untouched()) return report("fused_rollout", false, "the unfused path left the projection untouched");
        const std::vector<half_t> got  = c.step(ctx, true, c.h_fused);
        one_dispatch = one_dispatch && c.proj_untouched();
        const Diff x = compare(want.data(), got.data(), want.size());
        const Diff h = compare(reinterpret_cast<const half_t*>(c.h_layers.host_ptr),
                               reinterpret_cast<const half_t*>(c.h_fused.host_ptr),
                               static_cast<size_t>(RolloutCase::L) * RolloutCase::B * RolloutCase::H);
        x_diff = {x_diff.differing + x.differing, std::max(x_diff.worst, x.worst), std::max(x_diff.largest, x.largest)};
        h_diff = {h_diff.differing + h.differing, std::max(h_diff.worst, h.worst), std::max(h_diff.largest, h.largest)};
    }
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "output: %zu differ (worst %.2e, largest value %.2f); state: %zu differ (worst %.2e); layer kernels %s",
                  x_diff.differing, x_diff.worst, x_diff.largest, h_diff.differing, h_diff.worst,
                  one_dispatch ? "skipped" : "STILL RAN");
    const bool live = x_diff.largest > 0.1 && h_diff.largest > 0.1;  // not a comparison of zeros
    return report("fused_rollout", live && one_dispatch && x_diff.differing == 0 && h_diff.differing == 0, detail);
}

}  // namespace mp
