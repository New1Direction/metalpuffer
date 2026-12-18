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

// The matched workload's network on a minibatch of MB sequences of T steps, with random biases, random starting
// state and some finished episodes.
struct TrainFwdCase {
    static constexpr uint32_t obs = 118u, H = 32u, L = 4u, O = 3u;
    PufferNet net;
    Arena     arena;
    Tensor    dones;
    uint32_t  T, MB, N, K = 0u;

    TrainFwdCase(const MetalCtx& ctx, uint32_t T_, uint32_t MB_) : T(T_), MB(MB_), N(T_ * MB_) {
        net.init(ctx, obs, H, L, ActionSpec::discrete(O), 8u, T, MB, 2026ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false);
        K = net.W_enc.shape[1];
        Pcg32 rng;
        pcg32_seed(&rng, 20261218ULL + T, 13ULL);
        auto fill = [&rng](float* p, size_t n, float scale) {
            for (size_t i = 0; i < n; ++i) p[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * scale;
        };
        fill(net.b_enc.host_ptr, H, 0.5f);
        for (uint32_t l = 0; l < L; ++l) fill(net.layers[l].b_blk.host_ptr, 3u * H, 0.5f);
        net.sync_weights_to_fp16(ctx);
        arena.reg(dones, {N});
        arena.finalize(ctx.device, "fused_train_fwd");
        for (uint32_t i = 0; i < N; ++i) dones.host_ptr[i] = (pcg32_uniform(&rng) < 0.1f) ? 1.0f : 0.0f;
        half_t* o = reinterpret_cast<half_t*>(net.t_obs.host_ptr);
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t k = 0; k < K; ++k) {
                o[static_cast<size_t>(r) * K + k] = k < obs ? static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f)
                                                             : static_cast<half_t>(0.0f);
            }
        }
        half_t* h0 = reinterpret_cast<half_t*>(net.t_h0_all.host_ptr);
        for (size_t i = 0; i < static_cast<size_t>(L) * MB * H; ++i) {
            h0[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
        }
    }

    // Every tensor the forward writes before the heads, in one vector.
    std::vector<const Tensor*> outputs() const {
        std::vector<const Tensor*> out{&net.t_enc_u};
        for (uint32_t l = 0; l <= L; ++l) out.push_back(&net.t_layer_in[l]);
        for (uint32_t l = 0; l < L; ++l) {
            out.push_back(&net.t_blk_proj[l]);
            out.push_back(&net.t_mg_out[l]);
        }
        return out;
    }
    static size_t halves(const Tensor& t) { return static_cast<size_t>(t.shape[0]) * t.shape[1]; }

    std::vector<half_t> forward(const MetalCtx& ctx, bool fused) {
        net.fused_train_fwd = fused;
        for (const Tensor* t : outputs()) {  // a stale value from the other path must not pass as this one's
            std::memset(t->host_ptr, 0x7B, halves(*t) * sizeof(half_t));
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            net.encode_train_forward(cmd, dones);
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        std::vector<half_t> all;
        for (const Tensor* t : outputs()) {
            const half_t* p = reinterpret_cast<const half_t*>(t->host_ptr);
            all.insert(all.end(), p, p + halves(*t));
        }
        return all;
    }
};

// 37 sequences leave the last threadgroup part empty at 8, 16 and 32 steps (8, 4 and 2 sequences per threadgroup).
// The four cases compare 3.1 million values: a kernel whose rounding differs in the state update shows up as a few
// hundred of them (measured: about 1 state in 8,000).
constexpr uint32_t kTrainFwdSeqs = 37u;

}  // namespace

// --fused-train-fwd: one dispatch writes the same encoder pre-activation, layer inputs, projections and states,
// bit for bit, as the encoder kernel and the two kernels per layer it replaces, for sequence lengths 8 to 64.
bool test_fused_train_fwd(const MetalCtx& ctx) {
    size_t differing = 0, compared = 0;
    double worst = 0.0, largest = 0.0;
    bool fused_ran = true;
    for (const uint32_t T : {8u, 16u, 32u, 64u}) {
        TrainFwdCase c(ctx, T, kTrainFwdSeqs);
        if (!c.net.can_fuse_train_fwd()) return report("fused_train_fwd", false, "the matched network cannot use the fused kernel");
        const std::vector<half_t> want = c.forward(ctx, false);
        const uint32_t before = c.net.fused_dispatches;
        const std::vector<half_t> got = c.forward(ctx, true);
        fused_ran = fused_ran && (c.net.fused_dispatches == before + 1u);
        const Diff d = compare(want.data(), got.data(), want.size());
        if (d.differing != 0) {  // which tensors, for whoever reads the failure
            size_t at = 0, index = 0;  // index: 0 enc_u, 1..L+1 layer inputs, then (projection, state) per layer
            for (const Tensor* t : c.outputs()) {
                ++index;
                const size_t n = TrainFwdCase::halves(*t);
                const Diff part = compare(want.data() + at, got.data() + at, n);
                if (part.differing != 0) {
                    size_t first = 0;
                    while (std::memcmp(&want[at + first], &got[at + first], sizeof(half_t)) == 0) ++first;
                    std::printf("    T=%u tensor[%zu cols %u]: %zu differ, first at row %zu col %zu: %.6f vs %.6f\n", T,
                                index - 1u, t->shape[1], part.differing,
                                first / t->shape[1], first % t->shape[1], static_cast<double>(want[at + first]),
                                static_cast<double>(got[at + first]));
                }
                at += n;
            }
        }
        differing += d.differing;
        compared += want.size();
        worst = std::max(worst, d.worst);
        largest = std::max(largest, d.largest);
    }
    char detail[200];
    std::snprintf(detail, sizeof(detail), "T 8, 16, 32, 64: %zu of %zu values differ (worst %.2e, largest value %.2f); fused kernel %s",
                  differing, compared, worst, largest, fused_ran ? "ran" : "DID NOT RUN");
    return report("fused_train_fwd", fused_ran && differing == 0 && largest > 0.1, detail);
}

// --fused-rollout and --fused-train-fwd are refused where they are not implemented: other modes, the CPU backend,
// other network shapes and, for the training forward, other sequence lengths.
bool test_fused_flags(const MetalCtx& ctx) {
    EngineConfig plain;
    EngineConfig fused = plain;
    fused.fused_rollout = true;
    EngineConfig fwd_only = plain;
    fwd_only.fused_train_fwd = true;
    EngineConfig fwd_cpu = fwd_only;
    fwd_cpu.backend = BackendType::CPU;
    std::string fwd_why;
    const bool fwd_modes_ok = v2_speed_flags_supported(fwd_only, &fwd_why) && fwd_why.empty() &&
                              !v2_speed_flags_supported(fwd_cpu, &fwd_why) &&
                              fwd_why.find("--fused-train-fwd") != std::string::npos;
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
    // The matched network at 24 steps per sequence: the rollout kernel applies, the training one does not.
    PufferNet odd_steps;
    odd_steps.init(ctx, 118u, 32u, 4u, ActionSpec::discrete(3u), 64u, 24u, 64u, 1ULL, true, false, ConvSpec{}, false, 0u,
                   ARCH_MINGRU, false);
    const bool shapes_ok = !wide.can_fuse_rollout() && !mlp.can_fuse_rollout() && !fused_rollout_shape_note().empty() &&
                           !wide.can_fuse_train_fwd() && !mlp.can_fuse_train_fwd() &&
                           odd_steps.can_fuse_rollout() && !odd_steps.can_fuse_train_fwd() &&
                           !fused_train_fwd_shape_note().empty();
    char detail[200];
    std::snprintf(detail, sizeof(detail), "modes %s, shapes %s; says: %s", modes_ok && fwd_modes_ok ? "ok" : "WRONG",
                  shapes_ok ? "ok" : "WRONG", why.c_str());
    return report("fused_flags", modes_ok && fwd_modes_ok && shapes_ok, detail);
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
