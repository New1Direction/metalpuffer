// Checks of the fused kernels (shaders/fused.metal) against the kernels they replace.
#include "algo_opts.hpp"
#include "cpu_mingru.hpp"
#include "cpu_ppo.hpp"
#include "flash_spec.hpp"
#include "jit_megakernel.hpp"
#include "live_view.hpp"
#include "muon.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstring>
#include <string>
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
// One backward pass's results: every gradient tensor as floats, by name, and the last layer's gate gradients.
struct BwdOut {
    std::vector<std::string>        names;
    std::vector<std::vector<float>> tensors;
    std::vector<half_t>             d_proj;
};

struct TrainFwdCase {
    static constexpr uint32_t obs = 118u, H = 32u, O = 3u;
    struct FloatSpan {
        std::string name;
        float*      data;
        size_t      count;
    };
    PufferNet net;
    Arena     arena;
    Tensor    dones;
    uint32_t  L, T, MB, N, K = 0u;

    TrainFwdCase(const MetalCtx& ctx, uint32_t T_, uint32_t MB_, uint32_t L_ = 4u) : L(L_), T(T_), MB(MB_), N(T_ * MB_) {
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

    // Head gradients as a loss leaves them: a value of order 1 per row and output, padding columns zero.
    void fill_head_gradients() {
        Pcg32 rng;
        pcg32_seed(&rng, 20261219ULL + T, 17ULL);
        const auto fill = [&rng, this](const Tensor& t, uint32_t used) {
            half_t* p = reinterpret_cast<half_t*>(t.host_ptr);
            const uint32_t cols = t.shape[1];
            for (uint32_t r = 0; r < N; ++r) {
                for (uint32_t k = 0; k < cols; ++k) {
                    p[static_cast<size_t>(r) * cols + k] =
                        k < used ? static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f) : static_cast<half_t>(0.0f);
                }
            }
        };
        fill(net.t_d_logits, O);
        fill(net.t_d_values, 1u);
    }

    // Every fp32 gradient the backward pass writes below the heads.
    std::vector<FloatSpan> gradients() const {
        std::vector<FloatSpan> out;
        for (uint32_t l = 0; l < L; ++l) {
            out.push_back({"layer " + std::to_string(l) + " weights", net.d_layers[l].W_blk.host_ptr, static_cast<size_t>(3u * H) * H});
            out.push_back({"layer " + std::to_string(l) + " biases", net.d_layers[l].b_blk.host_ptr, 3u * H});
        }
        out.push_back({"encoder weights", net.dW_enc.host_ptr, static_cast<size_t>(H) * K});
        out.push_back({"encoder biases", net.db_enc.host_ptr, H});
        out.push_back({"initial state", net.t_d_h0_all.host_ptr, static_cast<size_t>(L) * MB * H});
        return out;
    }

    // The backward pass after forward() and fill_head_gradients(), with the unfused kernels or the fused one.
    BwdOut backward(const MetalCtx& ctx, bool fused) {
        net.fused_train_bwd       = fused;
        net.fused_bwd_keep_d_proj = fused;
        for (const FloatSpan& g : gradients()) std::memset(g.data, 0x7B, g.count * sizeof(float));
        std::memset(net.t_d_enc_u.host_ptr, 0x7B, halves(net.t_d_enc_u) * sizeof(half_t));
        std::memset(net.t_d_blk_proj.host_ptr, 0x7B, halves(net.t_d_blk_proj) * sizeof(half_t));
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            net.encode_train_backward(cmd, dones);
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        BwdOut out;
        for (const FloatSpan& g : gradients()) {
            out.names.push_back(g.name);
            out.tensors.emplace_back(g.data, g.data + g.count);
        }
        const half_t* to_encoder = reinterpret_cast<const half_t*>(net.t_d_enc_u.host_ptr);
        out.names.push_back("gradient handed to the encoder");
        out.tensors.emplace_back(to_encoder, to_encoder + halves(net.t_d_enc_u));
        const half_t* gates = reinterpret_cast<const half_t*>(net.t_d_blk_proj.host_ptr);
        out.d_proj.assign(gates, gates + halves(net.t_d_blk_proj));
        return out;
    }
};

// How many representable halves lie between two halves: 0 for equal values (+0 and -0 included), 1 for neighbours.
int64_t half_steps_apart(half_t a, half_t b) {
    const auto ordinal = [](half_t v) {
        uint16_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        const int64_t magnitude = bits & 0x7FFFu;
        return (bits & 0x8000u) != 0u ? -magnitude : magnitude;
    };
    const int64_t apart = ordinal(a) - ordinal(b);
    return apart < 0 ? -apart : apart;
}

// PLAN.md, "Step 4b's check": each gradient tensor within this fraction of its largest magnitude.
constexpr double kBwdGradTolerance = 1e-3;
constexpr uint32_t kBwdLayers = 4u;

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

// --fused-gather: the fused forward, given the rollout's observations and the minibatch's permutation, writes the
// same t_obs as a gather would and the same outputs as it does from that t_obs, bit for bit. The source holds more
// environments than the minibatch and one more step than it trains on, as the rollout's storage does.
bool test_fused_gather(const MetalCtx& ctx) {
    constexpr uint32_t kSourceEnvs = 53u;
    size_t differing = 0, compared = 0, obs_differing = 0, obs_compared = 0;
    bool fused_ran = true;
    for (const uint32_t T : {8u, 16u, 32u, 64u}) {
        TrainFwdCase c(ctx, T, kTrainFwdSeqs);
        if (!c.net.can_fuse_train_fwd()) return report("fused_gather", false, "the matched network cannot use the fused kernel");
        Arena  arena;
        Tensor source, perm;
        arena.reg(source, {(T + 1u) * kSourceEnvs, c.K}, sizeof(half_t));
        arena.reg(perm, {c.MB}, sizeof(uint32_t));
        arena.finalize(ctx.device, "fused_gather");
        Pcg32 rng;
        pcg32_seed(&rng, 20261220ULL + T, 19ULL);
        half_t*   src   = source.ptr<half_t>();
        uint32_t* order = perm.u32_ptr();
        for (size_t i = 0; i < static_cast<size_t>(T + 1u) * kSourceEnvs * c.K; ++i) {
            src[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
        }
        for (uint32_t b = 0; b < c.MB; ++b) {
            order[b] = static_cast<uint32_t>(pcg32_uniform(&rng) * static_cast<float>(kSourceEnvs)) % kSourceEnvs;
        }
        // What a gather leaves in t_obs, and the fused forward's outputs from it.
        half_t* obs = reinterpret_cast<half_t*>(c.net.t_obs.host_ptr);
        const size_t obs_halves = static_cast<size_t>(c.N) * c.K;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t b = 0; b < c.MB; ++b) {
                std::memcpy(obs + (static_cast<size_t>(t) * c.MB + b) * c.K,
                            src + (static_cast<size_t>(t) * kSourceEnvs + order[b]) * c.K, c.K * sizeof(half_t));
            }
        }
        const std::vector<half_t> want_obs(obs, obs + obs_halves);
        const std::vector<half_t> want = c.forward(ctx, true);

        std::memset(obs, 0x7B, obs_halves * sizeof(half_t));
        c.net.fused_obs_source = {source.buf, source.offset_bytes, perm.buf, perm.offset_bytes, kSourceEnvs};
        const uint32_t before = c.net.fused_dispatches;
        const std::vector<half_t> got = c.forward(ctx, true);
        c.net.fused_obs_source = {};
        fused_ran = fused_ran && (c.net.fused_dispatches == before + 1u);

        differing     += compare(want.data(), got.data(), want.size()).differing;
        compared      += want.size();
        obs_differing += compare(want_obs.data(), obs, obs_halves).differing;
        obs_compared  += obs_halves;
    }
    char detail[200];
    std::snprintf(detail, sizeof(detail), "T 8, 16, 32, 64: %zu of %zu outputs differ, %zu of %zu gathered observations differ; fused kernel %s",
                  differing, compared, obs_differing, obs_compared, fused_ran ? "ran" : "DID NOT RUN");
    return report("fused_gather", fused_ran && differing == 0 && obs_differing == 0 && compared > 0, detail);
}

// --fused-train-bwd against the unfused kernels, as PLAN.md's "Step 4b's check" sets out. It is not the same bits
// (the scan and the gradient sums take another order), so the check bounds the difference. One layer: the fused
// kernel reads what the unfused kernels read, and every gate gradient is within one half-float step. Four layers:
// every gradient tensor is within kBwdGradTolerance of its largest magnitude. That bound is tight enough to catch
// a rounding to half that the unfused kernels perform and the fused one drops (measured: 1.3e-3 to 1.5e-3).
bool test_fused_train_bwd(const MetalCtx& ctx) {
    size_t gates = 0, gates_differ = 0, gates_far = 0;
    double worst = 0.0;
    std::string worst_name = "none";
    bool fused_ran = true;
    for (const uint32_t T : {8u, 16u, 32u, 64u}) {
        {
            TrainFwdCase c(ctx, T, kTrainFwdSeqs, 1u);
            if (!c.net.can_fuse_train_bwd()) return report("fused_train_bwd", false, "the matched network cannot use the fused kernel");
            c.forward(ctx, false);
            c.fill_head_gradients();
            const BwdOut want = c.backward(ctx, false);
            const uint32_t before = c.net.fused_dispatches;
            const BwdOut got = c.backward(ctx, true);
            fused_ran = fused_ran && (c.net.fused_dispatches == before + 1u);
            for (size_t i = 0; i < want.d_proj.size(); ++i) {
                const int64_t apart = half_steps_apart(want.d_proj[i], got.d_proj[i]);
                gates_differ += apart != 0 ? 1u : 0u;
                gates_far    += apart > 1 ? 1u : 0u;
            }
            gates += want.d_proj.size();
        }
        TrainFwdCase c(ctx, T, kTrainFwdSeqs, kBwdLayers);
        c.forward(ctx, false);
        c.fill_head_gradients();
        const BwdOut want = c.backward(ctx, false);
        const uint32_t before = c.net.fused_dispatches;
        const BwdOut got = c.backward(ctx, true);
        fused_ran = fused_ran && (c.net.fused_dispatches == before + kBwdLayers);
        for (size_t k = 0; k < want.tensors.size(); ++k) {
            double largest = 0.0, apart = 0.0;
            for (size_t i = 0; i < want.tensors[k].size(); ++i) {
                const double a = static_cast<double>(want.tensors[k][i]), b = static_cast<double>(got.tensors[k][i]);
                largest = std::max(largest, std::fabs(a));
                if (!(std::fabs(a - b) <= apart)) apart = std::fabs(a - b);  // a NaN sticks
            }
            const double relative = largest > 0.0 ? apart / largest : 1.0;  // a gradient of zeros is not a check
            if (!(relative <= kBwdGradTolerance)) {
                std::printf("    T=%u %s: differs by %.3e of its largest magnitude %.3e\n", T, want.names[k].c_str(),
                            relative, largest);
            }
            if (!(relative <= worst)) {
                worst = relative;
                worst_name = want.names[k] + " at " + std::to_string(T) + " steps";
            }
        }
    }
    char detail[320];
    std::snprintf(detail, sizeof(detail),
                  "gate gradients, one layer: %zu of %zu differ, %zu by more than one half-float step; four layers: "
                  "worst gradient difference %.2e of the tensor's largest value (%s); fused kernel %s",
                  gates_differ, gates, gates_far, worst, worst_name.c_str(), fused_ran ? "ran" : "DID NOT RUN");
    return report("fused_train_bwd", fused_ran && gates > 0 && gates_far == 0 && worst <= kBwdGradTolerance, detail);
}

// --fused-rollout, --fused-train-fwd and --fused-train-bwd are refused where they are not implemented: other
// modes, the CPU backend, other network shapes and, for the training kernels, other sequence lengths.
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
    EngineConfig bwd_only = plain;
    bwd_only.fused_train_bwd = true;
    EngineConfig bwd_cpu = bwd_only;
    bwd_cpu.backend = BackendType::CPU;
    std::string bwd_why;
    const bool bwd_modes_ok = v2_speed_flags_supported(bwd_only, &bwd_why) && bwd_why.empty() &&
                              !v2_speed_flags_supported(bwd_cpu, &bwd_why) &&
                              bwd_why.find("--fused-train-bwd") != std::string::npos;
    EngineConfig gather_only = plain;
    gather_only.fused_gather = true;
    EngineConfig gather_cpu = gather_only;
    gather_cpu.backend = BackendType::CPU;
    std::string gather_why;
    const bool gather_modes_ok = v2_speed_flags_supported(gather_only, &gather_why) && gather_why.empty() &&
                                 !v2_speed_flags_supported(gather_cpu, &gather_why) &&
                                 gather_why.find("--fused-gather") != std::string::npos &&
                                 fused_gather_note().find("--fused-train-fwd") != std::string::npos;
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
                           !fused_train_fwd_shape_note().empty() &&
                           !wide.can_fuse_train_bwd() && !mlp.can_fuse_train_bwd() && !odd_steps.can_fuse_train_bwd() &&
                           fused_train_bwd_shape_note().find("--fused-train-bwd") != std::string::npos;
    const bool all_modes_ok = modes_ok && fwd_modes_ok && bwd_modes_ok && gather_modes_ok;
    char detail[200];
    std::snprintf(detail, sizeof(detail), "modes %s, shapes %s; says: %s", all_modes_ok ? "ok" : "WRONG",
                  shapes_ok ? "ok" : "WRONG", why.c_str());
    return report("fused_flags", all_modes_ok && shapes_ok, detail);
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

// --fused-rollout with inline heads + PCG32 sample / critic bootstrap: one dispatch gives the exact same actions,
// logprobs, values, RNG state, recurrent state and bootstrap values as the unfused body + heads_sample + critic_boot.
bool test_fused_rollout_sample(const MetalCtx& ctx) {
    RolloutCase c(ctx);
    Pcg32 host_rng;
    pcg32_seed(&host_rng, 20261218ULL, 99ULL);
    for (uint32_t a = 0; a < RolloutCase::O; ++a) c.net.b_actor.host_ptr[a] = (pcg32_uniform(&host_rng) * 2.0f - 1.0f) * 0.5f;
    c.net.b_critic.host_ptr[0] = (pcg32_uniform(&host_rng) * 2.0f - 1.0f) * 0.5f;
    c.net.sync_weights_to_fp16(ctx);

    constexpr uint32_t B = RolloutCase::B;
    Arena io;
    Tensor rng_ref, rng_fuz, act_ref, act_fuz, lp_ref, lp_fuz, val_ref, val_fuz, boot_ref, boot_fuz, mask_t;
    io.reg(rng_ref,  {B, 4u});
    io.reg(rng_fuz,  {B, 4u});
    io.reg(act_ref,  {B});
    io.reg(act_fuz,  {B});
    io.reg(lp_ref,   {B});
    io.reg(lp_fuz,   {B});
    io.reg(val_ref,  {B});
    io.reg(val_fuz,  {B});
    io.reg(boot_ref, {B});
    io.reg(boot_fuz, {B});
    io.reg(mask_t,   {B});
    io.finalize(ctx.device, "fused_rollout_sample");

    Pcg32* r0 = reinterpret_cast<Pcg32*>(rng_ref.host_ptr);
    Pcg32* r1 = reinterpret_cast<Pcg32*>(rng_fuz.host_ptr);
    for (uint32_t b = 0; b < B; ++b) {
        pcg32_seed(&r0[b], 7777ULL + b, 33ULL + b);
        r1[b] = r0[b];
    }

    const size_t h_stride = static_cast<size_t>(B) * RolloutCase::H * sizeof(half_t);
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        c.net.fused_rollout = false;
        const Tensor* xf = c.net.encode_rollout_body(cmd, c.obs_t.buf, c.obs_t.offset_bytes, c.K, nil,
                                                     c.done_t.buf, c.done_t.offset_bytes,
                                                     c.h_layers.buf, c.h_layers.offset_bytes, h_stride,
                                                     c.h_layers.buf, c.h_layers.offset_bytes);
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        c.net.encode_rollout_heads_sample(enc, xf, rng_ref.buf, rng_ref.offset_bytes,
                                          act_ref.buf, act_ref.offset_bytes,
                                          lp_ref.buf, lp_ref.offset_bytes,
                                          val_ref.buf, val_ref.offset_bytes,
                                          mask_t.buf, mask_t.offset_bytes, false, false);
        c.net.encode_rollout_critic_boot(enc, xf, boot_ref.buf, boot_ref.offset_bytes);
        [enc endEncoding];

        // Fused sample step, then fused bootstrap from the starting recurrent state copy.
        Tensor h_tmp;
        Arena a2;
        a2.reg(h_tmp, {RolloutCase::L, B, RolloutCase::H});
        a2.finalize(ctx.device, "fused_rollout_boot_tmp");
        std::memcpy(h_tmp.host_ptr, c.h_fused.host_ptr, static_cast<size_t>(RolloutCase::L) * B * RolloutCase::H * sizeof(half_t));

        id<MTLComputeCommandEncoder> enc2 = [cmd computeCommandEncoder];
        c.net.encode_rollout_mingru_fused_sample(enc2, c.obs_t.buf, c.obs_t.offset_bytes,
                                                 c.done_t.buf, c.done_t.offset_bytes,
                                                 c.h_fused.buf, c.h_fused.offset_bytes, h_stride,
                                                 c.h_fused.buf, c.h_fused.offset_bytes,
                                                 rng_fuz.buf, rng_fuz.offset_bytes,
                                                 act_fuz.buf, act_fuz.offset_bytes,
                                                 lp_fuz.buf, lp_fuz.offset_bytes,
                                                 val_fuz.buf, val_fuz.offset_bytes,
                                                 mask_t.buf, mask_t.offset_bytes,
                                                 false, false, false);
        c.net.encode_rollout_mingru_fused_boot(enc2, c.obs_t.buf, c.obs_t.offset_bytes,
                                               c.done_t.buf, c.done_t.offset_bytes,
                                               h_tmp.buf, h_tmp.offset_bytes, h_stride,
                                               h_tmp.buf, h_tmp.offset_bytes,
                                               boot_fuz.buf, boot_fuz.offset_bytes, false);
        [enc2 endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    size_t act_diff = 0, lp_diff = 0, val_diff = 0, boot_diff = 0, rng_diff = 0;
    const int32_t* ar = reinterpret_cast<const int32_t*>(act_ref.host_ptr);
    const int32_t* af = reinterpret_cast<const int32_t*>(act_fuz.host_ptr);
    for (uint32_t b = 0; b < B; ++b) {
        if (ar[b] != af[b]) ++act_diff;
        if (std::memcmp(&lp_ref.host_ptr[b], &lp_fuz.host_ptr[b], sizeof(float)) != 0) ++lp_diff;
        if (std::memcmp(&val_ref.host_ptr[b], &val_fuz.host_ptr[b], sizeof(float)) != 0) ++val_diff;
        if (std::memcmp(&boot_ref.host_ptr[b], &boot_fuz.host_ptr[b], sizeof(float)) != 0) ++boot_diff;
        if (r0[b].state != r1[b].state || r0[b].inc != r1[b].inc) ++rng_diff;
    }
    const Diff hd = compare(reinterpret_cast<const half_t*>(c.h_layers.host_ptr),
                            reinterpret_cast<const half_t*>(c.h_fused.host_ptr),
                            static_cast<size_t>(RolloutCase::L) * B * RolloutCase::H);
    char detail[220];
    std::snprintf(detail, sizeof(detail),
                  "differ: act %zu, lp %zu, val %zu, boot %zu, rng %zu, state %zu",
                  act_diff, lp_diff, val_diff, boot_diff, rng_diff, hd.differing);
    const bool ok = (act_diff == 0 && lp_diff == 0 && val_diff == 0 && boot_diff == 0 && rng_diff == 0 && hd.differing == 0);
    return report("fused_rollout_sample", ok, detail);
}

// --fused-scan: 256-thread parallel affine forward + 4-layer transcendental-free persistent backward compared against
// the unfused forward and backward across T = 8, 16, 32 and 64.
bool test_fused_fast_scan(const MetalCtx& ctx) {
    double worst_fwd_rel = 0.0, worst_bwd_rel = 0.0;
    std::string worst_name;
    uint32_t worst_T = 0u;
    bool ran = true;
    for (const uint32_t T : {8u, 16u, 32u, 64u}) {
        TrainFwdCase c_ref(ctx, T, kTrainFwdSeqs, kBwdLayers);
        TrainFwdCase c_fast(ctx, T, kTrainFwdSeqs, kBwdLayers);
        if (!c_fast.net.can_fuse_fast_scan()) return report("fused_fast_scan", false, "cannot fuse fast scan");

        c_ref.forward(ctx, false);
        c_ref.fill_head_gradients();
        const BwdOut b_ref = c_ref.backward(ctx, false);

        c_fast.net.fused_scan = true;
        const uint32_t before = c_fast.net.fused_dispatches;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            c_fast.net.encode_train_forward(cmd, c_fast.dones);
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        c_fast.fill_head_gradients();
        const BwdOut b_fast = c_fast.backward(ctx, true);
        ran = ran && (c_fast.net.fused_dispatches == before + 2u);

        const size_t n_out = TrainFwdCase::halves(c_ref.net.t_layer_in[kBwdLayers]);
        const Diff df = compare(reinterpret_cast<const half_t*>(c_ref.net.t_layer_in[kBwdLayers].host_ptr),
                                reinterpret_cast<const half_t*>(c_fast.net.t_layer_in[kBwdLayers].host_ptr), n_out);
        worst_fwd_rel = std::max(worst_fwd_rel, df.worst / std::max(1e-6, df.largest));

        for (size_t i = 0; i < b_ref.tensors.size(); ++i) {
            double max_err = 0.0, max_mag = 0.0;
            for (size_t k = 0; k < b_ref.tensors[i].size(); ++k) {
                const double a = b_ref.tensors[i][k], b = b_fast.tensors[i][k];
                max_err = std::max(max_err, std::fabs(a - b));
                max_mag = std::max(max_mag, std::fabs(a));
            }
            const double rel = max_err / std::max(1e-6, max_mag);
            if (rel > worst_bwd_rel) {
                worst_bwd_rel = rel;
                worst_name = b_ref.names[i];
                worst_T = T;
            }
        }
    }
    char detail[220];
    std::snprintf(detail, sizeof(detail), "T 8..64: fwd rel %.2e, bwd worst %.2e (%s at T=%u); fast kernels %s",
                  worst_fwd_rel, worst_bwd_rel, worst_name.c_str(), worst_T, ran ? "ran" : "DID NOT RUN");
    return report("fused_fast_scan", ran && worst_fwd_rel < 2e-3 && worst_bwd_rel < 3e-3, detail);
}

// --fused-heads (+ --fused-scan + 32x128 bwd_enc): inline critic in forward, single-pass actor/PPO-loss/head-backward
// writing tile-contiguous t_d_cur (bypassing t_logits, t_d_logits and t_d_values), and tile-contiguous top-layer bwd.
bool test_fused_heads_loss(const MetalCtx& ctx) {
    double worst_val = 0.0, worst_met = 0.0, worst_grad = 0.0;
    std::string worst_name;
    bool bypassed = true, ran = true;
    id<MTLComputePipelineState> pso_p1  = ctx.pso("ppo_loss_grad_p1_f16");
    id<MTLComputePipelineState> pso_fin = ctx.pso("ppo_loss_metrics_finalize");

    for (const uint32_t T : {8u, 16u, 32u, 64u}) {
        TrainFwdCase c_ref(ctx, T, kTrainFwdSeqs, kBwdLayers);
        TrainFwdCase c_fuz(ctx, T, kTrainFwdSeqs, kBwdLayers);
        if (!c_fuz.net.can_fuse_heads()) return report("fused_heads_loss", false, "cannot fuse heads");

        Pcg32 rng;
        pcg32_seed(&rng, 20261225ULL + T, 55ULL);
        for (uint32_t a = 0; a < TrainFwdCase::O; ++a) c_ref.net.b_actor.host_ptr[a] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        c_ref.net.b_critic.host_ptr[0] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        c_ref.net.sync_weights_to_fp16(ctx);
        std::memcpy(c_fuz.net.b_actor.host_ptr, c_ref.net.b_actor.host_ptr, TrainFwdCase::O * sizeof(float));
        c_fuz.net.b_critic.host_ptr[0] = c_ref.net.b_critic.host_ptr[0];
        c_fuz.net.sync_weights_to_fp16(ctx);

        const uint32_t N = c_ref.N;
        Arena io;
        Tensor act_t, lp_t, val_t, adv_t, ret_t, mask_t, part_t, met_ref_t, met_fuz_t;
        io.reg(act_t,     {N});
        io.reg(lp_t,      {N});
        io.reg(val_t,     {N});
        io.reg(adv_t,     {N});
        io.reg(ret_t,     {N});
        io.reg_bytes(mask_t, static_cast<size_t>(N) * TrainFwdCase::O);
        io.reg(part_t,    {128u * 21u});
        io.reg_bytes(met_ref_t, sizeof(PpoMetricsBuf));
        io.reg_bytes(met_fuz_t, sizeof(PpoMetricsBuf));
        io.finalize(ctx.device, "fused_heads_loss");

        int32_t* acts = reinterpret_cast<int32_t*>(act_t.host_ptr);
        for (uint32_t i = 0; i < N; ++i) {
            acts[i]           = static_cast<int32_t>(i % TrainFwdCase::O);
            lp_t.host_ptr[i]  = -1.2f - 0.3f * pcg32_uniform(&rng);
            val_t.host_ptr[i] = pcg32_uniform(&rng) * 2.0f - 1.0f;
            adv_t.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 1.5f;
            ret_t.host_ptr[i] = pcg32_uniform(&rng) * 2.0f - 1.0f;
        }
        std::memset(mask_t.raw_ptr, 1, static_cast<size_t>(N) * TrainFwdCase::O);
        met_ref_t.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_ref_t.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;
        met_fuz_t.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_fuz_t.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

        PpoLossParams pp{};
        pp.N               = N;
        pp.actor_out_dim   = TrainFwdCase::O;
        pp.actor_out_pad   = c_ref.net.actor_out_pad;
        pp.normalize_adv   = 0u;
        pp.action_type     = ACT_DISCRETE;
        pp.action_branches = 1u;
        pp.use_action_mask = 0u;
        pp.use_symlog      = 0u;
        pp.clip_coef       = 0.2f;
        pp.vf_clip_coef    = 0.25f;
        pp.vf_coef         = 0.5f;
        pp.ent_coef        = 0.01f;
        pp.grad_scale      = 1.0f;
        pp.branch_sizes[0] = TrainFwdCase::O;

        // 1. Reference unfused pass
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            c_ref.net.encode_train_forward(cmd, c_ref.dones);
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setBuffer:c_ref.net.t_logits.buf   offset:c_ref.net.t_logits.offset_bytes   atIndex:0];
            [enc setBuffer:c_ref.net.t_values.buf   offset:c_ref.net.t_values.offset_bytes   atIndex:1];
            [enc setBuffer:act_t.buf                offset:act_t.offset_bytes                atIndex:2];
            [enc setBuffer:lp_t.buf                 offset:lp_t.offset_bytes                 atIndex:3];
            [enc setBuffer:val_t.buf                offset:val_t.offset_bytes                atIndex:4];
            [enc setBuffer:adv_t.buf                offset:adv_t.offset_bytes                atIndex:5];
            [enc setBuffer:ret_t.buf                offset:ret_t.offset_bytes                atIndex:6];
            [enc setBuffer:met_ref_t.buf            offset:met_ref_t.offset_bytes            atIndex:7];
            [enc setBuffer:c_ref.net.t_d_logits.buf offset:c_ref.net.t_d_logits.offset_bytes atIndex:8];
            [enc setBuffer:c_ref.net.t_d_values.buf offset:c_ref.net.t_d_values.offset_bytes atIndex:9];
            [enc setBuffer:part_t.buf               offset:part_t.offset_bytes               atIndex:10];
            [enc setBuffer:c_ref.net.log_std.buf    offset:c_ref.net.log_std.offset_bytes    atIndex:11];
            [enc setBytes:&pp length:sizeof(pp) atIndex:12];
            [enc setBuffer:mask_t.buf               offset:mask_t.offset_bytes               atIndex:13];
            [enc setBuffer:c_ref.net.t_logits.buf   offset:c_ref.net.t_logits.offset_bytes   atIndex:14];
            [enc setBuffer:c_ref.net.log_std.buf    offset:c_ref.net.log_std.offset_bytes    atIndex:15];
            dispatch_groups(enc, pso_p1, 128u, 256u);

            [enc setBuffer:part_t.buf               offset:part_t.offset_bytes               atIndex:0];
            [enc setBuffer:met_ref_t.buf            offset:met_ref_t.offset_bytes            atIndex:1];
            [enc setBuffer:c_ref.net.d_log_std.buf  offset:c_ref.net.d_log_std.offset_bytes  atIndex:2];
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            dispatch_groups(enc, pso_fin, 1u, 128u);
            [enc endEncoding];
            c_ref.net.encode_train_backward(cmd, c_ref.dones);
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        // 2. Single-encoder --fused-scan + --fused-heads pass
        c_fuz.net.fused_scan  = true;
        c_fuz.net.fused_heads = true;
        std::memset(c_fuz.net.t_logits.host_ptr,   0x7B, c_fuz.net.t_logits.byte_size());
        std::memset(c_fuz.net.t_d_logits.host_ptr, 0x7B, c_fuz.net.t_d_logits.byte_size());
        std::memset(c_fuz.net.t_d_values.host_ptr, 0x7B, c_fuz.net.t_d_values.byte_size());
        const uint32_t before = c_fuz.net.fused_dispatches;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            c_fuz.net.encode_train_forward_in_enc(enc, cmd, c_fuz.dones, true);
            c_fuz.net.encode_fused_heads_ppo_loss_bwd(enc, act_t, lp_t, val_t, adv_t, ret_t, mask_t,
                                                      met_fuz_t.buf, met_fuz_t.offset_bytes, pp, false);
            c_fuz.net.encode_train_backward_in_enc(enc, cmd, c_fuz.dones, true);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        ran = ran && (c_fuz.net.fused_dispatches == before + 3u);

        const uint8_t* lg_bytes = reinterpret_cast<const uint8_t*>(c_fuz.net.t_logits.host_ptr);
        const uint8_t* dl_bytes = reinterpret_cast<const uint8_t*>(c_fuz.net.t_d_logits.host_ptr);
        const uint8_t* dv_bytes = reinterpret_cast<const uint8_t*>(c_fuz.net.t_d_values.host_ptr);
        for (size_t i = 0; i < c_fuz.net.t_logits.byte_size();   ++i) bypassed = bypassed && (lg_bytes[i] == 0x7Bu);
        for (size_t i = 0; i < c_fuz.net.t_d_logits.byte_size(); ++i) bypassed = bypassed && (dl_bytes[i] == 0x7Bu);
        for (size_t i = 0; i < c_fuz.net.t_d_values.byte_size(); ++i) bypassed = bypassed && (dv_bytes[i] == 0x7Bu);

        for (uint32_t i = 0; i < N; ++i) {
            worst_val = std::max(worst_val, std::fabs(static_cast<double>(c_ref.net.t_values.host_ptr[i]) -
                                                      static_cast<double>(c_fuz.net.t_values.host_ptr[i])));
        }
        const PpoMetricsBuf* mr = met_ref_t.ptr<PpoMetricsBuf>();
        const PpoMetricsBuf* mf = met_fuz_t.ptr<PpoMetricsBuf>();
        worst_met = std::max({worst_met,
                              std::fabs(static_cast<double>(mr->pg_loss)   - mf->pg_loss),
                              std::fabs(static_cast<double>(mr->vf_loss)   - mf->vf_loss),
                              std::fabs(static_cast<double>(mr->ent_loss)  - mf->ent_loss),
                              std::fabs(static_cast<double>(mr->approx_kl) - mf->approx_kl),
                              std::fabs(static_cast<double>(mr->clipfrac)  - mf->clipfrac)});

        std::vector<TrainFwdCase::FloatSpan> r_all = c_ref.gradients();
        std::vector<TrainFwdCase::FloatSpan> f_all = c_fuz.gradients();
        r_all.push_back({"actor weights",  c_ref.net.dW_actor.host_ptr,  static_cast<size_t>(TrainFwdCase::O) * TrainFwdCase::H});
        r_all.push_back({"actor biases",   c_ref.net.db_actor.host_ptr,  TrainFwdCase::O});
        r_all.push_back({"critic weights", c_ref.net.dW_critic.host_ptr, TrainFwdCase::H});
        r_all.push_back({"critic bias",    c_ref.net.db_critic.host_ptr, 1u});
        f_all.push_back({"actor weights",  c_fuz.net.dW_actor.host_ptr,  static_cast<size_t>(TrainFwdCase::O) * TrainFwdCase::H});
        f_all.push_back({"actor biases",   c_fuz.net.db_actor.host_ptr,  TrainFwdCase::O});
        f_all.push_back({"critic weights", c_fuz.net.dW_critic.host_ptr, TrainFwdCase::H});
        f_all.push_back({"critic bias",    c_fuz.net.db_critic.host_ptr, 1u});

        for (size_t s = 0; s < r_all.size(); ++s) {
            double max_err = 0.0, max_mag = 0.0;
            for (size_t k = 0; k < r_all[s].count; ++k) {
                const double a = r_all[s].data[k], b = f_all[s].data[k];
                max_err = std::max(max_err, std::fabs(a - b));
                max_mag = std::max(max_mag, std::fabs(a));
            }
            const double rel = max_err / std::max(1e-4, max_mag);
            if (rel > worst_grad) {
                worst_grad = rel;
                worst_name = r_all[s].name;
            }
        }
    }
    char detail[240];
    std::snprintf(detail, sizeof(detail),
                  "T 8..64: val err %.2e, metrics %.2e, grad rel %.2e (%s); head tensors %s",
                  worst_val, worst_met, worst_grad, worst_name.c_str(), bypassed ? "bypassed" : "TOUCHED");
    return report("fused_heads_loss", ran && bypassed && worst_val < 2e-3 && worst_met < 1e-3 && worst_grad < 3e-3, detail);
}

// --cpu-mingru: UMA CPU+SME2 (cblas_sgemm) + ARM64 NEON recurrent forward/GAE/PPO-loss/backward + cpu_mingru_grad_add,
// checked both 100% CPU vs 100% GPU and 50/50 GPU+CPU split vs 100% GPU across T = 8..64 (permuted gather + GAE recompute).
bool test_cpu_mingru_parity(const MetalCtx& ctx) {
    constexpr uint32_t B_total = 53u;
    double worst_cpu_grad = 0.0, worst_cpu_met = 0.0;
    double worst_split_grad = 0.0, worst_split_met = 0.0;
    std::string worst_name;

    id<MTLComputePipelineState> pso_g_scal       = ctx.pso("gather_minibatch_scalars");
    id<MTLComputePipelineState> pso_g_h0         = ctx.pso("gather_minibatch_h0_f16");
    id<MTLComputePipelineState> pso_gae_mb       = ctx.pso("gae_minibatch");
    id<MTLComputePipelineState> pso_cpu_grad_add = ctx.pso("cpu_mingru_grad_add");

    CpuMinGru cpu_pool(3u, 8u);

    for (const uint32_t T : {8u, 16u, 32u, 64u}) {
        constexpr uint32_t MB = kTrainFwdSeqs;
        constexpr uint32_t L  = kBwdLayers;
        constexpr uint32_t H  = TrainFwdCase::H;
        constexpr uint32_t O  = TrainFwdCase::O;
        const uint32_t N_mb = T * MB;

        TrainFwdCase c_gpu(ctx, T, MB, L);
        TrainFwdCase c_spl(ctx, T, MB, L);
        const uint32_t K = c_gpu.K;

        Pcg32 rng;
        pcg32_seed(&rng, 20261230ULL + T, 71ULL);
        for (uint32_t a = 0; a < O; ++a) c_gpu.net.b_actor.host_ptr[a] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        c_gpu.net.b_critic.host_ptr[0] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        c_gpu.net.sync_weights_to_fp16(ctx);
        std::memcpy(c_spl.net.b_actor.host_ptr, c_gpu.net.b_actor.host_ptr, O * sizeof(float));
        c_spl.net.b_critic.host_ptr[0] = c_gpu.net.b_critic.host_ptr[0];
        c_spl.net.sync_weights_to_fp16(ctx);

        const uint32_t padded_params = c_gpu.net.padded_param_count();
        Arena sl;
        Tensor obs_src, h0_src, act_src, lp_src, val_src, rew_src, done_src, adv_src, ret_src, perm_t;
        Tensor mb_act, mb_lp, mb_val, mb_dones, mb_adv, mb_ret, mb_masks;
        Tensor cpu_part, met_gpu, met_spl;
        sl.reg(obs_src,  {(T + 1u) * B_total, K}, sizeof(half_t));
        sl.reg(h0_src,   {L * B_total, H},        sizeof(half_t));
        sl.reg(act_src,  {T * B_total});
        sl.reg(lp_src,   {T * B_total});
        sl.reg(val_src,  {T * B_total});
        sl.reg(rew_src,  {T * B_total});
        sl.reg(done_src, {(T + 1u) * B_total});
        sl.reg(adv_src,  {T * B_total});
        sl.reg(ret_src,  {T * B_total});
        sl.reg(perm_t,   {B_total}, sizeof(uint32_t));
        sl.reg(mb_act,   {N_mb});
        sl.reg(mb_lp,    {N_mb});
        sl.reg(mb_val,   {N_mb});
        sl.reg(mb_dones, {N_mb});
        sl.reg(mb_adv,   {N_mb});
        sl.reg(mb_ret,   {N_mb});
        sl.reg_bytes(mb_masks, static_cast<size_t>(N_mb) * O);
        sl.reg(cpu_part, {padded_params + 8u});
        sl.reg_bytes(met_gpu, sizeof(PpoMetricsBuf));
        sl.reg_bytes(met_spl, sizeof(PpoMetricsBuf));
        sl.finalize(ctx.device, "cpu_mingru_parity");

        half_t* obs_p = obs_src.ptr<half_t>();
        half_t* h0_p  = h0_src.ptr<half_t>();
        for (size_t i = 0; i < static_cast<size_t>(T + 1u) * B_total * K; ++i) {
            const uint32_t col = static_cast<uint32_t>(i % K);
            obs_p[i] = (col < TrainFwdCase::obs) ? static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f)
                                                 : static_cast<half_t>(0.0f);
        }
        for (size_t i = 0; i < static_cast<size_t>(L) * B_total * H; ++i) {
            h0_p[i] = static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f);
        }
        int32_t* acts_p = reinterpret_cast<int32_t*>(act_src.host_ptr);
        for (uint32_t i = 0; i < T * B_total; ++i) {
            acts_p[i]           = static_cast<int32_t>(pcg32_bounded(&rng, O));
            lp_src.host_ptr[i]  = -1.2f - 0.3f * pcg32_uniform(&rng);
            val_src.host_ptr[i] = pcg32_uniform(&rng) * 2.0f - 1.0f;
            rew_src.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 4.0f;  // exercises --clamp-rewards
            adv_src.host_ptr[i] = 0.0f;
            ret_src.host_ptr[i] = 0.0f;
        }
        for (uint32_t i = 0; i < (T + 1u) * B_total; ++i) {
            done_src.host_ptr[i] = (pcg32_uniform(&rng) < 0.12f) ? 1.0f : 0.0f;
        }
        uint32_t* perm_p = perm_t.u32_ptr();
        for (uint32_t b = 0; b < B_total; ++b) perm_p[b] = (b * 29u + 7u) % B_total;
        std::memset(mb_masks.raw_ptr, 1, static_cast<size_t>(N_mb) * O);
        met_gpu.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_gpu.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;
        met_spl.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_spl.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

        PpoLossParams pp{};
        pp.N               = N_mb;
        pp.actor_out_dim   = O;
        pp.actor_out_pad   = c_gpu.net.actor_out_pad;
        pp.normalize_adv   = 0u;
        pp.action_type     = ACT_DISCRETE;
        pp.action_branches = 1u;
        pp.use_action_mask = 0u;
        pp.use_symlog      = 0u;
        pp.clip_coef       = 0.2f;
        pp.vf_clip_coef    = 0.25f;
        pp.vf_coef         = 0.5f;
        pp.ent_coef        = 0.01f;
        pp.grad_scale      = 1.0f;
        pp.branch_sizes[0] = O;

        constexpr uint32_t mb_off = 5u;  // non-zero permutation offset (5 + 37 <= 53)
        constexpr float gamma = 0.99f, gae_lambda = 0.95f;

        auto run_gpu_slice = [&](PufferNet& pnet, uint32_t mb_slice, Tensor& met_out) {
            pnet.fused_scan     = true;
            pnet.fused_heads    = true;
            pnet.active_train_mb = (mb_slice < MB) ? mb_slice : 0u;
            const uint32_t n_slice = T * mb_slice;
            const GatherParams gp{T, B_total, mb_slice, TrainFwdCase::obs, K, H, L, mb_off, 1u, 0u, O, 1u};
            const GaeMbParams gmp{T, B_total, mb_slice, mb_off, 0u, 1u, gamma, gae_lambda};
            const size_t mb_perm_off = perm_t.offset_bytes + static_cast<size_t>(mb_off) * sizeof(uint32_t);
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:act_src.buf  offset:act_src.offset_bytes  atIndex:0];
                [enc setBuffer:lp_src.buf   offset:lp_src.offset_bytes   atIndex:1];
                [enc setBuffer:val_src.buf  offset:val_src.offset_bytes  atIndex:2];
                [enc setBuffer:done_src.buf offset:done_src.offset_bytes atIndex:3];
                [enc setBuffer:adv_src.buf  offset:adv_src.offset_bytes  atIndex:4];
                [enc setBuffer:ret_src.buf  offset:ret_src.offset_bytes  atIndex:5];
                [enc setBuffer:perm_t.buf   offset:perm_t.offset_bytes   atIndex:6];
                [enc setBuffer:mb_act.buf   offset:mb_act.offset_bytes   atIndex:7];
                [enc setBuffer:mb_lp.buf    offset:mb_lp.offset_bytes    atIndex:8];
                [enc setBuffer:mb_val.buf   offset:mb_val.offset_bytes   atIndex:9];
                [enc setBuffer:mb_dones.buf offset:mb_dones.offset_bytes atIndex:10];
                [enc setBuffer:mb_adv.buf   offset:mb_adv.offset_bytes   atIndex:11];
                [enc setBuffer:mb_ret.buf   offset:mb_ret.offset_bytes   atIndex:12];
                [enc setBytes:&gp length:sizeof(gp) atIndex:13];
                dispatch_1d(enc, pso_g_scal, n_slice);

                [enc setBuffer:h0_src.buf          offset:h0_src.offset_bytes          atIndex:0];
                [enc setBuffer:perm_t.buf          offset:perm_t.offset_bytes          atIndex:1];
                [enc setBuffer:pnet.t_h0_all.buf   offset:pnet.t_h0_all.offset_bytes   atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                dispatch_1d(enc, pso_g_h0, L * mb_slice * (H >> 2u));

                pnet.fused_obs_source = {obs_src.buf, obs_src.offset_bytes, perm_t.buf, mb_perm_off, B_total};
                pnet.encode_train_forward_in_enc(enc, cmd, mb_dones, true);
                pnet.fused_obs_source = {};

                [enc setBuffer:rew_src.buf       offset:rew_src.offset_bytes       atIndex:0];
                [enc setBuffer:done_src.buf      offset:done_src.offset_bytes      atIndex:1];
                [enc setBuffer:perm_t.buf        offset:perm_t.offset_bytes        atIndex:2];
                [enc setBuffer:pnet.t_values.buf offset:pnet.t_values.offset_bytes atIndex:3];
                [enc setBuffer:mb_adv.buf        offset:mb_adv.offset_bytes        atIndex:4];
                [enc setBuffer:mb_ret.buf        offset:mb_ret.offset_bytes        atIndex:5];
                [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
                dispatch_1d(enc, pso_gae_mb, mb_slice);

                pnet.encode_fused_heads_ppo_loss_bwd(enc, mb_act, mb_lp, mb_val, mb_adv, mb_ret, mb_masks,
                                                     met_out.buf, met_out.offset_bytes, pp, false);
                pnet.encode_train_backward_in_enc(enc, cmd, mb_dones, true);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            pnet.active_train_mb = 0u;
        };

        auto make_cpu_job = [&](const PufferNet& pnet, uint32_t s_begin, uint32_t s_end) {
            CpuMinGruJob j{};
            j.obs           = static_cast<const uint16_t*>(obs_src.raw_ptr);
            j.h0_saved      = static_cast<const uint16_t*>(h0_src.raw_ptr);
            j.actions       = act_src.raw_ptr;
            j.old_logprobs  = lp_src.host_ptr;
            j.old_values    = val_src.host_ptr;
            j.rewards       = rew_src.host_ptr;
            j.dones         = done_src.host_ptr;
            j.advantages    = adv_src.host_ptr;
            j.returns       = ret_src.host_ptr;
            j.masks         = nullptr;
            j.perm          = perm_t.u32_ptr();
            j.weights       = static_cast<const float*>([pnet.weights_arena.buf contents]);
            j.T             = T;
            j.B_total       = B_total;
            j.MB_total      = MB;
            j.mb_offset     = mb_off;
            j.seq_begin     = s_begin;
            j.seq_end       = s_end;
            j.contiguous    = 0u;
            j.obs_dim       = TrainFwdCase::obs;
            j.obs_dim_pad   = K;
            j.use_obs_rms   = 0u;
            j.num_layers    = L;
            j.gae_recompute = 1u;
            j.clamp_rewards = 1u;
            j.gamma         = gamma;
            j.gae_lambda    = gae_lambda;
            j.padded_params = padded_params;
            j.w_enc_off     = static_cast<uint32_t>(pnet.W_enc.offset_bytes     >> 2u);
            j.b_enc_off     = static_cast<uint32_t>(pnet.b_enc.offset_bytes     >> 2u);
            for (uint32_t l = 0; l < L; ++l) {
                j.w_blk_off[l] = static_cast<uint32_t>(pnet.layers[l].W_blk.offset_bytes >> 2u);
                j.b_blk_off[l] = static_cast<uint32_t>(pnet.layers[l].b_blk.offset_bytes >> 2u);
            }
            j.w_act_off = static_cast<uint32_t>(pnet.W_actor.offset_bytes  >> 2u);
            j.b_act_off = static_cast<uint32_t>(pnet.b_actor.offset_bytes  >> 2u);
            j.w_crt_off = static_cast<uint32_t>(pnet.W_critic.offset_bytes >> 2u);
            j.b_crt_off = static_cast<uint32_t>(pnet.b_critic.offset_bytes >> 2u);
            j.pp        = pp;
            j.partial   = cpu_part.host_ptr;
            return j;
        };

        // 1. 100% GPU reference
        run_gpu_slice(c_gpu.net, MB, met_gpu);

        // 2. 100% CPU+SME2 check on [0, MB)
        cpu_pool.run(make_cpu_job(c_gpu.net, 0u, MB));
        const float inv_n = 1.0f / static_cast<float>(N_mb);
        const PpoMetricsBuf* mg = met_gpu.ptr<PpoMetricsBuf>();
        for (uint32_t m = 0; m < 5u; ++m) {
            const float gpu_m = (&mg->pg_loss)[m];
            const float cpu_m = cpu_part.host_ptr[padded_params + m] * inv_n;
            worst_cpu_met = std::max(worst_cpu_met, std::fabs(static_cast<double>(gpu_m) - cpu_m));
        }

        auto grad_spans = [](const PufferNet& n, uint32_t K_cols) {
            std::vector<TrainFwdCase::FloatSpan> out;
            out.push_back({"W_enc",    n.dW_enc.host_ptr,    static_cast<size_t>(H) * K_cols});
            out.push_back({"b_enc",    n.db_enc.host_ptr,    H});
            for (uint32_t l = 0; l < L; ++l) {
                out.push_back({"W_blk" + std::to_string(l), n.d_layers[l].W_blk.host_ptr, static_cast<size_t>(3u * H) * H});
                out.push_back({"b_blk" + std::to_string(l), n.d_layers[l].b_blk.host_ptr, 3u * H});
            }
            out.push_back({"W_actor",  n.dW_actor.host_ptr,  static_cast<size_t>(O) * H});
            out.push_back({"b_actor",  n.db_actor.host_ptr,  O});
            out.push_back({"W_critic", n.dW_critic.host_ptr, H});
            out.push_back({"b_critic", n.db_critic.host_ptr, 1u});
            return out;
        };
        const auto g_ref = grad_spans(c_gpu.net, K);
        const float* grads_base = static_cast<const float*>([c_gpu.net.grads_arena.buf contents]);
        for (const auto& sp : g_ref) {
            const size_t off = static_cast<size_t>(sp.data - grads_base);
            double max_err = 0.0, max_mag = 0.0;
            for (size_t i = 0; i < sp.count; ++i) {
                const double a = sp.data[i];
                const double b = static_cast<double>(cpu_part.host_ptr[off + i]) * inv_n;
                max_err = std::max(max_err, std::fabs(a - b));
                max_mag = std::max(max_mag, std::fabs(a));
            }
            worst_cpu_grad = std::max(worst_cpu_grad, max_err / std::max(1e-4, max_mag));
        }

        // 3. Split GPU [0, mb_gpu) + CPU [mb_gpu, MB) + cpu_mingru_grad_add
        const uint32_t spt    = std::max(1u, 64u / T);
        const uint32_t mb_gpu = std::max(spt, ((MB / 2u) / spt) * spt);
        run_gpu_slice(c_spl.net, mb_gpu, met_spl);
        cpu_pool.run(make_cpu_job(c_spl.net, mb_gpu, MB));
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            const CpuGradAddParams cgp{padded_params, inv_n};
            [enc setBuffer:c_spl.net.grads_arena.buf offset:0                    atIndex:0];
            [enc setBuffer:cpu_part.buf              offset:cpu_part.offset_bytes atIndex:1];
            [enc setBuffer:met_spl.buf               offset:met_spl.offset_bytes  atIndex:2];
            [enc setBytes:&cgp length:sizeof(cgp) atIndex:3];
            dispatch_1d(enc, pso_cpu_grad_add, padded_params + 1u, 256u);
        });

        const PpoMetricsBuf* ms = met_spl.ptr<PpoMetricsBuf>();
        for (uint32_t m = 0; m < 5u; ++m) {
            worst_split_met = std::max(worst_split_met,
                                       std::fabs(static_cast<double>((&mg->pg_loss)[m]) - (&ms->pg_loss)[m]));
        }
        const auto g_spl = grad_spans(c_spl.net, K);
        for (size_t s = 0; s < g_ref.size(); ++s) {
            double max_err = 0.0, max_mag = 0.0;
            for (size_t i = 0; i < g_ref[s].count; ++i) {
                const double a = g_ref[s].data[i], b = g_spl[s].data[i];
                max_err = std::max(max_err, std::fabs(a - b));
                max_mag = std::max(max_mag, std::fabs(a));
            }
            const double rel = max_err / std::max(1e-4, max_mag);
            if (rel > worst_split_grad) {
                worst_split_grad = rel;
                worst_name       = g_ref[s].name;
            }
        }
        // 4. Deferred MinGruShareKind::Lag handoff with scratch-permutation overwrite + BF16 SME2 check
        {
            CpuMinGruShare share(ctx.device, padded_params + 8u, 2u, 0.5f);
            CpuMinGruJob lag_j = make_cpu_job(c_spl.net, mb_gpu, MB);
            lag_j.partial      = share.row();
            std::vector<uint32_t> scratch_perm(perm_t.u32_ptr(), perm_t.u32_ptr() + mb_off + MB);
            lag_j.perm         = scratch_perm.data();
            const uint64_t v   = share.submit(lag_j, MinGruShareKind::Lag, scratch_perm.data() + mb_off, MB);
            std::fill(scratch_perm.begin(), scratch_perm.end(), 0u);  // deferred job must read its own perm copy!
            @autoreleasepool {
                id<MTLCommandBuffer> sig = [ctx.queue commandBuffer];
                [sig encodeSignalEvent:share.ready_event() value:v];
                [sig commit];
                id<MTLCommandBuffer> after = [ctx.queue commandBuffer];
                [after enqueue];
                share.commit_after(v, after);
                share.wait_committed(v);
                [after waitUntilCompleted];
            }
            for (uint32_t i = 0; i < padded_params + 5u; ++i) {
                const double diff = std::fabs(static_cast<double>(share.row()[i]) - cpu_part.host_ptr[i]);
                if (diff > 1e-5) worst_split_grad = std::max(worst_split_grad, diff);
            }

            CpuMinGruJob bf_j = make_cpu_job(c_gpu.net, 0u, MB);
            bf_j.use_bf16     = 1u;
            cpu_pool.run(bf_j);
            for (uint32_t i = 0; i < padded_params + 5u; ++i) {
                if (!std::isfinite(cpu_part.host_ptr[i])) worst_cpu_grad = 1e9;
            }
        }
    }

    char detail[240];
    std::snprintf(detail, sizeof(detail),
                  "T 8..64: 100%% CPU grad %.2e met %.2e | GPU+CPU split grad %.2e (%s) met %.2e",
                  worst_cpu_grad, worst_cpu_met, worst_split_grad, worst_name.c_str(), worst_split_met);
    return report("cpu_mingru_parity",
                  worst_cpu_grad < 3e-3 && worst_cpu_met < 1e-3 && worst_split_grad < 3e-3 && worst_split_met < 1e-3,
                  detail);
}

// Specialized sgm_mlp_fused_rollout_h64_f16 (function constants + zero-stack scalar discrete sampler + boot_only)
// vs generic pso_mlp_fused_h64: 0 differing bits on sample outputs/RNGs and <= 1-ULP FMA contraction on boot_only.
bool test_flash_rollout_spec(const MetalCtx& ctx) {
    size_t diff_act = 0, diff_lp = 0, diff_val = 0, diff_rng = 0;
    double boot_err = 0.0;
    for (const bool masked : {false, true}) {
        constexpr uint32_t B = 200u, obs_dim = 16u, H = 64u, L = 1u, O = 5u;
        PufferNet net_gen, net_spc;
        net_gen.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), B, 8u, 64u, 2026ULL, true, false, ConvSpec{}, false,
                     0u, ARCH_MLP, false);
        net_spc.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), B, 8u, 64u, 2026ULL, true, false, ConvSpec{}, false,
                     0u, ARCH_MLP, false);

        Pcg32 rng;
        pcg32_seed(&rng, 20261231ULL + (masked ? 1ULL : 0ULL), 99ULL);
        for (uint32_t a = 0; a < O; ++a) net_gen.b_actor.host_ptr[a] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.4f;
        net_gen.b_critic.host_ptr[0] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.4f;
        std::memcpy(net_spc.b_actor.host_ptr, net_gen.b_actor.host_ptr, O * sizeof(float));
        net_spc.b_critic.host_ptr[0] = net_gen.b_critic.host_ptr[0];
        net_gen.sync_weights_to_fp16(ctx);
        net_spc.sync_weights_to_fp16(ctx);

        RolloutSpec rs{};
        rs.obs_dim_pad     = net_spc.obs_dim_pad;
        rs.num_layers      = L;
        rs.actor_out_dim   = O;
        rs.use_action_mask = masked;
        rs.disc_1br_8      = true;
        net_spc.pso_mlp_fused_h64_spec = rollout_mlp_h64_specialized(ctx, rs);
        rs.boot_only = true;
        net_spc.pso_mlp_fused_h64_boot = rollout_mlp_h64_specialized(ctx, rs);
        if (!net_spc.pso_mlp_fused_h64_spec || !net_spc.pso_mlp_fused_h64_boot) {
            return report("flash_rollout_spec", false, "failed to specialize sgm_mlp_fused_rollout_h64_f16");
        }

        Arena io;
        Tensor obs_t, mask_t, rng_g, rng_s, act_g, act_s, lp_g, lp_s, val_g, val_s, boot_g, boot_s;
        io.reg(obs_t, {B, net_gen.obs_dim_pad}, sizeof(half_t));
        io.reg_bytes(mask_t, static_cast<size_t>(B) * O);
        io.reg_bytes(rng_g,  static_cast<size_t>(B) * sizeof(Pcg32));
        io.reg_bytes(rng_s,  static_cast<size_t>(B) * sizeof(Pcg32));
        io.reg(act_g,  {B});
        io.reg(act_s,  {B});
        io.reg(lp_g,   {B});
        io.reg(lp_s,   {B});
        io.reg(val_g,  {B});
        io.reg(val_s,  {B});
        io.reg(boot_g, {B});
        io.reg(boot_s, {B});
        io.finalize(ctx.device, "flash_rollout_spec");

        half_t* op = obs_t.ptr<half_t>();
        for (size_t i = 0; i < static_cast<size_t>(B) * net_gen.obs_dim_pad; ++i) {
            op[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
        }
        uint8_t* mp_b = static_cast<uint8_t*>(mask_t.raw_ptr);
        for (size_t i = 0; i < static_cast<size_t>(B) * O; ++i) {
            mp_b[i] = (!masked || pcg32_uniform(&rng) > 0.35f) ? 1u : 0u;
        }
        Pcg32* rg = rng_g.ptr<Pcg32>();
        Pcg32* rs_p = rng_s.ptr<Pcg32>();
        for (uint32_t b = 0; b < B; ++b) {
            pcg32_seed(&rg[b], 5000ULL + b, 3ULL * b + 1ULL);
            rs_p[b] = rg[b];
        }

        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            net_gen.encode_rollout_mlp_fused_sample(enc, obs_t.buf, obs_t.offset_bytes, rng_g.buf, rng_g.offset_bytes,
                                                    act_g.buf, act_g.offset_bytes, lp_g.buf, lp_g.offset_bytes,
                                                    val_g.buf, val_g.offset_bytes, mask_t.buf, mask_t.offset_bytes,
                                                    false, masked, false);
            net_gen.encode_rollout_mlp_fused_boot(enc, obs_t.buf, obs_t.offset_bytes, boot_g.buf, boot_g.offset_bytes,
                                                  false);
            net_spc.encode_rollout_mlp_fused_sample(enc, obs_t.buf, obs_t.offset_bytes, rng_s.buf, rng_s.offset_bytes,
                                                    act_s.buf, act_s.offset_bytes, lp_s.buf, lp_s.offset_bytes,
                                                    val_s.buf, val_s.offset_bytes, mask_t.buf, mask_t.offset_bytes,
                                                    false, masked, false);
            net_spc.encode_rollout_mlp_fused_boot(enc, obs_t.buf, obs_t.offset_bytes, boot_s.buf, boot_s.offset_bytes,
                                                  false);
        });

        for (uint32_t b = 0; b < B; ++b) {
            if (std::memcmp(&act_g.host_ptr[b], &act_s.host_ptr[b], sizeof(float)) != 0) ++diff_act;
            if (std::memcmp(&lp_g.host_ptr[b],  &lp_s.host_ptr[b],  sizeof(float)) != 0) ++diff_lp;
            if (std::memcmp(&val_g.host_ptr[b], &val_s.host_ptr[b], sizeof(float)) != 0) ++diff_val;
            boot_err = std::max(boot_err, std::fabs(static_cast<double>(boot_g.host_ptr[b]) - boot_s.host_ptr[b]));
            if (std::memcmp(&rg[b], &rs_p[b], sizeof(Pcg32)) != 0) ++diff_rng;
        }

        // Also check joint dual-policy self-play rollout (Learner + external-weights Opponent in 1 dispatch)
        PufferNet opp_src, opp_ext;
        opp_src.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), B, 0u, 0u, 3032ULL, true, false, ConvSpec{}, false,
                     0u, ARCH_MLP, false);
        opp_ext.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), B, 0u, 0u, 3033ULL, true, false, ConvSpec{}, false,
                     0u, ARCH_MLP, false);
        for (uint32_t a = 0; a < O; ++a) opp_src.b_actor.host_ptr[a] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f;
        opp_src.sync_weights_to_fp16(ctx);
        opp_ext.bind_external_weights(opp_src.weights_f16_arena.buf, 0u, opp_src.weights_arena.buf, 0u,
                                      opp_src.obs_rms_arena.buf, opp_src.rms_mean.offset_bytes,
                                      opp_src.rms_inv_std.offset_bytes, false);

        RolloutSpec ds{};
        ds.obs_dim_pad     = net_spc.obs_dim_pad;
        ds.num_layers      = L;
        ds.actor_out_dim   = O;
        ds.use_action_mask = masked;
        ds.disc_1br_8      = true;
        net_spc.pso_mlp_dual_h64_spec = rollout_mlp_dual_h64_specialized(ctx, ds);

        Arena dio;
        Tensor d_obs, d_mask, dr_ref, dr_dual, da_ref, da_dual, dl_ref, dl_dual, dv_ref, dv_dual;
        dio.reg(d_obs,   {2u * B, net_gen.obs_dim_pad}, sizeof(half_t));
        dio.reg_bytes(d_mask,  static_cast<size_t>(2u * B) * (masked ? O : 1u));
        dio.reg_bytes(dr_ref,  static_cast<size_t>(2u * B) * sizeof(Pcg32));
        dio.reg_bytes(dr_dual, static_cast<size_t>(2u * B) * sizeof(Pcg32));
        dio.reg(da_ref,  {2u * B});
        dio.reg(da_dual, {2u * B});
        dio.reg(dl_ref,  {2u * B});
        dio.reg(dl_dual, {2u * B});
        dio.reg(dv_ref,  {2u * B});
        dio.reg(dv_dual, {2u * B});
        dio.finalize(ctx.device, "flash_dual_rollout_spec");

        half_t* dop = d_obs.ptr<half_t>();
        for (size_t i = 0; i < static_cast<size_t>(2u * B) * net_gen.obs_dim_pad; ++i) {
            dop[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
        }
        uint8_t* dmp = static_cast<uint8_t*>(d_mask.raw_ptr);
        for (size_t i = 0; i < static_cast<size_t>(2u * B) * (masked ? O : 1u); ++i) {
            dmp[i] = (!masked || pcg32_uniform(&rng) > 0.35f) ? 1u : 0u;
        }
        Pcg32* dr0 = dr_ref.ptr<Pcg32>();
        Pcg32* dr1 = dr_dual.ptr<Pcg32>();
        for (uint32_t b = 0; b < 2u * B; ++b) {
            pcg32_seed(&dr0[b], 9000ULL + b, 5ULL * b + 1ULL);
            dr1[b] = dr0[b];
        }

        const size_t half_obs_b  = static_cast<size_t>(B) * net_gen.obs_dim_pad * sizeof(half_t);
        const size_t half_mask_b = static_cast<size_t>(B) * (masked ? O : 1u);
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            net_spc.encode_rollout_mlp_fused_sample(
                enc, d_obs.buf, d_obs.offset_bytes, dr_ref.buf, dr_ref.offset_bytes,
                da_ref.buf, da_ref.offset_bytes, dl_ref.buf, dl_ref.offset_bytes,
                dv_ref.buf, dv_ref.offset_bytes, d_mask.buf, d_mask.offset_bytes,
                false, masked, false);
            opp_ext.encode_rollout_mlp_fused_sample(
                enc, d_obs.buf, d_obs.offset_bytes + half_obs_b,
                dr_ref.buf, dr_ref.offset_bytes + static_cast<size_t>(B) * sizeof(Pcg32),
                da_ref.buf, da_ref.offset_bytes + static_cast<size_t>(B) * sizeof(uint32_t),
                dl_ref.buf, dl_ref.offset_bytes + static_cast<size_t>(B) * sizeof(float),
                dv_ref.buf, dv_ref.offset_bytes + static_cast<size_t>(B) * sizeof(float),
                d_mask.buf, d_mask.offset_bytes + half_mask_b,
                false, masked, false);
            net_spc.encode_rollout_mlp_dual_sample(
                enc, opp_ext, d_obs.buf, d_obs.offset_bytes, dr_dual.buf, dr_dual.offset_bytes,
                da_dual.buf, da_dual.offset_bytes, dl_dual.buf, dl_dual.offset_bytes,
                dv_dual.buf, dv_dual.offset_bytes, d_mask.buf, d_mask.offset_bytes, masked);
        });
        for (uint32_t b = 0; b < 2u * B; ++b) {
            if (std::memcmp(&da_ref.host_ptr[b], &da_dual.host_ptr[b], sizeof(float)) != 0) ++diff_act;
            if (std::memcmp(&dl_ref.host_ptr[b], &dl_dual.host_ptr[b], sizeof(float)) != 0) ++diff_lp;
            if (std::memcmp(&dv_ref.host_ptr[b], &dv_dual.host_ptr[b], sizeof(float)) != 0) ++diff_val;
            if (std::memcmp(&dr0[b], &dr1[b], sizeof(Pcg32)) != 0) ++diff_rng;
        }

        // Also check L1-transposed (wt) and SRAM-pinned (pin) looped-depth R=4 Breakout-shape K=120 rollout
        // across both full tiles (m0 < 192) and tail tile (m0 = 192..199, B=200)!
        for (bool pin_mode : {false, true}) {
            constexpr uint32_t BK = 200u, obs_k = 120u, OK = 4u, RK = 4u;
            PufferNet lk_gen, lk_spc;
            lk_gen.init(ctx, obs_k, H, 1u, ActionSpec::discrete(OK), BK, 8u, 64u, 7777ULL, true, false, ConvSpec{},
                        false, 0u, ARCH_MLP, false, EntitySpec{}, RK, false);
            lk_spc.init(ctx, obs_k, H, 1u, ActionSpec::discrete(OK), BK, 8u, 64u, 7777ULL, true, false, ConvSpec{},
                        false, 0u, ARCH_MLP, false, EntitySpec{}, RK, false);
            for (uint32_t i = 0; i < (RK - 1u) * H; ++i)
                lk_gen.layers[0].b_loop.host_ptr[i] = lk_spc.layers[0].b_loop.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.25f;
            for (uint32_t i = 0; i < RK * H; ++i)
                lk_gen.layers[0].g_loop.host_ptr[i] = lk_spc.layers[0].g_loop.host_ptr[i] = 0.2f + pcg32_uniform(&rng) * 0.6f;
            lk_gen.sync_weights_to_fp16(ctx);
            lk_spc.sync_weights_to_fp16(ctx);

            RolloutSpec lrs{};
            lrs.obs_dim_pad     = lk_spc.obs_dim_pad;
            lrs.num_layers      = 1u;
            lrs.actor_out_dim   = OK;
            lrs.loop_depth      = RK;
            lrs.use_action_mask = masked;
            lrs.disc_1br_8      = true;
            lrs.use_w_trans     = true;
            lrs.pin_wblk        = pin_mode;
            lk_spc.pso_mlp_fused_h64_spec = rollout_mlp_h64_specialized(ctx, lrs);
            lrs.boot_only = true;
            lk_spc.pso_mlp_fused_h64_boot = rollout_mlp_h64_specialized(ctx, lrs);
            if (!lk_spc.pso_mlp_fused_h64_spec || !lk_spc.pso_mlp_fused_h64_boot) {
                return report("flash_rollout_spec", false, "failed to specialize looped K=120 rollout");
            }

            Arena lio;
            Tensor l_obs, l_mask, lr_g, lr_s, la_g, la_s, ll_g, ll_s, lv_g, lv_s, lb_g, lb_s;
            lio.reg(l_obs, {BK, lk_gen.obs_dim_pad}, sizeof(half_t));
            lio.reg_bytes(l_mask, static_cast<size_t>(BK) * OK);
            lio.reg_bytes(lr_g,   static_cast<size_t>(BK) * sizeof(Pcg32));
            lio.reg_bytes(lr_s,   static_cast<size_t>(BK) * sizeof(Pcg32));
            lio.reg(la_g, {BK}); lio.reg(la_s, {BK});
            lio.reg(ll_g, {BK}); lio.reg(ll_s, {BK});
            lio.reg(lv_g, {BK}); lio.reg(lv_s, {BK});
            lio.reg(lb_g, {BK}); lio.reg(lb_s, {BK});
            lio.finalize(ctx.device, "flash_looped_rollout_spec");

            half_t* lop = l_obs.ptr<half_t>();
            for (size_t i = 0; i < static_cast<size_t>(BK) * lk_gen.obs_dim_pad; ++i)
                lop[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
            uint8_t* lmp = static_cast<uint8_t*>(l_mask.raw_ptr);
            for (size_t i = 0; i < static_cast<size_t>(BK) * OK; ++i)
                lmp[i] = (!masked || pcg32_uniform(&rng) > 0.35f) ? 1u : 0u;
            Pcg32* lrg = lr_g.ptr<Pcg32>();
            Pcg32* lrs_p = lr_s.ptr<Pcg32>();
            for (uint32_t b = 0; b < BK; ++b) {
                pcg32_seed(&lrg[b], 12000ULL + b, 7ULL * b + 1ULL);
                lrs_p[b] = lrg[b];
            }
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                lk_gen.encode_rollout_mlp_fused_sample(enc, l_obs.buf, l_obs.offset_bytes, lr_g.buf, lr_g.offset_bytes,
                                                       la_g.buf, la_g.offset_bytes, ll_g.buf, ll_g.offset_bytes,
                                                       lv_g.buf, lv_g.offset_bytes, l_mask.buf, l_mask.offset_bytes,
                                                       false, masked, false);
                lk_gen.encode_rollout_mlp_fused_boot(enc, l_obs.buf, l_obs.offset_bytes, lb_g.buf, lb_g.offset_bytes, false);
                lk_spc.encode_rollout_mlp_fused_sample(enc, l_obs.buf, l_obs.offset_bytes, lr_s.buf, lr_s.offset_bytes,
                                                       la_s.buf, la_s.offset_bytes, ll_s.buf, ll_s.offset_bytes,
                                                       lv_s.buf, lv_s.offset_bytes, l_mask.buf, l_mask.offset_bytes,
                                                       false, masked, false);
                lk_spc.encode_rollout_mlp_fused_boot(enc, l_obs.buf, l_obs.offset_bytes, lb_s.buf, lb_s.offset_bytes, false);
            });
            for (uint32_t b = 0; b < BK; ++b) {
                if (std::memcmp(&la_g.host_ptr[b], &la_s.host_ptr[b], sizeof(float)) != 0) ++diff_act;
                if (std::memcmp(&ll_g.host_ptr[b], &ll_s.host_ptr[b], sizeof(float)) != 0) ++diff_lp;
                if (std::memcmp(&lv_g.host_ptr[b], &lv_s.host_ptr[b], sizeof(float)) != 0) ++diff_val;
                boot_err = std::max(boot_err, std::fabs(static_cast<double>(lb_g.host_ptr[b]) - lb_s.host_ptr[b]));
                if (std::memcmp(&lrg[b], &lrs_p[b], sizeof(Pcg32)) != 0) ++diff_rng;
            }
        }
    }
    char detail[180];
    std::snprintf(detail, sizeof(detail), "differ (unmasked+masked): act %zu, lp %zu, val %zu, rng %zu, boot err %.2e",
                  diff_act, diff_lp, diff_val, diff_rng, boot_err);
    return report("flash_rollout_spec",
                  diff_act == 0 && diff_lp == 0 && diff_val == 0 && diff_rng == 0 && boot_err < 1e-6, detail);
}

// Persistent MTLBinaryArchive PSO disk cache: confirms SHA-256 archive serialized on first init and hits on reload.
bool test_pso_binary_archive(const MetalCtx& ctx) {
    if (std::getenv("MP_NO_PSO_CACHE") != nullptr) {
        return report("pso_binary_archive", true, "skipped (MP_NO_PSO_CACHE set)");
    }
    const double t0 = static_cast<double>(clock()) / CLOCKS_PER_SEC;
    MetalCtx ctx2;
    const bool ok_init = ctx2.init(false);
    const double ms = (static_cast<double>(clock()) / CLOCKS_PER_SEC - t0) * 1e3;
    const bool hit = ok_init && ctx2.pso_cache_hit && ctx2.pipelines.size() == ctx.pipelines.size();
    char detail[180];
    std::snprintf(detail, sizeof(detail), "cache hit %s (%zu PSOs, %.1f ms CPU init)",
                  hit ? "YES" : "NO", ctx2.pipelines.size(), ms);
    return report("pso_binary_archive", hit, detail);
}

// Native Apple9 Metal 3.1+ bfloat16 + hardware simdgroup_bfloat8x8 (--bf16):
//   1. Rollout, forward, inline PPO loss/head-bwd, 4-layer MinGRU bwd, encoder dW/db, GPU+CPU split, and Muon mirror.
//   2. Dynamic-range proof: bias = 100,000.0f (> 65,504 IEEE FP16 max) overflows FP16 to Inf/NaN, stays finite in BF16!
bool test_native_bf16(const MetalCtx& ctx) {
    if (!ctx.lib_bf16) return report("native_bf16", false, "lib_bf16 unavailable on this GPU/OS");

    constexpr uint32_t T = 16u, MB = kTrainFwdSeqs, L = kBwdLayers, H = TrainFwdCase::H, O = TrainFwdCase::O;
    const uint32_t N = T * MB;

    TrainFwdCase c_f16(ctx, T, MB, L);
    TrainFwdCase c_bf(ctx, T, MB, L);
    if (!c_bf.net.enable_bf16(ctx)) return report("native_bf16", false, "enable_bf16 failed");

    // Convert c_bf's initial h0 from half bits to bfloat16 bits so both start from the same initial states.
    {
        const half_t*   h_src = reinterpret_cast<const half_t*>(c_f16.net.t_h0_all.host_ptr);
        uint16_t*       b_dst = reinterpret_cast<uint16_t*>(c_bf.net.t_h0_all.host_ptr);
        const size_t    cnt   = static_cast<size_t>(L) * MB * H;
        for (size_t i = 0; i < cnt; ++i) {
            const float f = static_cast<float>(h_src[i]);
            uint32_t bits;
            std::memcpy(&bits, &f, sizeof(bits));
            bits += 0x7FFFu + ((bits >> 16u) & 1u);
            b_dst[i] = static_cast<uint16_t>(bits >> 16u);
        }
    }

    Pcg32 rng;
    pcg32_seed(&rng, 20270101ULL, 123ULL);
    Arena io;
    Tensor act_t, lp_t, val_t, adv_t, ret_t, mask_t, met_f16, met_bf;
    io.reg(act_t,  {N});
    io.reg(lp_t,   {N});
    io.reg(val_t,  {N});
    io.reg(adv_t,  {N});
    io.reg(ret_t,  {N});
    io.reg_bytes(mask_t, static_cast<size_t>(N) * O);
    io.reg_bytes(met_f16, sizeof(PpoMetricsBuf));
    io.reg_bytes(met_bf,  sizeof(PpoMetricsBuf));
    io.finalize(ctx.device, "native_bf16");

    int32_t* acts = reinterpret_cast<int32_t*>(act_t.host_ptr);
    for (uint32_t i = 0; i < N; ++i) {
        acts[i]           = static_cast<int32_t>(i % O);
        lp_t.host_ptr[i]  = -1.1f - 0.2f * pcg32_uniform(&rng);
        val_t.host_ptr[i] = pcg32_uniform(&rng) * 2.0f - 1.0f;
        adv_t.host_ptr[i] = pcg32_uniform(&rng) * 2.0f - 1.0f;
        ret_t.host_ptr[i] = pcg32_uniform(&rng) * 2.0f - 1.0f;
    }
    std::memset(mask_t.raw_ptr, 1, static_cast<size_t>(N) * O);
    met_f16.ptr<PpoMetricsBuf>()->adv_mean = met_bf.ptr<PpoMetricsBuf>()->adv_mean = 0.0f;
    met_f16.ptr<PpoMetricsBuf>()->adv_inv_std = met_bf.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

    PpoLossParams pp{};
    pp.N               = N;
    pp.actor_out_dim   = O;
    pp.actor_out_pad   = c_f16.net.actor_out_pad;
    pp.normalize_adv   = 0u;
    pp.action_type     = ACT_DISCRETE;
    pp.action_branches = 1u;
    pp.clip_coef       = 2.0f;   // smooth region so 7-bit vs 10-bit mantissa doesn't straddle a step-function kink
    pp.vf_clip_coef    = 5.0f;
    pp.vf_coef         = 0.5f;
    pp.ent_coef        = 0.01f;
    pp.grad_scale      = 1.0f;
    pp.branch_sizes[0] = O;

    auto run_pass = [&](TrainFwdCase& c, Tensor& met) {
        c.net.fused_scan  = true;
        c.net.fused_heads = true;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            c.net.encode_train_forward_in_enc(enc, cmd, c.dones, true);
            c.net.encode_fused_heads_ppo_loss_bwd(enc, act_t, lp_t, val_t, adv_t, ret_t, mask_t,
                                                  met.buf, met.offset_bytes, pp, false);
            c.net.encode_train_backward_in_enc(enc, cmd, c.dones, true);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
    };
    run_pass(c_f16, met_f16);
    run_pass(c_bf,  met_bf);

    double worst_grad = 0.0, worst_met = 0.0;
    std::string worst_name = "none";
    const auto g16 = c_f16.gradients();
    const auto gbf = c_bf.gradients();
    for (size_t s = 0; s < g16.size(); ++s) {
        double err = 0.0, mag = 0.0;
        for (size_t i = 0; i < g16[s].count; ++i) {
            err = std::max(err, std::fabs(static_cast<double>(g16[s].data[i]) - gbf[s].data[i]));
            mag = std::max(mag, std::fabs(static_cast<double>(g16[s].data[i])));
        }
        const double rel = err / std::max(1e-3, mag);
        if (rel > worst_grad) {
            worst_grad = rel;
            worst_name = g16[s].name;
        }
    }
    for (uint32_t m = 0; m < 5u; ++m) {
        worst_met = std::max(worst_met, std::fabs(static_cast<double>((&met_f16.ptr<PpoMetricsBuf>()->pg_loss)[m]) -
                                                  (&met_bf.ptr<PpoMetricsBuf>()->pg_loss)[m]));
    }

    // Dynamic-range silicon proof: b_enc = 100,000.0f (> 65,504 IEEE FP16 max -> Inf/NaN in FP16, finite in BF16!).
    for (uint32_t c = 0; c < H; ++c) {
        c_f16.net.b_enc.host_ptr[c] = 100000.0f;
        c_bf.net.b_enc.host_ptr[c]  = 100000.0f;
    }
    run_pass(c_f16, met_f16);
    run_pass(c_bf,  met_bf);
    bool f16_overflowed = false, bf16_all_finite = true;
    for (uint32_t i = 0; i < N; ++i) {
        if (!std::isfinite(c_f16.net.t_values.host_ptr[i])) f16_overflowed = true;
        if (!std::isfinite(c_bf.net.t_values.host_ptr[i]))  bf16_all_finite = false;
    }
    for (const auto& sp : c_bf.gradients()) {
        for (size_t i = 0; i < sp.count; ++i) {
            if (!std::isfinite(sp.data[i])) bf16_all_finite = false;
        }
    }

    char detail[240];
    std::snprintf(detail, sizeof(detail),
                  "grad rel vs f16 %.2e (%s), met %.2e; 1e5 range: bf16 %s, f16 %s",
                  worst_grad, worst_name.c_str(), worst_met, bf16_all_finite ? "finite" : "NONFINITE",
                  f16_overflowed ? "overflowed" : "finite");
    return report("native_bf16", worst_grad < 2.5e-2 && worst_met < 1e-2 && bf16_all_finite && f16_overflowed, detail);
}

// Headless zero-copy GPU grid renderer check (shaders/render.metal + LiveView::encode_grid_to_texture):
// Initializes real MTLStorageModePrivate `env_states` on the GPU across all 5 supported environments
// (`puffer_breakout`, `duel_arena`, `breakout`, `squared`, `snake`), steps them on the GPU, renders both a 64x64
// mega-grid (4,096 simultaneous envs!) and a 1x1 hero view directly into an offscreen BGRA8Unorm MTLTexture with zero
// CPU readback of `env_states`, and verifies alpha = 255 and rich multi-color foreground geometry vs background.
bool test_live_render_offscreen(const MetalCtx& ctx) {
    if (!ctx.lib_render) return report("live_render_offscreen", false, "lib_render unavailable");

    constexpr uint32_t W = 256u, H_tex = 256u, B = 4096u;
    MTLTextureDescriptor* td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                                                  width:W
                                                                                 height:H_tex
                                                                              mipmapped:NO];
    td.usage       = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex = [ctx.device newTextureWithDescriptor:td];
    if (!tex) return report("live_render_offscreen", false, "failed to allocate offscreen MTLTexture");

    struct CaseSpec {
        const char*                 label;
        uint32_t                    kind;
        uint32_t                    num_envs;
        uint32_t                    instances;
        uint32_t                    obs_dim;
        size_t                      state_bytes;
        id<MTLComputePipelineState> pso_init;
        id<MTLComputePipelineState> pso_step;
    };

    const std::string root = ctx.shader_dir.empty() ? "." : (ctx.shader_dir + "/..");
    auto find_example = [&](const char* rel) -> std::string {
        if (!MetalCtx::read_text_file(rel).empty()) return rel;
        const std::string alt = root + "/" + rel;
        return !MetalCtx::read_text_file(alt).empty() ? alt : "";
    };

    GpuMetalPlugin pb_plug, duel_plug;
    const std::string pb_path   = find_example("examples/puffer_breakout.metal");
    const std::string duel_path = find_example("examples/gpu_duel_arena.metal");
    if (pb_path.empty() || !pb_plug.load(ctx, pb_path, true)) {
        return report("live_render_offscreen", false, "failed to load puffer_breakout.metal");
    }
    if (duel_path.empty() || !duel_plug.load(ctx, duel_path, true)) {
        return report("live_render_offscreen", false, "failed to load gpu_duel_arena.metal");
    }

    const CaseSpec cases[5] = {
        {"puffer_breakout", LIVE_ENV_PUFFER_BREAKOUT, B, B,       118u,            80u,                    pb_plug.pso_init,               pb_plug.pso_step},
        {"duel_arena",      LIVE_ENV_DUEL_ARENA,      B, B >> 1u, 14u,             32u,                    duel_plug.pso_init,             duel_plug.pso_step},
        {"breakout",        LIVE_ENV_BREAKOUT,        B, B,       BREAKOUT_OBS_DIM, sizeof(BreakoutState), ctx.pso("env_breakout_init_f16"), ctx.pso("env_breakout_step_f16")},
        {"squared",         LIVE_ENV_SQUARED,         B, B,       SQUARED_OBS_DIM,  sizeof(SquaredState),  ctx.pso("env_squared_init_f16"),  ctx.pso("env_squared_step_f16")},
        {"snake",           LIVE_ENV_SNAKE,           B, B,       SNAKE_OBS_DIM,    sizeof(SnakeState),    ctx.pso("env_snake_init_f16"),    ctx.pso("env_snake_step_f16")},
    };

    std::vector<uint8_t> pixels(static_cast<size_t>(W) * H_tex * 4u);
    size_t min_colors = 999999u;
    bool all_ok = true;

    for (const auto& cs : cases) {
        const uint32_t obs_pad = (cs.obs_dim + 3u) & ~3u;
        // Allocate env_states in MTLResourceStorageModePrivate to prove 100% zero-CPU-readback GPU rendering!
        id<MTLBuffer> states_priv = [ctx.device newBufferWithLength:static_cast<size_t>(cs.num_envs) * cs.state_bytes
                                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> obs_priv    = [ctx.device newBufferWithLength:static_cast<size_t>(cs.num_envs) * obs_pad * sizeof(uint16_t)
                                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> mask_priv   = [ctx.device newBufferWithLength:static_cast<size_t>(cs.num_envs) * 8u
                                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> rew_priv    = [ctx.device newBufferWithLength:static_cast<size_t>(cs.num_envs) * sizeof(float)
                                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> done_priv   = [ctx.device newBufferWithLength:static_cast<size_t>(cs.num_envs) * sizeof(float)
                                                            options:MTLResourceStorageModePrivate];
        id<MTLBuffer> act_sh      = [ctx.device newBufferWithLength:static_cast<size_t>(cs.num_envs) * sizeof(int32_t)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> stats_sh    = [ctx.device newBufferWithLength:sizeof(EpisodeStatsBuf)
                                                            options:MTLResourceStorageModeShared];
        std::memset([stats_sh contents], 0, sizeof(EpisodeStatsBuf));
        int32_t* ap = static_cast<int32_t*>([act_sh contents]);
        for (uint32_t i = 0; i < cs.num_envs; ++i) ap[i] = static_cast<int32_t>(i % 3u);

        EnvKernelParams ep{};
        ep.num_envs      = cs.num_envs;
        ep.obs_dim       = cs.obs_dim;
        ep.obs_dim_pad   = obs_pad;
        ep.seed_lo       = 42u;
        ep.action_stride = 1u;
        ep.actor_out_dim = 5u;

        for (const uint32_t grid_side : {64u, 1u}) {
            std::memset(pixels.data(), 0, pixels.size());
            [tex replaceRegion:MTLRegionMake2D(0, 0, W, H_tex) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:W * 4u];

            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:states_priv offset:0 atIndex:0];
                [enc setBuffer:obs_priv    offset:0 atIndex:1];
                [enc setBytes:&ep length:sizeof(ep) atIndex:2];
                [enc setBuffer:mask_priv   offset:0 atIndex:3];
                dispatch_1d(enc, cs.pso_init, cs.instances, 128u);

                [enc setBuffer:states_priv offset:0 atIndex:0];
                [enc setBuffer:act_sh      offset:0 atIndex:1];
                [enc setBuffer:obs_priv    offset:0 atIndex:2];
                [enc setBuffer:rew_priv    offset:0 atIndex:3];
                [enc setBuffer:done_priv   offset:0 atIndex:4];
                [enc setBuffer:stats_sh    offset:0 atIndex:5];
                [enc setBytes:&ep length:sizeof(ep) atIndex:6];
                [enc setBuffer:mask_priv   offset:0 atIndex:7];
                dispatch_1d(enc, cs.pso_step, cs.instances, 128u);
                [enc endEncoding];

                LiveRenderParams rp{};
                rp.env_kind      = cs.kind;
                rp.num_instances = cs.instances;
                rp.grid_cols     = grid_side;
                rp.grid_rows     = std::min(grid_side, (cs.instances + grid_side - 1u) / grid_side);
                rp.base_env      = 0u;
                rp.tex_w         = W;
                rp.tex_h         = H_tex;
                rp.frame_idx     = 1u;
                LiveView::encode_grid_to_texture(cmd, ctx, states_priv, 0u, rp, tex);
                [cmd commit];
                [cmd waitUntilCompleted];
            }

            [tex getBytes:pixels.data() bytesPerRow:W * 4u fromRegion:MTLRegionMake2D(0, 0, W, H_tex) mipmapLevel:0];
            bool alpha_ok = true;
            size_t bright_px = 0;
            // Quantize RGB into a 4x4x4 = 64-bin color histogram to verify rich foreground + background geometry.
            uint64_t color_bins = 0ULL;
            for (size_t p = 0; p < static_cast<size_t>(W) * H_tex; ++p) {
                const uint8_t b = pixels[p * 4u + 0u];
                const uint8_t g = pixels[p * 4u + 1u];
                const uint8_t r = pixels[p * 4u + 2u];
                const uint8_t a = pixels[p * 4u + 3u];
                if (a != 255u) alpha_ok = false;
                if (r > 80u || g > 80u || b > 80u) ++bright_px;
                const uint32_t bin = ((r >> 6u) << 4u) | ((g >> 6u) << 2u) | (b >> 6u);
                color_bins |= (1ULL << bin);
            }
            const size_t distinct_bins = static_cast<size_t>(__builtin_popcountll(color_bins));
            min_colors = std::min(min_colors, distinct_bins);
            if (!alpha_ok || bright_px < 128u || distinct_bins < 3u) all_ok = false;
        }
    }

    char detail[200];
    std::snprintf(detail, sizeof(detail),
                  "5 GPU envs x {64x64 (4096 envs), 1x1} private->BGRA8: min %zu color bins, alpha=255",
                  min_colors);
    return report("live_render_offscreen", all_ok, detail);
}

bool test_jit_megakernel_rollout(const MetalCtx& ctx) {
    id<MTLComputePipelineState> pso_copy_f16 = ctx.pso("copy_f16");
    id<MTLComputePipelineState> pso_copy_f32 = ctx.pso("copy_f32");
    id<MTLComputePipelineState> pso_copy_u8  = ctx.pso("copy_u8");
    id<MTLComputePipelineState> pso_fill_f32 = ctx.pso("fill_f32");
    id<MTLComputePipelineState> pso_rng_init = ctx.pso("policy_rng_init");

    size_t total_act_diff = 0, total_rng_diff = 0, total_state_diff = 0, total_mask_diff = 0;
    double max_val_err = 0.0, max_lp_err = 0.0, max_boot_err = 0.0, max_h_err = 0.0, max_obs_err = 0.0;

    auto randomize_net_and_rms = [&](PufferNet& n, uint64_t seed_base, bool enable_rms) {
        Pcg32 rng;
        pcg32_seed(&rng, seed_base, 17ULL);
        for (size_t i = 0; i < n.b_enc.numel; ++i) n.b_enc.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.35f;
        for (uint32_t l = 0; l < n.num_layers; ++l) {
            for (size_t i = 0; i < n.layers[l].b_blk.numel; ++i) {
                n.layers[l].b_blk.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.35f;
            }
        }
        for (size_t i = 0; i < n.b_actor.numel; ++i) n.b_actor.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.35f;
        n.b_critic.host_ptr[0] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.35f;
        n.has_obs_rms = enable_rms;
        if (enable_rms) {
            n.rms_count.host_ptr[0] = 100.0f;
            for (uint32_t d = 0; d < n.obs_dim; ++d) {
                n.rms_mean.host_ptr[d]    = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.25f;
                n.rms_inv_std.host_ptr[d] = 0.7f + pcg32_uniform(&rng) * 0.8f;
            }
        }
        n.sync_weights_to_fp16(ctx);
    };

    // ------------------------------------------------------------------------
    // Case 1: MlpSingleH64 (Built-in Breakout, B=130 -> 2*64 + 2 tail, T=8, L=1)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t B = 130u, T = 8u, H = 64u, L = 1u, O = BREAKOUT_ACTIONS;
        constexpr uint32_t obs_dim = BREAKOUT_OBS_DIM, K = (obs_dim + 3u) & ~3u;
        PufferNet net;
        net.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), B, T, B, 202601ULL, true, false, ConvSpec{}, true, 0u,
                 ARCH_MLP, false);
        randomize_net_and_rms(net, 202602ULL, true);

        id<MTLComputePipelineState> pso_mega = compile_jit_rollout_megakernel(
            ctx, JitMegaKind::MlpSingleH64, EnvType::Breakout, "", K, L, O, T, false, true);
        if (!pso_mega) return report("jit_megakernel", false, "MlpSingleH64 compile failed");
        id<MTLComputePipelineState> pso_init = ctx.pso("env_breakout_init_f16");
        id<MTLComputePipelineState> pso_step = ctx.pso("env_breakout_step_f16");

        struct Side {
            Arena  ar;
            Tensor states, rngs, stats, h_dummy;
            Tensor obs[2], actions[2], lp[2], val[2], rew[2], dones[2], masks[2], boot[2];
        } ref, jit;

        for (Side* s : {&ref, &jit}) {
            s->ar.reg_bytes(s->states, static_cast<size_t>(B) * sizeof(BreakoutState));
            s->ar.reg_bytes(s->rngs,   static_cast<size_t>(B) * sizeof(Pcg32));
            s->ar.reg_bytes(s->stats,  sizeof(EpisodeStatsBuf));
            s->ar.reg(s->h_dummy, {1u, B, H}, sizeof(half_t));
            for (int k = 0; k < 2; ++k) {
                s->ar.reg(s->obs[k],     {T + 1u, B, K}, sizeof(half_t));
                s->ar.reg(s->actions[k], {T, B},         sizeof(int32_t));
                s->ar.reg(s->lp[k],      {T, B});
                s->ar.reg(s->val[k],     {T, B});
                s->ar.reg(s->rew[k],     {T, B});
                s->ar.reg(s->dones[k],   {T + 1u, B});
                s->ar.reg(s->masks[k],   {T + 1u, B, 1u}, sizeof(uint8_t));
                s->ar.reg(s->boot[k],    {B});
            }
            s->ar.finalize(ctx.device, "jit_test_mlp_single", false);
        }

        const EnvKernelParams ep_init{B, obs_dim, K, 12345u, 0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        const EnvKernelParams ep_step{B, obs_dim, K, 0u,     0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        SampleParams sp_rng{};
        sp_rng.B = B; sp_rng.H = H; sp_rng.actor_out_dim = O; sp_rng.step_seed_lo = 12345u;
        const float one_f = 1.0f;

        for (Side* s : {&ref, &jit}) {
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:s->rngs.buf offset:s->rngs.offset_bytes atIndex:0];
                [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
                dispatch_1d(enc, pso_rng_init, B);

                [enc setBuffer:s->states.buf offset:s->states.offset_bytes atIndex:0];
                [enc setBuffer:s->obs[0].buf offset:s->obs[0].offset_bytes atIndex:1];
                [enc setBytes:&ep_init length:sizeof(ep_init) atIndex:2];
                dispatch_1d(enc, pso_init, B);

                uint32_t cnt = B;
                [enc setBuffer:s->dones[0].buf offset:s->dones[0].offset_bytes atIndex:0];
                [enc setBytes:&cnt   length:sizeof(cnt)   atIndex:1];
                [enc setBytes:&one_f length:sizeof(one_f) atIndex:2];
                dispatch_1d(enc, pso_fill_f32, B);
            });
        }

        const size_t step_obs_bytes = static_cast<size_t>(B) * K * sizeof(half_t);
        for (int it = 0; it < 2; ++it) {
            const int cur = it & 1, prv = (it + 1) & 1;
            const bool cprev = (it > 0);
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                if (cprev) {
                    uint32_t oc = B * K;
                    [enc setBuffer:ref.obs[prv].buf offset:ref.obs[prv].offset_bytes + T * step_obs_bytes atIndex:0];
                    [enc setBuffer:ref.obs[cur].buf offset:ref.obs[cur].offset_bytes                      atIndex:1];
                    [enc setBytes:&oc length:sizeof(oc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f16, oc);
                    uint32_t dc = B;
                    [enc setBuffer:ref.dones[prv].buf offset:ref.dones[prv].offset_bytes + T * B * sizeof(float) atIndex:0];
                    [enc setBuffer:ref.dones[cur].buf offset:ref.dones[cur].offset_bytes                         atIndex:1];
                    [enc setBytes:&dc length:sizeof(dc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f32, dc);
                }
                for (uint32_t t = 0; t < T; ++t) {
                    const size_t f_off = static_cast<size_t>(t) * B * sizeof(float);
                    net.encode_rollout_mlp_fused_sample(
                        enc,
                        ref.obs[cur].buf,     ref.obs[cur].offset_bytes     + t * step_obs_bytes,
                        ref.rngs.buf,         ref.rngs.offset_bytes,
                        ref.actions[cur].buf, ref.actions[cur].offset_bytes + f_off,
                        ref.lp[cur].buf,      ref.lp[cur].offset_bytes      + f_off,
                        ref.val[cur].buf,     ref.val[cur].offset_bytes     + f_off,
                        ref.masks[cur].buf,   ref.masks[cur].offset_bytes   + t * B,
                        true, false, false);
                    [enc setBuffer:ref.states.buf       offset:ref.states.offset_bytes                             atIndex:0];
                    [enc setBuffer:ref.actions[cur].buf offset:ref.actions[cur].offset_bytes + f_off               atIndex:1];
                    [enc setBuffer:ref.obs[cur].buf     offset:ref.obs[cur].offset_bytes + (t + 1u) * step_obs_bytes atIndex:2];
                    [enc setBuffer:ref.rew[cur].buf     offset:ref.rew[cur].offset_bytes + f_off                   atIndex:3];
                    [enc setBuffer:ref.dones[cur].buf   offset:ref.dones[cur].offset_bytes + (t + 1u) * B * sizeof(float) atIndex:4];
                    [enc setBuffer:ref.stats.buf        offset:ref.stats.offset_bytes                              atIndex:5];
                    [enc setBytes:&ep_step length:sizeof(ep_step) atIndex:6];
                    dispatch_1d(enc, pso_step, B);
                }
                net.encode_rollout_mlp_fused_boot(
                    enc, ref.obs[cur].buf, ref.obs[cur].offset_bytes + T * step_obs_bytes,
                    ref.boot[cur].buf, ref.boot[cur].offset_bytes, true);
            });

            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                encode_jit_megakernel_rollout(
                    enc, pso_mega, JitMegaKind::MlpSingleH64,
                    net, nullptr,
                    jit.states,
                    jit.obs[cur], jit.obs[prv], T * step_obs_bytes,
                    jit.actions[cur], jit.lp[cur], jit.val[cur], jit.rew[cur],
                    jit.dones[cur], jit.dones[prv], T * B * sizeof(float),
                    jit.masks[cur], jit.masks[prv], T * B,
                    jit.boot[cur], jit.rngs, jit.stats,
                    jit.h_dummy, jit.h_dummy, static_cast<size_t>(B) * H * sizeof(half_t),
                    ep_step, B, T, cprev, true, false, false);
            });

            const auto* ar = ref.actions[cur].ptr<int32_t>();
            const auto* aj = jit.actions[cur].ptr<int32_t>();
            for (uint32_t i = 0; i < T * B; ++i) {
                if (ar[i] != aj[i]) ++total_act_diff;
                max_lp_err  = std::max(max_lp_err,  static_cast<double>(std::fabs(ref.lp[cur].host_ptr[i]  - jit.lp[cur].host_ptr[i])));
                max_val_err = std::max(max_val_err, static_cast<double>(std::fabs(ref.val[cur].host_ptr[i] - jit.val[cur].host_ptr[i])));
            }
            for (uint32_t b = 0; b < B; ++b) {
                max_boot_err = std::max(max_boot_err, static_cast<double>(std::fabs(ref.boot[cur].host_ptr[b] - jit.boot[cur].host_ptr[b])));
            }
            const auto* ob_r = ref.obs[cur].ptr<half_t>();
            const auto* ob_j = jit.obs[cur].ptr<half_t>();
            for (size_t i = 0; i < static_cast<size_t>(T + 1u) * B * K; ++i) {
                max_obs_err = std::max(max_obs_err, std::fabs(static_cast<double>(ob_r[i]) - static_cast<double>(ob_j[i])));
            }
        }
        const auto* rr = ref.rngs.ptr<Pcg32>();
        const auto* rj = jit.rngs.ptr<Pcg32>();
        for (uint32_t b = 0; b < B; ++b) {
            if (rr[b].state != rj[b].state || rr[b].inc != rj[b].inc) ++total_rng_diff;
        }
        if (std::memcmp(ref.states.raw_ptr, jit.states.raw_ptr, static_cast<size_t>(B) * sizeof(BreakoutState)) != 0) {
            ++total_state_diff;
        }
    }

    // ------------------------------------------------------------------------
    // Case 2: MlpSelfPlayH64 (gpu_duel_arena.metal, B=140 -> M=70 = 2*32 + 6 tail, T=8, L=1, mask+ext opp)
    // ------------------------------------------------------------------------
    {
        GpuMetalPlugin plug;
        if (!plug.load(ctx, "examples/gpu_duel_arena.metal", true)) {
            return report("jit_megakernel", false, "failed to load examples/gpu_duel_arena.metal");
        }
        constexpr uint32_t B = 140u, M = B / 2u, T = 8u, H = 64u, L = 1u;
        const uint32_t obs_dim = plug.env_spec.obs_dim, K = (obs_dim + 3u) & ~3u;
        const uint32_t O       = plug.env_spec.act_spec.actor_out_dim;

        PufferNet lrn, opp_src, opp;
        lrn.init(ctx, obs_dim, H, L, plug.env_spec.act_spec, M, T, M, 202610ULL, true, false, ConvSpec{}, true, 0u, ARCH_MLP, false);
        opp_src.init(ctx, obs_dim, H, L, plug.env_spec.act_spec, M, 0u, 0u, 202611ULL, true, false, ConvSpec{}, true, 0u, ARCH_MLP, false);
        opp.init(ctx, obs_dim, H, L, plug.env_spec.act_spec, M, 0u, 0u, 202612ULL, true, false, ConvSpec{}, true, 0u, ARCH_MLP, false);
        randomize_net_and_rms(lrn, 202620ULL, true);
        randomize_net_and_rms(opp_src, 202621ULL, true);
        opp.bind_external_weights(opp_src.weights_f16_arena.buf, 0u,
                                  opp_src.weights_arena.buf, 0u,
                                  opp_src.obs_rms_arena.buf, opp_src.rms_mean.offset_bytes, opp_src.rms_inv_std.offset_bytes,
                                  true);

        id<MTLComputePipelineState> pso_mega = compile_jit_rollout_megakernel(
            ctx, JitMegaKind::MlpSelfPlayH64, EnvType::PluginGpu, plug.jit_full_src, K, L, O, T, true, true);
        if (!pso_mega) return report("jit_megakernel", false, "MlpSelfPlayH64 compile failed");

        struct Side {
            Arena  ar;
            Tensor states, rngs, stats, h_dummy;
            Tensor obs[2], actions[2], lp[2], val[2], rew[2], dones[2], masks[2], boot[2];
        } ref, jit;

        for (Side* s : {&ref, &jit}) {
            s->ar.reg_bytes(s->states, static_cast<size_t>(B) * plug.env_spec.state_bytes);
            s->ar.reg_bytes(s->rngs,   static_cast<size_t>(B) * sizeof(Pcg32));
            s->ar.reg_bytes(s->stats,  sizeof(EpisodeStatsBuf));
            s->ar.reg(s->h_dummy, {1u, B, H}, sizeof(half_t));
            for (int k = 0; k < 2; ++k) {
                s->ar.reg(s->obs[k],     {T + 1u, B, K}, sizeof(half_t));
                s->ar.reg(s->actions[k], {T, B},         sizeof(int32_t));
                s->ar.reg(s->lp[k],      {T, B});
                s->ar.reg(s->val[k],     {T, B});
                s->ar.reg(s->rew[k],     {T, B});
                s->ar.reg(s->dones[k],   {T + 1u, B});
                s->ar.reg(s->masks[k],   {T + 1u, B, O}, sizeof(uint8_t));
                s->ar.reg(s->boot[k],    {B});
            }
            s->ar.finalize(ctx.device, "jit_test_mlp_sp", false);
        }

        const EnvKernelParams ep_init{B, obs_dim, K, 54321u, 0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        const EnvKernelParams ep_step{B, obs_dim, K, 0u,     0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        SampleParams sp_rng{};
        sp_rng.B = B; sp_rng.H = H; sp_rng.actor_out_dim = O; sp_rng.step_seed_lo = 54321u;
        const float one_f = 1.0f;

        for (Side* s : {&ref, &jit}) {
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:s->rngs.buf offset:s->rngs.offset_bytes atIndex:0];
                [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
                dispatch_1d(enc, pso_rng_init, B);

                [enc setBuffer:s->states.buf   offset:s->states.offset_bytes   atIndex:0];
                [enc setBuffer:s->obs[0].buf   offset:s->obs[0].offset_bytes   atIndex:1];
                [enc setBytes:&ep_init length:sizeof(ep_init) atIndex:2];
                [enc setBuffer:s->masks[0].buf offset:s->masks[0].offset_bytes atIndex:3];
                dispatch_1d(enc, plug.pso_init, M);

                uint32_t cnt = B;
                [enc setBuffer:s->dones[0].buf offset:s->dones[0].offset_bytes atIndex:0];
                [enc setBytes:&cnt   length:sizeof(cnt)   atIndex:1];
                [enc setBytes:&one_f length:sizeof(one_f) atIndex:2];
                dispatch_1d(enc, pso_fill_f32, B);
            });
        }

        const size_t step_obs_bytes  = static_cast<size_t>(B) * K * sizeof(half_t);
        const size_t slice_obs_bytes = static_cast<size_t>(M) * K * sizeof(half_t);
        const size_t step_mask_bytes = static_cast<size_t>(B) * O;
        for (int it = 0; it < 2; ++it) {
            const int cur = it & 1, prv = (it + 1) & 1;
            const bool cprev = (it > 0);
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                if (cprev) {
                    uint32_t oc = B * K;
                    [enc setBuffer:ref.obs[prv].buf offset:ref.obs[prv].offset_bytes + T * step_obs_bytes atIndex:0];
                    [enc setBuffer:ref.obs[cur].buf offset:ref.obs[cur].offset_bytes                      atIndex:1];
                    [enc setBytes:&oc length:sizeof(oc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f16, oc);
                    uint32_t dc = B;
                    [enc setBuffer:ref.dones[prv].buf offset:ref.dones[prv].offset_bytes + T * B * sizeof(float) atIndex:0];
                    [enc setBuffer:ref.dones[cur].buf offset:ref.dones[cur].offset_bytes                         atIndex:1];
                    [enc setBytes:&dc length:sizeof(dc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f32, dc);
                    uint32_t mc = B * O;
                    [enc setBuffer:ref.masks[prv].buf offset:ref.masks[prv].offset_bytes + T * step_mask_bytes atIndex:0];
                    [enc setBuffer:ref.masks[cur].buf offset:ref.masks[cur].offset_bytes                       atIndex:1];
                    [enc setBytes:&mc length:sizeof(mc) atIndex:2];
                    dispatch_1d(enc, pso_copy_u8, mc);
                }
                for (uint32_t t = 0; t < T; ++t) {
                    const size_t f_off = static_cast<size_t>(t) * B * sizeof(float);
                    const size_t m_off = static_cast<size_t>(t) * step_mask_bytes;
                    for (uint32_t sl_i = 0; sl_i < 2u; ++sl_i) {
                        const PufferNet& pn = (sl_i == 0u) ? lrn : opp;
                        const size_t e_off  = static_cast<size_t>(sl_i) * M;
                        pn.encode_rollout_mlp_fused_sample(
                            enc,
                            ref.obs[cur].buf,     ref.obs[cur].offset_bytes     + t * step_obs_bytes + sl_i * slice_obs_bytes,
                            ref.rngs.buf,         ref.rngs.offset_bytes         + e_off * sizeof(Pcg32),
                            ref.actions[cur].buf, ref.actions[cur].offset_bytes + f_off + e_off * sizeof(uint32_t),
                            ref.lp[cur].buf,      ref.lp[cur].offset_bytes      + f_off + e_off * sizeof(float),
                            ref.val[cur].buf,     ref.val[cur].offset_bytes     + f_off + e_off * sizeof(float),
                            ref.masks[cur].buf,   ref.masks[cur].offset_bytes   + m_off + e_off * O,
                            true, true, false);
                    }
                    [enc setBuffer:ref.states.buf       offset:ref.states.offset_bytes                               atIndex:0];
                    [enc setBuffer:ref.actions[cur].buf offset:ref.actions[cur].offset_bytes + f_off                 atIndex:1];
                    [enc setBuffer:ref.obs[cur].buf     offset:ref.obs[cur].offset_bytes + (t + 1u) * step_obs_bytes atIndex:2];
                    [enc setBuffer:ref.rew[cur].buf     offset:ref.rew[cur].offset_bytes + f_off                     atIndex:3];
                    [enc setBuffer:ref.dones[cur].buf   offset:ref.dones[cur].offset_bytes + (t + 1u) * B * sizeof(float) atIndex:4];
                    [enc setBuffer:ref.stats.buf        offset:ref.stats.offset_bytes                                atIndex:5];
                    [enc setBytes:&ep_step length:sizeof(ep_step) atIndex:6];
                    [enc setBuffer:ref.masks[cur].buf   offset:ref.masks[cur].offset_bytes + (t + 1u) * step_mask_bytes atIndex:7];
                    dispatch_1d(enc, plug.pso_step, M);
                }
                lrn.encode_rollout_mlp_fused_boot(
                    enc, ref.obs[cur].buf, ref.obs[cur].offset_bytes + T * step_obs_bytes,
                    ref.boot[cur].buf, ref.boot[cur].offset_bytes, true);
            });

            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                encode_jit_megakernel_rollout(
                    enc, pso_mega, JitMegaKind::MlpSelfPlayH64,
                    lrn, &opp,
                    jit.states,
                    jit.obs[cur], jit.obs[prv], T * step_obs_bytes,
                    jit.actions[cur], jit.lp[cur], jit.val[cur], jit.rew[cur],
                    jit.dones[cur], jit.dones[prv], T * B * sizeof(float),
                    jit.masks[cur], jit.masks[prv], T * step_mask_bytes,
                    jit.boot[cur], jit.rngs, jit.stats,
                    jit.h_dummy, jit.h_dummy, static_cast<size_t>(B) * H * sizeof(half_t),
                    ep_step, B, T, cprev, true, true, false);
            });

            const auto* ar = ref.actions[cur].ptr<int32_t>();
            const auto* aj = jit.actions[cur].ptr<int32_t>();
            for (uint32_t i = 0; i < T * B; ++i) {
                if (ar[i] != aj[i]) ++total_act_diff;
                max_lp_err  = std::max(max_lp_err,  static_cast<double>(std::fabs(ref.lp[cur].host_ptr[i]  - jit.lp[cur].host_ptr[i])));
                max_val_err = std::max(max_val_err, static_cast<double>(std::fabs(ref.val[cur].host_ptr[i] - jit.val[cur].host_ptr[i])));
            }
            for (uint32_t b = 0; b < M; ++b) {
                max_boot_err = std::max(max_boot_err, static_cast<double>(std::fabs(ref.boot[cur].host_ptr[b] - jit.boot[cur].host_ptr[b])));
            }
            if (std::memcmp(ref.masks[cur].raw_ptr, jit.masks[cur].raw_ptr, static_cast<size_t>(T + 1u) * step_mask_bytes) != 0) {
                ++total_mask_diff;
            }
        }
        const auto* rr = ref.rngs.ptr<Pcg32>();
        const auto* rj = jit.rngs.ptr<Pcg32>();
        for (uint32_t b = 0; b < B; ++b) {
            if (rr[b].state != rj[b].state || rr[b].inc != rj[b].inc) ++total_rng_diff;
        }
        if (std::memcmp(ref.states.raw_ptr, jit.states.raw_ptr, static_cast<size_t>(M) * 2u * plug.env_spec.state_bytes) != 0) {
            ++total_state_diff;
        }
    }

    // ------------------------------------------------------------------------
    // Case 3: MinGruSingleH32 (puffer_breakout.metal, B=130 -> 2*64 + 2 tail, T=8, L=4)
    // ------------------------------------------------------------------------
    {
        GpuMetalPlugin plug;
        if (!plug.load(ctx, "examples/puffer_breakout.metal", true)) {
            return report("jit_megakernel", false, "failed to load examples/puffer_breakout.metal");
        }
        constexpr uint32_t B = 130u, T = 8u, H = 32u, L = 4u;
        const uint32_t obs_dim = plug.env_spec.obs_dim, K = (obs_dim + 3u) & ~3u;
        const uint32_t O       = plug.env_spec.act_spec.actor_out_dim;

        PufferNet net;
        net.init(ctx, obs_dim, H, L, plug.env_spec.act_spec, B, T, B, 202630ULL, true, false, ConvSpec{}, false, 0u, ARCH_MINGRU, false);
        randomize_net_and_rms(net, 202631ULL, true);

        id<MTLComputePipelineState> pso_mega = compile_jit_rollout_megakernel(
            ctx, JitMegaKind::MinGruSingleH32, EnvType::PluginGpu, plug.jit_full_src, K, L, O, T, false, false);
        if (!pso_mega) return report("jit_megakernel", false, "MinGruSingleH32 compile failed");

        struct Side {
            Arena  ar;
            Tensor states, rngs, stats, h_state, h_boot;
            Tensor obs[2], actions[2], lp[2], val[2], rew[2], dones[2], masks[2], boot[2], h0[2];
        } ref, jit;

        for (Side* s : {&ref, &jit}) {
            s->ar.reg_bytes(s->states, static_cast<size_t>(B) * plug.env_spec.state_bytes);
            s->ar.reg_bytes(s->rngs,   static_cast<size_t>(B) * sizeof(Pcg32));
            s->ar.reg_bytes(s->stats,  sizeof(EpisodeStatsBuf));
            s->ar.reg(s->h_state, {L, B, H}, sizeof(half_t));
            s->ar.reg(s->h_boot,  {L, B, H}, sizeof(half_t));
            for (int k = 0; k < 2; ++k) {
                s->ar.reg(s->obs[k],     {T + 1u, B, K}, sizeof(half_t));
                s->ar.reg(s->actions[k], {T, B},         sizeof(int32_t));
                s->ar.reg(s->lp[k],      {T, B});
                s->ar.reg(s->val[k],     {T, B});
                s->ar.reg(s->rew[k],     {T, B});
                s->ar.reg(s->dones[k],   {T + 1u, B});
                s->ar.reg(s->masks[k],   {T + 1u, B, 1u}, sizeof(uint8_t));
                s->ar.reg(s->boot[k],    {B});
                s->ar.reg(s->h0[k],      {L, B, H}, sizeof(half_t));
            }
            s->ar.finalize(ctx.device, "jit_test_mingru", false);
        }

        Pcg32 hrng;
        pcg32_seed(&hrng, 99991ULL, 3ULL);
        auto* hr = ref.h_state.ptr<half_t>();
        auto* hj = jit.h_state.ptr<half_t>();
        for (size_t i = 0; i < static_cast<size_t>(L) * B * H; ++i) {
            hr[i] = static_cast<half_t>((pcg32_uniform(&hrng) * 2.0f - 1.0f) * 0.5f);
            hj[i] = hr[i];
        }

        const EnvKernelParams ep_init{B, obs_dim, K, 77777u, 0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        const EnvKernelParams ep_step{B, obs_dim, K, 0u,     0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        SampleParams sp_rng{};
        sp_rng.B = B; sp_rng.H = H; sp_rng.actor_out_dim = O; sp_rng.step_seed_lo = 77777u;

        for (Side* s : {&ref, &jit}) {
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:s->rngs.buf offset:s->rngs.offset_bytes atIndex:0];
                [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
                dispatch_1d(enc, pso_rng_init, B);

                [enc setBuffer:s->states.buf offset:s->states.offset_bytes atIndex:0];
                [enc setBuffer:s->obs[0].buf offset:s->obs[0].offset_bytes atIndex:1];
                [enc setBytes:&ep_init length:sizeof(ep_init) atIndex:2];
                dispatch_1d(enc, plug.pso_init, B);
            });
            // Leave ~80% of envs with dones[0] = 0 so initial h_state carries across step 0!
            for (uint32_t b = 0; b < B; ++b) s->dones[0].host_ptr[b] = ((b % 5u) == 0u) ? 1.0f : 0.0f;
        }

        const size_t step_obs_bytes = static_cast<size_t>(B) * K * sizeof(half_t);
        const size_t h_layer_stride = static_cast<size_t>(B) * H * sizeof(half_t);
        for (int it = 0; it < 2; ++it) {
            const int cur = it & 1, prv = (it + 1) & 1;
            const bool cprev = (it > 0);
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                if (cprev) {
                    uint32_t oc = B * K;
                    [enc setBuffer:ref.obs[prv].buf offset:ref.obs[prv].offset_bytes + T * step_obs_bytes atIndex:0];
                    [enc setBuffer:ref.obs[cur].buf offset:ref.obs[cur].offset_bytes                      atIndex:1];
                    [enc setBytes:&oc length:sizeof(oc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f16, oc);
                    uint32_t dc = B;
                    [enc setBuffer:ref.dones[prv].buf offset:ref.dones[prv].offset_bytes + T * B * sizeof(float) atIndex:0];
                    [enc setBuffer:ref.dones[cur].buf offset:ref.dones[cur].offset_bytes                         atIndex:1];
                    [enc setBytes:&dc length:sizeof(dc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f32, dc);
                }
                uint32_t hc = L * B * H;
                [enc setBuffer:ref.h_state.buf offset:ref.h_state.offset_bytes atIndex:0];
                [enc setBuffer:ref.h0[cur].buf offset:ref.h0[cur].offset_bytes atIndex:1];
                [enc setBytes:&hc length:sizeof(hc) atIndex:2];
                dispatch_1d(enc, pso_copy_f16, hc);

                for (uint32_t t = 0; t < T; ++t) {
                    const size_t f_off = static_cast<size_t>(t) * B * sizeof(float);
                    net.encode_rollout_mingru_fused_sample(
                        enc,
                        ref.obs[cur].buf,     ref.obs[cur].offset_bytes     + t * step_obs_bytes,
                        ref.dones[cur].buf,   ref.dones[cur].offset_bytes   + f_off,
                        ref.h_state.buf,      ref.h_state.offset_bytes,     h_layer_stride,
                        ref.h_state.buf,      ref.h_state.offset_bytes,
                        ref.rngs.buf,         ref.rngs.offset_bytes,
                        ref.actions[cur].buf, ref.actions[cur].offset_bytes + f_off,
                        ref.lp[cur].buf,      ref.lp[cur].offset_bytes      + f_off,
                        ref.val[cur].buf,     ref.val[cur].offset_bytes     + f_off,
                        ref.masks[cur].buf,   ref.masks[cur].offset_bytes   + t * B,
                        true, false, false);
                    [enc setBuffer:ref.states.buf       offset:ref.states.offset_bytes                               atIndex:0];
                    [enc setBuffer:ref.actions[cur].buf offset:ref.actions[cur].offset_bytes + f_off                 atIndex:1];
                    [enc setBuffer:ref.obs[cur].buf     offset:ref.obs[cur].offset_bytes + (t + 1u) * step_obs_bytes atIndex:2];
                    [enc setBuffer:ref.rew[cur].buf     offset:ref.rew[cur].offset_bytes + f_off                     atIndex:3];
                    [enc setBuffer:ref.dones[cur].buf   offset:ref.dones[cur].offset_bytes + (t + 1u) * B * sizeof(float) atIndex:4];
                    [enc setBuffer:ref.stats.buf        offset:ref.stats.offset_bytes                                atIndex:5];
                    [enc setBytes:&ep_step length:sizeof(ep_step) atIndex:6];
                    dispatch_1d(enc, plug.pso_step, B);
                }
                net.encode_rollout_mingru_fused_boot(
                    enc,
                    ref.obs[cur].buf,   ref.obs[cur].offset_bytes   + T * step_obs_bytes,
                    ref.dones[cur].buf, ref.dones[cur].offset_bytes + T * B * sizeof(float),
                    ref.h_state.buf,    ref.h_state.offset_bytes,   h_layer_stride,
                    ref.h_boot.buf,     ref.h_boot.offset_bytes,
                    ref.boot[cur].buf,  ref.boot[cur].offset_bytes, true);
            });

            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                encode_jit_megakernel_rollout(
                    enc, pso_mega, JitMegaKind::MinGruSingleH32,
                    net, nullptr,
                    jit.states,
                    jit.obs[cur], jit.obs[prv], T * step_obs_bytes,
                    jit.actions[cur], jit.lp[cur], jit.val[cur], jit.rew[cur],
                    jit.dones[cur], jit.dones[prv], T * B * sizeof(float),
                    jit.masks[cur], jit.masks[prv], T * B,
                    jit.boot[cur], jit.rngs, jit.stats,
                    jit.h_state, jit.h0[cur], h_layer_stride,
                    ep_step, B, T, cprev, true, false, false);
            });

            const auto* ar = ref.actions[cur].ptr<int32_t>();
            const auto* aj = jit.actions[cur].ptr<int32_t>();
            for (uint32_t i = 0; i < T * B; ++i) {
                if (ar[i] != aj[i]) ++total_act_diff;
                max_lp_err  = std::max(max_lp_err,  static_cast<double>(std::fabs(ref.lp[cur].host_ptr[i]  - jit.lp[cur].host_ptr[i])));
                max_val_err = std::max(max_val_err, static_cast<double>(std::fabs(ref.val[cur].host_ptr[i] - jit.val[cur].host_ptr[i])));
            }
            for (uint32_t b = 0; b < B; ++b) {
                max_boot_err = std::max(max_boot_err, static_cast<double>(std::fabs(ref.boot[cur].host_ptr[b] - jit.boot[cur].host_ptr[b])));
            }
            const auto* h0_r = ref.h0[cur].ptr<half_t>();
            const auto* h0_j = jit.h0[cur].ptr<half_t>();
            for (size_t i = 0; i < static_cast<size_t>(L) * B * H; ++i) {
                max_h_err = std::max(max_h_err, std::fabs(static_cast<double>(h0_r[i]) - static_cast<double>(h0_j[i])));
            }
        }
        for (size_t i = 0; i < static_cast<size_t>(L) * B * H; ++i) {
            max_h_err = std::max(max_h_err, std::fabs(static_cast<double>(hr[i]) - static_cast<double>(hj[i])));
        }
        const auto* rr = ref.rngs.ptr<Pcg32>();
        const auto* rj = jit.rngs.ptr<Pcg32>();
        for (uint32_t b = 0; b < B; ++b) {
            if (rr[b].state != rj[b].state || rr[b].inc != rj[b].inc) ++total_rng_diff;
        }
        if (std::memcmp(ref.states.raw_ptr, jit.states.raw_ptr, static_cast<size_t>(B) * plug.env_spec.state_bytes) != 0) {
            ++total_state_diff;
        }
    }

    // ------------------------------------------------------------------------
    // Case 4: MlpSingleH64 Looped R=2, K=120 (puffer_breakout.metal, B=130, T=8, L=1, R=2)
    // ------------------------------------------------------------------------
    {
        GpuMetalPlugin plug;
        if (!plug.load(ctx, "examples/puffer_breakout.metal", true)) {
            return report("jit_megakernel", false, "failed to load examples/puffer_breakout.metal for Case 4");
        }
        constexpr uint32_t B = 130u, T = 8u, H = 64u, L = 1u, R_loop = 2u;
        const uint32_t obs_dim = plug.env_spec.obs_dim, K = (obs_dim + 3u) & ~3u;
        const uint32_t O       = plug.env_spec.act_spec.actor_out_dim;

        PufferNet net;
        net.init(ctx, obs_dim, H, L, plug.env_spec.act_spec, B, T, B, 202640ULL, true, false, ConvSpec{}, true, 0u,
                 ARCH_MLP, false, EntitySpec{}, R_loop, false);
        randomize_net_and_rms(net, 202641ULL, true);

        id<MTLComputePipelineState> pso_mega = compile_jit_rollout_megakernel(
            ctx, JitMegaKind::MlpSingleH64, EnvType::PluginGpu, plug.jit_full_src, K, L, O, T, false, true, false, false, R_loop);
        if (!pso_mega) return report("jit_megakernel", false, "MlpSingleH64 K=120 R=2 compile failed");

        struct Side {
            Arena  ar;
            Tensor states, rngs, stats, h_dummy;
            Tensor obs[2], actions[2], lp[2], val[2], rew[2], dones[2], masks[2], boot[2];
        } ref, jit;

        for (Side* s : {&ref, &jit}) {
            s->ar.reg_bytes(s->states, static_cast<size_t>(B) * plug.env_spec.state_bytes);
            s->ar.reg_bytes(s->rngs,   static_cast<size_t>(B) * sizeof(Pcg32));
            s->ar.reg_bytes(s->stats,  sizeof(EpisodeStatsBuf));
            s->ar.reg(s->h_dummy, {1u, B, H}, sizeof(half_t));
            for (int k = 0; k < 2; ++k) {
                s->ar.reg(s->obs[k],     {T + 1u, B, K}, sizeof(half_t));
                s->ar.reg(s->actions[k], {T, B},         sizeof(int32_t));
                s->ar.reg(s->lp[k],      {T, B});
                s->ar.reg(s->val[k],     {T, B});
                s->ar.reg(s->rew[k],     {T, B});
                s->ar.reg(s->dones[k],   {T + 1u, B});
                s->ar.reg(s->masks[k],   {T + 1u, B, 1u}, sizeof(uint8_t));
                s->ar.reg(s->boot[k],    {B});
            }
            s->ar.finalize(ctx.device, "jit_test_mlp_k120_r2", false);
        }

        const EnvKernelParams ep_init{B, obs_dim, K, 54321u, 0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        const EnvKernelParams ep_step{B, obs_dim, K, 0u,     0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        SampleParams sp_rng{};
        sp_rng.B = B; sp_rng.H = H; sp_rng.actor_out_dim = O; sp_rng.step_seed_lo = 54321u;
        const float one_f = 1.0f;

        for (Side* s : {&ref, &jit}) {
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:s->rngs.buf offset:s->rngs.offset_bytes atIndex:0];
                [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
                dispatch_1d(enc, pso_rng_init, B);

                [enc setBuffer:s->states.buf offset:s->states.offset_bytes atIndex:0];
                [enc setBuffer:s->obs[0].buf offset:s->obs[0].offset_bytes atIndex:1];
                [enc setBytes:&ep_init length:sizeof(ep_init) atIndex:2];
                dispatch_1d(enc, plug.pso_init, B);

                uint32_t cnt = B;
                [enc setBuffer:s->dones[0].buf offset:s->dones[0].offset_bytes atIndex:0];
                [enc setBytes:&cnt   length:sizeof(cnt)   atIndex:1];
                [enc setBytes:&one_f length:sizeof(one_f) atIndex:2];
                dispatch_1d(enc, pso_fill_f32, B);
            });
        }

        const size_t step_obs_bytes = static_cast<size_t>(B) * K * sizeof(half_t);
        for (int it = 0; it < 2; ++it) {
            const int cur = it & 1, prv = (it + 1) & 1;
            const bool cprev = (it > 0);
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                if (cprev) {
                    uint32_t oc = B * K;
                    [enc setBuffer:ref.obs[prv].buf offset:ref.obs[prv].offset_bytes + T * step_obs_bytes atIndex:0];
                    [enc setBuffer:ref.obs[cur].buf offset:ref.obs[cur].offset_bytes                      atIndex:1];
                    [enc setBytes:&oc length:sizeof(oc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f16, oc);
                    uint32_t dc = B;
                    [enc setBuffer:ref.dones[prv].buf offset:ref.dones[prv].offset_bytes + T * B * sizeof(float) atIndex:0];
                    [enc setBuffer:ref.dones[cur].buf offset:ref.dones[cur].offset_bytes                         atIndex:1];
                    [enc setBytes:&dc length:sizeof(dc) atIndex:2];
                    dispatch_1d(enc, pso_copy_f32, dc);
                }
                for (uint32_t t = 0; t < T; ++t) {
                    const size_t f_off = static_cast<size_t>(t) * B * sizeof(float);
                    net.encode_rollout_mlp_fused_sample(
                        enc,
                        ref.obs[cur].buf,     ref.obs[cur].offset_bytes     + t * step_obs_bytes,
                        ref.rngs.buf,         ref.rngs.offset_bytes,
                        ref.actions[cur].buf, ref.actions[cur].offset_bytes + f_off,
                        ref.lp[cur].buf,      ref.lp[cur].offset_bytes      + f_off,
                        ref.val[cur].buf,     ref.val[cur].offset_bytes     + f_off,
                        ref.masks[cur].buf,   ref.masks[cur].offset_bytes   + t * B,
                        true, false, false);
                    [enc setBuffer:ref.states.buf       offset:ref.states.offset_bytes                             atIndex:0];
                    [enc setBuffer:ref.actions[cur].buf offset:ref.actions[cur].offset_bytes + f_off               atIndex:1];
                    [enc setBuffer:ref.obs[cur].buf     offset:ref.obs[cur].offset_bytes + (t + 1u) * step_obs_bytes atIndex:2];
                    [enc setBuffer:ref.rew[cur].buf     offset:ref.rew[cur].offset_bytes + f_off                   atIndex:3];
                    [enc setBuffer:ref.dones[cur].buf   offset:ref.dones[cur].offset_bytes + (t + 1u) * B * sizeof(float) atIndex:4];
                    [enc setBuffer:ref.stats.buf        offset:ref.stats.offset_bytes                              atIndex:5];
                    [enc setBytes:&ep_step length:sizeof(ep_step) atIndex:6];
                    dispatch_1d(enc, plug.pso_step, B);
                }
                net.encode_rollout_mlp_fused_boot(
                    enc, ref.obs[cur].buf, ref.obs[cur].offset_bytes + T * step_obs_bytes,
                    ref.boot[cur].buf, ref.boot[cur].offset_bytes, true);
            });

            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                encode_jit_megakernel_rollout(
                    enc, pso_mega, JitMegaKind::MlpSingleH64,
                    net, nullptr,
                    jit.states,
                    jit.obs[cur], jit.obs[prv], T * step_obs_bytes,
                    jit.actions[cur], jit.lp[cur], jit.val[cur], jit.rew[cur],
                    jit.dones[cur], jit.dones[prv], T * B * sizeof(float),
                    jit.masks[cur], jit.masks[prv], T * B,
                    jit.boot[cur], jit.rngs, jit.stats,
                    jit.h_dummy, jit.h_dummy, static_cast<size_t>(B) * H * sizeof(half_t),
                    ep_step, B, T, cprev, true, false, false);
            });

            const auto* ar = ref.actions[cur].ptr<int32_t>();
            const auto* aj = jit.actions[cur].ptr<int32_t>();
            for (uint32_t i = 0; i < T * B; ++i) {
                if (ar[i] != aj[i]) ++total_act_diff;
                max_lp_err  = std::max(max_lp_err,  static_cast<double>(std::fabs(ref.lp[cur].host_ptr[i]  - jit.lp[cur].host_ptr[i])));
                max_val_err = std::max(max_val_err, static_cast<double>(std::fabs(ref.val[cur].host_ptr[i] - jit.val[cur].host_ptr[i])));
            }
            for (uint32_t b = 0; b < B; ++b) {
                max_boot_err = std::max(max_boot_err, static_cast<double>(std::fabs(ref.boot[cur].host_ptr[b] - jit.boot[cur].host_ptr[b])));
            }
            const auto* ob_r = ref.obs[cur].ptr<half_t>();
            const auto* ob_j = jit.obs[cur].ptr<half_t>();
            for (size_t i = 0; i < static_cast<size_t>(T + 1u) * B * K; ++i) {
                max_obs_err = std::max(max_obs_err, std::fabs(static_cast<double>(ob_r[i]) - static_cast<double>(ob_j[i])));
            }
        }
        const auto* rr = ref.rngs.ptr<Pcg32>();
        const auto* rj = jit.rngs.ptr<Pcg32>();
        for (uint32_t b = 0; b < B; ++b) {
            if (rr[b].state != rj[b].state || rr[b].inc != rj[b].inc) ++total_rng_diff;
        }
        if (std::memcmp(ref.states.raw_ptr, jit.states.raw_ptr, static_cast<size_t>(B) * plug.env_spec.state_bytes) != 0) {
            ++total_state_diff;
        }
    }

    char detail[240];
    std::snprintf(detail, sizeof(detail),
                  "4 JIT megakernels x 2 rollouts: act=%zu rng=%zu st=%zu mask=%zu | err val=%.2e lp=%.2e boot=%.2e h=%.2e obs=%.2e",
                  total_act_diff, total_rng_diff, total_state_diff, total_mask_diff,
                  max_val_err, max_lp_err, max_boot_err, max_h_err, max_obs_err);
    const bool ok = (total_act_diff == 0 && total_rng_diff == 0 && total_state_diff == 0 && total_mask_diff == 0 &&
                     max_val_err < 1e-3 && max_lp_err < 1e-3 && max_boot_err < 1e-3 && max_h_err < 2e-3 && max_obs_err < 1e-3);
    return report("jit_megakernel", ok, detail);
}

bool test_hl_gauss_critic(const MetalCtx& ctx) {
    // ------------------------------------------------------------------------
    // Check 1: Chebyshev mp_erf_f32 (< 2e-7 vs std::erf) + symlog Gaussian q_k
    // ------------------------------------------------------------------------
    double max_erf_err = 0.0, max_q_sum_err = 0.0, max_q_mean_err = 0.0;
    for (int i = -1000; i <= 1000; ++i) {
        const float  x   = static_cast<float>(i) * 0.005f;
        const double err = std::fabs(static_cast<double>(mp_erf_f32(x)) - std::erf(static_cast<double>(x)));
        max_erf_err = std::max(max_erf_err, err);
    }

    auto hl_q_bins = [](float raw_target, double q_out[HL_GAUSS_BINS]) {
        const float y_tgt  = std::clamp(raw_target, HL_V_MIN, HL_V_MAX);
        const float cdf_lo = 0.5f * mp_erf_f32((HL_V_MIN - y_tgt) * HL_INV_SQRT2_SIGMA);
        const float cdf_hi = 0.5f * mp_erf_f32((HL_V_MAX - y_tgt) * HL_INV_SQRT2_SIGMA);
        const double inv_Z = 1.0 / std::max(static_cast<double>(cdf_hi - cdf_lo), 1e-12);
        float c_prev = cdf_lo;
        for (uint32_t k = 0; k < HL_GAUSS_BINS; ++k) {
            const float edge_hi = HL_V_MIN + static_cast<float>(k + 1u) * HL_DELTA;
            const float c_cur   = (k + 1u == HL_GAUSS_BINS) ? cdf_hi
                                                            : (0.5f * mp_erf_f32((edge_hi - y_tgt) * HL_INV_SQRT2_SIGMA));
            q_out[k] = std::max(0.0, static_cast<double>(c_cur - c_prev)) * inv_Z;
            c_prev   = c_cur;
        }
    };

    for (const float target : {-250.0f, -11.5f, 0.0f, 6.37f, 12.25f, 600.0f}) {
        double q[HL_GAUSS_BINS];
        hl_q_bins(target, q);
        double q_sum = 0.0, q_mean = 0.0;
        for (uint32_t k = 0; k < HL_GAUSS_BINS; ++k) {
            q_sum  += q[k];
            q_mean += q[k] * (static_cast<double>(HL_V_MIN) + (static_cast<double>(k) + 0.5) * static_cast<double>(HL_DELTA));
        }
        max_q_sum_err = std::max(max_q_sum_err, std::fabs(q_sum - 1.0));
        if (std::fabs(target) <= 12.5f) {
            max_q_mean_err = std::max(max_q_mean_err, std::fabs(q_mean - static_cast<double>(target)));
        }
    }

    // Mode gating check + Muon mask == 2 check on W_critic[32, 32]
    EngineConfig bad_cfg{};
    bad_cfg.hl_gauss = true;
    bad_cfg.backend  = BackendType::CPU;
    std::string why;
    const bool mode_refused = !v2_speed_flags_supported(bad_cfg, &why) &&
                              why.find("--hl-gauss") != std::string::npos &&
                              hl_gauss_shape_note().find("32") != std::string::npos;

    // ------------------------------------------------------------------------
    // Check 2: Forward Expectation Parity (Uniform=0, Peaked Bin, Rollout vs JIT Megakernel vs Fast Train Forward)
    // ------------------------------------------------------------------------
    double zero_val_err = 0.0, peak_rel_err = 0.0, jit_val_err = 0.0, train_fwd_val_err = 0.0;
    size_t jit_act_diff = 0;
    bool   shape_and_muon_ok = true;
    {
        GpuMetalPlugin plug;
        if (!plug.load(ctx, "examples/puffer_breakout.metal", true)) {
            return report("hl_gauss_critic", false, "failed to load examples/puffer_breakout.metal");
        }
        constexpr uint32_t B = 64u, T = 8u, H = 32u, L = 4u;
        const uint32_t obs_dim = plug.env_spec.obs_dim, K = (obs_dim + 3u) & ~3u;
        const uint32_t O       = plug.env_spec.act_spec.actor_out_dim;

        PufferNet net;
        net.init(ctx, obs_dim, H, L, plug.env_spec.act_spec, B, T, B, 202650ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false, EntitySpec{}, 1u, true);
        shape_and_muon_ok = (net.hl_gauss && net.critic_bins() == HL_GAUSS_BINS &&
                             net.W_critic.numel == static_cast<size_t>(HL_GAUSS_BINS) * H &&
                             net.b_critic.numel == HL_GAUSS_BINS);

        MuonOpt mopt;
        shape_and_muon_ok = shape_and_muon_ok && mopt.init(ctx, net, MuonScope::All);
        if (shape_and_muon_ok) {
            const uint8_t* mask = mopt.mask_t.u8_ptr();
            const size_t crt_off  = net.W_critic.offset_bytes / sizeof(float);
            const size_t bcrt_off = net.b_critic.offset_bytes / sizeof(float);
            const size_t enc_off  = net.W_enc.offset_bytes / sizeof(float);
            for (size_t i = 0; i < static_cast<size_t>(HL_GAUSS_BINS) * H; ++i) {
                if (mask[crt_off + i] != 2u) shape_and_muon_ok = false;
            }
            for (size_t k = 0; k < HL_GAUSS_BINS; ++k) {
                if (mask[bcrt_off + k] != 0u) shape_and_muon_ok = false;
            }
            if (mask[enc_off] != 1u) shape_and_muon_ok = false;
        }

        Arena  ar;
        Tensor obs_t, dones_t, h_in, h_out, rngs, act_t, lp_t, val_t, masks_t;
        ar.reg(obs_t,   {B, K}, sizeof(half_t));
        ar.reg(dones_t, {B});
        ar.reg(h_in,    {L, B, H}, sizeof(half_t));
        ar.reg(h_out,   {L, B, H}, sizeof(half_t));
        ar.reg_bytes(rngs, static_cast<size_t>(B) * sizeof(Pcg32));
        ar.reg(act_t,   {B}, sizeof(int32_t));
        ar.reg(lp_t,    {B});
        ar.reg(val_t,   {B});
        ar.reg(masks_t, {B, 1u}, sizeof(uint8_t));
        ar.finalize(ctx.device, "hl_fwd_basic", false);

        Pcg32 rng;
        pcg32_seed(&rng, 202651ULL, 9ULL);
        auto* ob_p = obs_t.ptr<half_t>();
        auto* hi_p = h_in.ptr<half_t>();
        for (size_t i = 0; i < static_cast<size_t>(B) * K; ++i) ob_p[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
        for (size_t i = 0; i < static_cast<size_t>(L) * B * H; ++i) hi_p[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 0.4f);
        for (uint32_t b = 0; b < B; ++b) dones_t.host_ptr[b] = 0.0f;

        SampleParams sp_rng{};
        sp_rng.B = B; sp_rng.H = H; sp_rng.actor_out_dim = O; sp_rng.step_seed_lo = 31415u;
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:rngs.buf offset:rngs.offset_bytes atIndex:0];
            [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
            dispatch_1d(enc, ctx.pso("policy_rng_init"), B);
        });

        const size_t h_stride = static_cast<size_t>(B) * H * sizeof(half_t);

        // 2a. Zero critic weights & zero biases => symmetric uniform softmax => E[V] == 0.0
        std::memset(net.W_critic.host_ptr, 0, net.W_critic.byte_size());
        std::memset(net.b_critic.host_ptr, 0, net.b_critic.byte_size());
        net.sync_weights_to_fp16(ctx);
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            net.encode_rollout_mingru_fused_sample(
                enc, obs_t.buf, obs_t.offset_bytes, dones_t.buf, dones_t.offset_bytes,
                h_in.buf, h_in.offset_bytes, h_stride, h_out.buf, h_out.offset_bytes,
                rngs.buf, rngs.offset_bytes, act_t.buf, act_t.offset_bytes,
                lp_t.buf, lp_t.offset_bytes, val_t.buf, val_t.offset_bytes,
                masks_t.buf, masks_t.offset_bytes, true, false, false);
        });
        for (uint32_t b = 0; b < B; ++b) zero_val_err = std::max(zero_val_err, static_cast<double>(std::fabs(val_t.host_ptr[b])));

        // 2b. Peaked bin k = 22 => E[V] == HL_V_MIN + 22.5 * HL_DELTA
        constexpr uint32_t kPeak = 22u;
        const double expected_peak = static_cast<double>(HL_V_MIN) + (static_cast<double>(kPeak) + 0.5) * static_cast<double>(HL_DELTA);
        for (uint32_t k = 0; k < HL_GAUSS_BINS; ++k) net.b_critic.host_ptr[k] = (k == kPeak) ? 28.0f : -28.0f;
        net.sync_weights_to_fp16(ctx);
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            net.encode_rollout_mingru_fused_boot(
                enc, obs_t.buf, obs_t.offset_bytes, dones_t.buf, dones_t.offset_bytes,
                h_in.buf, h_in.offset_bytes, h_stride, h_out.buf, h_out.offset_bytes,
                val_t.buf, val_t.offset_bytes, true);
        });
        for (uint32_t b = 0; b < B; ++b) {
            peak_rel_err = std::max(peak_rel_err, std::fabs(static_cast<double>(val_t.host_ptr[b]) - expected_peak) / expected_peak);
        }

        // 2c. Random non-zero W_critic + b_critic: Fused Rollout vs JIT Megakernel (hl_gauss=true) vs Fast Train Forward
        for (size_t i = 0; i < net.W_critic.numel; ++i) net.W_critic.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.45f;
        for (size_t i = 0; i < net.b_critic.numel; ++i) net.b_critic.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.8f;
        for (size_t i = 0; i < net.b_actor.numel; ++i)  net.b_actor.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        net.sync_weights_to_fp16(ctx);

        id<MTLComputePipelineState> pso_mega = compile_jit_rollout_megakernel(
            ctx, JitMegaKind::MinGruSingleH32, EnvType::PluginGpu, plug.jit_full_src, K, L, O, T, false, false, true);
        if (!pso_mega) return report("hl_gauss_critic", false, "MinGruSingleH32 hl_gauss JIT compile failed");

        struct Side {
            Arena  a;
            Tensor states, rngs, stats, h_state, h_boot, obs, actions, lp, val, rew, dones, masks, boot, h0;
        } ref, jit;
        for (Side* s : {&ref, &jit}) {
            s->a.reg_bytes(s->states, static_cast<size_t>(B) * plug.env_spec.state_bytes);
            s->a.reg_bytes(s->rngs,   static_cast<size_t>(B) * sizeof(Pcg32));
            s->a.reg_bytes(s->stats,  sizeof(EpisodeStatsBuf));
            s->a.reg(s->h_state, {L, B, H},      sizeof(half_t));
            s->a.reg(s->h_boot,  {L, B, H},      sizeof(half_t));
            s->a.reg(s->obs,     {T + 1u, B, K}, sizeof(half_t));
            s->a.reg(s->actions, {T, B},         sizeof(int32_t));
            s->a.reg(s->lp,      {T, B});
            s->a.reg(s->val,     {T, B});
            s->a.reg(s->rew,     {T, B});
            s->a.reg(s->dones,   {T + 1u, B});
            s->a.reg(s->masks,   {T + 1u, B, 1u}, sizeof(uint8_t));
            s->a.reg(s->boot,    {B});
            s->a.reg(s->h0,      {L, B, H}, sizeof(half_t));
            s->a.finalize(ctx.device, "hl_jit_parity", false);
        }
        std::memcpy(ref.h_state.raw_ptr, hi_p, static_cast<size_t>(L) * B * H * sizeof(half_t));
        std::memcpy(jit.h_state.raw_ptr, hi_p, static_cast<size_t>(L) * B * H * sizeof(half_t));

        const EnvKernelParams ep_init{B, obs_dim, K, 88888u, 0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        const EnvKernelParams ep_step{B, obs_dim, K, 0u,     0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        for (Side* s : {&ref, &jit}) {
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:s->rngs.buf offset:s->rngs.offset_bytes atIndex:0];
                [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
                dispatch_1d(enc, ctx.pso("policy_rng_init"), B);
                [enc setBuffer:s->states.buf offset:s->states.offset_bytes atIndex:0];
                [enc setBuffer:s->obs.buf    offset:s->obs.offset_bytes    atIndex:1];
                [enc setBytes:&ep_init length:sizeof(ep_init) atIndex:2];
                dispatch_1d(enc, plug.pso_init, B);
            });
            for (uint32_t b = 0; b < B; ++b) s->dones.host_ptr[b] = ((b % 4u) == 0u) ? 1.0f : 0.0f;
        }

        const size_t step_obs_bytes = static_cast<size_t>(B) * K * sizeof(half_t);
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            uint32_t hc = L * B * H;
            [enc setBuffer:ref.h_state.buf offset:ref.h_state.offset_bytes atIndex:0];
            [enc setBuffer:ref.h0.buf      offset:ref.h0.offset_bytes      atIndex:1];
            [enc setBytes:&hc length:sizeof(hc) atIndex:2];
            dispatch_1d(enc, ctx.pso("copy_f16"), hc);
            for (uint32_t t = 0; t < T; ++t) {
                const size_t f_off = static_cast<size_t>(t) * B * sizeof(float);
                net.encode_rollout_mingru_fused_sample(
                    enc,
                    ref.obs.buf,     ref.obs.offset_bytes     + t * step_obs_bytes,
                    ref.dones.buf,   ref.dones.offset_bytes   + f_off,
                    ref.h_state.buf, ref.h_state.offset_bytes, h_stride,
                    ref.h_state.buf, ref.h_state.offset_bytes,
                    ref.rngs.buf,    ref.rngs.offset_bytes,
                    ref.actions.buf, ref.actions.offset_bytes + f_off,
                    ref.lp.buf,      ref.lp.offset_bytes      + f_off,
                    ref.val.buf,     ref.val.offset_bytes     + f_off,
                    ref.masks.buf,   ref.masks.offset_bytes   + t * B,
                    true, false, false);
                [enc setBuffer:ref.states.buf  offset:ref.states.offset_bytes                               atIndex:0];
                [enc setBuffer:ref.actions.buf offset:ref.actions.offset_bytes + f_off                      atIndex:1];
                [enc setBuffer:ref.obs.buf     offset:ref.obs.offset_bytes     + (t + 1u) * step_obs_bytes  atIndex:2];
                [enc setBuffer:ref.rew.buf     offset:ref.rew.offset_bytes     + f_off                      atIndex:3];
                [enc setBuffer:ref.dones.buf   offset:ref.dones.offset_bytes   + (t + 1u) * B * sizeof(float) atIndex:4];
                [enc setBuffer:ref.stats.buf   offset:ref.stats.offset_bytes                                atIndex:5];
                [enc setBytes:&ep_step length:sizeof(ep_step) atIndex:6];
                dispatch_1d(enc, plug.pso_step, B);
            }
            net.encode_rollout_mingru_fused_boot(
                enc,
                ref.obs.buf,   ref.obs.offset_bytes   + T * step_obs_bytes,
                ref.dones.buf, ref.dones.offset_bytes + T * B * sizeof(float),
                ref.h_state.buf, ref.h_state.offset_bytes, h_stride,
                ref.h_boot.buf,  ref.h_boot.offset_bytes,
                ref.boot.buf,    ref.boot.offset_bytes, true);
        });

        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            encode_jit_megakernel_rollout(
                enc, pso_mega, JitMegaKind::MinGruSingleH32, net, nullptr,
                jit.states, jit.obs, jit.obs, T * step_obs_bytes,
                jit.actions, jit.lp, jit.val, jit.rew,
                jit.dones, jit.dones, T * B * sizeof(float),
                jit.masks, jit.masks, T * B,
                jit.boot, jit.rngs, jit.stats,
                jit.h_state, jit.h0, h_stride,
                ep_step, B, T, false, true, false, false);
        });

        const auto* ar_p = ref.actions.ptr<int32_t>();
        const auto* aj_p = jit.actions.ptr<int32_t>();
        for (uint32_t i = 0; i < T * B; ++i) {
            if (ar_p[i] != aj_p[i]) ++jit_act_diff;
            jit_val_err = std::max(jit_val_err, static_cast<double>(std::fabs(ref.val.host_ptr[i] - jit.val.host_ptr[i])));
        }
        for (uint32_t b = 0; b < B; ++b) {
            jit_val_err = std::max(jit_val_err, static_cast<double>(std::fabs(ref.boot.host_ptr[b] - jit.boot.host_ptr[b])));
        }

        // Fast Train Forward inline HL-Gauss critic parity vs Rollout values
        std::memcpy(net.t_obs.raw_ptr,    ref.obs.raw_ptr,   static_cast<size_t>(T) * B * K * sizeof(half_t));
        std::memcpy(net.t_h0_all.raw_ptr, ref.h0.raw_ptr,    static_cast<size_t>(L) * B * H * sizeof(half_t));
        Arena mb_ar;
        Tensor mb_dones;
        mb_ar.reg(mb_dones, {T, B});
        mb_ar.finalize(ctx.device, "hl_mb_dones", false);
        std::memcpy(mb_dones.host_ptr, ref.dones.host_ptr, static_cast<size_t>(T) * B * sizeof(float));

        net.fused_scan = true;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_train_forward_in_enc(enc, cmd, mb_dones, true);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        for (uint32_t i = 0; i < T * B; ++i) {
            const double denom = std::max(1.0, std::fabs(static_cast<double>(ref.val.host_ptr[i])));
            train_fwd_val_err = std::max(train_fwd_val_err,
                                         std::fabs(static_cast<double>(net.t_values.host_ptr[i]) - ref.val.host_ptr[i]) / denom);
        }
    }

    // ------------------------------------------------------------------------
    // Check 3: Analytic GPU Gradients vs FP64 Central Finite-Difference (FD64)
    // ------------------------------------------------------------------------
    double max_fd_met_err = 0.0, max_fd_grad_rel = 0.0;
    {
        constexpr uint32_t T = 8u, MB = 8u, N = T * MB, H = 32u, L = 1u, O = 3u;
        PufferNet net;
        net.init(ctx, 16u, H, L, ActionSpec::discrete(O), 0u, T, MB, 202660ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false, EntitySpec{}, 1u, true);
        net.fused_scan  = false;  // contiguous untiled t_layer_in[L] and t_d_cur [N, 32]
        net.fused_heads = true;

        Arena  ar;
        Tensor act_t, lp_t, val_t, adv_t, ret_t, mask_t, met_t;
        ar.reg(act_t,  {N}, sizeof(int32_t));
        ar.reg(lp_t,   {N});
        ar.reg(val_t,  {N});
        ar.reg(adv_t,  {N});
        ar.reg(ret_t,  {N});
        ar.reg(mask_t, {N, O}, sizeof(uint8_t));
        ar.reg(met_t,  {static_cast<uint32_t>(sizeof(PpoMetricsBuf) / sizeof(float))});
        ar.finalize(ctx.device, "hl_fd64", false);

        Pcg32 rng;
        pcg32_seed(&rng, 202661ULL, 13ULL);
        auto* x_f16 = net.t_layer_in[L].ptr<half_t>();
        for (size_t i = 0; i < static_cast<size_t>(N) * H; ++i) {
            x_f16[i] = static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 1.1f);
        }
        for (size_t i = 0; i < net.W_actor.numel; ++i)  net.W_actor.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f;
        for (size_t i = 0; i < net.b_actor.numel; ++i)  net.b_actor.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.4f;
        for (size_t i = 0; i < net.W_critic.numel; ++i) net.W_critic.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.45f;
        for (size_t i = 0; i < net.b_critic.numel; ++i) net.b_critic.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.7f;
        net.sync_weights_to_fp16(ctx);

        auto* act_p = act_t.ptr<int32_t>();
        for (uint32_t n = 0; n < N; ++n) {
            act_p[n]         = static_cast<int32_t>(n % O);
            lp_t.host_ptr[n] = -1.1f - 0.35f * pcg32_uniform(&rng);
            val_t.host_ptr[n] = 0.0f;
            adv_t.host_ptr[n] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 2.0f;
            // Span negative, near-zero, and large Atari returns up to +500!
            ret_t.host_ptr[n] = (pcg32_uniform(&rng) * 2.0f - 0.35f) * 400.0f;
        }
        std::memset(mask_t.raw_ptr, 1, static_cast<size_t>(N) * O);
        met_t.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_t.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

        PpoLossParams pp{};
        pp.N               = N;
        pp.actor_out_dim   = O;
        pp.actor_out_pad   = net.actor_out_pad;
        pp.normalize_adv   = 0u;
        pp.action_type     = ACT_DISCRETE;
        pp.action_branches = 1u;
        pp.use_action_mask = 0u;
        pp.use_symlog      = 0u;
        pp.hl_gauss        = 1u;
        pp.clip_coef       = 0.2f;
        pp.vf_clip_coef    = 0.0f;
        pp.vf_coef         = 0.5f;
        pp.ent_coef        = 0.02f;
        pp.grad_scale      = 1.0f;
        pp.branch_sizes[0] = O;

        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            net.encode_fused_heads_ppo_loss_bwd(enc, act_t, lp_t, val_t, adv_t, ret_t, mask_t,
                                                met_t.buf, met_t.offset_bytes, pp, false);
        });

        // Snapshot exact FP16-quantized inputs read by the GPU kernel into FP64 vectors
        const auto* w16_base = static_cast<const half_t*>([net.weights_f16_arena.buf contents]);
        const auto* wa16     = w16_base + (net.W_actor.offset_bytes  >> 2u);
        const auto* wc16     = w16_base + (net.W_critic.offset_bytes >> 2u);

        std::vector<double> X64(static_cast<size_t>(N) * H);
        std::vector<double> Wa64(static_cast<size_t>(O) * H), ba64(O);
        std::vector<double> Wc64(static_cast<size_t>(HL_GAUSS_BINS) * H), bc64(HL_GAUSS_BINS);
        for (size_t i = 0; i < X64.size();  ++i) X64[i]  = static_cast<double>(x_f16[i]);
        for (size_t i = 0; i < Wa64.size(); ++i) Wa64[i] = static_cast<double>(wa16[i]);
        for (size_t i = 0; i < ba64.size(); ++i) ba64[i] = static_cast<double>(net.b_actor.host_ptr[i]);
        for (size_t i = 0; i < Wc64.size(); ++i) Wc64[i] = static_cast<double>(wc16[i]);
        for (size_t i = 0; i < bc64.size(); ++i) bc64[i] = static_cast<double>(net.b_critic.host_ptr[i]);

        double q_all[N][HL_GAUSS_BINS];
        for (uint32_t n = 0; n < N; ++n) hl_q_bins(ret_t.host_ptr[n], q_all[n]);

        struct LossTerms { double total, pg, vf, ent, kl, cf; };
        auto eval_loss64 = [&]() -> LossTerms {
            double s_pg = 0.0, s_vf = 0.0, s_ent = 0.0, s_kl = 0.0, s_cf = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                const double* xn = X64.data() + static_cast<size_t>(n) * H;
                double lg[O], max_l = -1e300;
                for (uint32_t a = 0; a < O; ++a) {
                    double s = ba64[a];
                    for (uint32_t c = 0; c < H; ++c) s += xn[c] * Wa64[static_cast<size_t>(a) * H + c];
                    lg[a] = s;
                    max_l = std::max(max_l, s);
                }
                double sum_ea = 0.0;
                for (uint32_t a = 0; a < O; ++a) sum_ea += std::exp(lg[a] - max_l);
                const double lse_a = max_l + std::log(sum_ea);
                double ent_n = 0.0;
                for (uint32_t a = 0; a < O; ++a) {
                    const double lp = lg[a] - lse_a;
                    ent_n -= std::exp(lp) * lp;
                }
                const double new_lp = lg[static_cast<uint32_t>(act_p[n])] - lse_a;
                const double lr     = new_lp - static_cast<double>(lp_t.host_ptr[n]);
                const double ratio  = std::exp(std::clamp(lr, -20.0, 20.0));
                const double adv    = static_cast<double>(adv_t.host_ptr[n]);
                const double clip_c = static_cast<double>(pp.clip_coef);
                const bool   is_cl  = std::fabs(ratio - 1.0) > clip_c;
                const double pg1    = -adv * ratio;
                const double pg2    = -adv * std::clamp(ratio, 1.0 - clip_c, 1.0 + clip_c);
                const double pg_n   = (is_cl && pg2 > pg1) ? pg2 : pg1;

                double z[HL_GAUSS_BINS], max_z = -1e300;
                for (uint32_t k = 0; k < HL_GAUSS_BINS; ++k) {
                    double s = bc64[k];
                    for (uint32_t c = 0; c < H; ++c) s += xn[c] * Wc64[static_cast<size_t>(k) * H + c];
                    z[k]  = s;
                    max_z = std::max(max_z, s);
                }
                double sum_ez = 0.0;
                for (uint32_t k = 0; k < HL_GAUSS_BINS; ++k) sum_ez += std::exp(z[k] - max_z);
                const double lse_z = max_z + std::log(sum_ez);
                double vf_n = 0.0;
                for (uint32_t k = 0; k < HL_GAUSS_BINS; ++k) vf_n -= q_all[n][k] * (z[k] - lse_z);
                vf_n *= static_cast<double>(HL_SIGMA_SQ);

                s_pg  += pg_n;
                s_vf  += vf_n;
                s_ent += ent_n;
                s_kl  += (ratio - 1.0) - lr;
                s_cf  += is_cl ? 1.0 : 0.0;
            }
            const double inv_n = 1.0 / static_cast<double>(N);
            return {(s_pg - static_cast<double>(pp.ent_coef) * s_ent + static_cast<double>(pp.vf_coef) * s_vf) * inv_n,
                    s_pg * inv_n, s_vf * inv_n, s_ent * inv_n, s_kl * inv_n, s_cf * inv_n};
        };

        const LossTerms lt = eval_loss64();
        const PpoMetricsBuf* gm = met_t.ptr<PpoMetricsBuf>();
        max_fd_met_err = std::max({std::fabs(lt.pg  - gm->pg_loss),
                                   std::fabs(lt.vf  - gm->vf_loss),
                                   std::fabs(lt.ent - gm->ent_loss),
                                   std::fabs(lt.kl  - gm->approx_kl),
                                   std::fabs(lt.cf  - gm->clipfrac)});

        auto check_fd_vec = [&](std::vector<double>& param, const float* gpu_grad, double gpu_scale) {
            constexpr double eps = 1e-4;
            double err_sq = 0.0, ref_sq = 0.0;
            for (size_t i = 0; i < param.size(); ++i) {
                const double orig = param[i];
                param[i] = orig + eps;
                const double lp_v = eval_loss64().total;
                param[i] = orig - eps;
                const double lm_v = eval_loss64().total;
                param[i] = orig;
                const double fd = (lp_v - lm_v) / (2.0 * eps);
                const double gg = static_cast<double>(gpu_grad[i]) * gpu_scale;
                err_sq += (gg - fd) * (gg - fd);
                ref_sq += fd * fd;
            }
            const double rel = std::sqrt(err_sq) / std::max(1e-6, std::sqrt(ref_sq));
            max_fd_grad_rel = std::max(max_fd_grad_rel, rel);
        };

        check_fd_vec(Wc64, net.dW_critic.host_ptr, 1.0);
        check_fd_vec(bc64, net.db_critic.host_ptr, 1.0);
        check_fd_vec(Wa64, net.dW_actor.host_ptr,  1.0);
        check_fd_vec(ba64, net.db_actor.host_ptr,  1.0);

        const auto* dx_f16 = net.t_d_cur.ptr<half_t>();
        std::vector<float> dx_f32(X64.size());
        for (size_t i = 0; i < X64.size(); ++i) dx_f32[i] = static_cast<float>(dx_f16[i]);
        check_fd_vec(X64, dx_f32.data(), 1.0 / static_cast<double>(N));
    }

    // ------------------------------------------------------------------------
    // Check 4: GPU + CpuMinGru (SME2) HL-Gauss Co-Training Split Parity
    // ------------------------------------------------------------------------
    double max_cpu_met = 0.0, max_cpu_grad = 0.0, max_split_grad = 0.0;
    {
        constexpr uint32_t obs_dim = 118u, H = 32u, L = 4u, O = 3u;
        constexpr uint32_t T = 8u, B_total = 36u, MB = 24u, N_mb = T * MB;
        PufferNet n_gpu, n_spl;
        n_gpu.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), 0u, T, MB, 202670ULL, true, false, ConvSpec{}, false,
                   0u, ARCH_MINGRU, false, EntitySpec{}, 1u, true);
        n_spl.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), 0u, T, MB, 202670ULL, true, false, ConvSpec{}, false,
                   0u, ARCH_MINGRU, false, EntitySpec{}, 1u, true);
        const uint32_t K = n_gpu.W_enc.shape[1];
        const uint32_t padded_params = static_cast<uint32_t>(n_gpu.padded_param_count());

        Pcg32 rng;
        pcg32_seed(&rng, 202671ULL, 19ULL);
        for (PufferNet* pn : {&n_gpu, &n_spl}) {
            Pcg32 wr = rng;
            for (size_t i = 0; i < pn->b_enc.numel; ++i)    pn->b_enc.host_ptr[i]    = (pcg32_uniform(&wr) - 0.5f) * 0.3f;
            for (size_t i = 0; i < pn->W_critic.numel; ++i) pn->W_critic.host_ptr[i] = (pcg32_uniform(&wr) - 0.5f) * 0.4f;
            for (size_t i = 0; i < pn->b_critic.numel; ++i) pn->b_critic.host_ptr[i] = (pcg32_uniform(&wr) - 0.5f) * 0.6f;
            pn->sync_weights_to_fp16(ctx);
        }

        Arena ar;
        Tensor obs_src, h0_src, act_src, lp_src, val_src, rew_src, done_src, adv_src, ret_src, perm_t;
        Tensor mb_act, mb_lp, mb_val, mb_dones, mb_adv, mb_ret, mb_masks, met_gpu, met_spl, cpu_part;
        ar.reg(obs_src,  {T + 1u, B_total, K}, sizeof(half_t));
        ar.reg(h0_src,   {L, B_total, H},      sizeof(half_t));
        ar.reg(act_src,  {T, B_total},         sizeof(int32_t));
        ar.reg(lp_src,   {T, B_total});
        ar.reg(val_src,  {T, B_total});
        ar.reg(rew_src,  {T, B_total});
        ar.reg(done_src, {T + 1u, B_total});
        ar.reg(adv_src,  {T, B_total});
        ar.reg(ret_src,  {T, B_total});
        ar.reg(perm_t,   {B_total}, sizeof(uint32_t));
        ar.reg(mb_act,   {N_mb},    sizeof(int32_t));
        ar.reg(mb_lp,    {N_mb});
        ar.reg(mb_val,   {N_mb});
        ar.reg(mb_dones, {N_mb});
        ar.reg(mb_adv,   {N_mb});
        ar.reg(mb_ret,   {N_mb});
        ar.reg(mb_masks, {N_mb, O}, sizeof(uint8_t));
        ar.reg(met_gpu,  {static_cast<uint32_t>(sizeof(PpoMetricsBuf) / sizeof(float))});
        ar.reg(met_spl,  {static_cast<uint32_t>(sizeof(PpoMetricsBuf) / sizeof(float))});
        ar.reg(cpu_part, {padded_params + 8u});
        ar.finalize(ctx.device, "hl_cpu_split", false);

        auto* ob_p = obs_src.ptr<half_t>();
        auto* h0_p = h0_src.ptr<half_t>();
        auto* ac_p = act_src.ptr<int32_t>();
        for (size_t i = 0; i < static_cast<size_t>(T + 1u) * B_total * K; ++i) ob_p[i] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
        for (size_t i = 0; i < static_cast<size_t>(L) * B_total * H; ++i)      h0_p[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 0.5f);
        for (uint32_t i = 0; i < T * B_total; ++i) {
            ac_p[i]             = static_cast<int32_t>(i % O);
            lp_src.host_ptr[i]  = -1.1f - 0.3f * pcg32_uniform(&rng);
            val_src.host_ptr[i] = 0.0f;
            rew_src.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 4.0f;
            adv_src.host_ptr[i] = 0.0f;
            ret_src.host_ptr[i] = 0.0f;
        }
        for (uint32_t i = 0; i < (T + 1u) * B_total; ++i) done_src.host_ptr[i] = (pcg32_uniform(&rng) < 0.12f) ? 1.0f : 0.0f;
        uint32_t* perm_p = perm_t.u32_ptr();
        for (uint32_t b = 0; b < B_total; ++b) perm_p[b] = (b * 17u + 5u) % B_total;
        std::memset(mb_masks.raw_ptr, 1, static_cast<size_t>(N_mb) * O);
        met_gpu.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_gpu.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;
        met_spl.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_spl.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

        PpoLossParams pp{};
        pp.N               = N_mb;
        pp.actor_out_dim   = O;
        pp.actor_out_pad   = n_gpu.actor_out_pad;
        pp.normalize_adv   = 0u;
        pp.action_type     = ACT_DISCRETE;
        pp.action_branches = 1u;
        pp.use_action_mask = 0u;
        pp.use_symlog      = 0u;
        pp.hl_gauss        = 1u;
        pp.clip_coef       = 0.2f;
        pp.vf_clip_coef    = 0.0f;
        pp.vf_coef         = 0.5f;
        pp.ent_coef        = 0.01f;
        pp.grad_scale      = 1.0f;
        pp.branch_sizes[0] = O;

        constexpr uint32_t mb_off = 4u;
        constexpr float gamma = 0.99f, gae_lambda = 0.95f;

        auto run_gpu_slice = [&](PufferNet& pnet, uint32_t mb_slice, Tensor& met_out) {
            pnet.fused_scan      = true;
            pnet.fused_heads     = true;
            pnet.active_train_mb = (mb_slice < MB) ? mb_slice : 0u;
            const uint32_t n_slice = T * mb_slice;
            const GatherParams gp{T, B_total, mb_slice, obs_dim, K, H, L, mb_off, 1u, 0u, O, 1u};
            const GaeMbParams  gmp{T, B_total, mb_slice, mb_off, 0u, 1u, gamma, gae_lambda};
            const size_t mb_perm_off = perm_t.offset_bytes + static_cast<size_t>(mb_off) * sizeof(uint32_t);
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                [enc setBuffer:act_src.buf  offset:act_src.offset_bytes  atIndex:0];
                [enc setBuffer:lp_src.buf   offset:lp_src.offset_bytes   atIndex:1];
                [enc setBuffer:val_src.buf  offset:val_src.offset_bytes  atIndex:2];
                [enc setBuffer:done_src.buf offset:done_src.offset_bytes atIndex:3];
                [enc setBuffer:adv_src.buf  offset:adv_src.offset_bytes  atIndex:4];
                [enc setBuffer:ret_src.buf  offset:ret_src.offset_bytes  atIndex:5];
                [enc setBuffer:perm_t.buf   offset:perm_t.offset_bytes   atIndex:6];
                [enc setBuffer:mb_act.buf   offset:mb_act.offset_bytes   atIndex:7];
                [enc setBuffer:mb_lp.buf    offset:mb_lp.offset_bytes    atIndex:8];
                [enc setBuffer:mb_val.buf   offset:mb_val.offset_bytes   atIndex:9];
                [enc setBuffer:mb_dones.buf offset:mb_dones.offset_bytes atIndex:10];
                [enc setBuffer:mb_adv.buf   offset:mb_adv.offset_bytes   atIndex:11];
                [enc setBuffer:mb_ret.buf   offset:mb_ret.offset_bytes   atIndex:12];
                [enc setBytes:&gp length:sizeof(gp) atIndex:13];
                dispatch_1d(enc, ctx.pso("gather_minibatch_scalars"), n_slice);

                [enc setBuffer:h0_src.buf        offset:h0_src.offset_bytes        atIndex:0];
                [enc setBuffer:perm_t.buf        offset:perm_t.offset_bytes        atIndex:1];
                [enc setBuffer:pnet.t_h0_all.buf offset:pnet.t_h0_all.offset_bytes atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                dispatch_1d(enc, ctx.pso("gather_minibatch_h0_f16"), L * mb_slice * (H >> 2u));

                pnet.fused_obs_source = {obs_src.buf, obs_src.offset_bytes, perm_t.buf, mb_perm_off, B_total};
                pnet.encode_train_forward_in_enc(enc, cmd, mb_dones, true);
                pnet.fused_obs_source = {};

                [enc setBuffer:rew_src.buf       offset:rew_src.offset_bytes       atIndex:0];
                [enc setBuffer:done_src.buf      offset:done_src.offset_bytes      atIndex:1];
                [enc setBuffer:perm_t.buf        offset:perm_t.offset_bytes        atIndex:2];
                [enc setBuffer:pnet.t_values.buf offset:pnet.t_values.offset_bytes atIndex:3];
                [enc setBuffer:mb_adv.buf        offset:mb_adv.offset_bytes        atIndex:4];
                [enc setBuffer:mb_ret.buf        offset:mb_ret.offset_bytes        atIndex:5];
                [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
                dispatch_1d(enc, ctx.pso("gae_minibatch"), mb_slice);

                pnet.encode_fused_heads_ppo_loss_bwd(enc, mb_act, mb_lp, mb_val, mb_adv, mb_ret, mb_masks,
                                                     met_out.buf, met_out.offset_bytes, pp, false);
                pnet.encode_train_backward_in_enc(enc, cmd, mb_dones, true);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            pnet.active_train_mb = 0u;
        };

        auto make_cpu_job = [&](const PufferNet& pnet, uint32_t s_begin, uint32_t s_end) {
            CpuMinGruJob j{};
            j.obs           = static_cast<const uint16_t*>(obs_src.raw_ptr);
            j.h0_saved      = static_cast<const uint16_t*>(h0_src.raw_ptr);
            j.actions       = act_src.raw_ptr;
            j.old_logprobs  = lp_src.host_ptr;
            j.old_values    = val_src.host_ptr;
            j.rewards       = rew_src.host_ptr;
            j.dones         = done_src.host_ptr;
            j.advantages    = adv_src.host_ptr;
            j.returns       = ret_src.host_ptr;
            j.masks         = nullptr;
            j.perm          = perm_t.u32_ptr();
            j.weights       = static_cast<const float*>([pnet.weights_arena.buf contents]);
            j.T             = T;
            j.B_total       = B_total;
            j.MB_total      = MB;
            j.mb_offset     = mb_off;
            j.seq_begin     = s_begin;
            j.seq_end       = s_end;
            j.contiguous    = 0u;
            j.obs_dim       = obs_dim;
            j.obs_dim_pad   = K;
            j.use_obs_rms   = 0u;
            j.num_layers    = L;
            j.gae_recompute = 1u;
            j.clamp_rewards = 1u;
            j.gamma         = gamma;
            j.gae_lambda    = gae_lambda;
            j.padded_params = padded_params;
            j.w_enc_off     = static_cast<uint32_t>(pnet.W_enc.offset_bytes >> 2u);
            j.b_enc_off     = static_cast<uint32_t>(pnet.b_enc.offset_bytes >> 2u);
            for (uint32_t l = 0; l < L; ++l) {
                j.w_blk_off[l] = static_cast<uint32_t>(pnet.layers[l].W_blk.offset_bytes >> 2u);
                j.b_blk_off[l] = static_cast<uint32_t>(pnet.layers[l].b_blk.offset_bytes >> 2u);
            }
            j.w_act_off = static_cast<uint32_t>(pnet.W_actor.offset_bytes  >> 2u);
            j.b_act_off = static_cast<uint32_t>(pnet.b_actor.offset_bytes  >> 2u);
            j.w_crt_off = static_cast<uint32_t>(pnet.W_critic.offset_bytes >> 2u);
            j.b_crt_off = static_cast<uint32_t>(pnet.b_critic.offset_bytes >> 2u);
            j.pp        = pp;
            j.partial   = cpu_part.host_ptr;
            return j;
        };

        CpuMinGru cpu_pool(3u, 8u);
        run_gpu_slice(n_gpu, MB, met_gpu);
        cpu_pool.run(make_cpu_job(n_gpu, 0u, MB));

        const float inv_n = 1.0f / static_cast<float>(N_mb);
        const PpoMetricsBuf* mg = met_gpu.ptr<PpoMetricsBuf>();
        for (uint32_t m = 0; m < 5u; ++m) {
            max_cpu_met = std::max(max_cpu_met,
                                   std::fabs(static_cast<double>((&mg->pg_loss)[m]) - cpu_part.host_ptr[padded_params + m] * inv_n));
        }

        auto grad_spans = [&](const PufferNet& n) {
            std::vector<TrainFwdCase::FloatSpan> out;
            out.push_back({"W_enc",    n.dW_enc.host_ptr,    static_cast<size_t>(H) * K});
            out.push_back({"b_enc",    n.db_enc.host_ptr,    H});
            for (uint32_t l = 0; l < L; ++l) {
                out.push_back({"W_blk", n.d_layers[l].W_blk.host_ptr, static_cast<size_t>(3u * H) * H});
                out.push_back({"b_blk", n.d_layers[l].b_blk.host_ptr, 3u * H});
            }
            out.push_back({"W_actor",  n.dW_actor.host_ptr,  static_cast<size_t>(O) * H});
            out.push_back({"b_actor",  n.db_actor.host_ptr,  O});
            out.push_back({"W_critic", n.dW_critic.host_ptr, static_cast<size_t>(HL_GAUSS_BINS) * H});
            out.push_back({"b_critic", n.db_critic.host_ptr, HL_GAUSS_BINS});
            return out;
        };

        const auto g_ref = grad_spans(n_gpu);
        const float* grads_base = static_cast<const float*>([n_gpu.grads_arena.buf contents]);
        for (const auto& sp : g_ref) {
            const size_t off = static_cast<size_t>(sp.data - grads_base);
            double max_e = 0.0, max_m = 0.0;
            for (size_t i = 0; i < sp.count; ++i) {
                const double a = sp.data[i], b = static_cast<double>(cpu_part.host_ptr[off + i]) * inv_n;
                max_e = std::max(max_e, std::fabs(a - b));
                max_m = std::max(max_m, std::fabs(a));
            }
            max_cpu_grad = std::max(max_cpu_grad, max_e / std::max(1e-4, max_m));
        }

        // 50/50 GPU [0, 16) + CpuMinGru [16, 24) split
        run_gpu_slice(n_spl, 16u, met_spl);
        cpu_pool.run(make_cpu_job(n_spl, 16u, MB));
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            const CpuGradAddParams cgp{padded_params, inv_n};
            [enc setBuffer:n_spl.grads_arena.buf offset:0                    atIndex:0];
            [enc setBuffer:cpu_part.buf          offset:cpu_part.offset_bytes atIndex:1];
            [enc setBuffer:met_spl.buf           offset:met_spl.offset_bytes  atIndex:2];
            [enc setBytes:&cgp length:sizeof(cgp) atIndex:3];
            dispatch_1d(enc, ctx.pso("cpu_mingru_grad_add"), padded_params + 1u, 256u);
        });
        const auto g_spl = grad_spans(n_spl);
        for (size_t s = 0; s < g_ref.size(); ++s) {
            double max_e = 0.0, max_m = 0.0;
            for (size_t i = 0; i < g_ref[s].count; ++i) {
                max_e = std::max(max_e, std::fabs(static_cast<double>(g_ref[s].data[i]) - g_spl[s].data[i]));
                max_m = std::max(max_m, std::fabs(static_cast<double>(g_ref[s].data[i])));
            }
            max_split_grad = std::max(max_split_grad, max_e / std::max(1e-4, max_m));
        }
    }

    char detail[256];
    std::snprintf(detail, sizeof(detail),
                  "erf=%.2e q_sum=%.2e | V0=%.2e peak=%.2e jit=%.2e fwd=%.2e | FD64 grad=%.2e met=%.2e | CPU+GPU=%.2e/%.2e",
                  max_erf_err, max_q_sum_err, zero_val_err, peak_rel_err, jit_val_err, train_fwd_val_err,
                  max_fd_grad_rel, max_fd_met_err, max_cpu_grad, max_split_grad);
    const bool ok = mode_refused && shape_and_muon_ok &&
                    max_erf_err < 5e-7 && max_q_sum_err < 1e-6 && max_q_mean_err < 2e-3 &&
                    zero_val_err < 1e-5 && peak_rel_err < 2e-3 && jit_act_diff == 0 &&
                    jit_val_err < 2e-3 && train_fwd_val_err < 3e-3 &&
                    max_fd_met_err < 1e-4 && max_fd_grad_rel < 5e-3 &&
                    max_cpu_met < 2e-4 && max_cpu_grad < 6e-3 && max_split_grad < 6e-3;
    return report("hl_gauss_critic", ok, detail);
}

bool test_flash_reduce_norm(const MetalCtx& ctx) {
    constexpr uint32_t P = 7206u, S = 37u, stride = P + 8u, N = 65536u;
    Arena  ar;
    Tensor partials, cpu_row, g_ref, g_fuz, m_ref, m_fuz, n_ref, n_fuz;
    Tensor w_ref, w_fuz, w16_ref, w16_fuz, om_ref, om_fuz, ov_ref, ov_fuz;
    ar.reg(partials, {S * stride});
    ar.reg(cpu_row,  {stride});
    ar.reg(g_ref,    {P});
    ar.reg(g_fuz,    {P});
    ar.reg_bytes(m_ref, sizeof(PpoMetricsBuf));
    ar.reg_bytes(m_fuz, sizeof(PpoMetricsBuf));
    ar.reg(n_ref,    {128u});
    ar.reg(n_fuz,    {128u});
    ar.reg(w_ref,    {P});
    ar.reg(w_fuz,    {P});
    ar.reg(w16_ref,  {P}, sizeof(half_t));
    ar.reg(w16_fuz,  {P}, sizeof(half_t));
    ar.reg(om_ref,   {P});
    ar.reg(om_fuz,   {P});
    ar.reg(ov_ref,   {P});
    ar.reg(ov_fuz,   {P});
    ar.finalize(ctx.device, "test_flash_red_norm", false);

    Pcg32 rng;
    pcg32_seed(&rng, 202680ULL, 23ULL);
    for (size_t i = 0; i < static_cast<size_t>(S) * stride; ++i) partials.host_ptr[i] = (pcg32_uniform(&rng) - 0.5f) * 80.0f;
    for (size_t i = 0; i < stride; ++i) cpu_row.host_ptr[i] = (pcg32_uniform(&rng) - 0.5f) * 120.0f;
    for (uint32_t i = 0; i < P; ++i) {
        const float wv = (pcg32_uniform(&rng) - 0.5f) * 0.5f;
        const float mv = (pcg32_uniform(&rng) - 0.5f) * 0.02f;
        const float vv = pcg32_uniform(&rng) * 0.005f;
        w_ref.host_ptr[i] = w_fuz.host_ptr[i] = wv;
        om_ref.host_ptr[i] = om_fuz.host_ptr[i] = mv;
        ov_ref.host_ptr[i] = ov_fuz.host_ptr[i] = vv;
    }
    // Pre-fill n_fuz with poison to verify TG 0 zeros partial_norm[red_groups..127]!
    for (uint32_t i = 0; i < 128u; ++i) n_fuz.host_ptr[i] = 999.0f;

    FlashPpoParams fp{};
    fp.padded_params = P;
    fp.num_slices    = S;
    fp.cpu_slices    = 1u;
    PpoLossParams pp{};
    pp.N = N;
    const AdamWParams ap{P, 128u, 3e-3f, 0.9f, 0.999f, 1e-5f, 1e-2f, 0.5f, 1.0f / 0.1f, 1.0f / 0.001f};
    const uint32_t red_groups = std::min(128u, std::max(1u, (P + 255u) / 256u));

    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:partials.buf offset:partials.offset_bytes atIndex:0];
        [enc setBuffer:g_ref.buf    offset:g_ref.offset_bytes    atIndex:1];
        [enc setBuffer:m_ref.buf    offset:m_ref.offset_bytes    atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc setBytes:&pp length:sizeof(pp) atIndex:4];
        [enc setBuffer:cpu_row.buf  offset:cpu_row.offset_bytes  atIndex:5];
        dispatch_1d(enc, ctx.pso("flash_ppo_reduce"), P + 1u, 256u);

        [enc setBuffer:g_ref.buf offset:g_ref.offset_bytes atIndex:0];
        [enc setBuffer:n_ref.buf offset:n_ref.offset_bytes atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        dispatch_groups(enc, ctx.pso("grad_norm_sq_p1"), 128u, 256u);

        [enc setBuffer:partials.buf offset:partials.offset_bytes atIndex:0];
        [enc setBuffer:g_fuz.buf    offset:g_fuz.offset_bytes    atIndex:1];
        [enc setBuffer:m_fuz.buf    offset:m_fuz.offset_bytes    atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc setBytes:&pp length:sizeof(pp) atIndex:4];
        [enc setBuffer:cpu_row.buf  offset:cpu_row.offset_bytes  atIndex:5];
        [enc setBuffer:n_fuz.buf    offset:n_fuz.offset_bytes    atIndex:6];
        dispatch_groups(enc, ctx.pso("flash_ppo_reduce_and_norm"), red_groups, 256u);
    });

    double max_g_err = 0.0, norm_ref_sq = 0.0, norm_fuz_sq = 0.0;
    for (uint32_t i = 0; i < P; ++i) {
        max_g_err = std::max(max_g_err, static_cast<double>(std::fabs(g_ref.host_ptr[i] - g_fuz.host_ptr[i])));
    }
    for (uint32_t i = 0; i < 128u; ++i) {
        norm_ref_sq += n_ref.host_ptr[i];
        norm_fuz_sq += n_fuz.host_ptr[i];
    }
    const double norm_rel_err = std::fabs(std::sqrt(norm_ref_sq) - std::sqrt(norm_fuz_sq)) /
                                std::max(1e-6, std::sqrt(norm_ref_sq));

    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:w_ref.buf   offset:w_ref.offset_bytes   atIndex:0];
        [enc setBuffer:w16_ref.buf offset:w16_ref.offset_bytes atIndex:1];
        [enc setBuffer:g_ref.buf   offset:g_ref.offset_bytes   atIndex:2];
        [enc setBuffer:om_ref.buf  offset:om_ref.offset_bytes  atIndex:3];
        [enc setBuffer:ov_ref.buf  offset:ov_ref.offset_bytes  atIndex:4];
        [enc setBuffer:n_ref.buf   offset:n_ref.offset_bytes   atIndex:5];
        [enc setBuffer:m_ref.buf   offset:m_ref.offset_bytes   atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        dispatch_1d(enc, ctx.pso("adamw_fused_clip_step_f16"), P, 256u);

        [enc setBuffer:w_fuz.buf   offset:w_fuz.offset_bytes   atIndex:0];
        [enc setBuffer:w16_fuz.buf offset:w16_fuz.offset_bytes atIndex:1];
        [enc setBuffer:g_fuz.buf   offset:g_fuz.offset_bytes   atIndex:2];
        [enc setBuffer:om_fuz.buf  offset:om_fuz.offset_bytes  atIndex:3];
        [enc setBuffer:ov_fuz.buf  offset:ov_fuz.offset_bytes  atIndex:4];
        [enc setBuffer:n_fuz.buf   offset:n_fuz.offset_bytes   atIndex:5];
        [enc setBuffer:m_fuz.buf   offset:m_fuz.offset_bytes   atIndex:6];
        [enc setBytes:&ap length:sizeof(ap) atIndex:7];
        dispatch_1d(enc, ctx.pso("adamw_fused_clip_step_f16"), P, 256u);
    });

    double max_w_err = 0.0, max_met_err = 0.0;
    for (uint32_t i = 0; i < P; ++i) {
        max_w_err = std::max(max_w_err, static_cast<double>(std::fabs(w_ref.host_ptr[i] - w_fuz.host_ptr[i])));
    }
    const auto* mr = m_ref.ptr<PpoMetricsBuf>();
    const auto* mf = m_fuz.ptr<PpoMetricsBuf>();
    for (uint32_t k = 0; k < 6u; ++k) {
        max_met_err = std::max(max_met_err, static_cast<double>(std::fabs((&mr->pg_loss)[k] - (&mf->pg_loss)[k])));
    }

    char detail[180];
    std::snprintf(detail, sizeof(detail), "P=%u S=%u+CPU (%u TGs): g=%.2e norm_rel=%.2e w=%.2e met=%.2e",
                  P, S, red_groups, max_g_err, norm_rel_err, max_w_err, max_met_err);
    return report("flash_reduce_norm", max_g_err == 0.0 && norm_rel_err < 1e-6 && max_w_err < 1e-7 && max_met_err < 1e-6, detail);
}

bool test_flash_mingru_fwd_gae(const MetalCtx& ctx) {
    double max_adv_err = 0.0, max_ret_err = 0.0, max_val_err = 0.0;
    const ActionSpec as = ActionSpec::discrete(4u);

    for (uint32_t T : {8u, 16u, 32u, 64u}) {
        for (bool use_hl : {false, true}) {
            for (bool contig : {false, true}) {
                const uint32_t MB      = 21u;  // exercises partial tail tile for T in {8, 16, 32}
                const uint32_t B_total = contig ? MB : 37u;
                const uint32_t obs_dim = 124u, K = 128u, H = 32u, L = 4u;
                const bool     clamp_r = (T == 16u || T == 64u);

                PufferNet net;
                net.init(ctx, obs_dim, H, L, as, B_total, T, MB, 202690ULL + T + (use_hl ? 100u : 0u),
                         true, false, ConvSpec{}, false, 0u, ARCH_MINGRU, false, EntitySpec{}, 1u, use_hl);
                Pcg32 rng;
                pcg32_seed(&rng, 202691ULL + T * 7u + (contig ? 3u : 0u), 29ULL);
                auto* wf32 = static_cast<float*>(net.weights_arena.buf.contents);
                for (uint32_t i = 0; i < net.padded_param_count(); ++i) {
                    wf32[i] = (pcg32_uniform(&rng) - 0.5f) * 0.45f;
                }
                net.sync_weights_to_fp16(ctx);

                Arena  ar;
                Tensor obs_roll, rew_roll, dn_roll, mb_dones, perm_t;
                Tensor adv_ref, ret_ref, val_ref, adv_fuz, ret_fuz;
                ar.reg(obs_roll, {T * B_total * K}, sizeof(half_t));
                ar.reg(rew_roll, {T * B_total});
                ar.reg(dn_roll,  {(T + 1u) * B_total});
                ar.reg(mb_dones, {T * MB});
                ar.reg(perm_t,   {B_total}, sizeof(uint32_t));
                ar.reg(adv_ref,  {T * MB});
                ar.reg(ret_ref,  {T * MB});
                ar.reg(val_ref,  {T * MB});
                ar.reg(adv_fuz,  {T * MB});
                ar.reg(ret_fuz,  {T * MB});
                ar.finalize(ctx.device, "test_fwd_gae", false);

                auto* ob16 = obs_roll.ptr<half_t>();
                for (uint32_t i = 0; i < T * B_total * K; ++i) {
                    ob16[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 2.0f);
                }
                for (uint32_t i = 0; i < T * B_total; ++i) {
                    rew_roll.host_ptr[i] = (pcg32_uniform(&rng) - 0.5f) * 5.0f;  // exceeds [-1, 1] for clamp check
                }
                for (uint32_t i = 0; i < (T + 1u) * B_total; ++i) {
                    dn_roll.host_ptr[i] = (pcg32_uniform(&rng) < 0.15f) ? 1.0f : 0.0f;
                }
                auto* perm = perm_t.ptr<uint32_t>();
                for (uint32_t i = 0; i < B_total; ++i) perm[i] = (i * 11u + 5u) % B_total;
                const uint32_t mb_off = contig ? 0u : 7u;

                auto* t_obs16 = net.t_obs.ptr<half_t>();
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t mb = 0; mb < MB; ++mb) {
                        const uint32_t src_b = contig ? mb : perm[mb_off + mb];
                        mb_dones.host_ptr[t * MB + mb] = dn_roll.host_ptr[t * B_total + src_b];
                        if (contig) {
                            std::memcpy(t_obs16 + static_cast<size_t>(t * MB + mb) * K,
                                        ob16 + static_cast<size_t>(t * B_total + src_b) * K,
                                        K * sizeof(half_t));
                        }
                    }
                }
                auto* h0_16 = net.t_h0_all.ptr<half_t>();
                for (uint32_t i = 0; i < L * MB * H; ++i) {
                    h0_16[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 0.6f);
                }

                // 1. Reference: separate encode_fast_train_fwd + gae_minibatch
                if (!contig) {
                    net.fused_obs_source = {obs_roll.buf, obs_roll.offset_bytes,
                                            perm_t.buf, perm_t.offset_bytes + mb_off * sizeof(uint32_t), B_total};
                }
                const GaeMbParams gmp{T, B_total, MB, mb_off, contig ? 1u : 0u, clamp_r ? 1u : 0u, 0.99f, 0.95f};
                run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                    net.encode_fast_train_fwd(enc, mb_dones, true, true, true);
                    [enc setBuffer:rew_roll.buf     offset:rew_roll.offset_bytes     atIndex:0];
                    [enc setBuffer:dn_roll.buf      offset:dn_roll.offset_bytes      atIndex:1];
                    [enc setBuffer:perm_t.buf       offset:perm_t.offset_bytes       atIndex:2];
                    [enc setBuffer:net.t_values.buf offset:net.t_values.offset_bytes atIndex:3];
                    [enc setBuffer:adv_ref.buf      offset:adv_ref.offset_bytes      atIndex:4];
                    [enc setBuffer:ret_ref.buf      offset:ret_ref.offset_bytes      atIndex:5];
                    [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
                    dispatch_1d(enc, ctx.pso("gae_minibatch"), MB);
                });
                net.fused_obs_source = {};
                std::memcpy(val_ref.host_ptr, net.t_values.host_ptr, static_cast<size_t>(T) * MB * sizeof(float));

                // 2. Fused: inline SRAM GAE inside mingru_fast_train_fwd_h32_f16
                for (uint32_t i = 0; i < T * MB; ++i) {
                    adv_fuz.host_ptr[i] = ret_fuz.host_ptr[i] = net.t_values.host_ptr[i] = -777.0f;
                }
                if (!contig) {
                    net.fused_obs_source = {obs_roll.buf, obs_roll.offset_bytes,
                                            perm_t.buf, perm_t.offset_bytes + mb_off * sizeof(uint32_t), B_total};
                }
                net.fused_gae_source = {
                    rew_roll.buf, rew_roll.offset_bytes,
                    adv_fuz.buf,  adv_fuz.offset_bytes,
                    ret_fuz.buf,  ret_fuz.offset_bytes,
                    perm_t.buf,   perm_t.offset_bytes + mb_off * sizeof(uint32_t),
                    B_total,      contig, clamp_r, 0.99f, 0.95f
                };
                run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                    net.encode_fast_train_fwd(enc, mb_dones, true, true, true);
                });
                net.fused_obs_source = {};
                net.fused_gae_source = {};

                for (uint32_t i = 0; i < T * MB; ++i) {
                    max_val_err = std::max(max_val_err, static_cast<double>(std::fabs(val_ref.host_ptr[i] - net.t_values.host_ptr[i])));
                    max_adv_err = std::max(max_adv_err, static_cast<double>(std::fabs(adv_ref.host_ptr[i] - adv_fuz.host_ptr[i])));
                    max_ret_err = std::max(max_ret_err, static_cast<double>(std::fabs(ret_ref.host_ptr[i] - ret_fuz.host_ptr[i])));
                }
            }
        }
    }

    // 3. Fused cpu_mingru_grad_add_and_norm vs cpu_mingru_grad_add + grad_norm_sq_p1
    constexpr uint32_t P = 16768u;
    Arena  gar;
    Tensor g_ref, g_fuz, cpu_row, m_ref, m_fuz, n_ref, n_fuz;
    gar.reg(g_ref,   {P});
    gar.reg(g_fuz,   {P});
    gar.reg(cpu_row, {P + 8u});
    gar.reg_bytes(m_ref, sizeof(PpoMetricsBuf));
    gar.reg_bytes(m_fuz, sizeof(PpoMetricsBuf));
    gar.reg(n_ref,   {128u});
    gar.reg(n_fuz,   {128u});
    gar.finalize(ctx.device, "test_cpu_add_norm", false);

    Pcg32 grng;
    pcg32_seed(&grng, 202699ULL, 31ULL);
    for (uint32_t i = 0; i < P; ++i) {
        const float v = (pcg32_uniform(&grng) - 0.5f) * 2.0f;
        g_ref.host_ptr[i] = g_fuz.host_ptr[i] = v;
    }
    for (uint32_t i = 0; i < P + 8u; ++i) cpu_row.host_ptr[i] = (pcg32_uniform(&grng) - 0.5f) * 60.0f;
    std::memset(m_ref.raw_ptr, 0, sizeof(PpoMetricsBuf));
    std::memset(m_fuz.raw_ptr, 0, sizeof(PpoMetricsBuf));
    m_ref.ptr<PpoMetricsBuf>()->pg_loss = m_fuz.ptr<PpoMetricsBuf>()->pg_loss = 0.25f;

    const CpuGradAddParams cgp{P, 1.0f / 32768.0f};
    const AdamWParams ap{P, 128u, 1e-3f, 0.9f, 0.999f, 1e-5f, 0.0f, 1.0f, 1.0f, 1.0f};
    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        [enc setBuffer:g_ref.buf   offset:g_ref.offset_bytes   atIndex:0];
        [enc setBuffer:cpu_row.buf offset:cpu_row.offset_bytes atIndex:1];
        [enc setBuffer:m_ref.buf   offset:m_ref.offset_bytes   atIndex:2];
        [enc setBytes:&cgp length:sizeof(cgp) atIndex:3];
        dispatch_1d(enc, ctx.pso("cpu_mingru_grad_add"), P + 1u, 256u);

        [enc setBuffer:g_ref.buf offset:g_ref.offset_bytes atIndex:0];
        [enc setBuffer:n_ref.buf offset:n_ref.offset_bytes atIndex:1];
        [enc setBytes:&ap length:sizeof(ap) atIndex:2];
        dispatch_groups(enc, ctx.pso("grad_norm_sq_p1"), 128u, 256u);

        [enc setBuffer:g_fuz.buf   offset:g_fuz.offset_bytes   atIndex:0];
        [enc setBuffer:cpu_row.buf offset:cpu_row.offset_bytes atIndex:1];
        [enc setBuffer:m_fuz.buf   offset:m_fuz.offset_bytes   atIndex:2];
        [enc setBuffer:n_fuz.buf   offset:n_fuz.offset_bytes   atIndex:3];
        [enc setBytes:&cgp length:sizeof(cgp) atIndex:4];
        dispatch_groups(enc, ctx.pso("cpu_mingru_grad_add_and_norm"), 128u, 256u);
    });

    double max_cg_err = 0.0, max_cm_err = 0.0, nr_sq = 0.0, nf_sq = 0.0;
    for (uint32_t i = 0; i < P; ++i) {
        max_cg_err = std::max(max_cg_err, static_cast<double>(std::fabs(g_ref.host_ptr[i] - g_fuz.host_ptr[i])));
    }
    for (uint32_t i = 0; i < 128u; ++i) {
        nr_sq += n_ref.host_ptr[i];
        nf_sq += n_fuz.host_ptr[i];
    }
    const double norm_rel = std::fabs(std::sqrt(nr_sq) - std::sqrt(nf_sq)) / std::max(1e-6, std::sqrt(nr_sq));
    for (uint32_t k = 0; k < 5u; ++k) {
        max_cm_err = std::max(max_cm_err,
                              static_cast<double>(std::fabs((&m_ref.ptr<PpoMetricsBuf>()->pg_loss)[k] -
                                                            (&m_fuz.ptr<PpoMetricsBuf>()->pg_loss)[k])));
    }

    char detail[180];
    std::snprintf(detail, sizeof(detail), "T=8..64 (scalar+HL): val=%.2e adv=%.2e ret=%.2e | cpu_add+norm: g=%.2e norm_rel=%.2e met=%.2e",
                  max_val_err, max_adv_err, max_ret_err, max_cg_err, norm_rel, max_cm_err);
    const bool ok = max_val_err == 0.0 && max_adv_err < 5e-6 && max_ret_err < 5e-6 &&
                    max_cg_err == 0.0 && norm_rel < 1e-6 && max_cm_err == 0.0;
    return report("flash_mingru_fwd_gae", ok, detail);
}

bool test_tensor_core_cnn_and_flash_entity(const MetalCtx& ctx) {
    Pcg32 rng;
    pcg32_seed(&rng, 202705ULL, 37ULL);

    // ------------------------------------------------------------------------
    // Part 1: Tensor-core implicit-GEMM 3x3 Conv2D (Fwd+SiLU, Bwd dX, Bwd dW+db)
    //   Tests odd HxW, stride 1 & 2, non-multiple-of-32 channels, and trailing flat_dim preservation!
    // ------------------------------------------------------------------------
    double max_conv_fwd = 0.0, max_conv_pre = 0.0, max_conv_dx = 0.0, max_conv_dw_rel = 0.0, max_conv_db_rel = 0.0;
    bool   flat_untouched = true;

    struct Cfg { uint32_t N, C_in, H_in, W_in, C_out, stride, flat_pad, split_n; };
    const Cfg cfgs[2] = {
        {29u,  5u, 13u, 11u, 36u, 2u, 13u, 5u},
        {17u, 18u,  9u,  9u, 52u, 1u,  0u, 7u},
    };
    for (const Cfg& c : cfgs) {
        const uint32_t H_out   = (c.H_in + 2u - 3u) / c.stride + 1u;
        const uint32_t W_out   = (c.W_in + 2u - 3u) / c.stride + 1u;
        const uint32_t in_str  = ((c.C_in * c.H_in * c.W_in + c.flat_pad) + 3u) & ~3u;
        const uint32_t out_cnt = c.C_out * H_out * W_out;
        const uint32_t K       = c.C_in * 9u;
        const uint32_t w_row   = (K + 3u) & ~3u;
        const float    gscale  = 1.0f / static_cast<float>(c.N);

        Arena  ar;
        Tensor x_t, W_t, b_t, pre_ref, out_ref, pre_sgm, out_sgm;
        Tensor dpre_t, dx_ref, dx_sgm, dw_ref, db_ref, dw_sgm, db_sgm, part_dw, part_db;
        ar.reg(x_t,     {c.N * in_str},          sizeof(half_t));
        ar.reg(W_t,     {c.C_out * w_row},       sizeof(half_t));
        ar.reg(b_t,     {c.C_out});
        ar.reg(pre_ref, {c.N * out_cnt},         sizeof(half_t));
        ar.reg(out_ref, {c.N * out_cnt},         sizeof(half_t));
        ar.reg(pre_sgm, {c.N * out_cnt},         sizeof(half_t));
        ar.reg(out_sgm, {c.N * out_cnt},         sizeof(half_t));
        ar.reg(dpre_t,  {c.N * out_cnt},         sizeof(half_t));
        ar.reg(dx_ref,  {c.N * in_str},          sizeof(half_t));
        ar.reg(dx_sgm,  {c.N * in_str},          sizeof(half_t));
        ar.reg(dw_ref,  {c.C_out * w_row});
        ar.reg(db_ref,  {c.C_out});
        ar.reg(dw_sgm,  {c.C_out * w_row});
        ar.reg(db_sgm,  {c.C_out});
        ar.reg(part_dw, {c.split_n * c.C_out * K});
        ar.reg(part_db, {c.split_n * c.C_out});
        ar.finalize(ctx.device, "test_conv_sgm", false);

        for (uint32_t i = 0; i < c.N * in_str; ++i) {
            x_t.ptr<half_t>()[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 2.0f);
            const half_t sentinel = static_cast<half_t>(3.25f);
            dx_ref.ptr<half_t>()[i] = sentinel;
            dx_sgm.ptr<half_t>()[i] = sentinel;
        }
        for (uint32_t oc = 0; oc < c.C_out; ++oc) {
            b_t.host_ptr[oc] = (pcg32_uniform(&rng) - 0.5f) * 0.6f;
            for (uint32_t k = 0; k < w_row; ++k) {
                W_t.ptr<half_t>()[oc * w_row + k] = (k < K)
                    ? static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 0.8f)
                    : static_cast<half_t>(9.5f);  // non-zero padding poison in K..w_row-1!
                dw_ref.host_ptr[oc * w_row + k] = 0.0f;
                dw_sgm.host_ptr[oc * w_row + k] = 0.0f;
            }
        }
        for (uint32_t i = 0; i < c.N * out_cnt; ++i) {
            dpre_t.ptr<half_t>()[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 1.6f);
        }

        const ConvParams cp{c.N, c.C_in, c.H_in, c.W_in, c.C_out, H_out, W_out, c.stride, in_str, 1u, gscale, c.split_n};
        const uint32_t k_tiles  = (K + 31u) / 32u;
        const uint32_t oc_tiles = (c.C_out + 31u) / 32u;

        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            // Reference Fwd, dX, dW, db
            [enc setBuffer:x_t.buf     offset:x_t.offset_bytes     atIndex:0];
            [enc setBuffer:W_t.buf     offset:W_t.offset_bytes     atIndex:1];
            [enc setBuffer:b_t.buf     offset:b_t.offset_bytes     atIndex:2];
            [enc setBuffer:pre_ref.buf offset:pre_ref.offset_bytes atIndex:3];
            [enc setBuffer:out_ref.buf offset:out_ref.offset_bytes atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            dispatch_1d(enc, ctx.pso("conv2d_3x3_silu_fwd_f16"), c.N * out_cnt);

            [enc setBuffer:dpre_t.buf offset:dpre_t.offset_bytes atIndex:0];
            [enc setBuffer:W_t.buf    offset:W_t.offset_bytes    atIndex:1];
            [enc setBuffer:dx_ref.buf offset:dx_ref.offset_bytes atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            dispatch_1d(enc, ctx.pso("conv2d_3x3_bwd_dx_f16"), c.N * c.C_in * c.H_in * c.W_in);

            [enc setBuffer:x_t.buf    offset:x_t.offset_bytes    atIndex:0];
            [enc setBuffer:dpre_t.buf offset:dpre_t.offset_bytes atIndex:1];
            [enc setBuffer:dw_ref.buf offset:dw_ref.offset_bytes atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            dispatch_groups(enc, ctx.pso("conv2d_3x3_bwd_dw_f16"), c.C_out * K, 256u);

            [enc setBuffer:dpre_t.buf offset:dpre_t.offset_bytes atIndex:0];
            [enc setBuffer:db_ref.buf offset:db_ref.offset_bytes atIndex:1];
            [enc setBytes:&cp length:sizeof(cp) atIndex:2];
            dispatch_groups(enc, ctx.pso("conv2d_3x3_bwd_db_f16"), c.C_out, 256u);

            // Tensor-Core SGM Fwd, dX, dW+db
            [enc setBuffer:x_t.buf     offset:x_t.offset_bytes     atIndex:0];
            [enc setBuffer:W_t.buf     offset:W_t.offset_bytes     atIndex:1];
            [enc setBuffer:b_t.buf     offset:b_t.offset_bytes     atIndex:2];
            [enc setBuffer:pre_sgm.buf offset:pre_sgm.offset_bytes atIndex:3];
            [enc setBuffer:out_sgm.buf offset:out_sgm.offset_bytes atIndex:4];
            [enc setBytes:&cp length:sizeof(cp) atIndex:5];
            dispatch_groups_2d(enc, ctx.pso("conv2d_3x3_silu_sgm_f16"), oc_tiles, (c.N * H_out * W_out + 63u) / 64u, 256u, 1u);

            [enc setBuffer:dpre_t.buf offset:dpre_t.offset_bytes atIndex:0];
            [enc setBuffer:W_t.buf    offset:W_t.offset_bytes    atIndex:1];
            [enc setBuffer:dx_sgm.buf offset:dx_sgm.offset_bytes atIndex:2];
            [enc setBytes:&cp length:sizeof(cp) atIndex:3];
            dispatch_groups_2d(enc, ctx.pso("conv2d_3x3_bwd_dx_sgm_f16"), (c.C_in + 31u) / 32u,
                               (c.N * c.H_in * c.W_in + 63u) / 64u, 256u, 1u);

            [enc setBuffer:x_t.buf     offset:x_t.offset_bytes     atIndex:0];
            [enc setBuffer:dpre_t.buf  offset:dpre_t.offset_bytes  atIndex:1];
            [enc setBuffer:part_dw.buf offset:part_dw.offset_bytes atIndex:2];
            [enc setBuffer:part_db.buf offset:part_db.offset_bytes atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            dispatch_groups_3d(enc, ctx.pso("conv2d_3x3_bwd_dw_db_sgm_f16"), k_tiles, oc_tiles, c.split_n, 256u);

            [enc setBuffer:part_dw.buf offset:part_dw.offset_bytes atIndex:0];
            [enc setBuffer:part_db.buf offset:part_db.offset_bytes atIndex:1];
            [enc setBuffer:dw_sgm.buf  offset:dw_sgm.offset_bytes  atIndex:2];
            [enc setBuffer:db_sgm.buf  offset:db_sgm.offset_bytes  atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            dispatch_1d(enc, ctx.pso("conv2d_reduce_partials"), c.C_out * K + c.C_out);
        });

        for (uint32_t i = 0; i < c.N * out_cnt; ++i) {
            const double ro = static_cast<double>(out_ref.ptr<half_t>()[i]);
            const double so = static_cast<double>(out_sgm.ptr<half_t>()[i]);
            const double rp = static_cast<double>(pre_ref.ptr<half_t>()[i]);
            const double sp = static_cast<double>(pre_sgm.ptr<half_t>()[i]);
            max_conv_fwd = std::max(max_conv_fwd, std::fabs(ro - so) / std::max(1.0, std::fabs(ro)));
            max_conv_pre = std::max(max_conv_pre, std::fabs(rp - sp) / std::max(1.0, std::fabs(rp)));
        }
        const uint32_t chw_in = c.C_in * c.H_in * c.W_in;
        for (uint32_t n = 0; n < c.N; ++n) {
            for (uint32_t d = 0; d < in_str; ++d) {
                const double r = static_cast<double>(dx_ref.ptr<half_t>()[n * in_str + d]);
                const double s = static_cast<double>(dx_sgm.ptr<half_t>()[n * in_str + d]);
                if (d < chw_in) max_conv_dx = std::max(max_conv_dx, std::fabs(r - s) / std::max(1.0, std::fabs(r)));
                else if (r != s) flat_untouched = false;
            }
        }
        double dw_max_abs = 1e-6, dw_err = 0.0, db_max_abs = 1e-6, db_err = 0.0;
        for (uint32_t oc = 0; oc < c.C_out; ++oc) {
            db_max_abs = std::max(db_max_abs, static_cast<double>(std::fabs(db_ref.host_ptr[oc])));
            db_err     = std::max(db_err, static_cast<double>(std::fabs(db_ref.host_ptr[oc] - db_sgm.host_ptr[oc])));
            for (uint32_t k = 0; k < K; ++k) {
                const float r = dw_ref.host_ptr[oc * w_row + k];
                const float s = dw_sgm.host_ptr[oc * w_row + k];
                dw_max_abs = std::max(dw_max_abs, static_cast<double>(std::fabs(r)));
                dw_err     = std::max(dw_err, static_cast<double>(std::fabs(r - s)));
            }
        }
        max_conv_dw_rel = std::max(max_conv_dw_rel, dw_err / dw_max_abs);
        max_conv_db_rel = std::max(max_conv_db_rel, db_err / db_max_abs);
    }

    // ------------------------------------------------------------------------
    // Part 2: FlashEntity SRAM Self-Attention (single-tile K<=j_tile AND multi-tile K>j_tile),
    //         Single-Pass Online-Softmax Cross-Attention, and Fused sgm_64x64_linear_res_mask_f16!
    // ------------------------------------------------------------------------
    double max_ent_sa_fwd = 0.0, max_ent_sa_bwd = 0.0, max_ent_mha_fwd = 0.0, max_ent_mha_bwd = 0.0;
    size_t lin_res_diff = 0;
    const auto half_error = [](float ref, half_t got) {
        const double error = static_cast<double>(static_cast<half_t>(ref)) - static_cast<double>(got);
        return std::isfinite(error) ? std::fabs(error) : HUGE_VAL;
    };

    for (int mode = 0; mode < 3; ++mode) {
        // mode 0: K=16, Dm=64, heads=4 (dh=16 -> j_tile=16, single-tile SRAM path)
        // mode 1: K=28, Dm=64, heads=2 (dh=32, four tiles)
        // mode 2: K=11, Dm=64, heads=8 (dh=8, partial tile)
        const uint32_t N     = 19u;
        const uint32_t K     = (mode == 0) ? 16u : (mode == 1) ? 28u : 11u;
        const uint32_t Dm    = 64u;
        const uint32_t heads = (mode == 0) ? 4u : (mode == 1) ? 2u : 8u;
        const uint32_t dh    = Dm / heads;
        const uint32_t ego   = 7u, ego_pad = 8u, enc_in_pad = 144u;
        const uint32_t NK    = N * K;

        Arena  ar;
        Tensor qkv16, qkv32, b_qkv, mask_t, ctx16, ctx16m, ctx32, dctx16, dctx32, dqkv16, dqkv16m, dqkv32;
        Tensor w_out16, b_out, e0_16, tmp_out16, e1_ref16, e1_fuz16;
        Tensor ego16, ego32, eh16, eh32, q16, q32, bq, kv16, kv32, bkv, enc16, enc32;
        Tensor denc16, denc32, dq16, dq32, dkv16, dkv32, deh16, deh32;
        ar.reg(qkv16,     {NK * 3u * Dm}, sizeof(half_t));
        ar.reg(qkv32,     {NK * 3u * Dm});
        ar.reg(b_qkv,     {3u * Dm});
        ar.reg(mask_t,    {NK},           sizeof(uint8_t));
        ar.reg(ctx16,     {NK * Dm},      sizeof(half_t));
        ar.reg(ctx16m,    {NK * Dm},      sizeof(half_t));
        ar.reg(ctx32,     {NK * Dm});
        ar.reg(dctx16,    {NK * Dm},      sizeof(half_t));
        ar.reg(dctx32,    {NK * Dm});
        ar.reg(dqkv16,    {NK * 3u * Dm}, sizeof(half_t));
        ar.reg(dqkv16m,   {NK * 3u * Dm}, sizeof(half_t));
        ar.reg(dqkv32,    {NK * 3u * Dm});
        ar.reg(w_out16,   {Dm * Dm},      sizeof(half_t));
        ar.reg(b_out,     {Dm});
        ar.reg(e0_16,     {NK * Dm},      sizeof(half_t));
        ar.reg(tmp_out16, {NK * Dm},      sizeof(half_t));
        ar.reg(e1_ref16,  {NK * Dm},      sizeof(half_t));
        ar.reg(e1_fuz16,  {NK * Dm},      sizeof(half_t));
        ar.reg(ego16,     {N * ego_pad},  sizeof(half_t));
        ar.reg(ego32,     {N * ego_pad});
        ar.reg(eh16,      {NK * Dm},      sizeof(half_t));
        ar.reg(eh32,      {NK * Dm});
        ar.reg(q16,       {N * Dm},       sizeof(half_t));
        ar.reg(q32,       {N * Dm});
        ar.reg(bq,        {Dm});
        ar.reg(kv16,      {NK * 2u * Dm}, sizeof(half_t));
        ar.reg(kv32,      {NK * 2u * Dm});
        ar.reg(bkv,       {2u * Dm});
        ar.reg(enc16,     {N * enc_in_pad}, sizeof(half_t));
        ar.reg(enc32,     {N * enc_in_pad});
        ar.reg(denc16,    {N * enc_in_pad}, sizeof(half_t));
        ar.reg(denc32,    {N * enc_in_pad});
        ar.reg(dq16,      {N * Dm},       sizeof(half_t));
        ar.reg(dq32,      {N * Dm});
        ar.reg(dkv16,     {NK * 2u * Dm}, sizeof(half_t));
        ar.reg(dkv32,     {NK * 2u * Dm});
        ar.reg(deh16,     {NK * Dm},      sizeof(half_t));
        ar.reg(deh32,     {NK * Dm});
        ar.finalize(ctx.device, "test_flash_ent", false);

        auto fill_pair = [&](Tensor& t16, Tensor& t32, uint32_t cnt, float scale) {
            for (uint32_t i = 0; i < cnt; ++i) {
                const half_t h = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * scale);
                t16.ptr<half_t>()[i] = h;
                t32.host_ptr[i]      = static_cast<float>(h);
            }
        };
        fill_pair(qkv16,  qkv32,  NK * 3u * Dm,   1.6f);
        fill_pair(dctx16, dctx32, NK * Dm,        1.2f);
        fill_pair(ego16,  ego32,  N * ego_pad,    1.4f);
        fill_pair(eh16,   eh32,   NK * Dm,        1.4f);
        fill_pair(q16,    q32,    N * Dm,         1.5f);
        fill_pair(kv16,   kv32,   NK * 2u * Dm,   1.5f);
        fill_pair(denc16, denc32, N * enc_in_pad, 1.2f);
        for (uint32_t i = 0; i < 3u * Dm; ++i) b_qkv.host_ptr[i] = (pcg32_uniform(&rng) - 0.5f) * 0.5f;
        for (uint32_t i = 0; i < Dm; ++i) {
            b_out.host_ptr[i] = (pcg32_uniform(&rng) - 0.5f) * 0.5f;
            bq.host_ptr[i]    = (pcg32_uniform(&rng) - 0.5f) * 0.5f;
        }
        for (uint32_t i = 0; i < 2u * Dm; ++i) bkv.host_ptr[i] = (pcg32_uniform(&rng) - 0.5f) * 0.5f;
        for (uint32_t i = 0; i < Dm * Dm; ++i) w_out16.ptr<half_t>()[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 0.6f);
        for (uint32_t i = 0; i < NK * Dm; ++i) e0_16.ptr<half_t>()[i] = static_cast<half_t>((pcg32_uniform(&rng) - 0.5f) * 1.2f);

        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t e = 0; e < K; ++e) {
                uint8_t mv = 0u;
                if (n == 3u || n == 14u) mv = 0u;           // completely empty mask!
                else if (n == 7u)        mv = 1u;           // 100% full mask!
                else                     mv = (pcg32_uniform(&rng) < 0.42f) ? 1u : 0u;
                mask_t.u8_ptr()[n * K + e] = mv;
            }
        }

        // Sample 7 has a full mask. Make one projected value exactly -1
        // and cancel it with the residual. The low bit of this half bias
        // is lost if the compiler adds it to +1 in FP32 first.
        constexpr float tiny_bias = 0x1.004p-14f;
        const uint32_t row = 7u * K;
        b_qkv.host_ptr[2u * Dm] = 0.0f;
        for (uint32_t e = row; e < row + K; ++e) {
            const uint32_t v = (3u * e + 2u) * Dm;
            qkv16.ptr<half_t>()[v] = -1.0f;
            qkv32.host_ptr[v] = -1.0f;
        }
        for (uint32_t d = 0; d < Dm; ++d) w_out16.ptr<half_t>()[d] = d == 0u ? 1.0f : 0.0f;
        e0_16.ptr<half_t>()[row * Dm] = 1.0f;
        b_out.host_ptr[0] = tiny_bias;

        const EntityParams ep{N, ego, ego_pad, K, 8u, 8u, Dm, heads, dh, 256u, enc_in_pad,
                              1.0f / std::sqrt(static_cast<float>(dh))};
        const uint32_t sa_sgs = (K <= 16u) ? 4u : 1u;
        const SgmLinearParams slp_no_b{NK, Dm, Dm, 0u};
        const SgmLinearParams slp_res{NK, Dm, Dm, 1u};

        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            // Self-Attn Fwd (FP32 ref vs FlashEntity FP16)
            [enc setBuffer:qkv32.buf  offset:qkv32.offset_bytes  atIndex:0];
            [enc setBuffer:b_qkv.buf  offset:b_qkv.offset_bytes  atIndex:1];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:2];
            [enc setBuffer:ctx32.buf  offset:ctx32.offset_bytes  atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            dispatch_groups(enc, ctx.pso("entity_self_attn_fwd"), (N * heads + 7u) / 8u, 256u);

            [enc setBuffer:qkv16.buf  offset:qkv16.offset_bytes  atIndex:0];
            [enc setBuffer:b_qkv.buf  offset:b_qkv.offset_bytes  atIndex:1];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:2];
            [enc setBuffer:ctx16.buf  offset:ctx16.offset_bytes  atIndex:3];
            [enc setBytes:&ep length:sizeof(ep) atIndex:4];
            dispatch_groups(enc, ctx.pso("entity_self_attn_fwd_f16"), (N * heads + 7u) / 8u, 256u);

            [enc setBuffer:ctx16m.buf offset:ctx16m.offset_bytes atIndex:3];
            dispatch_groups(enc, ctx.pso("entity_self_attn_fwd_f16_mma"), (N * heads + 7u) / 8u, 256u);

            // Fused sgm_64x64_linear_res_mask_f16 vs sgm_64x64_linear_f16 + entity_sa_res_add_f16
            [enc setBuffer:ctx16.buf     offset:ctx16.offset_bytes     atIndex:0];
            [enc setBuffer:w_out16.buf   offset:w_out16.offset_bytes   atIndex:1];
            [enc setBuffer:b_out.buf     offset:b_out.offset_bytes     atIndex:2];
            [enc setBuffer:tmp_out16.buf offset:tmp_out16.offset_bytes atIndex:3];
            [enc setBytes:&slp_no_b length:sizeof(slp_no_b) atIndex:4];
            dispatch_groups_2d(enc, ctx.pso("sgm_64x64_linear_f16"), (Dm + 63u) / 64u, (NK + 63u) / 64u, 256u, 1u);

            [enc setBuffer:e0_16.buf     offset:e0_16.offset_bytes     atIndex:0];
            [enc setBuffer:tmp_out16.buf offset:tmp_out16.offset_bytes atIndex:1];
            [enc setBuffer:b_out.buf     offset:b_out.offset_bytes     atIndex:2];
            [enc setBuffer:mask_t.buf    offset:mask_t.offset_bytes    atIndex:3];
            [enc setBuffer:e1_ref16.buf  offset:e1_ref16.offset_bytes  atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            dispatch_1d(enc, ctx.pso("entity_sa_res_add_f16"), NK * (Dm >> 2u));

            [enc setBuffer:ctx16.buf    offset:ctx16.offset_bytes    atIndex:0];
            [enc setBuffer:w_out16.buf  offset:w_out16.offset_bytes  atIndex:1];
            [enc setBuffer:b_out.buf    offset:b_out.offset_bytes    atIndex:2];
            [enc setBuffer:e0_16.buf    offset:e0_16.offset_bytes    atIndex:3];
            [enc setBuffer:mask_t.buf   offset:mask_t.offset_bytes   atIndex:4];
            [enc setBuffer:e1_fuz16.buf offset:e1_fuz16.offset_bytes atIndex:5];
            [enc setBytes:&slp_res length:sizeof(slp_res) atIndex:6];
            dispatch_groups_2d(enc, ctx.pso("sgm_64x64_linear_res_mask_f16"), (Dm + 63u) / 64u, (NK + 63u) / 64u, 256u, 1u);

            // Self-Attn Bwd (FP32 ref vs FlashEntity FP16)
            [enc setBuffer:dctx32.buf offset:dctx32.offset_bytes atIndex:0];
            [enc setBuffer:qkv32.buf  offset:qkv32.offset_bytes  atIndex:1];
            [enc setBuffer:b_qkv.buf  offset:b_qkv.offset_bytes  atIndex:2];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:3];
            [enc setBuffer:dqkv32.buf offset:dqkv32.offset_bytes atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            dispatch_groups(enc, ctx.pso("entity_self_attn_bwd"), (N * heads + sa_sgs - 1u) / sa_sgs, sa_sgs * 32u);

            [enc setBuffer:dctx16.buf offset:dctx16.offset_bytes atIndex:0];
            [enc setBuffer:qkv16.buf  offset:qkv16.offset_bytes  atIndex:1];
            [enc setBuffer:b_qkv.buf  offset:b_qkv.offset_bytes  atIndex:2];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:3];
            [enc setBuffer:dqkv16.buf offset:dqkv16.offset_bytes atIndex:4];
            [enc setBytes:&ep length:sizeof(ep) atIndex:5];
            dispatch_groups(enc, ctx.pso("entity_self_attn_bwd_f16"), (N * heads + sa_sgs - 1u) / sa_sgs, sa_sgs * 32u);

            [enc setBuffer:dqkv16m.buf offset:dqkv16m.offset_bytes atIndex:4];
            dispatch_groups(enc, ctx.pso("entity_self_attn_bwd_f16_mma"), (N * heads + sa_sgs - 1u) / sa_sgs, sa_sgs * 32u);

            // Cross-Attn MHA Fwd & Bwd (FP32 ref vs FlashEntity FP16)
            [enc setBuffer:ego32.buf  offset:ego32.offset_bytes  atIndex:0];
            [enc setBuffer:eh32.buf   offset:eh32.offset_bytes   atIndex:1];
            [enc setBuffer:q32.buf    offset:q32.offset_bytes    atIndex:2];
            [enc setBuffer:bq.buf     offset:bq.offset_bytes     atIndex:3];
            [enc setBuffer:kv32.buf   offset:kv32.offset_bytes   atIndex:4];
            [enc setBuffer:bkv.buf    offset:bkv.offset_bytes    atIndex:5];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:6];
            [enc setBuffer:enc32.buf  offset:enc32.offset_bytes  atIndex:7];
            [enc setBytes:&ep length:sizeof(ep) atIndex:8];
            dispatch_1d(enc, ctx.pso("entity_mha_fwd"), N * (Dm >> 2u));

            [enc setBuffer:ego16.buf  offset:ego16.offset_bytes  atIndex:0];
            [enc setBuffer:eh16.buf   offset:eh16.offset_bytes   atIndex:1];
            [enc setBuffer:q16.buf    offset:q16.offset_bytes    atIndex:2];
            [enc setBuffer:bq.buf     offset:bq.offset_bytes     atIndex:3];
            [enc setBuffer:kv16.buf   offset:kv16.offset_bytes   atIndex:4];
            [enc setBuffer:bkv.buf    offset:bkv.offset_bytes    atIndex:5];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:6];
            [enc setBuffer:enc16.buf  offset:enc16.offset_bytes  atIndex:7];
            [enc setBytes:&ep length:sizeof(ep) atIndex:8];
            dispatch_1d(enc, ctx.pso("entity_mha_fwd_f16"), N * (Dm >> 2u));

            [enc setBuffer:denc32.buf offset:denc32.offset_bytes atIndex:0];
            [enc setBuffer:q32.buf    offset:q32.offset_bytes    atIndex:1];
            [enc setBuffer:bq.buf     offset:bq.offset_bytes     atIndex:2];
            [enc setBuffer:kv32.buf   offset:kv32.offset_bytes   atIndex:3];
            [enc setBuffer:bkv.buf    offset:bkv.offset_bytes    atIndex:4];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:5];
            [enc setBuffer:dq32.buf   offset:dq32.offset_bytes   atIndex:6];
            [enc setBuffer:dkv32.buf  offset:dkv32.offset_bytes  atIndex:7];
            [enc setBuffer:deh32.buf  offset:deh32.offset_bytes  atIndex:8];
            [enc setBytes:&ep length:sizeof(ep) atIndex:9];
            dispatch_1d(enc, ctx.pso("entity_mha_bwd"), N * (Dm >> 2u));

            [enc setBuffer:denc16.buf offset:denc16.offset_bytes atIndex:0];
            [enc setBuffer:q16.buf    offset:q16.offset_bytes    atIndex:1];
            [enc setBuffer:bq.buf     offset:bq.offset_bytes     atIndex:2];
            [enc setBuffer:kv16.buf   offset:kv16.offset_bytes   atIndex:4 - 1];
            [enc setBuffer:bkv.buf    offset:bkv.offset_bytes    atIndex:4];
            [enc setBuffer:mask_t.buf offset:mask_t.offset_bytes atIndex:5];
            [enc setBuffer:dq16.buf   offset:dq16.offset_bytes   atIndex:6];
            [enc setBuffer:dkv16.buf  offset:dkv16.offset_bytes  atIndex:7];
            [enc setBuffer:deh16.buf  offset:deh16.offset_bytes  atIndex:8];
            [enc setBytes:&ep length:sizeof(ep) atIndex:9];
            dispatch_1d(enc, ctx.pso("entity_mha_bwd_f16"), N * (Dm >> 2u));
        });

        if (e1_ref16.ptr<half_t>()[row * Dm] != tiny_bias) ++lin_res_diff;
        const auto* r16 = reinterpret_cast<const uint16_t*>(e1_ref16.raw_ptr);
        const auto* f16 = reinterpret_cast<const uint16_t*>(e1_fuz16.raw_ptr);
        for (uint32_t i = 0; i < NK * Dm; ++i) {
            if (r16[i] != f16[i]) ++lin_res_diff;
        }
        for (uint32_t i = 0; i < NK * Dm; ++i) {
            max_ent_sa_fwd = std::max(max_ent_sa_fwd,
                                      half_error(ctx32.host_ptr[i], ctx16.ptr<half_t>()[i]));
            max_ent_sa_fwd = std::max(max_ent_sa_fwd,
                                      half_error(ctx32.host_ptr[i], ctx16m.ptr<half_t>()[i]));
        }
        for (uint32_t i = 0; i < NK * 3u * Dm; ++i) {
            max_ent_sa_bwd = std::max(max_ent_sa_bwd,
                                      half_error(dqkv32.host_ptr[i], dqkv16.ptr<half_t>()[i]));
            max_ent_sa_bwd = std::max(max_ent_sa_bwd,
                                      half_error(dqkv32.host_ptr[i], dqkv16m.ptr<half_t>()[i]));
        }
        for (uint32_t i = 0; i < N * enc_in_pad; ++i) {
            max_ent_mha_fwd = std::max(max_ent_mha_fwd,
                                       std::fabs(static_cast<double>(static_cast<half_t>(enc32.host_ptr[i])) -
                                                 static_cast<double>(enc16.ptr<half_t>()[i])));
        }
        for (uint32_t i = 0; i < N * Dm; ++i) {
            max_ent_mha_bwd = std::max(max_ent_mha_bwd,
                                       std::fabs(static_cast<double>(static_cast<half_t>(dq32.host_ptr[i])) -
                                                 static_cast<double>(dq16.ptr<half_t>()[i])));
        }
        for (uint32_t i = 0; i < NK * 2u * Dm; ++i) {
            max_ent_mha_bwd = std::max(max_ent_mha_bwd,
                                       std::fabs(static_cast<double>(static_cast<half_t>(dkv32.host_ptr[i])) -
                                                 static_cast<double>(dkv16.ptr<half_t>()[i])));
        }
    }

    char detail[200];
    std::snprintf(detail, sizeof(detail),
                  "cnn: fwd=%.1e pre=%.1e dx=%.1e dw=%.1e db=%.1e | ent: sa=%.1e/%.1e mha=%.1e/%.1e res_diff=%zu",
                  max_conv_fwd, max_conv_pre, max_conv_dx, max_conv_dw_rel, max_conv_db_rel,
                  max_ent_sa_fwd, max_ent_sa_bwd, max_ent_mha_fwd, max_ent_mha_bwd, lin_res_diff);
    const bool ok = flat_untouched && max_conv_fwd < 2e-3 && max_conv_pre < 2e-3 && max_conv_dx < 2e-3 &&
                    max_conv_dw_rel < 2e-5 && max_conv_db_rel < 2e-5 &&
                    lin_res_diff == 0u && max_ent_sa_fwd < 2e-3 && max_ent_sa_bwd < 2e-3 &&
                    max_ent_mha_fwd < 2e-3 && max_ent_mha_bwd < 2e-3;
    return report("tensor_cnn_flash_ent", ok, detail);
}

// ============================================================================
// Step 6 Checks:
//   1. IMPALA V-Trace 1-Lag Off-Policy Truncation (--vtrace-lag) in CpuMinGru & CpuPpo:
//      - Exact on-policy equivalence (pi == mu => 0 difference vs standard GAE),
//      - Exact off-policy parity vs independent FP64 Espeholt et al. (ICML 2018) V-Trace recursion (with action masks
//        and mid-episode resets), plus CpuPpo V-Trace critic target truncation parity.
//   2. Zero-DRAM Per-Layer Post-Highway Register RMSNorm (--rms-norm):
//      - Rollout (mingru_fused_rollout_sample_h32_f16) vs JIT Megakernel (MinGruSingleH32, rms_norm=true) vs
//        Fast-Train Forward (mingru_fast_train_fwd_h32_f16),
//      - FlashMinGRU 4-Layer Backward (mingru_flash_bwd_all_h32_f16) vs CpuMinGru (SME2+NEON) AND full 4-layer
//        unquantized FP64 Central Finite-Difference (FD64) gradcheck across encoder, all 4 recurrent blocks, and heads.
// ============================================================================
bool test_vtrace_and_rmsnorm(const MetalCtx& ctx) {
    // ------------------------------------------------------------------------
    // Check 1: IMPALA V-Trace 1-Lag in CpuMinGru (gae_recompute=1) & CpuPpo
    // ------------------------------------------------------------------------
    double vt_onpol_diff = 0.0, vt_offpol_shift = 0.0, vt_ref64_rel = 0.0, cpu_ppo_vt_rel = 0.0;
    {
        constexpr uint32_t T = 8u, B = 16u, MB = 8u, N = T * MB, K = 16u, H = 32u, L = 2u, O = 4u;
        constexpr float    gamma = 0.97f, gae_lambda = 0.93f;
        PufferNet net;
        net.init(ctx, K, H, L, ActionSpec::discrete(O), B, T, MB, 202690ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false);
        Pcg32 rng;
        pcg32_seed(&rng, 202691ULL, 31ULL);
        for (size_t i = 0; i < net.b_enc.numel; ++i)    net.b_enc.host_ptr[i]    = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        for (uint32_t l = 0; l < L; ++l) {
            for (size_t i = 0; i < net.layers[l].b_blk.numel; ++i)
                net.layers[l].b_blk.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        }
        for (size_t i = 0; i < net.b_actor.numel; ++i)  net.b_actor.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.4f;
        net.b_critic.host_ptr[0] = 0.25f;
        net.sync_weights_to_fp16(ctx);

        const uint32_t padded_params = net.padded_param_count();
        std::vector<uint16_t> obs16(static_cast<size_t>(T + 1u) * B * K);
        std::vector<uint16_t> h0_16(static_cast<size_t>(L) * B * H);
        std::vector<int32_t>  acts(static_cast<size_t>(T) * B);
        std::vector<float>    old_lp(static_cast<size_t>(T) * B, 0.0f);
        std::vector<float>    old_v(static_cast<size_t>(T) * B, 0.0f);
        std::vector<float>    rews(static_cast<size_t>(T) * B);
        std::vector<float>    dones(static_cast<size_t>(T + 1u) * B);
        std::vector<uint8_t>  masks(static_cast<size_t>(T + 1u) * B * O, 1u);
        std::vector<uint32_t> perm(B);

        for (size_t i = 0; i < obs16.size(); ++i)
            obs16[i] = __builtin_bit_cast(uint16_t, static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.9f));
        for (size_t i = 0; i < h0_16.size(); ++i)
            h0_16[i] = __builtin_bit_cast(uint16_t, static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.4f));
        for (uint32_t i = 0; i < T * B; ++i) {
            // Mask out action 3 on even steps; pick a guaranteed legal action in {0, 1, 2}.
            if ((i & 1u) == 0u) masks[static_cast<size_t>(i) * O + 3u] = 0u;
            acts[i]  = static_cast<int32_t>(i % 3u);
            old_v[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 1.5f;
            rews[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 2.5f;
        }
        for (size_t i = 0; i < dones.size(); ++i) dones[i] = (pcg32_uniform(&rng) < 0.15f) ? 1.0f : 0.0f;
        for (uint32_t b = 0; b < B; ++b) perm[b] = (b * 5u + 3u) % B;

        // Evaluate exact forward logits & values of the MB sequences on the GPU so we know exact on-policy new_lp!
        net.fused_scan  = true;
        net.fused_heads = true;
        Arena  mb_ar;
        Tensor mb_dones, mb_act, mb_lp, mb_val, mb_adv, mb_ret, mb_masks, met_t;
        mb_ar.reg(mb_dones, {N});
        mb_ar.reg(mb_act,   {N}, sizeof(int32_t));
        mb_ar.reg(mb_lp,    {N});
        mb_ar.reg(mb_val,   {N});
        mb_ar.reg(mb_adv,   {N});
        mb_ar.reg(mb_ret,   {N});
        mb_ar.reg(mb_masks, {N, O}, sizeof(uint8_t));
        mb_ar.reg(met_t,    {static_cast<uint32_t>(sizeof(PpoMetricsBuf) / sizeof(float))});
        mb_ar.finalize(ctx.device, "vt_fwd_ref", false);

        for (uint32_t mb = 0; mb < MB; ++mb) {
            const uint32_t src_b = perm[mb];
            for (uint32_t l = 0; l < L; ++l) {
                std::memcpy(reinterpret_cast<uint16_t*>(net.t_h0_all.raw_ptr) + (static_cast<size_t>(l) * MB + mb) * H,
                            h0_16.data() + (static_cast<size_t>(l) * B + src_b) * H,
                            H * sizeof(uint16_t));
            }
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t dst = t * MB + mb;
                const uint32_t src = t * B + src_b;
                std::memcpy(reinterpret_cast<uint16_t*>(net.t_obs.raw_ptr) + static_cast<size_t>(dst) * K,
                            obs16.data() + static_cast<size_t>(src) * K,
                            K * sizeof(uint16_t));
                mb_dones.host_ptr[dst]   = dones[src];
                mb_act.ptr<int32_t>()[dst] = acts[src];
                mb_val.host_ptr[dst]     = old_v[src];
                mb_adv.host_ptr[dst]     = 0.0f;
                mb_ret.host_ptr[dst]     = 0.0f;
                std::memcpy(static_cast<uint8_t*>(mb_masks.raw_ptr) + static_cast<size_t>(dst) * O,
                            masks.data() + static_cast<size_t>(src) * O, O);
            }
        }

        PpoLossParams pp{};
        pp.N               = N;
        pp.actor_out_dim   = O;
        pp.actor_out_pad   = net.actor_out_pad;
        pp.normalize_adv   = 0u;
        pp.action_type     = ACT_DISCRETE;
        pp.action_branches = 1u;
        pp.use_action_mask = 1u;
        pp.use_symlog      = 0u;
        pp.clip_coef       = 0.2f;
        pp.vf_clip_coef    = 100.0f;  // unclipped value loss for clean analytic V-Trace target check
        pp.vf_coef         = 0.5f;
        pp.ent_coef        = 0.01f;
        pp.grad_scale      = 1.0f;
        pp.branch_sizes[0] = O;

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_train_forward_in_enc(enc, cmd, mb_dones, true);
            net.encode_fused_heads_ppo_loss_bwd(enc, mb_act, mb_lp, mb_val, mb_adv, mb_ret, mb_masks,
                                                met_t.buf, met_t.offset_bytes, pp, true);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        // Compute exact on-policy new_lp[t, mb] in FP64 from net.t_logits
        std::vector<double> exact_new_lp(N, 0.0), exact_ent(N, 0.0);
        for (uint32_t mb = 0; mb < MB; ++mb) {
            const uint32_t src_b = perm[mb];
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t idx = t * MB + mb;
                const uint32_t src = t * B + src_b;
                const float*   lg  = net.t_logits.host_ptr + static_cast<size_t>(idx) * O;
                const uint8_t* mk  = masks.data() + static_cast<size_t>(src) * O;
                double max_l = -1e30;
                for (uint32_t a = 0; a < O; ++a) if (mk[a]) max_l = std::max(max_l, static_cast<double>(lg[a]));
                double sum_e = 0.0;
                for (uint32_t a = 0; a < O; ++a) if (mk[a]) sum_e += std::exp(static_cast<double>(lg[a]) - max_l);
                const double lse = max_l + std::log(sum_e);
                double ent = 0.0;
                for (uint32_t a = 0; a < O; ++a) {
                    if (mk[a]) {
                        const double lpa = static_cast<double>(lg[a]) - lse;
                        ent -= std::exp(lpa) * lpa;
                    }
                }
                exact_new_lp[idx] = static_cast<double>(lg[acts[src]]) - lse;
                exact_ent[idx]    = ent;
                old_lp[src]       = static_cast<float>(exact_new_lp[idx]);
            }
        }

        std::vector<float> part_gae(padded_params + 8u, 0.0f), part_vt(padded_params + 8u, 0.0f);
        CpuMinGruJob j{};
        j.obs           = obs16.data();
        j.h0_saved      = h0_16.data();
        j.actions       = acts.data();
        j.old_logprobs  = old_lp.data();
        j.old_values    = old_v.data();
        j.rewards       = rews.data();
        j.dones         = dones.data();
        j.masks         = masks.data();
        j.perm          = perm.data();
        j.weights       = static_cast<const float*>([net.weights_arena.buf contents]);
        j.T             = T;
        j.B_total       = B;
        j.MB_total      = MB;
        j.mb_offset     = 0u;
        j.seq_begin     = 0u;
        j.seq_end       = MB;
        j.contiguous    = 0u;
        j.obs_dim       = K;
        j.obs_dim_pad   = K;
        j.num_layers    = L;
        j.gae_recompute = 1u;
        j.clamp_rewards = 1u;
        j.gamma         = gamma;
        j.gae_lambda    = gae_lambda;
        j.padded_params = padded_params;
        j.w_enc_off     = static_cast<uint32_t>(net.W_enc.offset_bytes    >> 2u);
        j.b_enc_off     = static_cast<uint32_t>(net.b_enc.offset_bytes    >> 2u);
        for (uint32_t l = 0; l < L; ++l) {
            j.w_blk_off[l] = static_cast<uint32_t>(net.layers[l].W_blk.offset_bytes >> 2u);
            j.b_blk_off[l] = static_cast<uint32_t>(net.layers[l].b_blk.offset_bytes >> 2u);
        }
        j.w_act_off = static_cast<uint32_t>(net.W_actor.offset_bytes  >> 2u);
        j.b_act_off = static_cast<uint32_t>(net.b_actor.offset_bytes  >> 2u);
        j.w_crt_off = static_cast<uint32_t>(net.W_critic.offset_bytes >> 2u);
        j.b_crt_off = static_cast<uint32_t>(net.b_critic.offset_bytes >> 2u);
        j.pp        = pp;

        CpuMinGru pool(2u);
        // 1a. On-policy (pi == mu): V-Trace 1-lag must reduce identically to standard GAE!
        j.vtrace_lag = 0u; j.partial = part_gae.data(); pool.run(j);
        j.vtrace_lag = 1u; j.partial = part_vt.data();  pool.run(j);
        for (size_t i = 0; i < padded_params + 5u; ++i) {
            vt_onpol_diff = std::max(vt_onpol_diff, std::fabs(static_cast<double>(part_gae[i]) - part_vt[i]));
        }

        // 1b. Off-policy 1-lagged mu != pi (span both r_t < 1 where rho_bar < 1 and r_t > 1 where rho_bar == 1):
        for (uint32_t mb = 0; mb < MB; ++mb) {
            const uint32_t src_b = perm[mb];
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t idx   = t * MB + mb;
                const uint32_t src   = t * B + src_b;
                const double   shift = ((t + mb) & 1u) ? 1.15 : -0.85;  // +1.15 => r_t = e^-1.15 = 0.317 < 1!
                old_lp[src] = static_cast<float>(exact_new_lp[idx] + shift);
            }
        }
        j.vtrace_lag = 0u; j.partial = part_gae.data(); pool.run(j);
        j.vtrace_lag = 1u; j.partial = part_vt.data();  pool.run(j);
        vt_offpol_shift = std::fabs(static_cast<double>(part_gae[padded_params + 1u]) - part_vt[padded_params + 1u]) / N;

        // Independent FP64 Espeholt et al. (2018) V-Trace + PPO loss reference
        double ref_pg = 0.0, ref_vf = 0.0, ref_ent = 0.0, ref_kl = 0.0, ref_cf = 0.0;
        for (uint32_t mb = 0; mb < MB; ++mb) {
            const uint32_t src_b = perm[mb];
            double dv = 0.0;
            for (int ti = static_cast<int>(T) - 1; ti >= 0; --ti) {
                const uint32_t ut  = static_cast<uint32_t>(ti);
                const uint32_t idx = ut * MB + mb;
                const uint32_t src = ut * B + src_b;
                const double vc       = net.t_values.host_ptr[idx];
                const double log_r    = exact_new_lp[idx] - static_cast<double>(old_lp[src]);
                const double ratio    = std::exp(std::clamp(log_r, -20.0, 20.0));
                const double rho_bar  = std::min(1.0, ratio);
                double adv_t = 0.0, ret_t = vc;
                if (ti < static_cast<int>(T) - 1) {
                    const double rw    = std::clamp(static_cast<double>(rews[src]), -1.0, 1.0);
                    const double nt    = 1.0 - static_cast<double>(dones[src + B]);
                    const double vn    = net.t_values.host_ptr[idx + MB];
                    const double delta = rw + static_cast<double>(gamma) * vn * nt - vc;
                    const double trace = static_cast<double>(gamma) * static_cast<double>(gae_lambda) * nt * dv;
                    dv    = rho_bar * delta + rho_bar * trace;
                    adv_t = delta + trace;
                    ret_t = vc + dv;
                }
                const double pg1     = -adv_t * ratio;
                const double pg2     = -adv_t * std::clamp(ratio, 1.0 - pp.clip_coef, 1.0 + pp.clip_coef);
                const bool   pg_clip = std::fabs(ratio - 1.0) > pp.clip_coef;
                ref_pg  += (pg_clip && pg2 > pg1) ? pg2 : pg1;
                ref_vf  += 0.5 * (vc - ret_t) * (vc - ret_t);
                ref_ent += exact_ent[idx];
                ref_kl  += (ratio - 1.0) - log_r;
                ref_cf  += pg_clip ? 1.0 : 0.0;
            }
        }
        const double refs[5] = {ref_pg, ref_vf, ref_ent, ref_kl, ref_cf};
        for (uint32_t m = 0; m < 5u; ++m) {
            const double got = part_vt[padded_params + m];
            vt_ref64_rel = std::max(vt_ref64_rel, std::fabs(got - refs[m]) / std::max(1.0, std::fabs(refs[m])));
        }

        // 1c. CpuPpo (MLP H=64, L=1) V-Trace 1-lag critic target truncation check
        PufferNet mlp;
        mlp.init(ctx, K, 64u, 1u, ActionSpec::discrete(O), N, 1u, N, 202692ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MLP, false);
        mlp.sync_weights_to_fp16(ctx);
        const uint32_t mlp_pad = mlp.padded_param_count();
        std::vector<float> mlp_ret(N), mlp_adv(N), mlp_lp(N), mlp_ov(N, 0.0f);
        std::vector<int32_t> mlp_act(N);
        for (uint32_t i = 0; i < N; ++i) {
            mlp_act[i] = static_cast<int32_t>(i % O);
            mlp_adv[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 1.2f;
            mlp_ret[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 4.0f;
            mlp_lp[i]  = ((i & 1u) == 0u) ? -0.2f : -2.6f;  // mix of rho_bar < 1 and rho_bar == 1
        }
        PpoMetricsBuf met_host{};
        met_host.adv_mean    = 0.0f;
        met_host.adv_inv_std = 1.0f;
        FlashPpoParams fp_mlp{};
        fp_mlp.T             = 1u;
        fp_mlp.B_total       = N;
        fp_mlp.MB            = N;
        fp_mlp.obs_dim       = K;
        fp_mlp.obs_dim_pad   = K;
        fp_mlp.contiguous    = 1u;
        fp_mlp.padded_params = mlp_pad;
        fp_mlp.w_enc_off     = static_cast<uint32_t>(mlp.W_enc.offset_bytes           >> 2u);
        fp_mlp.b_enc_off     = static_cast<uint32_t>(mlp.b_enc.offset_bytes           >> 2u);
        fp_mlp.w_blk_off     = static_cast<uint32_t>(mlp.layers[0].W_blk.offset_bytes >> 2u);
        fp_mlp.b_blk_off     = static_cast<uint32_t>(mlp.layers[0].b_blk.offset_bytes >> 2u);
        fp_mlp.w_act_off     = static_cast<uint32_t>(mlp.W_actor.offset_bytes         >> 2u);
        fp_mlp.b_act_off     = static_cast<uint32_t>(mlp.b_actor.offset_bytes         >> 2u);
        fp_mlp.w_crt_off     = static_cast<uint32_t>(mlp.W_critic.offset_bytes        >> 2u);
        fp_mlp.b_crt_off     = static_cast<uint32_t>(mlp.b_critic.offset_bytes        >> 2u);
        PpoLossParams pp_mlp = pp;
        pp_mlp.use_action_mask = 0u;
        pp_mlp.clip_coef       = 100.0f;  // unclipped value loss -> exact v - v_target check

        std::vector<float> mlp_part_vt(mlp_pad + 8u, 0.0f), mlp_part_base(mlp_pad + 8u, 0.0f);
        CpuPpoJob cj{};
        cj.obs          = obs16.data();
        cj.actions      = mlp_act.data();
        cj.old_logprobs = mlp_lp.data();
        cj.old_values   = mlp_ov.data();
        cj.advantages   = mlp_adv.data();
        cj.returns      = mlp_ret.data();
        cj.weights      = static_cast<const float*>([mlp.weights_arena.buf contents]);
        cj.metrics      = &met_host;
        cj.fp           = fp_mlp;
        cj.pp           = pp_mlp;
        cj.hidden       = 64u;
        cj.n_begin      = 0u;
        cj.n_end        = N;

        CpuPpo cppo(1u);
        cj.vtrace_lag = 0u; cj.partial = mlp_part_base.data(); cppo.run(cj);
        cj.vtrace_lag = 1u; cj.partial = mlp_part_vt.data();   cppo.run(cj);
        // With rho_bar <= 1 (and strictly < 1 on even samples), V-Trace strictly shrinks critic MSE & |db_critic|!
        const double vf_base = mlp_part_base[mlp_pad + 1u], vf_vt = mlp_part_vt[mlp_pad + 1u];
        cpu_ppo_vt_rel = (vf_vt > 0.0 && vf_vt < vf_base * 0.85) ? 0.0 : 1.0;
    }

    // ------------------------------------------------------------------------
    // Check 2: Register RMSNorm Rollout vs JIT Megakernel vs Fast-Train Forward
    // ------------------------------------------------------------------------
    size_t rms_jit_act_diff = 0, rms_obs_bad_rows = 0;
    double rms_jit_val_err = 0.0, rms_train_val_err = 0.0;
    // Cover both intra-SIMD steps and state transfers across 2, 4 and 8 chunks.
    for (uint32_t T : {8u, 16u, 32u, 64u}) {
        constexpr uint32_t B = 64u, H = 32u, L = 4u, O = BREAKOUT_ACTIONS;
        constexpr uint32_t obs_dim = BREAKOUT_OBS_DIM, K = (obs_dim + 7u) & ~7u;  // multiple of 8 for can_fuse_rollout
        PufferNet net;
        net.init(ctx, K, H, L, ActionSpec::discrete(O), B, T, B, 202693ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false);
        net.obs_dim       = obs_dim;  // Breakout writes obs_dim cells into stride-K rows
        net.rms_norm      = true;
        net.fused_rollout = true;
        net.fused_scan    = true;
        net.fused_heads   = true;

        Pcg32 rng;
        pcg32_seed(&rng, 202694ULL, 19ULL);
        for (size_t i = 0; i < net.b_enc.numel; ++i) net.b_enc.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f;
        for (uint32_t l = 0; l < L; ++l) {
            for (size_t i = 0; i < net.layers[l].b_blk.numel; ++i)
                net.layers[l].b_blk.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f;
        }
        for (size_t i = 0; i < net.W_critic.numel; ++i) net.W_critic.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.6f;
        for (size_t i = 0; i < net.b_actor.numel; ++i)  net.b_actor.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.4f;
        net.b_critic.host_ptr[0] = 0.15f;
        net.sync_weights_to_fp16(ctx);

        id<MTLComputePipelineState> pso_mega = compile_jit_rollout_megakernel(
            ctx, JitMegaKind::MinGruSingleH32, EnvType::Breakout, "", K, L, O, T, false, false, false, true);
        if (!pso_mega) return report("vtrace_and_rmsnorm", false, "MinGruSingleH32 rms_norm JIT compile failed");

        struct Side {
            Arena  ar;
            Tensor states, rngs, stats, h_state, h_boot, obs, actions, lp, val, rew, dones, masks, boot, h0;
        } ref, jit, plain;
        for (Side* s : {&ref, &jit, &plain}) {
            s->ar.reg_bytes(s->states, static_cast<size_t>(B) * sizeof(BreakoutState));
            s->ar.reg_bytes(s->rngs,   static_cast<size_t>(B) * sizeof(Pcg32));
            s->ar.reg_bytes(s->stats,  sizeof(EpisodeStatsBuf));
            s->ar.reg(s->h_state, {L, B, H},      sizeof(half_t));
            s->ar.reg(s->h_boot,  {L, B, H},      sizeof(half_t));
            s->ar.reg(s->obs,     {T + 1u, B, K}, sizeof(half_t));
            s->ar.reg(s->actions, {T, B},         sizeof(int32_t));
            s->ar.reg(s->lp,      {T, B});
            s->ar.reg(s->val,     {T, B});
            s->ar.reg(s->rew,     {T, B});
            s->ar.reg(s->dones,   {T + 1u, B});
            s->ar.reg(s->masks,   {T + 1u, B, 1u}, sizeof(uint8_t));
            s->ar.reg(s->boot,    {B});
            s->ar.reg(s->h0,      {L, B, H}, sizeof(half_t));
            s->ar.finalize(ctx.device, "rms_jit_parity", false);
        }
        for (size_t i = 0; i < static_cast<size_t>(L) * B * H; ++i) {
            const half_t hv = static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f);
            ref.h_state.ptr<half_t>()[i]   = hv;
            jit.h_state.ptr<half_t>()[i]   = hv;
            plain.h_state.ptr<half_t>()[i] = hv;
        }
        const EnvKernelParams ep_init{B, obs_dim, K, 77777u, 0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        const EnvKernelParams ep_step{B, obs_dim, K, 0u,     0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        SampleParams sp_rng{};
        sp_rng.B = B; sp_rng.H = H; sp_rng.actor_out_dim = O; sp_rng.step_seed_lo = 77777u;
        for (Side* s : {&ref, &jit, &plain}) {
            std::memset(s->obs.raw_ptr, 0, s->obs.byte_size());
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:s->rngs.buf offset:s->rngs.offset_bytes atIndex:0];
                [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
                dispatch_1d(enc, ctx.pso("policy_rng_init"), B);
                [enc setBuffer:s->states.buf offset:s->states.offset_bytes atIndex:0];
                [enc setBuffer:s->obs.buf    offset:s->obs.offset_bytes    atIndex:1];
                [enc setBytes:&ep_init length:sizeof(ep_init) atIndex:2];
                dispatch_1d(enc, ctx.pso("env_breakout_init_f16"), B);
            });
            for (uint32_t b = 0; b < B; ++b) s->dones.host_ptr[b] = ((b % 5u) == 0u) ? 1.0f : 0.0f;
        }

        const size_t step_obs_bytes = static_cast<size_t>(B) * K * sizeof(half_t);
        const size_t h_stride       = static_cast<size_t>(B) * H * sizeof(half_t);
        auto run_rollout_side = [&](Side& s, bool use_rms_norm) {
            net.rms_norm = use_rms_norm;
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                uint32_t hc = L * B * H;
                [enc setBuffer:s.h_state.buf offset:s.h_state.offset_bytes atIndex:0];
                [enc setBuffer:s.h0.buf      offset:s.h0.offset_bytes      atIndex:1];
                [enc setBytes:&hc length:sizeof(hc) atIndex:2];
                dispatch_1d(enc, ctx.pso("copy_f16"), hc);
                for (uint32_t t = 0; t < T; ++t) {
                    const size_t f_off = static_cast<size_t>(t) * B * sizeof(float);
                    net.encode_rollout_mingru_fused_sample(
                        enc,
                        s.obs.buf,     s.obs.offset_bytes     + t * step_obs_bytes,
                        s.dones.buf,   s.dones.offset_bytes   + f_off,
                        s.h_state.buf, s.h_state.offset_bytes, h_stride,
                        s.h_state.buf, s.h_state.offset_bytes,
                        s.rngs.buf,    s.rngs.offset_bytes,
                        s.actions.buf, s.actions.offset_bytes + f_off,
                        s.lp.buf,      s.lp.offset_bytes      + f_off,
                        s.val.buf,     s.val.offset_bytes     + f_off,
                        s.masks.buf,   s.masks.offset_bytes   + t * B,
                        false, false, false);
                    [enc setBuffer:s.states.buf  offset:s.states.offset_bytes                                atIndex:0];
                    [enc setBuffer:s.actions.buf offset:s.actions.offset_bytes + f_off                       atIndex:1];
                    [enc setBuffer:s.obs.buf     offset:s.obs.offset_bytes     + (t + 1u) * step_obs_bytes   atIndex:2];
                    [enc setBuffer:s.rew.buf     offset:s.rew.offset_bytes     + f_off                       atIndex:3];
                    [enc setBuffer:s.dones.buf   offset:s.dones.offset_bytes   + (t + 1u) * B * sizeof(float) atIndex:4];
                    [enc setBuffer:s.stats.buf   offset:s.stats.offset_bytes                                 atIndex:5];
                    [enc setBytes:&ep_step length:sizeof(ep_step) atIndex:6];
                    dispatch_1d(enc, ctx.pso("env_breakout_step_f16"), B);
                }
                net.encode_rollout_mingru_fused_boot(
                    enc,
                    s.obs.buf,   s.obs.offset_bytes   + T * step_obs_bytes,
                    s.dones.buf, s.dones.offset_bytes + T * B * sizeof(float),
                    s.h_state.buf, s.h_state.offset_bytes, h_stride,
                    s.h_boot.buf,  s.h_boot.offset_bytes,
                    s.boot.buf,    s.boot.offset_bytes, false);
            });
        };
        run_rollout_side(plain, false);
        run_rollout_side(ref,   true);
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            encode_jit_megakernel_rollout(
                enc, pso_mega, JitMegaKind::MinGruSingleH32, net, nullptr,
                jit.states, jit.obs, jit.obs, T * step_obs_bytes,
                jit.actions, jit.lp, jit.val, jit.rew,
                jit.dones, jit.dones, T * B * sizeof(float),
                jit.masks, jit.masks, T * B,
                jit.boot, jit.rngs, jit.stats,
                jit.h_state, jit.h0, h_stride,
                ep_step, B, T, false, true, false, false);
        });

        double rms_effect_diff = 0.0;
        for (uint32_t i = 0; i < T * B; ++i) {
            if (!std::isfinite(ref.val.host_ptr[i]) || !std::isfinite(jit.val.host_ptr[i]) || !std::isfinite(plain.val.host_ptr[i]))
                return report("vtrace_and_rmsnorm", false, "non-finite rollout value");
            rms_effect_diff = std::max(rms_effect_diff, static_cast<double>(std::fabs(ref.val.host_ptr[i] - plain.val.host_ptr[i])));
            if (ref.actions.ptr<int32_t>()[i] != jit.actions.ptr<int32_t>()[i]) ++rms_jit_act_diff;
            rms_jit_val_err = std::max(rms_jit_val_err, static_cast<double>(std::fabs(ref.val.host_ptr[i] - jit.val.host_ptr[i])));
        }
        if (!(rms_effect_diff > 0.1)) return report("vtrace_and_rmsnorm", false, "RMSNorm had no measurable effect");
        for (uint32_t b = 0; b < B; ++b) {
            if (!std::isfinite(ref.boot.host_ptr[b]) || !std::isfinite(jit.boot.host_ptr[b]))
                return report("vtrace_and_rmsnorm", false, "non-finite bootstrap value");
            rms_jit_val_err = std::max(rms_jit_val_err, static_cast<double>(std::fabs(ref.boot.host_ptr[b] - jit.boot.host_ptr[b])));
        }

        // Every environment's last observation row must still describe its own final state. A row stride shorter than
        // the observation lets one environment write into the next one's row, and which write lands last is a race.
        constexpr double OBS_TOL = 1e-3;  // half-float rounding of values in [-1, 1]
        for (const Side* s : {&ref, &jit, &plain}) {
            for (uint32_t b = 0; b < B; ++b) {
                const BreakoutState& st = reinterpret_cast<const BreakoutState*>(s->states.raw_ptr)[b];
                const half_t* row       = reinterpret_cast<const half_t*>(s->obs.raw_ptr) + (static_cast<size_t>(T) * B + b) * K;
                const float want[5]     = {st.paddle_x, st.ball_x, st.ball_y, st.ball_vx * 40.0f, st.ball_vy * 40.0f};
                bool row_ok = true;
                for (uint32_t k = 0; k < 5u; ++k) row_ok = row_ok && std::fabs(static_cast<double>(row[k]) - want[k]) < OBS_TOL;
                for (uint32_t i = 0; i < BREAKOUT_BRICKS; ++i)
                    row_ok = row_ok && (row[5u + i] != static_cast<half_t>(0.0f)) == (st.bricks[i] != 0u);
                if (!row_ok) ++rms_obs_bad_rows;
            }
        }

        // Fast-Train Forward parity vs Rollout values with rms_norm=true
        std::memcpy(net.t_obs.raw_ptr,    ref.obs.raw_ptr, static_cast<size_t>(T) * B * K * sizeof(half_t));
        std::memcpy(net.t_h0_all.raw_ptr, ref.h0.raw_ptr,  static_cast<size_t>(L) * B * H * sizeof(half_t));
        Arena d_ar;
        Tensor mb_dones;
        d_ar.reg(mb_dones, {T, B});
        d_ar.finalize(ctx.device, "rms_mb_dones", false);
        std::memcpy(mb_dones.host_ptr, ref.dones.host_ptr, static_cast<size_t>(T) * B * sizeof(float));
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_train_forward_in_enc(enc, cmd, mb_dones, true);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        for (uint32_t i = 0; i < T * B; ++i) {
            const double denom = std::max(1.0, std::fabs(static_cast<double>(ref.val.host_ptr[i])));
            if (!std::isfinite(net.t_values.host_ptr[i]))
                return report("vtrace_and_rmsnorm", false, "non-finite training value");
            rms_train_val_err = std::max(rms_train_val_err,
                                         std::fabs(static_cast<double>(net.t_values.host_ptr[i]) - ref.val.host_ptr[i]) / denom);
        }
    }

    // ------------------------------------------------------------------------
    // Check 3: 4-Layer FlashMinGRU + CpuMinGru (SME2) vs FP64 Central FD64
    // ------------------------------------------------------------------------
    double rms_cpu_grad_rel = 0.0, rms_cpu_met_err = 0.0, rms_fd64_rel = 0.0;
    {
        constexpr uint32_t T = 8u, MB = 8u, N = T * MB, K = 16u, H = 32u, L = 4u, O = 3u;
        PufferNet net;
        net.init(ctx, K, H, L, ActionSpec::discrete(O), 0u, T, MB, 202695ULL, true, false, ConvSpec{}, false, 0u,
                 ARCH_MINGRU, false);
        net.rms_norm    = true;
        net.fused_scan  = true;
        net.fused_heads = true;

        Pcg32 rng;
        pcg32_seed(&rng, 202696ULL, 23ULL);
        for (size_t i = 0; i < net.W_enc.numel; ++i)    net.W_enc.host_ptr[i]    = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.45f;
        for (size_t i = 0; i < net.b_enc.numel; ++i)    net.b_enc.host_ptr[i]    = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        for (uint32_t l = 0; l < L; ++l) {
            for (size_t i = 0; i < net.layers[l].W_blk.numel; ++i)
                net.layers[l].W_blk.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.4f;
            for (size_t i = 0; i < net.layers[l].b_blk.numel; ++i)
                net.layers[l].b_blk.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.35f;
        }
        for (size_t i = 0; i < net.W_actor.numel; ++i)  net.W_actor.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f;
        for (size_t i = 0; i < net.b_actor.numel; ++i)  net.b_actor.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.3f;
        for (size_t i = 0; i < net.W_critic.numel; ++i) net.W_critic.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.5f;
        net.b_critic.host_ptr[0] = 0.2f;
        net.sync_weights_to_fp16(ctx);

        Arena  ar;
        Tensor dones_t, act_t, lp_t, val_t, adv_t, ret_t, mask_t, met_t;
        ar.reg(dones_t, {T + 1u, MB});
        ar.reg(act_t,   {N}, sizeof(int32_t));
        ar.reg(lp_t,    {N});
        ar.reg(val_t,   {N});
        ar.reg(adv_t,   {N});
        ar.reg(ret_t,   {N});
        ar.reg(mask_t,  {N, O}, sizeof(uint8_t));
        ar.reg(met_t,   {static_cast<uint32_t>(sizeof(PpoMetricsBuf) / sizeof(float))});
        ar.finalize(ctx.device, "rms_fd64_ar", false);

        for (size_t i = 0; i < static_cast<size_t>(N) * K; ++i)
            net.t_obs.ptr<half_t>()[i] = static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.9f);
        for (size_t i = 0; i < static_cast<size_t>(L) * MB * H; ++i)
            net.t_h0_all.ptr<half_t>()[i] = static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.45f);
        for (uint32_t i = 0; i < (T + 1u) * MB; ++i)
            dones_t.host_ptr[i] = (pcg32_uniform(&rng) < 0.15f) ? 1.0f : 0.0f;
        for (uint32_t i = 0; i < N; ++i) {
            act_t.ptr<int32_t>()[i] = static_cast<int32_t>(i % O);
            lp_t.host_ptr[i]        = -1.1f;
            val_t.host_ptr[i]       = 0.0f;
            adv_t.host_ptr[i]       = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 1.5f;
            ret_t.host_ptr[i]       = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 2.5f;
        }
        std::memset(mask_t.raw_ptr, 1, static_cast<size_t>(N) * O);
        met_t.ptr<PpoMetricsBuf>()->adv_mean    = 0.0f;
        met_t.ptr<PpoMetricsBuf>()->adv_inv_std = 1.0f;

        PpoLossParams pp{};
        pp.N               = N;
        pp.actor_out_dim   = O;
        pp.actor_out_pad   = net.actor_out_pad;
        pp.normalize_adv   = 0u;
        pp.action_type     = ACT_DISCRETE;
        pp.action_branches = 1u;
        pp.use_action_mask = 0u;
        pp.use_symlog      = 0u;
        pp.clip_coef       = 10.0f;   // interior smooth region for exact C^inf FD64 derivative check
        pp.vf_clip_coef    = 100.0f;
        pp.vf_coef         = 0.5f;
        pp.ent_coef        = 0.02f;
        pp.grad_scale      = 1.0f;
        pp.branch_sizes[0] = O;

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            net.encode_train_forward_in_enc(enc, cmd, dones_t, true);
            net.encode_fused_heads_ppo_loss_bwd(enc, act_t, lp_t, val_t, adv_t, ret_t, mask_t,
                                                met_t.buf, met_t.offset_bytes, pp, false);
            net.encode_train_backward_in_enc(enc, cmd, dones_t, true);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        // 3a. CpuMinGru (SME2 + NEON, rms_norm=1) parity against 4-layer FlashMinGRU GPU gradients
        const uint32_t padded_params = net.padded_param_count();
        std::vector<float> cpu_part(padded_params + 8u, 0.0f);
        CpuMinGruJob cj{};
        cj.obs           = reinterpret_cast<const uint16_t*>(net.t_obs.raw_ptr);
        cj.h0_saved      = reinterpret_cast<const uint16_t*>(net.t_h0_all.raw_ptr);
        cj.actions       = act_t.raw_ptr;
        cj.old_logprobs  = lp_t.host_ptr;
        cj.old_values    = val_t.host_ptr;
        cj.dones         = dones_t.host_ptr;
        cj.advantages    = adv_t.host_ptr;
        cj.returns       = ret_t.host_ptr;
        cj.weights       = static_cast<const float*>([net.weights_arena.buf contents]);
        cj.T             = T;
        cj.B_total       = MB;
        cj.MB_total      = MB;
        cj.seq_begin     = 0u;
        cj.seq_end       = MB;
        cj.contiguous    = 1u;
        cj.obs_dim       = K;
        cj.obs_dim_pad   = K;
        cj.num_layers    = L;
        cj.gae_recompute = 0u;
        cj.rms_norm      = 1u;
        cj.padded_params = padded_params;
        cj.w_enc_off     = static_cast<uint32_t>(net.W_enc.offset_bytes    >> 2u);
        cj.b_enc_off     = static_cast<uint32_t>(net.b_enc.offset_bytes    >> 2u);
        for (uint32_t l = 0; l < L; ++l) {
            cj.w_blk_off[l] = static_cast<uint32_t>(net.layers[l].W_blk.offset_bytes >> 2u);
            cj.b_blk_off[l] = static_cast<uint32_t>(net.layers[l].b_blk.offset_bytes >> 2u);
        }
        cj.w_act_off = static_cast<uint32_t>(net.W_actor.offset_bytes  >> 2u);
        cj.b_act_off = static_cast<uint32_t>(net.b_actor.offset_bytes  >> 2u);
        cj.w_crt_off = static_cast<uint32_t>(net.W_critic.offset_bytes >> 2u);
        cj.b_crt_off = static_cast<uint32_t>(net.b_critic.offset_bytes >> 2u);
        cj.pp        = pp;
        cj.partial   = cpu_part.data();

        CpuMinGru pool(2u);
        pool.run(cj);

        const float inv_n = 1.0f / static_cast<float>(N);
        const PpoMetricsBuf* mg = met_t.ptr<PpoMetricsBuf>();
        for (uint32_t m = 0; m < 5u; ++m) {
            rms_cpu_met_err = std::max(rms_cpu_met_err,
                                       std::fabs(static_cast<double>((&mg->pg_loss)[m]) - cpu_part[padded_params + m] * inv_n));
        }

        struct Span { const float* gpu; uint32_t off; size_t n; };
        std::vector<Span> spans = {
            {net.dW_enc.host_ptr,    cj.w_enc_off, static_cast<size_t>(H) * K},
            {net.db_enc.host_ptr,    cj.b_enc_off, H},
            {net.dW_actor.host_ptr,  cj.w_act_off, static_cast<size_t>(O) * H},
            {net.db_actor.host_ptr,  cj.b_act_off, O},
            {net.dW_critic.host_ptr, cj.w_crt_off, H},
            {net.db_critic.host_ptr, cj.b_crt_off, 1u},
        };
        for (uint32_t l = 0; l < L; ++l) {
            spans.push_back({net.d_layers[l].W_blk.host_ptr, cj.w_blk_off[l], static_cast<size_t>(3u * H) * H});
            spans.push_back({net.d_layers[l].b_blk.host_ptr, cj.b_blk_off[l], 3u * H});
        }
        for (const auto& sp : spans) {
            double max_e = 0.0, max_m = 0.0;
            for (size_t i = 0; i < sp.n; ++i) {
                const double g_val = sp.gpu[i];
                const double c_val = static_cast<double>(cpu_part[sp.off + i]) * inv_n;
                max_e = std::max(max_e, std::fabs(g_val - c_val));
                max_m = std::max(max_m, std::fabs(g_val));
            }
            rms_cpu_grad_rel = std::max(rms_cpu_grad_rel, max_e / std::max(1e-3, max_m));
        }

        // 3b. Unquantized FP64 Central Finite-Difference (FD64) gradcheck across ALL 4 layers + encoder + heads!
        const auto* w16_base = static_cast<const half_t*>([net.weights_f16_arena.buf contents]);
        const auto* wf32     = static_cast<const float*>([net.weights_arena.buf contents]);
        std::vector<double> w64(padded_params, 0.0);
        auto copy16 = [&](uint32_t off, size_t n) {
            for (size_t i = 0; i < n; ++i) w64[off + i] = static_cast<double>(w16_base[off + i]);
        };
        auto copy32 = [&](uint32_t off, size_t n) {
            for (size_t i = 0; i < n; ++i) w64[off + i] = static_cast<double>(wf32[off + i]);
        };
        copy16(cj.w_enc_off, static_cast<size_t>(H) * K);
        copy32(cj.b_enc_off, H);
        for (uint32_t l = 0; l < L; ++l) {
            copy16(cj.w_blk_off[l], static_cast<size_t>(3u * H) * H);
            copy32(cj.b_blk_off[l], 3u * H);
        }
        copy16(cj.w_act_off, static_cast<size_t>(O) * H);
        copy32(cj.b_act_off, O);
        copy16(cj.w_crt_off, H);
        copy32(cj.b_crt_off, 1u);

        auto eval_loss64 = [&](const std::vector<double>& P) -> double {
            double h_cur[MB][H];
            double x_cur[N][H];
            // Encoder: SiLU(obs @ W_enc^T + b_enc)
            for (uint32_t n = 0; n < N; ++n) {
                const half_t* o = net.t_obs.ptr<half_t>() + static_cast<size_t>(n) * K;
                for (uint32_t c = 0; c < H; ++c) {
                    double acc = P[cj.b_enc_off + c];
                    const double* wr = P.data() + cj.w_enc_off + static_cast<size_t>(c) * K;
                    for (uint32_t k = 0; k < K; ++k) acc += static_cast<double>(o[k]) * wr[k];
                    x_cur[n][c] = acc / (1.0 + std::exp(-acc));
                }
            }
            // L=4 MinGRU + Highway + Post-Highway RMSNorm layers
            for (uint32_t l = 0; l < L; ++l) {
                for (uint32_t b = 0; b < MB; ++b) {
                    const half_t* h0p = net.t_h0_all.ptr<half_t>() + (static_cast<size_t>(l) * MB + b) * H;
                    for (uint32_t c = 0; c < H; ++c) h_cur[b][c] = static_cast<double>(h0p[c]);
                }
                const double* Wb = P.data() + cj.w_blk_off[l];
                const double* bb = P.data() + cj.b_blk_off[l];
                for (uint32_t t = 0; t < T; ++t) {
                    for (uint32_t b = 0; b < MB; ++b) {
                        const uint32_t n   = t * MB + b;
                        const bool     rst = dones_t.host_ptr[n] != 0.0f;
                        double u[H], ss = 0.0;
                        for (uint32_t c = 0; c < H; ++c) {
                            double pz = bb[c], ph = bb[H + c], pg = bb[2u * H + c];
                            for (uint32_t k = 0; k < H; ++k) {
                                const double xk = x_cur[n][k];
                                pz += xk * Wb[static_cast<size_t>(c) * H + k];
                                ph += xk * Wb[static_cast<size_t>(H + c) * H + k];
                                pg += xk * Wb[static_cast<size_t>(2u * H + c) * H + k];
                            }
                            const double z  = 1.0 / (1.0 + std::exp(-pz));
                            const double ht = std::tanh(ph);
                            const double g  = 1.0 / (1.0 + std::exp(-pg));
                            const double hp = rst ? 0.0 : h_cur[b][c];
                            const double hn = (1.0 - z) * hp + z * ht;
                            h_cur[b][c] = hn;
                            u[c] = g * hn + (1.0 - g) * x_cur[n][c];
                            ss  += u[c] * u[c];
                        }
                        const double inv_rms = 1.0 / std::sqrt(ss * (1.0 / 32.0) + 1e-5);
                        for (uint32_t c = 0; c < H; ++c) x_cur[n][c] = u[c] * inv_rms;
                    }
                }
            }
            // Actor + Critic heads + PPO loss (averaged over N)
            double total_loss = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                double lg[O];
                double max_l = -1e30;
                for (uint32_t a = 0; a < O; ++a) {
                    double s = P[cj.b_act_off + a];
                    const double* wa = P.data() + cj.w_act_off + static_cast<size_t>(a) * H;
                    for (uint32_t c = 0; c < H; ++c) s += x_cur[n][c] * wa[c];
                    lg[a] = s;
                    max_l = std::max(max_l, s);
                }
                double sum_e = 0.0;
                for (uint32_t a = 0; a < O; ++a) sum_e += std::exp(lg[a] - max_l);
                const double lse = max_l + std::log(sum_e);
                double ent = 0.0;
                for (uint32_t a = 0; a < O; ++a) {
                    const double lpa = lg[a] - lse;
                    ent -= std::exp(lpa) * lpa;
                }
                const double new_lp = lg[act_t.ptr<int32_t>()[n]] - lse;
                const double ratio  = std::exp(new_lp - static_cast<double>(lp_t.host_ptr[n]));
                const double pg_l   = -static_cast<double>(adv_t.host_ptr[n]) * ratio;

                double v = P[cj.b_crt_off];
                const double* wc = P.data() + cj.w_crt_off;
                for (uint32_t c = 0; c < H; ++c) v += x_cur[n][c] * wc[c];
                const double vd   = v - static_cast<double>(ret_t.host_ptr[n]);
                const double vf_l = 0.5 * static_cast<double>(pp.vf_coef) * vd * vd;

                total_loss += pg_l + vf_l - static_cast<double>(pp.ent_coef) * ent;
            }
            return total_loss / static_cast<double>(N);
        };

        // Check 8 scattered entries per parameter tensor (112 scalar parameters across encoder, all 4 blocks, heads)
        constexpr double eps = 1e-5;
        for (const auto& sp : spans) {
            const size_t picks = std::min<size_t>(8u, sp.n);
            double max_e = 0.0, max_m = 0.0;
            for (size_t k = 0; k < picks; ++k) {
                const size_t idx = (k * 97u + 3u) % sp.n;
                const double orig = w64[sp.off + idx];
                w64[sp.off + idx] = orig + eps;
                const double lp_v = eval_loss64(w64);
                w64[sp.off + idx] = orig - eps;
                const double lm_v = eval_loss64(w64);
                w64[sp.off + idx] = orig;
                const double fd   = (lp_v - lm_v) / (2.0 * eps);
                const double got  = sp.gpu[idx];
                max_e = std::max(max_e, std::fabs(got - fd));
                max_m = std::max(max_m, std::fabs(fd));
            }
            rms_fd64_rel = std::max(rms_fd64_rel, max_e / std::max(5e-3, max_m));
        }
    }

    char detail[240];
    std::snprintf(detail, sizeof(detail),
                  "vt: on=%.1e shift=%.2f ref=%.1e ppo=%.0f | rms: obs=%zu jit=%zu/%.1e fwd=%.1e cpu=%.1e fd64=%.1e",
                  vt_onpol_diff, vt_offpol_shift, vt_ref64_rel, cpu_ppo_vt_rel,
                  rms_obs_bad_rows, rms_jit_act_diff, rms_jit_val_err, rms_train_val_err, rms_cpu_grad_rel, rms_fd64_rel);
    const bool ok = vt_onpol_diff < 1e-5 && vt_offpol_shift > 1e-2 && vt_ref64_rel < 1e-4 && cpu_ppo_vt_rel == 0.0 &&
                    rms_obs_bad_rows == 0u && rms_jit_act_diff == 0u && rms_jit_val_err < 2e-3 &&
                    rms_train_val_err < 3e-3 && rms_cpu_grad_rel < 5e-3 && rms_cpu_met_err < 1e-3 &&
                    rms_fd64_rel < 2e-2;
    return report("vtrace_and_rmsnorm", ok, detail);
}

bool test_round4_flash_zero_gather(const MetalCtx& ctx) {
    // 1. Zero-gather mingru_flash_fwd_heads_h32_f16 + 512-thread bwd + sgm_32x128_dw_db_gather_f16
    //    (with t_obs poisoned to NaN to prove skip_obs_write=1 bypasses t_obs completely!)
    //    + 8-thread Hybrid 2-ticket SME2 + zero-pack NEON CpuMinGru with adv_norm (adv_mean != 0, adv_inv_std != 1)
    double max_grad_rel = 0.0, max_met_err = 0.0, cpu_norm_grad_rel = 0.0, cpu_norm_met_err = 0.0;
    {
        constexpr uint32_t T = 32u, B = 32u, MB = 16u, N_mb = T * MB, obs_dim = 118u, K = 120u, H = 32u, L = 4u, O = 3u;
        // Compare the flash and ordinary training paths with GAE, without it, and with GAE plus RMSNorm.
        for (int mode = 0; mode < 3; ++mode) {
            const bool do_gae = (mode != 1);
            PufferNet net_ref, net_zg;
            net_ref.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), 0u, T, MB, 202701ULL, true, false, ConvSpec{},
                         false, 0u, ARCH_MINGRU, false);
            net_zg.init(ctx, obs_dim, H, L, ActionSpec::discrete(O), 0u, T, MB, 202701ULL, true, false, ConvSpec{},
                        false, 0u, ARCH_MINGRU, false);
            for (PufferNet* n : {&net_ref, &net_zg}) {
                n->fused_scan  = true;
                n->fused_heads = true;
                n->rms_norm    = (mode == 2);
            }

            Pcg32 rng;
            pcg32_seed(&rng, 202702ULL + static_cast<uint64_t>(mode), 31ULL);
            for (size_t i = 0; i < net_ref.b_enc.numel; ++i)
                net_ref.b_enc.host_ptr[i] = net_zg.b_enc.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.25f;
            for (uint32_t l = 0; l < L; ++l) {
                for (size_t i = 0; i < net_ref.layers[l].b_blk.numel; ++i)
                    net_ref.layers[l].b_blk.host_ptr[i] = net_zg.layers[l].b_blk.host_ptr[i] =
                        (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.25f;
            }
            net_ref.b_critic.host_ptr[0] = net_zg.b_critic.host_ptr[0] = 0.12f;
            net_ref.sync_weights_to_fp16(ctx);
            net_zg.sync_weights_to_fp16(ctx);

            Arena ar;
            Tensor sl_obs, sl_dones, sl_rew, sl_h0, sl_act, sl_lp, sl_val, sl_adv, sl_ret, sl_masks, perm;
            Tensor mb_act, mb_lp, mb_val, mb_dones, mb_adv, mb_ret, mb_masks, met_ref, met_zg;
            ar.reg(sl_obs,   {T, B, K}, sizeof(half_t));
            ar.reg(sl_dones, {T + 1u, B});
            ar.reg(sl_rew,   {T, B});
            ar.reg(sl_h0,    {L, B, H}, sizeof(half_t));
            ar.reg(sl_act,   {T, B}, sizeof(int32_t));
            ar.reg(sl_lp,    {T, B});
            ar.reg(sl_val,   {T, B});
            ar.reg(sl_adv,   {T, B});
            ar.reg(sl_ret,   {T, B});
            ar.reg(sl_masks, {T, B, O}, sizeof(uint8_t));
            ar.reg(perm,     {B}, sizeof(uint32_t));
            ar.reg(mb_act,   {N_mb}, sizeof(int32_t));
            ar.reg(mb_lp,    {N_mb});
            ar.reg(mb_val,   {N_mb});
            ar.reg(mb_dones, {N_mb});
            ar.reg(mb_adv,   {N_mb});
            ar.reg(mb_ret,   {N_mb});
            ar.reg(mb_masks, {N_mb, O}, sizeof(uint8_t));
            ar.reg_bytes(met_ref, sizeof(PpoMetricsBuf));
            ar.reg_bytes(met_zg,  sizeof(PpoMetricsBuf));
            ar.finalize(ctx.device, "r4_zg_test", false);

            std::vector<uint32_t> pv(B);
            for (uint32_t b = 0; b < B; ++b) pv[b] = b;
            for (uint32_t b = B - 1u; b > 0u; --b) {
                const uint32_t j = pcg32_next(&rng) % (b + 1u);
                std::swap(pv[b], pv[j]);
            }
            for (uint32_t b = 0; b < B; ++b) perm.u32_ptr()[b] = pv[b];

            for (uint32_t r = 0; r < T * B; ++r) {
                for (uint32_t c = 0; c < obs_dim; ++c)
                    sl_obs.ptr<half_t>()[r * K + c] = static_cast<half_t>(pcg32_uniform(&rng) * 2.0f - 1.0f);
                for (uint32_t c = obs_dim; c < K; ++c)
                    sl_obs.ptr<half_t>()[r * K + c] = static_cast<half_t>(0.0f);
                sl_rew.host_ptr[r]       = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 2.5f;
                sl_act.ptr<int32_t>()[r] = static_cast<int32_t>(pcg32_next(&rng) % O);
                sl_lp.host_ptr[r]        = -1.1f + pcg32_uniform(&rng) * 0.3f;
                sl_val.host_ptr[r]       = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 1.2f;
                sl_adv.host_ptr[r]       = (pcg32_uniform(&rng) * 2.0f - 0.5f) * 2.0f;
                sl_ret.host_ptr[r]       = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 2.5f;
                for (uint32_t a = 0; a < O; ++a) sl_masks.u8_ptr()[r * O + a] = 1u;
                sl_masks.u8_ptr()[r * O + ((sl_act.ptr<int32_t>()[r] + 1) % O)] = 0u;
            }
            for (uint32_t i = 0; i < (T + 1u) * B; ++i)
                sl_dones.host_ptr[i] = (pcg32_uniform(&rng) < 0.12f) ? 1.0f : 0.0f;
            for (size_t i = 0; i < static_cast<size_t>(L) * B * H; ++i)
                sl_h0.ptr<half_t>()[i] = static_cast<half_t>((pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.35f);

            const uint32_t mb_off = MB;  // test non-zero minibatch offset inside perm!
            const float adv_mean    = do_gae ? 0.0f : 0.37f;
            const float adv_inv_std = do_gae ? 1.0f : 0.73f;
            met_ref.ptr<PpoMetricsBuf>()->adv_mean    = adv_mean;
            met_ref.ptr<PpoMetricsBuf>()->adv_inv_std = adv_inv_std;
            met_zg.ptr<PpoMetricsBuf>()->adv_mean     = adv_mean;
            met_zg.ptr<PpoMetricsBuf>()->adv_inv_std  = adv_inv_std;

            // Poison net_zg.t_obs with 0x7E00 (FP16 NaN) to verify skip_obs_write=1 never writes or reads t_obs!
            uint16_t* zg_obs_u16 = reinterpret_cast<uint16_t*>(net_zg.t_obs.raw_ptr);
            for (size_t i = 0; i < net_zg.t_obs.numel; ++i) zg_obs_u16[i] = 0x7E00u;

            PpoLossParams pp{};
            pp.N               = N_mb;
            pp.actor_out_dim   = O;
            pp.actor_out_pad   = net_ref.actor_out_pad;
            pp.normalize_adv   = do_gae ? 0u : 1u;
            pp.action_type     = ACT_DISCRETE;
            pp.action_branches = 1u;
            pp.use_action_mask = 1u;
            pp.clip_coef       = 0.25f;
            pp.vf_clip_coef    = 0.5f;
            pp.vf_coef         = 0.5f;
            pp.ent_coef        = 0.01f;
            pp.grad_scale      = 1.0f;
            pp.branch_sizes[0] = O;

            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];

                const GatherParams gp{T, B, MB, obs_dim, K, H, L, mb_off, 1u, 0u, O, do_gae ? 1u : 0u};
                [enc setBuffer:sl_obs.buf              offset:sl_obs.offset_bytes              atIndex:0];
                [enc setBuffer:perm.buf                offset:perm.offset_bytes                atIndex:1];
                [enc setBuffer:net_ref.t_obs.buf       offset:net_ref.t_obs.offset_bytes       atIndex:2];
                [enc setBuffer:net_ref.rms_mean.buf    offset:net_ref.rms_mean.offset_bytes    atIndex:3];
                [enc setBuffer:net_ref.rms_inv_std.buf offset:net_ref.rms_inv_std.offset_bytes atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                dispatch_1d(enc, ctx.pso("gather_minibatch_obs_f16"), N_mb * (K >> 2u));

                [enc setBuffer:sl_act.buf   offset:sl_act.offset_bytes   atIndex:0];
                [enc setBuffer:sl_lp.buf    offset:sl_lp.offset_bytes    atIndex:1];
                [enc setBuffer:sl_val.buf   offset:sl_val.offset_bytes   atIndex:2];
                [enc setBuffer:sl_dones.buf offset:sl_dones.offset_bytes atIndex:3];
                [enc setBuffer:sl_adv.buf   offset:sl_adv.offset_bytes   atIndex:4];
                [enc setBuffer:sl_ret.buf   offset:sl_ret.offset_bytes   atIndex:5];
                [enc setBuffer:perm.buf     offset:perm.offset_bytes     atIndex:6];
                [enc setBuffer:mb_act.buf   offset:mb_act.offset_bytes   atIndex:7];
                [enc setBuffer:mb_lp.buf    offset:mb_lp.offset_bytes    atIndex:8];
                [enc setBuffer:mb_val.buf   offset:mb_val.offset_bytes   atIndex:9];
                [enc setBuffer:mb_dones.buf offset:mb_dones.offset_bytes atIndex:10];
                [enc setBuffer:mb_adv.buf   offset:mb_adv.offset_bytes   atIndex:11];
                [enc setBuffer:mb_ret.buf   offset:mb_ret.offset_bytes   atIndex:12];
                [enc setBytes:&gp length:sizeof(gp) atIndex:13];
                dispatch_1d(enc, ctx.pso("gather_minibatch_scalars"), N_mb);

                [enc setBuffer:sl_h0.buf                offset:sl_h0.offset_bytes                atIndex:0];
                [enc setBuffer:perm.buf                 offset:perm.offset_bytes                 atIndex:1];
                [enc setBuffer:net_ref.t_h0_all.buf     offset:net_ref.t_h0_all.offset_bytes     atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                dispatch_1d(enc, ctx.pso("gather_minibatch_h0_f16"), L * MB * (H >> 2u));

                [enc setBuffer:sl_masks.buf offset:sl_masks.offset_bytes atIndex:0];
                [enc setBuffer:perm.buf     offset:perm.offset_bytes     atIndex:1];
                [enc setBuffer:mb_masks.buf offset:mb_masks.offset_bytes atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                dispatch_1d(enc, ctx.pso("gather_minibatch_masks"), N_mb * O);

                if (do_gae) {
                    net_ref.fused_gae_source = {
                        sl_rew.buf, sl_rew.offset_bytes,
                        mb_adv.buf, mb_adv.offset_bytes,
                        mb_ret.buf, mb_ret.offset_bytes,
                        perm.buf,   perm.offset_bytes + mb_off * sizeof(uint32_t),
                        B,          false, true, 0.99f, 0.95f
                    };
                }
                net_ref.encode_train_forward_in_enc(enc, cmd, mb_dones, true);
                net_ref.fused_gae_source = {};
                net_ref.encode_fused_heads_ppo_loss_bwd(enc, mb_act, mb_lp, mb_val, mb_adv, mb_ret, mb_masks,
                                                        met_ref.buf, met_ref.offset_bytes, pp, false);
                net_ref.encode_train_backward_in_enc(enc, cmd, mb_dones, true);

                // Zero-Gather Fused Round 4 Path
                net_zg.fused_zero_gather = {
                    sl_obs.buf,   sl_obs.offset_bytes,
                    sl_dones.buf, sl_dones.offset_bytes,
                    sl_h0.buf,    sl_h0.offset_bytes,
                    perm.buf,     perm.offset_bytes + mb_off * sizeof(uint32_t),
                    B,            false
                };
                net_zg.encode_flash_fwd_heads_ppo(
                    enc, sl_dones, sl_rew, sl_h0, sl_act, sl_lp, sl_val, sl_masks,
                    sl_adv, sl_ret, met_zg.buf, met_zg.offset_bytes, pp,
                    do_gae, true, 0.99f, 0.95f
                );
                net_zg.encode_train_backward_in_enc(enc, cmd, sl_dones, true);
                net_zg.fused_zero_gather = {};

                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
            }

            const uint32_t P = net_ref.padded_param_count();
            const float* gr = static_cast<const float*>([net_ref.grads_arena.buf contents]);
            const float* gz = static_cast<const float*>([net_zg.grads_arena.buf contents]);
            double diff_sq = 0.0, ref_sq = 0.0;
            for (uint32_t i = 0; i < P; ++i) {
                if (!std::isfinite(gz[i])) return report("round4_flash_zero_gath", false, "non-finite zero-gather grad");
                const double d = static_cast<double>(gz[i]) - static_cast<double>(gr[i]);
                diff_sq += d * d;
                ref_sq  += static_cast<double>(gr[i]) * static_cast<double>(gr[i]);
            }
            max_grad_rel = std::max(max_grad_rel, std::sqrt(diff_sq / std::max(1e-12, ref_sq)));

            const PpoMetricsBuf* mr = met_ref.ptr<PpoMetricsBuf>();
            const PpoMetricsBuf* mz = met_zg.ptr<PpoMetricsBuf>();
            for (uint32_t m = 0; m < 5u; ++m) {
                max_met_err = std::max(max_met_err, std::fabs(static_cast<double>((&mr->pg_loss)[m]) - (&mz->pg_loss)[m]));
            }

            // Mode 1: verify 8-thread Hybrid 2-ticket SME2 + overflow zero-pack NEON CpuMinGru with adv_norm!
            if (!do_gae) {
                std::vector<float> cpu_part(P + 8u, 0.0f);
                CpuMinGruJob cj{};
                cj.obs          = reinterpret_cast<const uint16_t*>(sl_obs.raw_ptr);
                cj.h0_saved     = reinterpret_cast<const uint16_t*>(sl_h0.raw_ptr);
                cj.actions      = sl_act.raw_ptr;
                cj.old_logprobs = sl_lp.host_ptr;
                cj.old_values   = sl_val.host_ptr;
                cj.dones        = sl_dones.host_ptr;
                cj.advantages   = sl_adv.host_ptr;
                cj.returns      = sl_ret.host_ptr;
                cj.masks        = sl_masks.u8_ptr();
                cj.perm         = perm.u32_ptr();
                cj.weights      = static_cast<const float*>([net_ref.weights_arena.buf contents]);
                cj.metrics      = mr;
                cj.T            = T;
                cj.B_total      = B;
                cj.MB_total     = MB;
                cj.mb_offset    = mb_off;
                cj.seq_begin    = 0u;
                cj.seq_end      = MB;
                cj.obs_dim      = obs_dim;
                cj.obs_dim_pad  = K;
                cj.num_layers   = L;
                cj.padded_params = P;
                cj.w_enc_off    = static_cast<uint32_t>(net_ref.W_enc.offset_bytes >> 2u);
                cj.b_enc_off    = static_cast<uint32_t>(net_ref.b_enc.offset_bytes >> 2u);
                for (uint32_t l = 0; l < L; ++l) {
                    cj.w_blk_off[l] = static_cast<uint32_t>(net_ref.layers[l].W_blk.offset_bytes >> 2u);
                    cj.b_blk_off[l] = static_cast<uint32_t>(net_ref.layers[l].b_blk.offset_bytes >> 2u);
                }
                cj.w_act_off = static_cast<uint32_t>(net_ref.W_actor.offset_bytes  >> 2u);
                cj.b_act_off = static_cast<uint32_t>(net_ref.b_actor.offset_bytes  >> 2u);
                cj.w_crt_off = static_cast<uint32_t>(net_ref.W_critic.offset_bytes >> 2u);
                cj.b_crt_off = static_cast<uint32_t>(net_ref.b_critic.offset_bytes >> 2u);
                cj.pp        = pp;
                cj.partial   = cpu_part.data();

                CpuMinGru pool(7u, 2u);  // 8 concurrent threads (caller + 7 workers) -> forces 2 SME2 + 6 NEON!
                pool.run(cj);

                const double inv_n = 1.0 / static_cast<double>(N_mb);
                double cd_sq = 0.0;
                for (uint32_t i = 0; i < P; ++i) {
                    const double d = static_cast<double>(cpu_part[i]) * inv_n - static_cast<double>(gr[i]);
                    cd_sq += d * d;
                }
                cpu_norm_grad_rel = std::sqrt(cd_sq / std::max(1e-12, ref_sq));
                for (uint32_t m = 0; m < 5u; ++m) {
                    cpu_norm_met_err = std::max(cpu_norm_met_err,
                                                std::fabs(static_cast<double>(cpu_part[P + m]) * inv_n - (&mr->pg_loss)[m]));
                }
            }
        }
    }

    // 2. adamw_fused_clip_step_f16_trans bit-exactness vs sync_weights_to_fp16 + zc_next 2-slot JIT boundary check
    size_t trans_half_diffs = 0, zc_act_diffs = 0;
    double zc_boot_err = 0.0;
    {
        PufferNet net_a, net_b;
        net_a.init(ctx, 18u, 64u, 1u, ActionSpec::discrete(5u), 64u, 8u, 64u, 202710ULL, true, false, ConvSpec{},
                   false, 0u, ARCH_MLP, false);
        net_b.init(ctx, 18u, 64u, 1u, ActionSpec::discrete(5u), 64u, 8u, 64u, 202710ULL, true, false, ConvSpec{},
                   false, 0u, ARCH_MLP, false);
        const uint32_t P = net_a.padded_param_count();
        Pcg32 rng;
        pcg32_seed(&rng, 202711ULL, 5ULL);
        float* ga = static_cast<float*>([net_a.grads_arena.buf contents]);
        for (uint32_t i = 0; i < P; ++i) ga[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.1f;

        Arena ar;
        Tensor norm_p, met_t;
        ar.reg(norm_p, {128u});
        ar.reg_bytes(met_t, sizeof(PpoMetricsBuf));
        ar.finalize(ctx.device, "r4_trans_test", false);

        const AdamWParams ap{P, 128u, 1e-3f, 0.9f, 0.999f, 1e-5f, 1e-4f, 0.5f, 10.0f, 1000.0f};
        const FlashTransParams tp{
            P,
            static_cast<uint32_t>(net_a.W_enc.offset_bytes >> 2u),
            net_a.enc_in_pad,
            static_cast<uint32_t>(net_a.layers[0].W_blk.offset_bytes >> 2u),
            net_a.w_enc_t_f16_off,
            net_a.w_blk_t_f16_off
        };
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:net_a.grads_arena.buf offset:0 atIndex:0];
            [enc setBuffer:norm_p.buf offset:norm_p.offset_bytes atIndex:1];
            [enc setBytes:&ap length:sizeof(ap) atIndex:2];
            dispatch_groups(enc, ctx.pso("grad_norm_sq_p1"), 128u, 256u);

            [enc setBuffer:net_a.weights_arena.buf     offset:0 atIndex:0];
            [enc setBuffer:net_a.weights_f16_arena.buf offset:0 atIndex:1];
            [enc setBuffer:net_a.grads_arena.buf       offset:0 atIndex:2];
            [enc setBuffer:net_a.opt_m_arena.buf       offset:0 atIndex:3];
            [enc setBuffer:net_a.opt_v_arena.buf       offset:0 atIndex:4];
            [enc setBuffer:norm_p.buf                  offset:norm_p.offset_bytes atIndex:5];
            [enc setBuffer:met_t.buf                   offset:met_t.offset_bytes  atIndex:6];
            [enc setBytes:&ap length:sizeof(ap) atIndex:7];
            [enc setBytes:&tp length:sizeof(tp) atIndex:8];
            dispatch_1d(enc, ctx.pso("adamw_fused_clip_step_f16_trans"), P, 256u);
        });
        std::memcpy([net_b.weights_arena.buf contents], [net_a.weights_arena.buf contents], net_a.weights_arena.total_bytes);
        net_b.sync_weights_to_fp16(ctx);

        const size_t total_halves = net_a.weights_f16_arena.total_bytes / sizeof(uint16_t);
        const uint16_t* ha = static_cast<const uint16_t*>([net_a.weights_f16_arena.buf contents]);
        const uint16_t* hb = static_cast<const uint16_t*>([net_b.weights_f16_arena.buf contents]);
        for (size_t i = 0; i < total_halves; ++i) {
            if (ha[i] != hb[i]) ++trans_half_diffs;
        }

        // zc_next 2-slot JIT boundary check on MlpSingleH64 (which also exercises W_blk_T non-transposed load!)
        constexpr uint32_t B = 64u, T = 8u, K = 20u, O = 5u;
        id<MTLComputePipelineState> pso_jit = compile_jit_rollout_megakernel(
            ctx, JitMegaKind::MlpSingleH64, EnvType::Squared, "", K, 1u, O, T, false, false);
        if (!pso_jit) return report("round4_flash_zero_gath", false, "MlpSingleH64 JIT compile failed");

        struct TwoSlot {
            Arena  ar;
            Tensor states, rngs, stats, h_dummy, obs[2], act[2], lp[2], val[2], rew[2], dones[2], masks[2], boot[2];
        } cp, zc;
        for (TwoSlot* s : {&cp, &zc}) {
            s->ar.reg_bytes(s->states, static_cast<size_t>(B) * sizeof(SquaredState));
            s->ar.reg_bytes(s->rngs,   static_cast<size_t>(B) * sizeof(Pcg32));
            s->ar.reg_bytes(s->stats,  sizeof(EpisodeStatsBuf));
            s->ar.reg(s->h_dummy, {1u, B, 64u}, sizeof(half_t));
            for (int k = 0; k < 2; ++k) {
                s->ar.reg(s->obs[k],   {T + 1u, B, K}, sizeof(half_t));
                s->ar.reg(s->act[k],   {T, B}, sizeof(int32_t));
                s->ar.reg(s->lp[k],    {T, B});
                s->ar.reg(s->val[k],   {T, B});
                s->ar.reg(s->rew[k],   {T, B});
                s->ar.reg(s->dones[k], {T + 1u, B});
                s->ar.reg(s->masks[k], {T + 1u, B, 1u}, sizeof(uint8_t));
                s->ar.reg(s->boot[k],  {B});
            }
            s->ar.finalize(ctx.device, "r4_zc_test", false);
        }
        const EnvKernelParams ep_init{B, 18u, K, 424242u, 0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        const EnvKernelParams ep_step{B, 18u, K, 0u,      0u, 1u, O, 0.0f, 0u, 0u, 0u, 0u};
        SampleParams sp_rng{};
        sp_rng.B = B; sp_rng.H = 64u; sp_rng.actor_out_dim = O; sp_rng.step_seed_lo = 424242u;
        for (TwoSlot* s : {&cp, &zc}) {
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                [enc setBuffer:s->rngs.buf offset:s->rngs.offset_bytes atIndex:0];
                [enc setBytes:&sp_rng length:sizeof(sp_rng) atIndex:1];
                dispatch_1d(enc, ctx.pso("policy_rng_init"), B);
                [enc setBuffer:s->states.buf offset:s->states.offset_bytes atIndex:0];
                [enc setBuffer:s->obs[0].buf offset:s->obs[0].offset_bytes atIndex:1];
                [enc setBytes:&ep_init length:sizeof(ep_init) atIndex:2];
                dispatch_1d(enc, ctx.pso("env_squared_init_f16"), B);
            });
        }
        const size_t step_obs_bytes = static_cast<size_t>(B) * K * sizeof(half_t);
        for (int it = 0; it < 2; ++it) {
            const int cur = it & 1, prv = (it + 1) & 1, nxt = (it + 1) & 1;
            run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
                encode_jit_megakernel_rollout(
                    enc, pso_jit, JitMegaKind::MlpSingleH64, net_a, nullptr,
                    cp.states, cp.obs[cur], cp.obs[prv], T * step_obs_bytes,
                    cp.act[cur], cp.lp[cur], cp.val[cur], cp.rew[cur],
                    cp.dones[cur], cp.dones[prv], T * B * sizeof(float),
                    cp.masks[cur], cp.masks[prv], T * B,
                    cp.boot[cur], cp.rngs, cp.stats, cp.h_dummy, cp.h_dummy, B * 64u * 2u,
                    ep_step, B, T, it > 0, true, false, false, false);
                encode_jit_megakernel_rollout(
                    enc, pso_jit, JitMegaKind::MlpSingleH64, net_a, nullptr,
                    zc.states, zc.obs[cur], zc.obs[nxt], 0u,
                    zc.act[cur], zc.lp[cur], zc.val[cur], zc.rew[cur],
                    zc.dones[cur], zc.dones[nxt], 0u,
                    zc.masks[cur], zc.masks[nxt], 0u,
                    zc.boot[cur], zc.rngs, zc.stats, zc.h_dummy, zc.h_dummy, B * 64u * 2u,
                    ep_step, B, T, false, true, false, false, true);
            });
            for (uint32_t i = 0; i < T * B; ++i) {
                if (cp.act[cur].ptr<int32_t>()[i] != zc.act[cur].ptr<int32_t>()[i]) ++zc_act_diffs;
            }
            for (uint32_t b = 0; b < B; ++b) {
                zc_boot_err = std::max(zc_boot_err,
                                       static_cast<double>(std::fabs(cp.boot[cur].host_ptr[b] - zc.boot[cur].host_ptr[b])));
            }
        }
    }

    char detail[240];
    std::snprintf(detail, sizeof(detail),
                  "zg grad=%.2e met=%.2e | 8T sme2+neon norm=%.2e/%.2e | trans_diff=%zu | zc_act=%zu/%.1e",
                  max_grad_rel, max_met_err, cpu_norm_grad_rel, cpu_norm_met_err,
                  trans_half_diffs, zc_act_diffs, zc_boot_err);
    const bool ok = max_grad_rel < 1e-4 && max_met_err < 1e-6 &&
                    cpu_norm_grad_rel < 2e-3 && cpu_norm_met_err < 1e-5 &&
                    trans_half_diffs == 0u && zc_act_diffs == 0u && zc_boot_err == 0.0;
    return report("round4_flash_zero_gath", ok, detail);
}

}  // namespace mp
