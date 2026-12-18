// Checks of the v2 learning options (bench/v2/PLAN.md) against fp64 host references. Run with --test-algo.
#include "metal_ctx.hpp"
#include "algo_opts.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mp {

namespace {

constexpr double kAdvTol = 1e-4;  // absolute, on advantages of magnitude up to about 40 computed in fp32

void run_kernels(const MetalCtx& ctx, void (^encode)(id<MTLComputeCommandEncoder>)) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode(enc);
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }
}

bool report(const char* name, bool ok, const char* detail) {
    std::printf("  %-22s %s  %s\n", name, ok ? "PASS" : "FAIL", detail);
    return ok;
}

// A rollout of T steps and B envs with rewards of up to 8 points a step, as Breakout's bricks give.
struct GaeCase {
    static constexpr uint32_t T = 8u, B = 64u;
    static constexpr float gamma = 0.96761483f, lambda = 0.982877254f;
    Arena  arena;
    Tensor rewards, values, dones, last_value, adv, ret;

    explicit GaeCase(const MetalCtx& ctx) {
        arena.reg(rewards,    {T, B});
        arena.reg(values,     {T, B});
        arena.reg(dones,      {T + 1u, B});
        arena.reg(last_value, {B});
        arena.reg(adv,        {T, B});
        arena.reg(ret,        {T, B});
        arena.finalize(ctx.device, "algo_gae");
        Pcg32 rng;
        pcg32_seed(&rng, 20261217ULL, 7ULL);
        for (uint32_t i = 0; i < T * B; ++i) {
            rewards.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 8.0f;
            values.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 3.0f;
        }
        for (uint32_t i = 0; i < (T + 1u) * B; ++i) dones.host_ptr[i] = (pcg32_uniform(&rng) < 0.1f) ? 1.0f : 0.0f;
        for (uint32_t b = 0; b < B; ++b) last_value.host_ptr[b] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 3.0f;
    }

    // The largest difference between the kernel's advantages and an fp64 GAE of the rewards, clamped or not.
    double worst_error(bool clamped) const {
        double worst = 0.0;
        for (uint32_t b = 0; b < B; ++b) {
            double gae = 0.0;
            for (int t = static_cast<int>(T) - 1; t >= 0; --t) {
                const uint32_t idx = static_cast<uint32_t>(t) * B + b;
                const double next_v = (t == static_cast<int>(T) - 1) ? last_value.host_ptr[b] : values.host_ptr[idx + B];
                const double nonterm = 1.0 - dones.host_ptr[idx + B];
                double r = rewards.host_ptr[idx];
                if (clamped) r = std::clamp(r, -1.0, 1.0);
                const double delta = r + gamma * next_v * nonterm - values.host_ptr[idx];
                gae = delta + gamma * lambda * nonterm * gae;
                worst = std::max(worst, std::fabs(gae - adv.host_ptr[idx]));
                worst = std::max(worst, std::fabs(gae + values.host_ptr[idx] - ret.host_ptr[idx]));
            }
        }
        return worst;
    }

    void run(const MetalCtx& ctx, bool clamp) const {
        const GaeParams gp{T, B, gamma, lambda};
        run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
            [enc setBuffer:rewards.buf    offset:rewards.offset_bytes    atIndex:0];
            [enc setBuffer:values.buf     offset:values.offset_bytes     atIndex:1];
            [enc setBuffer:dones.buf      offset:dones.offset_bytes      atIndex:2];
            [enc setBuffer:last_value.buf offset:last_value.offset_bytes atIndex:3];
            [enc setBuffer:adv.buf        offset:adv.offset_bytes        atIndex:4];
            [enc setBuffer:ret.buf        offset:ret.offset_bytes        atIndex:5];
            [enc setBytes:&gp length:sizeof(gp) atIndex:6];
            dispatch_1d(enc, ctx.pso(clamp ? "gae_compute_clamped" : "gae_compute"), B);
        });
    }
};

// --clamp-rewards: the advantage kernel reads each reward clamped to [-1, 1] and leaves the reward buffer alone,
// so anything else that reads it (episode returns, logs) still sees raw rewards.
bool test_gae_clamp(const MetalCtx& ctx) {
    GaeCase c(ctx);
    const std::vector<float> before(c.rewards.host_ptr, c.rewards.host_ptr + GaeCase::T * GaeCase::B);
    c.run(ctx, false);
    const double raw_err = c.worst_error(false);
    c.run(ctx, true);
    const double clamp_err = c.worst_error(true);
    const double clamp_vs_raw = c.worst_error(false);  // must be large: the clamp changed the result
    const bool untouched = std::memcmp(before.data(), c.rewards.host_ptr, before.size() * sizeof(float)) == 0;
    char detail[160];
    std::snprintf(detail, sizeof(detail), "raw err %.2e, clamped err %.2e, clamp moved adv by %.2f, rewards %s",
                  raw_err, clamp_err, clamp_vs_raw, untouched ? "untouched" : "CHANGED");
    return report("algo_gae_clamp", raw_err < kAdvTol && clamp_err < kAdvTol && clamp_vs_raw > 1.0 && untouched, detail);
}

// The value gradient of three samples with old value 0 and target 10, at predictions 0.5, 2 and 6.
struct VfClipResult { float d[3]; };

VfClipResult value_grads(const MetalCtx& ctx, float clip_coef, float vf_clip_coef, float vf_coef) {
    constexpr uint32_t N = 3u, O = 3u;
    Arena  arena;
    Tensor logits, values, actions, old_lp, old_v, adv, ret, metrics, d_logits, d_values, partials, log_std, masks;
    arena.reg(logits,   {N, O});
    arena.reg(values,   {N});
    arena.reg(actions,  {N}, sizeof(int32_t));
    arena.reg(old_lp,   {N});
    arena.reg(old_v,    {N});
    arena.reg(adv,      {N});
    arena.reg(ret,      {N});
    arena.reg(metrics,  {static_cast<uint32_t>(sizeof(PpoMetricsBuf) / sizeof(float))});
    arena.reg(d_logits, {N, O});
    arena.reg(d_values, {N});
    arena.reg(partials, {128u, 21u});
    arena.reg(log_std,  {MAX_ACT_HEAD_DIM});
    arena.reg(masks,    {N, O}, sizeof(uint8_t));
    arena.finalize(ctx.device, "algo_vf_clip");

    const float preds[N] = {0.5f, 2.0f, 6.0f};
    for (uint32_t i = 0; i < N; ++i) {
        values.host_ptr[i] = preds[i];
        old_v.host_ptr[i]  = 0.0f;
        ret.host_ptr[i]    = 10.0f;
        adv.host_ptr[i]    = 0.0f;
        old_lp.host_ptr[i] = -std::log(3.0f);  // uniform over 3 actions: the ratio is 1
        actions.i32_ptr()[i] = 0;
    }
    std::memset(logits.host_ptr, 0, logits.byte_size());
    auto* m = reinterpret_cast<PpoMetricsBuf*>(metrics.host_ptr);
    m->adv_mean = 0.0f;
    m->adv_inv_std = 1.0f;

    PpoLossParams pp{};
    pp.N = N;
    pp.actor_out_dim = O;
    pp.actor_out_pad = O;
    pp.action_type = ACT_DISCRETE;
    pp.action_branches = 1u;
    pp.branch_sizes[0] = O;
    pp.clip_coef = clip_coef;
    pp.vf_clip_coef = vf_clip_coef;
    pp.vf_coef = vf_coef;
    pp.grad_scale = 1.0f;
    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        const Tensor* bufs[] = {&logits, &values, &actions, &old_lp, &old_v, &adv, &ret, &metrics, &d_logits, &d_values,
                                &partials, &log_std};
        for (uint32_t i = 0; i < 12u; ++i) [enc setBuffer:bufs[i]->buf offset:bufs[i]->offset_bytes atIndex:i];
        [enc setBytes:&pp length:sizeof(pp) atIndex:12];
        [enc setBuffer:masks.buf   offset:masks.offset_bytes   atIndex:13];
        [enc setBuffer:logits.buf  offset:logits.offset_bytes  atIndex:14];
        [enc setBuffer:log_std.buf offset:log_std.offset_bytes atIndex:15];
        dispatch_groups(enc, ctx.pso("ppo_loss_grad_p1"), 128u, 256u);
    });
    return {{d_values.host_ptr[0], d_values.host_ptr[1], d_values.host_ptr[2]}};
}

// --vf-clip-coef: the value loss's clip range, apart from the policy's. At 0 it is the policy's, as before.
bool test_vf_clip(const MetalCtx& ctx) {
    constexpr float vf = 3.46657705f, clip = 0.81228894f;
    const VfClipResult wide = value_grads(ctx, clip, 4.97819614f, vf);
    const VfClipResult same = value_grads(ctx, clip, 0.0f, vf);
    const float want_wide[3] = {vf * (0.5f - 10.0f), vf * (2.0f - 10.0f), 0.0f};  // 6 is past 4.98 toward the target
    const float want_same[3] = {vf * (0.5f - 10.0f), 0.0f, 0.0f};                 // 2 and 6 are past 0.81
    bool ok = true;
    for (int i = 0; i < 3; ++i) {
        ok = ok && std::fabs(wide.d[i] - want_wide[i]) < 1e-4f && std::fabs(same.d[i] - want_same[i]) < 1e-4f;
    }
    char detail[160];
    std::snprintf(detail, sizeof(detail), "range 4.98: %.3f %.3f %.3f | range of the policy clip: %.3f %.3f %.3f",
                  wide.d[0], wide.d[1], wide.d[2], same.d[0], same.d[1], same.d[2]);
    return report("algo_vf_clip", ok, detail);
}

// --gae-recompute: a minibatch's advantages from the values of its own training forward (PufferLib's
// puff_advantage). The minibatch holds whole env columns, chosen by a permutation; the last step of the horizon gets
// advantage 0 and return = value. Returns the worst difference from an fp64 scan, or -1 if the last step is not exact.
double gae_minibatch_error(const MetalCtx& ctx, bool contiguous, bool clamp) {
    constexpr uint32_t T = 8u, B = 64u;
    constexpr float gamma = 0.96761483f, lambda = 0.982877254f;
    const uint32_t MB = contiguous ? B : 32u, offset = contiguous ? 0u : MB;  // permuted: the second minibatch
    Arena  arena;
    Tensor rewards, dones, perm, values, adv, ret;
    arena.reg(rewards, {T, B});
    arena.reg(dones,   {T + 1u, B});
    arena.reg(perm,    {B}, sizeof(uint32_t));
    arena.reg(values,  {T, MB});
    arena.reg(adv,     {T, MB});
    arena.reg(ret,     {T, MB});
    arena.finalize(ctx.device, "algo_gae_mb");
    Pcg32 rng;
    pcg32_seed(&rng, 20261218ULL, 11ULL);
    for (uint32_t i = 0; i < T * B; ++i) rewards.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 8.0f;
    for (uint32_t i = 0; i < (T + 1u) * B; ++i) dones.host_ptr[i] = (pcg32_uniform(&rng) < 0.1f) ? 1.0f : 0.0f;
    for (uint32_t i = 0; i < T * MB; ++i) values.host_ptr[i] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 3.0f;
    for (uint32_t b = 0; b < B; ++b) perm.u32_ptr()[b] = (b * 37u + 5u) % B;  // 37 is coprime to 64: a permutation
    for (uint32_t i = 0; i < T * MB; ++i) adv.host_ptr[i] = ret.host_ptr[i] = 1234.5f;

    const GaeMbParams gp{T, B, MB, offset, contiguous ? 1u : 0u, clamp ? 1u : 0u, gamma, lambda};
    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        const Tensor* bufs[] = {&rewards, &dones, &perm, &values, &adv, &ret};
        for (uint32_t i = 0; i < 6u; ++i) [enc setBuffer:bufs[i]->buf offset:bufs[i]->offset_bytes atIndex:i];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        dispatch_1d(enc, ctx.pso("gae_minibatch"), MB);
    });

    double worst = 0.0;
    for (uint32_t mb = 0; mb < MB; ++mb) {
        const uint32_t src = contiguous ? mb : perm.u32_ptr()[offset + mb];
        const uint32_t last = (T - 1u) * MB + mb;
        if (adv.host_ptr[last] != 0.0f || ret.host_ptr[last] != values.host_ptr[last]) return -1.0;
        double gae = 0.0;
        for (int t = static_cast<int>(T) - 2; t >= 0; --t) {
            const uint32_t i = static_cast<uint32_t>(t) * MB + mb, sidx = static_cast<uint32_t>(t) * B + src;
            double r = rewards.host_ptr[sidx];
            if (clamp) r = std::clamp(r, -1.0, 1.0);
            const double nonterm = 1.0 - dones.host_ptr[sidx + B];
            const double delta = r + gamma * values.host_ptr[i + MB] * nonterm - values.host_ptr[i];
            gae = delta + gamma * lambda * nonterm * gae;
            worst = std::max(worst, std::fabs(gae - adv.host_ptr[i]));
            worst = std::max(worst, std::fabs(gae + values.host_ptr[i] - ret.host_ptr[i]));
        }
    }
    return worst;
}

bool test_gae_minibatch(const MetalCtx& ctx) {
    const double permuted = gae_minibatch_error(ctx, false, false);
    const double contiguous = gae_minibatch_error(ctx, true, false);
    const double clamped = gae_minibatch_error(ctx, false, true);
    const auto good = [](double e) { return e >= 0.0 && e < kAdvTol; };
    char detail[160];
    std::snprintf(detail, sizeof(detail), "err permuted %.2e, contiguous %.2e, clamped %.2e (-1: last step not exact)",
                  permuted, contiguous, clamped);
    return report("algo_gae_minibatch", good(permuted) && good(contiguous) && good(clamped), detail);
}

// A v2 option on a path that does not implement it is refused, and FlashPPO stands aside for the general path.
bool test_flags_refused() {
    EngineConfig plain;
    EngineConfig clamp = plain;
    clamp.clamp_rewards = true;
    EngineConfig td3 = clamp;
    td3.algo = "td3";
    EngineConfig bc = clamp;
    bc.bc_demo_path = "demos.bin";
    EngineConfig vfc = plain;
    vfc.vf_clip_coef = 4.98f;
    std::string why;
    EngineConfig uni = plain;
    uni.init_mode = InitMode::Uniform;
    EngineConfig rec = plain;
    rec.gae_recompute = true;
    EngineConfig rec_symlog = rec;
    rec_symlog.use_symlog = true;
    EngineConfig rec_selfplay = rec;
    rec_selfplay.self_play = true;
    const bool recompute_ok = v2_flags_set(rec) && v2_flags_supported(rec, &why) && !flash_ppo_allowed(rec) &&
                              !v2_flags_supported(rec_symlog, &why) && !v2_flags_supported(rec_selfplay, &why);
    // The clamp is in the advantage kernel and the init on the host, both outside FlashPPO: only an option that
    // changes the loss makes FlashPPO stand aside.
    const bool ok = !v2_flags_set(plain) && v2_flags_set(clamp) && v2_flags_set(vfc) && v2_flags_set(uni) &&
                    v2_flags_supported(plain, &why) && v2_flags_supported(clamp, &why) &&
                    !v2_flags_supported(td3, &why) && !why.empty() && !v2_flags_supported(bc, &why) &&
                    flash_ppo_allowed(plain) && flash_ppo_allowed(clamp) && flash_ppo_allowed(uni) &&
                    !flash_ppo_allowed(vfc) && recompute_ok;
    return report("algo_flags_refused", ok, why.c_str());
}

// A weight matrix of the network: `cols` logical columns in rows of `stride` floats.
struct MatView {
    const float* w;
    uint32_t     rows, cols, stride;
    double at(uint32_t r, uint32_t c) const { return w[static_cast<size_t>(r) * stride + c]; }
};

// The largest difference between the Gram matrix of the rows (of the columns, when rows > cols) and gain^2 * I.
double orthogonality_error(const MatView& m, double gain) {
    const bool by_rows = m.rows <= m.cols;
    const uint32_t n = by_rows ? m.rows : m.cols, len = by_rows ? m.cols : m.rows;
    double worst = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            double dot = 0.0;
            for (uint32_t k = 0; k < len; ++k) dot += by_rows ? m.at(i, k) * m.at(j, k) : m.at(k, i) * m.at(k, j);
            worst = std::max(worst, std::fabs(dot - (i == j ? gain * gain : 0.0)));
        }
    }
    return worst;
}

bool all_equal(const float* v, size_t n, float want) {
    return std::all_of(v, v + n, [want](float x) { return x == want; });
}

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

// The default init: orthogonal with gain sqrt(2) on the encoder, 1 on the gates and candidate, 0.5 on the highway
// (bias -1), 0.01 on the actor and 1 on the critic; every other bias 0.
bool test_init_orthogonal(const MetalCtx& ctx) {
    InitCase c(ctx);
    constexpr uint32_t H = InitCase::H;
    double worst = std::max({orthogonality_error(c.enc(), std::sqrt(2.0)), orthogonality_error(c.actor(), 0.01),
                             orthogonality_error(c.critic(), 1.0)});
    bool biases = all_equal(c.net.b_enc.host_ptr, H, 0.0f) && all_equal(c.net.b_actor.host_ptr, InitCase::O, 0.0f) &&
                  all_equal(c.net.b_critic.host_ptr, 1u, 0.0f);
    for (uint32_t l = 0; l < InitCase::L; ++l) {
        worst = std::max({worst, orthogonality_error(c.blk(l, 0u, 2u * H), 1.0),
                          orthogonality_error(c.blk(l, 2u * H, H), 0.5)});
        biases = biases && all_equal(c.net.layers[l].b_blk.host_ptr, 2u * H, 0.0f) &&
                 all_equal(c.net.layers[l].b_blk.host_ptr + 2u * H, H, -1.0f);
    }
    char detail[160];
    std::snprintf(detail, sizeof(detail), "worst Gram error %.2e, biases %s, padding %s", worst,
                  biases ? "as documented" : "WRONG", c.padding_is_zero() ? "zero" : "NONZERO");
    return report("algo_init_orthogonal", worst < 1e-4 && biases && c.padding_is_zero(), detail);
}

// Whether every weight is inside +-bound; `var_ratio` gets the sample variance over a uniform's bound^2 / 3.
bool within_uniform(const MatView& m, double bound, double* var_ratio) {
    double sum_sq = 0.0;
    bool inside = true;
    for (uint32_t r = 0; r < m.rows; ++r) {
        for (uint32_t c = 0; c < m.cols; ++c) {
            inside = inside && std::fabs(m.at(r, c)) <= bound * (1.0 + 1e-6);
            sum_sq += m.at(r, c) * m.at(r, c);
        }
    }
    *var_ratio = (sum_sq / (static_cast<double>(m.rows) * m.cols)) / (bound * bound / 3.0);
    return inside;
}

// --init uniform, PufferLib's rule: U(+-gain / sqrt(fan_in)), gain sqrt(2) on the encoder and 1 elsewhere, no bias.
bool test_init_uniform(const MetalCtx& ctx) {
    InitCase c(ctx);
    constexpr uint32_t H = InitCase::H;
    const std::vector<float> orthogonal(c.net.W_enc.host_ptr, c.net.W_enc.host_ptr + c.net.W_enc.numel);
    const bool supported = c.net.init_weights_uniform(2026ULL);
    double ratio_enc = 0.0, ratio_blk = 0.0, ratio_small = 0.0;
    bool inside = within_uniform(c.enc(), std::sqrt(2.0) / std::sqrt(static_cast<double>(InitCase::obs)), &ratio_enc) &&
                  within_uniform(c.actor(), 1.0 / std::sqrt(static_cast<double>(H)), &ratio_small) &&
                  within_uniform(c.critic(), 1.0 / std::sqrt(static_cast<double>(H)), &ratio_small);
    bool biases = all_equal(c.net.b_enc.host_ptr, H, 0.0f) && all_equal(c.net.b_actor.host_ptr, InitCase::O, 0.0f) &&
                  all_equal(c.net.b_critic.host_ptr, 1u, 0.0f);
    double worst_blk = 0.0;
    for (uint32_t l = 0; l < InitCase::L; ++l) {
        inside = inside && within_uniform(c.blk(l, 0u, 3u * H), 1.0 / std::sqrt(static_cast<double>(H)), &ratio_blk);
        worst_blk = std::max(worst_blk, std::fabs(ratio_blk - 1.0));
        biases = biases && all_equal(c.net.layers[l].b_blk.host_ptr, 3u * H, 0.0f);
    }
    const bool changed = std::memcmp(orthogonal.data(), c.net.W_enc.host_ptr, orthogonal.size() * sizeof(float)) != 0;
    const bool variance = std::fabs(ratio_enc - 1.0) < 0.10 && worst_blk < 0.10;
    char detail[200];
    std::snprintf(detail, sizeof(detail), "inside bounds %s, variance/expected: encoder %.3f, blocks within %.3f, "
                  "biases %s, padding %s", inside ? "yes" : "NO", ratio_enc, worst_blk, biases ? "zero" : "NONZERO",
                  c.padding_is_zero() ? "zero" : "NONZERO");
    return report("algo_init_uniform", supported && inside && variance && biases && changed && c.padding_is_zero(),
                  detail);
}

}  // namespace

int run_algo_tests(const MetalCtx& ctx) {
    std::printf("\n=== v2 ALGORITHM CHECKS ===\n");
    const bool results[] = {
        test_gae_clamp(ctx),
        test_vf_clip(ctx),
        test_flags_refused(),
        test_init_orthogonal(ctx),
        test_init_uniform(ctx),
        test_gae_minibatch(ctx),
    };
    const size_t total = sizeof(results) / sizeof(results[0]);
    const size_t passed = static_cast<size_t>(std::count(results, results + total, true));
    std::printf("=== v2 ALGORITHM CHECKS (%zu/%zu): %s ===\n", passed, total, passed == total ? "PASS" : "FAIL");
    return passed == total ? 0 : 1;
}

}  // namespace mp
