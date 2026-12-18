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
    const bool ok = !v2_flags_set(plain) && v2_flags_set(clamp) && v2_flags_set(vfc) &&
                    v2_flags_supported(plain, &why) && v2_flags_supported(clamp, &why) &&
                    !v2_flags_supported(td3, &why) && !why.empty() && !v2_flags_supported(bc, &why) &&
                    flash_ppo_allowed(plain) && !flash_ppo_allowed(clamp);
    return report("algo_flags_refused", ok, why.c_str());
}

}  // namespace

int run_algo_tests(const MetalCtx& ctx) {
    std::printf("\n=== v2 ALGORITHM CHECKS ===\n");
    const bool results[] = {
        test_gae_clamp(ctx),
        test_vf_clip(ctx),
        test_flags_refused(),
    };
    const size_t total = sizeof(results) / sizeof(results[0]);
    const size_t passed = static_cast<size_t>(std::count(results, results + total, true));
    std::printf("=== v2 ALGORITHM CHECKS (%zu/%zu): %s ===\n", passed, total, passed == total ? "PASS" : "FAIL");
    return passed == total ? 0 : 1;
}

}  // namespace mp
