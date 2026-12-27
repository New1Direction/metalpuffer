// Checks of the v2 learning options (bench/v2/PLAN.md) against fp64 host references. Run with --test-algo.
#include "metal_ctx.hpp"
#include "algo_opts.hpp"
#include "cpu_ppo.hpp"
#include "flash_spec.hpp"
#include "test_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace mp {

namespace {

constexpr double kAdvTol = 1e-4;  // absolute, on advantages of magnitude up to about 40 computed in fp32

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
    const bool recompute_ok = v2_flags_set(rec) && v2_flags_supported(rec, &why) && flash_ppo_allowed(rec) &&
                              !v2_flags_supported(rec_symlog, &why) && !v2_flags_supported(rec_selfplay, &why);
    EngineConfig muon = plain;
    muon.opt = OptKind::Muon;
    EngineConfig muon_selfplay = muon;
    muon_selfplay.self_play = true;
    EngineConfig raw_adv = plain;
    raw_adv.adv_norm = false;
    EngineConfig cosine = plain;
    cosine.lr_schedule = LrSchedule::Cosine;
    EngineConfig hlg = plain;
    hlg.hl_gauss = true;
    EngineConfig bf16 = plain;
    bf16.use_bf16 = true;
    // FlashPPO + CpuPpo natively implement --vf-clip-coef, --gae-recompute, --opt muon, and --no-adv-norm; only
    // --hl-gauss and --bf16 use the dedicated MinGRU/unfused kernels.
    const bool update_ok = v2_flags_set(muon) && v2_flags_supported(muon, &why) && flash_ppo_allowed(muon) &&
                           !v2_flags_supported(muon_selfplay, &why) && v2_flags_set(raw_adv) &&
                           flash_ppo_allowed(raw_adv) && v2_flags_set(cosine) && flash_ppo_allowed(cosine) &&
                           !flash_ppo_allowed(hlg) && !flash_ppo_allowed(bf16);
    const bool ok = !v2_flags_set(plain) && v2_flags_set(clamp) && v2_flags_set(vfc) && v2_flags_set(uni) &&
                    v2_flags_supported(plain, &why) && v2_flags_supported(clamp, &why) &&
                    !v2_flags_supported(td3, &why) && !why.empty() && !v2_flags_supported(bc, &why) &&
                    flash_ppo_allowed(plain) && flash_ppo_allowed(clamp) && flash_ppo_allowed(uni) &&
                    flash_ppo_allowed(vfc) && recompute_ok && update_ok;
    return report("algo_flags_refused", ok, why.c_str());
}

// Verifies FlashPPO + flash_ppo_val_fwd_h64_f16 + CpuPpo parity against unfused PPO on puffer_breakout shape
// (obs=118, K=120, H=64, R=2) when --gae-recompute, --vf-clip-coef, and --no-adv-norm are all active simultaneously.
bool test_flash_v2_loss_parity(const MetalCtx& ctx) {
    constexpr uint32_t obs_dim = 118u, H = 64u, O = 3u, T = 8u, B = 64u, MB = 32u, N_mb = T * MB, mb_off = 32u;
    const ActionSpec as = ActionSpec::discrete(O);
    PufferNet net_ref, net_fl;
    net_ref.init(ctx, obs_dim, H, 1u, as, 0u, T, MB, 20261220ULL, true, false, ConvSpec{}, false, 0u, ARCH_MLP, false,
                 EntitySpec{}, 2u, false);
    net_fl.init (ctx, obs_dim, H, 1u, as, 0u, T, MB, 20261220ULL, true, false, ConvSpec{}, false, 0u, ARCH_MLP, false,
                 EntitySpec{}, 2u, false);
    const uint32_t obs_pad = net_ref.obs_dim_pad;
    const uint32_t padded  = net_ref.padded_param_count();

    Arena aux;
    Tensor obs32, obs16, actions, old_lp, old_val, rewards, dones, perm;
    Tensor mb_act, mb_lp, mb_val, mb_dones, mb_adv_ref, mb_ret_ref, mb_adv_fl, mb_ret_fl, mb_masks;
    Tensor ppo_part, met_ref, met_fl, cpu_row;
    aux.reg(obs32,      {T * B, obs_pad});
    aux.reg(obs16,      {T * B, obs_pad}, sizeof(uint16_t));
    aux.reg(actions,    {T * B}, sizeof(uint32_t));
    aux.reg(old_lp,     {T * B});
    aux.reg(old_val,    {T * B});
    aux.reg(rewards,    {T * B});
    aux.reg(dones,      {(T + 1u) * B});
    aux.reg(perm,       {B}, sizeof(uint32_t));
    aux.reg(mb_act,     {N_mb}, sizeof(uint32_t));
    aux.reg(mb_lp,      {N_mb});
    aux.reg(mb_val,     {N_mb});
    aux.reg(mb_dones,   {N_mb});
    aux.reg(mb_adv_ref, {N_mb});
    aux.reg(mb_ret_ref, {N_mb});
    aux.reg(mb_adv_fl,  {N_mb});
    aux.reg(mb_ret_fl,  {N_mb});
    aux.reg(mb_masks,   {1u}, sizeof(uint8_t));
    aux.reg(ppo_part,   {128u * 21u});
    aux.reg_bytes(met_ref, sizeof(PpoMetricsBuf));
    aux.reg_bytes(met_fl,  sizeof(PpoMetricsBuf));
    aux.reg(cpu_row,    {padded + 8u});
    aux.finalize(ctx.device, "algo_flash_v2");

    Pcg32 rng;
    pcg32_seed(&rng, 987654321ULL, 19ULL);
    for (uint32_t b = 0; b < B; ++b) perm.u32_ptr()[b] = (b * 19u + 7u) % B;
    for (uint32_t i = 0; i < T * B; ++i) {
        for (uint32_t d = 0; d < obs_dim; ++d) obs32.host_ptr[i * obs_pad + d] = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 0.6f;
        for (uint32_t d = obs_dim; d < obs_pad; ++d) obs32.host_ptr[i * obs_pad + d] = 0.0f;
        actions.i32_ptr()[i] = static_cast<int32_t>(i % O);
        old_lp.host_ptr[i]   = -1.1f + 0.2f * pcg32_uniform(&rng);
        old_val.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 3.0f;
        rewards.host_ptr[i]  = (pcg32_uniform(&rng) * 2.0f - 1.0f) * 2.5f;
        dones.host_ptr[i]    = (pcg32_uniform(&rng) < 0.05f) ? 1.0f : 0.0f;
    }
    for (uint32_t b = 0; b < B; ++b) dones.host_ptr[T * B + b] = 0.0f;
    met_ref.ptr<PpoMetricsBuf>()->adv_mean    = 0.99f;  // deliberately non-zero to verify normalize_adv == 0 ignores it!
    met_ref.ptr<PpoMetricsBuf>()->adv_inv_std = 9.99f;
    met_fl.ptr<PpoMetricsBuf>()->adv_mean     = 0.99f;
    met_fl.ptr<PpoMetricsBuf>()->adv_inv_std  = 9.99f;

    PpoLossParams pp{};
    pp.N               = N_mb;
    pp.actor_out_dim   = O;
    pp.actor_out_pad   = net_ref.actor_out_pad;
    pp.normalize_adv   = 0u;
    pp.action_type     = ACT_DISCRETE;
    pp.action_branches = 1u;
    pp.branch_sizes[0] = O;
    pp.clip_coef       = 0.81228894f;
    pp.vf_clip_coef    = 4.97819614f;
    pp.vf_coef         = 3.46657705f;
    pp.ent_coef        = 0.004893647f;
    pp.grad_scale      = 1.0f;

    FlashPpoParams fp{};
    fp.T              = T;
    fp.B_total        = B;
    fp.MB             = MB;
    fp.mb_offset      = mb_off;
    fp.obs_dim        = obs_dim;
    fp.obs_dim_pad    = obs_pad;
    fp.num_slices     = 6u;
    fp.padded_params  = padded;
    fp.w_enc_off      = static_cast<uint32_t>(net_fl.W_enc.offset_bytes              >> 2u);
    fp.b_enc_off      = static_cast<uint32_t>(net_fl.b_enc.offset_bytes              >> 2u);
    fp.w_blk_off      = static_cast<uint32_t>(net_fl.layers[0].W_blk.offset_bytes    >> 2u);
    fp.b_blk_off      = static_cast<uint32_t>(net_fl.layers[0].b_blk.offset_bytes    >> 2u);
    fp.b_loop_off     = static_cast<uint32_t>(net_fl.layers[0].b_loop.offset_bytes   >> 2u);
    fp.g_loop_off     = static_cast<uint32_t>(net_fl.layers[0].g_loop.offset_bytes   >> 2u);
    fp.w_act_off      = static_cast<uint32_t>(net_fl.W_actor.offset_bytes            >> 2u);
    fp.b_act_off      = static_cast<uint32_t>(net_fl.b_actor.offset_bytes            >> 2u);
    fp.w_crt_off      = static_cast<uint32_t>(net_fl.W_critic.offset_bytes           >> 2u);
    fp.b_crt_off      = static_cast<uint32_t>(net_fl.b_critic.offset_bytes           >> 2u);
    fp.log_std_off    = static_cast<uint32_t>(net_fl.log_std.offset_bytes            >> 2u);
    fp.w_enc_t_off    = net_fl.w_enc_t_f16_off;
    fp.w_blk_t_off    = net_fl.w_blk_t_f16_off;
    fp.loop_depth     = 2u;
    fp.adv_contiguous = 1u;

    FlashSpec spec;
    spec.obs_dim_pad    = obs_pad;
    spec.actor_out_dim  = O;
    spec.minibatch      = MB;
    spec.loop_depth     = 2u;
    spec.lane_loss      = true;
    spec.adv_contiguous = true;
    spec.use_w_trans    = true;
    id<MTLComputePipelineState> pso_spec = flash_ppo_h64_specialized(ctx, spec);
    if (!pso_spec) return report("algo_flash_v2_k120", false, "specialized k128 pipeline unavailable");

    const GaeMbParams gmp{T, B, MB, mb_off, 0u, 1u, 0.96761483f, 0.982877254f};
    const GatherParams gp{T, B, MB, obs_dim, obs_pad, H, 1u, mb_off, 1u, 0u, O, 1u};
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        uint32_t cnt = static_cast<uint32_t>(obs32.numel);
        [enc setBuffer:obs32.buf offset:obs32.offset_bytes atIndex:0];
        [enc setBuffer:obs16.buf offset:obs16.offset_bytes atIndex:1];
        [enc setBytes:&cnt length:sizeof(cnt) atIndex:2];
        dispatch_1d(enc, ctx.pso("cast_f32_to_f16"), cnt);

        // Reference unfused path: gather -> train_fwd -> gae_minibatch -> ppo_loss -> train_bwd
        [enc setBuffer:obs16.buf               offset:obs16.offset_bytes               atIndex:0];
        [enc setBuffer:perm.buf                offset:perm.offset_bytes                atIndex:1];
        [enc setBuffer:net_ref.t_obs.buf       offset:net_ref.t_obs.offset_bytes       atIndex:2];
        [enc setBuffer:net_ref.rms_mean.buf    offset:net_ref.rms_mean.offset_bytes    atIndex:3];
        [enc setBuffer:net_ref.rms_inv_std.buf offset:net_ref.rms_inv_std.offset_bytes atIndex:4];
        [enc setBytes:&gp length:sizeof(gp) atIndex:5];
        dispatch_1d(enc, ctx.pso("gather_minibatch_obs_f16"), N_mb * (obs_pad >> 2u));

        [enc setBuffer:actions.buf    offset:actions.offset_bytes    atIndex:0];
        [enc setBuffer:old_lp.buf     offset:old_lp.offset_bytes     atIndex:1];
        [enc setBuffer:old_val.buf    offset:old_val.offset_bytes    atIndex:2];
        [enc setBuffer:dones.buf      offset:dones.offset_bytes      atIndex:3];
        [enc setBuffer:mb_adv_ref.buf offset:mb_adv_ref.offset_bytes atIndex:4];
        [enc setBuffer:mb_ret_ref.buf offset:mb_ret_ref.offset_bytes atIndex:5];
        [enc setBuffer:perm.buf       offset:perm.offset_bytes       atIndex:6];
        [enc setBuffer:mb_act.buf     offset:mb_act.offset_bytes     atIndex:7];
        [enc setBuffer:mb_lp.buf      offset:mb_lp.offset_bytes      atIndex:8];
        [enc setBuffer:mb_val.buf     offset:mb_val.offset_bytes     atIndex:9];
        [enc setBuffer:mb_dones.buf   offset:mb_dones.offset_bytes   atIndex:10];
        [enc setBuffer:mb_adv_ref.buf offset:mb_adv_ref.offset_bytes atIndex:11];
        [enc setBuffer:mb_ret_ref.buf offset:mb_ret_ref.offset_bytes atIndex:12];
        [enc setBytes:&gp length:sizeof(gp) atIndex:13];
        dispatch_1d(enc, ctx.pso("gather_minibatch_scalars"), N_mb);

        net_ref.encode_train_forward_in_enc(enc, cmd, mb_dones, false);

        [enc setBuffer:rewards.buf          offset:rewards.offset_bytes          atIndex:0];
        [enc setBuffer:dones.buf            offset:dones.offset_bytes            atIndex:1];
        [enc setBuffer:perm.buf             offset:perm.offset_bytes             atIndex:2];
        [enc setBuffer:net_ref.t_values.buf offset:net_ref.t_values.offset_bytes atIndex:3];
        [enc setBuffer:mb_adv_ref.buf       offset:mb_adv_ref.offset_bytes       atIndex:4];
        [enc setBuffer:mb_ret_ref.buf       offset:mb_ret_ref.offset_bytes       atIndex:5];
        [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
        dispatch_1d(enc, ctx.pso("gae_minibatch"), MB);

        [enc setBuffer:net_ref.t_logits.buf   offset:net_ref.t_logits.offset_bytes   atIndex:0];
        [enc setBuffer:net_ref.t_values.buf   offset:net_ref.t_values.offset_bytes   atIndex:1];
        [enc setBuffer:mb_act.buf             offset:mb_act.offset_bytes             atIndex:2];
        [enc setBuffer:mb_lp.buf              offset:mb_lp.offset_bytes              atIndex:3];
        [enc setBuffer:mb_val.buf             offset:mb_val.offset_bytes             atIndex:4];
        [enc setBuffer:mb_adv_ref.buf         offset:mb_adv_ref.offset_bytes         atIndex:5];
        [enc setBuffer:mb_ret_ref.buf         offset:mb_ret_ref.offset_bytes         atIndex:6];
        [enc setBuffer:met_ref.buf            offset:met_ref.offset_bytes            atIndex:7];
        [enc setBuffer:net_ref.t_d_logits.buf offset:net_ref.t_d_logits.offset_bytes atIndex:8];
        [enc setBuffer:net_ref.t_d_values.buf offset:net_ref.t_d_values.offset_bytes atIndex:9];
        [enc setBuffer:ppo_part.buf           offset:ppo_part.offset_bytes           atIndex:10];
        [enc setBuffer:net_ref.log_std.buf    offset:net_ref.log_std.offset_bytes    atIndex:11];
        [enc setBytes:&pp length:sizeof(pp) atIndex:12];
        [enc setBuffer:mb_masks.buf           offset:mb_masks.offset_bytes           atIndex:13];
        [enc setBuffer:net_ref.t_logits.buf   offset:net_ref.t_logits.offset_bytes   atIndex:14];
        [enc setBuffer:net_ref.log_std.buf    offset:net_ref.log_std.offset_bytes    atIndex:15];
        dispatch_groups(enc, ctx.pso("ppo_loss_grad_p1_f16"), 128u, 256u);

        [enc setBuffer:ppo_part.buf          offset:ppo_part.offset_bytes          atIndex:0];
        [enc setBuffer:met_ref.buf           offset:met_ref.offset_bytes           atIndex:1];
        [enc setBuffer:net_ref.d_log_std.buf offset:net_ref.d_log_std.offset_bytes atIndex:2];
        [enc setBytes:&pp length:sizeof(pp) atIndex:3];
        dispatch_groups(enc, ctx.pso("ppo_loss_metrics_finalize"), 1u, 128u);

        net_ref.encode_train_backward_in_enc(enc, cmd, mb_dones, false);
        float inv_n = 1.0f / static_cast<float>(N_mb);
        // Note: encode_train_backward_in_enc already scales by 1/N_mb via its internal grad_scale!

        // FlashPPO path: flash_ppo_val_fwd_h64_f16 -> gae_minibatch (before GPU+CPU split)
        [enc setBuffer:obs16.buf                    offset:obs16.offset_bytes                 atIndex:0];
        [enc setBuffer:perm.buf                     offset:perm.offset_bytes                  atIndex:1];
        [enc setBuffer:net_fl.weights_f16_arena.buf offset:0                                  atIndex:2];
        [enc setBuffer:net_fl.weights_arena.buf     offset:0                                  atIndex:3];
        [enc setBuffer:net_fl.rms_mean.buf          offset:net_fl.rms_mean.offset_bytes       atIndex:4];
        [enc setBuffer:net_fl.rms_inv_std.buf       offset:net_fl.rms_inv_std.offset_bytes    atIndex:5];
        [enc setBuffer:net_fl.t_values.buf          offset:net_fl.t_values.offset_bytes       atIndex:6];
        [enc setBytes:&fp length:sizeof(fp) atIndex:7];
        dispatch_groups(enc, ctx.pso("flash_ppo_val_fwd_h64_f16"), (N_mb + 31u) / 32u, 256u);

        [enc setBuffer:rewards.buf         offset:rewards.offset_bytes         atIndex:0];
        [enc setBuffer:dones.buf           offset:dones.offset_bytes           atIndex:1];
        [enc setBuffer:perm.buf            offset:perm.offset_bytes            atIndex:2];
        [enc setBuffer:net_fl.t_values.buf offset:net_fl.t_values.offset_bytes atIndex:3];
        [enc setBuffer:mb_adv_fl.buf       offset:mb_adv_fl.offset_bytes       atIndex:4];
        [enc setBuffer:mb_ret_fl.buf       offset:mb_ret_fl.offset_bytes       atIndex:5];
        [enc setBytes:&gmp length:sizeof(gmp) atIndex:6];
        dispatch_1d(enc, ctx.pso("gae_minibatch"), MB);
        (void)inv_n;
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    // Split [0, 160) on GPU FlashPPO and [160, 256) on CpuPpo!
    constexpr uint32_t n_gpu = 160u;
    CpuPpo cpu(2u, 48u);
    CpuPpoJob job{};
    job.obs          = obs16.ptr<uint16_t>();
    job.actions      = actions.raw_ptr;
    job.old_logprobs = old_lp.host_ptr;
    job.old_values   = old_val.host_ptr;
    job.advantages   = mb_adv_fl.host_ptr;
    job.returns      = mb_ret_fl.host_ptr;
    job.masks        = mb_masks.u8_ptr();
    job.perm         = perm.u32_ptr();
    job.weights      = static_cast<const float*>([net_fl.weights_arena.buf contents]);
    job.rms_mean     = net_fl.rms_mean.host_ptr;
    job.rms_inv_std  = net_fl.rms_inv_std.host_ptr;
    job.metrics      = met_fl.ptr<PpoMetricsBuf>();
    job.fp           = fp;
    job.pp           = pp;
    job.hidden       = H;
    job.n_begin      = n_gpu;
    job.n_end        = N_mb;
    job.partial      = cpu_row.host_ptr;
    cpu.run(job);

    run_kernels(ctx, ^(id<MTLComputeCommandEncoder> enc) {
        PpoLossParams pp_gpu = pp;
        pp_gpu.N = n_gpu;
        [enc setBuffer:obs16.buf                    offset:obs16.offset_bytes              atIndex:0];
        [enc setBuffer:actions.buf                  offset:actions.offset_bytes            atIndex:1];
        [enc setBuffer:old_lp.buf                   offset:old_lp.offset_bytes             atIndex:2];
        [enc setBuffer:old_val.buf                  offset:old_val.offset_bytes            atIndex:3];
        [enc setBuffer:mb_adv_fl.buf                offset:mb_adv_fl.offset_bytes          atIndex:4];
        [enc setBuffer:mb_ret_fl.buf                offset:mb_ret_fl.offset_bytes          atIndex:5];
        [enc setBuffer:mb_masks.buf                 offset:mb_masks.offset_bytes           atIndex:6];
        [enc setBuffer:perm.buf                     offset:perm.offset_bytes               atIndex:7];
        [enc setBuffer:net_fl.weights_f16_arena.buf offset:0                               atIndex:8];
        [enc setBuffer:net_fl.weights_arena.buf     offset:0                               atIndex:9];
        [enc setBuffer:net_fl.rms_mean.buf          offset:net_fl.rms_mean.offset_bytes    atIndex:10];
        [enc setBuffer:net_fl.rms_inv_std.buf       offset:net_fl.rms_inv_std.offset_bytes atIndex:11];
        [enc setBuffer:met_fl.buf                   offset:met_fl.offset_bytes             atIndex:12];
        [enc setBuffer:net_fl.t_dw_partials.buf     offset:net_fl.t_dw_partials.offset_bytes atIndex:13];
        [enc setBytes:&fp length:sizeof(fp) atIndex:14];
        [enc setBytes:&pp_gpu length:sizeof(pp_gpu) atIndex:15];
        dispatch_groups(enc, pso_spec, fp.num_slices, 256u);

        FlashPpoParams fp_red = fp;
        fp_red.cpu_slices = 1u;
        [enc setBuffer:net_fl.t_dw_partials.buf offset:net_fl.t_dw_partials.offset_bytes atIndex:0];
        [enc setBuffer:net_fl.grads_arena.buf   offset:0                                 atIndex:1];
        [enc setBuffer:met_fl.buf               offset:met_fl.offset_bytes               atIndex:2];
        [enc setBytes:&fp_red length:sizeof(fp_red) atIndex:3];
        [enc setBytes:&pp length:sizeof(pp) atIndex:4];
        [enc setBuffer:cpu_row.buf              offset:cpu_row.offset_bytes              atIndex:5];
        dispatch_1d(enc, ctx.pso("flash_ppo_reduce"), padded + 1u, 256u);
    });

    const float* g_ref = static_cast<const float*>([net_ref.grads_arena.buf contents]);
    const float* g_fl  = static_cast<const float*>([net_fl.grads_arena.buf contents]);
    double sq_d = 0.0, sq_r = 0.0, val_err = 0.0;
    for (uint32_t i = 0; i < N_mb; ++i) {
        val_err = std::max(val_err, std::fabs(static_cast<double>(net_ref.t_values.host_ptr[i]) - net_fl.t_values.host_ptr[i]));
    }
    for (uint32_t i = 0; i < padded; ++i) {
        const double d = static_cast<double>(g_fl[i]) - g_ref[i];
        sq_d += d * d;
        sq_r += static_cast<double>(g_ref[i]) * g_ref[i];
    }
    const double rel = std::sqrt(sq_d) / std::max(std::sqrt(sq_r), 1e-12);
    const PpoMetricsBuf* mr = met_ref.ptr<PpoMetricsBuf>();
    const PpoMetricsBuf* mf = met_fl.ptr<PpoMetricsBuf>();
    const double met_d = std::max({std::fabs(mr->pg_loss - mf->pg_loss), std::fabs(mr->vf_loss - mf->vf_loss),
                                   std::fabs(mr->ent_loss - mf->ent_loss), std::fabs(mr->approx_kl - mf->approx_kl),
                                   std::fabs(mr->clipfrac - mf->clipfrac)});
    char detail[180];
    std::snprintf(detail, sizeof(detail), "K=120 R=2 gae_recompute+vf_clip+raw_adv GPU+CPU: val=%.2e grad_rel=%.2e met=%.2e",
                  val_err, rel, met_d);
    return report("algo_flash_v2_k120", val_err < 1e-4 && rel < 1e-3 && met_d < 1e-3, detail);
}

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

// The JSON export must give back every weight bit for bit. The weights here are the hard cases: signed zeros, the
// smallest and largest subnormals, FLT_MIN, FLT_MAX and random bit patterns over all exponents.
bool test_json_export_exact(const MetalCtx& ctx) {
    InitCase c(ctx);
    float* w = c.net.layers[0].W_blk.host_ptr;
    const size_t n = static_cast<size_t>(3u * InitCase::H) * InitCase::H;
    const uint32_t edges[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007fffffu, 0x00800000u,
                              0x7f7fffffu, 0xff7fffffu, 0x3f800001u, 0x3f7fffffu, 0x4b800001u};
    Pcg32 rng;
    pcg32_seed(&rng, 21ULL, 9ULL);
    for (size_t i = 0; i < n; ++i) {
        uint32_t bits = i < std::size(edges) ? edges[i] : pcg32_next(&rng);
        if ((bits & 0x7f800000u) == 0x7f800000u) bits &= ~0x40000000u;  // no infinities or NaNs
        std::memcpy(&w[i], &bits, sizeof(bits));
    }
    const std::string path = [[NSTemporaryDirectory() stringByAppendingPathComponent:[[NSUUID UUID] UUIDString]] UTF8String];
    const bool wrote = c.net.export_infer_json(path);
    const std::string text = MetalCtx::read_text_file(path);
    std::remove(path.c_str());
    const size_t at = text.find("\"W_blk\": [");
    size_t bad = n;
    if (wrote && at != std::string::npos) {
        bad = 0;
        const char* p = text.c_str() + at + std::strlen("\"W_blk\": [");
        for (size_t i = 0; i < n; ++i) {  // through a double, as a JSON reader does
            char* end = nullptr;
            const float back = static_cast<float>(std::strtod(p, &end));
            bad += std::memcmp(&back, &w[i], sizeof(back)) != 0;
            p = end + 1;
        }
    }
    char detail[96];
    std::snprintf(detail, sizeof(detail), "%zu of %zu weights changed in the JSON export", bad, n);
    return report("json_export_exact", bad == 0, detail);
}

}  // namespace

int run_algo_tests(const MetalCtx& ctx) {
    std::printf("\n=== v2 ALGORITHM CHECKS ===\n");
    const bool results[] = {
        test_gae_clamp(ctx),
        test_vf_clip(ctx),
        test_flags_refused(),
        test_flash_v2_loss_parity(ctx),
        test_init_orthogonal(ctx),
        test_init_uniform(ctx),
        test_gae_minibatch(ctx),
        test_cosine_lr(),
        test_muon_step(ctx, MuonScope::All),
        test_muon_step(ctx, MuonScope::Trunk),
        test_muon_h64_h128(ctx),
        test_muon_input_gains(ctx),
        test_muon_entity(ctx),
        test_muon_entity_run(ctx),
        test_muon_split(ctx),
        test_matmul_fixed(ctx),
        test_muon_nonfinite(ctx),
        test_fused_rollout(ctx),
        test_fused_rollout_sample(ctx),
        test_fused_flags(ctx),
        test_fused_train_fwd(ctx),
        test_fused_train_bwd(ctx),
        test_fused_gather(ctx),
        test_fused_fast_scan(ctx),
        test_fused_heads_loss(ctx),
        test_cpu_mingru_parity(ctx),
        test_flash_rollout_spec(ctx),
        test_pso_binary_archive(ctx),
        test_native_bf16(ctx),
        test_live_render_offscreen(ctx),
        test_jit_megakernel_rollout(ctx),
        test_hl_gauss_critic(ctx),
        test_flash_reduce_norm(ctx),
        test_flash_mingru_fwd_gae(ctx),
        test_tensor_core_cnn_and_flash_entity(ctx),
        test_entity_live_slots(ctx),
        test_vtrace_and_rmsnorm(ctx),
        test_round4_flash_zero_gather(ctx),
        test_json_export_exact(ctx),
    };
    const size_t total = sizeof(results) / sizeof(results[0]);
    const size_t passed = static_cast<size_t>(std::count(results, results + total, true));
    std::printf("=== v2 ALGORITHM CHECKS (%zu/%zu): %s ===\n", passed, total, passed == total ? "PASS" : "FAIL");
    return passed == total ? 0 : 1;
}

}  // namespace mp
