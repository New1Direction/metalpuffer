// The object network on used slots only against the same network on every slot, and both against FP32.
#include "test_util.hpp"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace mp {
namespace {

using half_t = _Float16;

constexpr uint32_t EGO = 4u, SLOTS = 26u, DIM = 6u, OBS = EGO + SLOTS * DIM, ACTIONS = 4u, HIDDEN = 64u;
constexpr const char* LIVE_SWITCH = "MP_ENT_LIVE";

enum class Kind { Fp32, AllSlots, UsedSlots };

// One forward and backward pass over `samples` rows. A slot is in use with probability `used`; row 1 has none.
struct Pass {
    PufferNet net;
    Arena     aux;
    Tensor    dones;
    bool      completed = false;

    Pass(const MetalCtx& ctx, Kind kind, uint32_t samples, float used) {
        if (kind == Kind::UsedSlots) setenv(LIVE_SWITCH, "1", 1); else setenv(LIVE_SWITCH, "0", 1);
        const bool fp16 = kind != Kind::Fp32;
        net.init(ctx, OBS, HIDDEN, 1u, ActionSpec::discrete(ACTIONS), samples, 1u, samples, 4242u, fp16, false, ConvSpec{},
                 false, 0u, ARCH_MLP, false, EntitySpec::make(OBS, EGO, SLOTS, DIM, 64u, 4u, false));
        aux.reg(dones, {samples});
        aux.finalize(ctx.device, "entity_live_aux");
        std::memset(dones.host_ptr, 0, dones.byte_size());

        Pcg32 rng;
        pcg32_seed(&rng, 99u, 7u);
        const auto put = [&](const Tensor& t, size_t at, float v) {
            if (fp16) t.ptr<half_t>()[at] = static_cast<half_t>(v); else t.ptr<float>()[at] = v;
        };
        for (uint32_t n = 0u; n < samples; ++n) {
            const size_t row = static_cast<size_t>(n) * net.obs_dim_pad;
            for (uint32_t d = 0u; d < net.obs_dim_pad; ++d) {
                const float v = pcg32_uniform(&rng) * 2.0f - 1.0f;
                const bool flag = d >= EGO && d < OBS && (d - EGO) % DIM == DIM - 1u;
                put(net.t_obs, row + d, d >= OBS ? 0.0f : flag ? ((n != 1u && (v + 1.0f) * 0.5f < used) ? 1.0f : 0.0f)
                                                               : static_cast<float>(static_cast<half_t>(v)));
            }
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            net.encode_train_forward(cmd, dones);
            if (fp16) {   // the rollout's own copy of the object network, on the same rows
                net.encode_rollout_body(cmd, net.t_obs.buf, net.t_obs.offset_bytes, net.obs_dim_pad, nil, dones.buf,
                                        dones.offset_bytes, nil, 0u, 0u, nil, 0u);
            }
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return;
        }
        // The FP16 network divides by the sample count when it adds up the weight gradients, the FP32 one before.
        const float scale = fp16 ? 1.0f : 1.0f / static_cast<float>(samples);
        // The FP16 rows are padded, so the same numbers go to the same sample and column, and the padding is zero.
        const auto fill = [&](const Tensor& t, uint32_t used_columns) {
            const size_t columns = t.numel / samples;
            for (size_t i = 0u; i < t.numel; ++i) {
                const bool real = i % columns < used_columns;
                put(t, i, real ? scale * static_cast<float>(static_cast<half_t>(pcg32_uniform(&rng) - 0.5f)) : 0.0f);
            }
        };
        fill(net.t_d_logits, ACTIONS);
        fill(net.t_d_values, 1u);
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [ctx.queue commandBuffer];
            net.encode_train_backward(cmd, dones);
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return;
        }
        completed = true;
    }
};

bool same_bytes(const Tensor& a, const Tensor& b) {
    return a.byte_size() == b.byte_size() && std::memcmp(a.ptr<char>(), b.ptr<char>(), a.byte_size()) == 0;
}

double distance(const Tensor& got, const Tensor& want) {
    double diff = 0.0, size = 0.0;
    for (size_t i = 0u; i < want.numel; ++i) {
        const double w = want.ptr<float>()[i], d = got.ptr<float>()[i] - w;
        if (!std::isfinite(w) || !std::isfinite(d)) return HUGE_VAL;
        diff += d * d;
        size += w * w;
    }
    return size > 0.0 ? std::sqrt(diff / size) : std::sqrt(diff);
}

}  // namespace

bool test_entity_live_slots(const MetalCtx& ctx) {
    const char* before = std::getenv(LIVE_SWITCH);
    const bool was_set = before != nullptr;
    const std::string saved = was_set ? before : "";
    bool ok = true;
    double worst_order = 0.0, worst_live = 0.0, worst_all = 0.0;
    struct Case { uint32_t samples; float used; };
    for (const Case c : {Case{2048u, 0.2f}, Case{2048u, 1.0f}, Case{2048u, 0.0f}, Case{777u, 0.2f}, Case{3u, 0.5f}}) {
        const auto truth = std::make_unique<Pass>(ctx, Kind::Fp32, c.samples, c.used);
        const auto all   = std::make_unique<Pass>(ctx, Kind::AllSlots, c.samples, c.used);
        const auto live  = std::make_unique<Pass>(ctx, Kind::UsedSlots, c.samples, c.used);
        if (!truth->completed || !all->completed || !live->completed) { ok = false; break; }
        const PufferNet &t = truth->net, &a = all->net, &l = live->net;
        ok = ok && a.ent_live_args == nil && l.ent_live_args != nil;
        // Everything with one row per sample keeps its bits.
        ok = ok && same_bytes(a.t_enc_in, l.t_enc_in) && same_bytes(a.r_enc_in, l.r_enc_in) &&
             same_bytes(l.r_enc_in, l.t_enc_in) && same_bytes(a.t_logits, l.t_logits) &&
             same_bytes(a.t_values, l.t_values) && same_bytes(a.t_d_q, l.t_d_q) && same_bytes(a.dW_q, l.dW_q) &&
             same_bytes(a.dW_enc, l.dW_enc);
        // The object weights' gradients add the same rows in another order.
        const Tensor PufferNet::* grads[] = {&PufferNet::dW_ent, &PufferNet::db_ent, &PufferNet::dW_kv, &PufferNet::db_kv};
        for (const auto g : grads) {
            worst_order = std::max(worst_order, distance(l.*g, a.*g));
            worst_live  = std::max(worst_live, distance(l.*g, t.*g));
            worst_all   = std::max(worst_all, distance(a.*g, t.*g));
        }
    }
    if (was_set) setenv(LIVE_SWITCH, saved.c_str(), 1); else unsetenv(LIVE_SWITCH);
    char detail[200];
    std::snprintf(detail, sizeof(detail), "per-sample outputs %s; object gradients: %.1e from the all-slot path; from FP32 %.2e, "
                  "all-slot path %.2e", ok ? "identical" : "DIFFER", worst_order, worst_live, worst_all);
    return report("algo_entity_live_slots", ok && std::isfinite(worst_all) && worst_order < 5e-6 && worst_live < 1.01 * worst_all, detail);
}

}  // namespace mp
