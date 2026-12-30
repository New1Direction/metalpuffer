// A single deterministic PufferNet pass at the paused decision point.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

// The runtime's unused batch path declares two NEON-only locals on scalar builds.
#if defined(__GNUC__) && !defined(__ARM_NEON) && !defined(__aarch64__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-variable"
#endif
#include "../../runtime/puffernet.h"
#if defined(__GNUC__) && !defined(__ARM_NEON) && !defined(__aarch64__)
#pragma GCC diagnostic pop
#endif

namespace drive {

struct Proposal {
    uint32_t action;
    float logit;
    bool fallback;
};

// obs is one 32-float drive_plan_obs. count excludes appended brake/coast actions.
inline bool propose(const std::string& path, const float* obs, uint32_t count,
                    std::vector<Proposal>* out, std::string* err) {
    constexpr uint32_t inputs = 32, actions = 24;
    const auto fail = [&](const char* reason) {
        if (err) *err = reason;
        return false;
    };
    if (out) out->clear();
    if (!obs || !out || count < 1 || count > actions)
        return fail("Drive requires an observation and 1 to 24 policy proposals");
    for (uint32_t i = 0; i < inputs; ++i)
        if (!std::isfinite(obs[i])) return fail("Nonfinite Drive observation");

    // Check dimensions before the generic runtime does any size arithmetic.
    // MLP first appeared in v3. Newer exports extend the end of this header.
    std::unique_ptr<FILE, int(*)(FILE*)> f(std::fopen(path.c_str(), "rb"), std::fclose);
    if (!f || std::fseek(f.get(), 0, SEEK_END)) return fail("Cannot open Drive policy");
    const long length = std::ftell(f.get());
    MPInferHeader h{};
    constexpr size_t base = offsetof(MPInferHeader, entity_ego);
    if (length < long(base) || std::fseek(f.get(), 0, SEEK_SET) ||
        std::fread(&h, 1, base, f.get()) != base || h.magic != MP_INFER_MPW_MAGIC ||
        h.version < 3 || h.version > 6) return fail("Expected an MLP .mpw policy (v3 to v6)");
    const size_t header = h.version == 3 ? base :
                          h.version == 4 ? offsetof(MPInferHeader, entity_self_attn) :
                          h.version == 5 ? offsetof(MPInferHeader, loop_depth) : sizeof h;
    if (std::fread(reinterpret_cast<char*>(&h) + base, 1, header - base, f.get()) != header - base)
        return fail("Truncated .mpw header");
    if (h.arch_type != MP_INFER_ARCH_MLP || h.conv_c_in || h.conv_h_in || h.conv_w_in ||
        h.conv_c1 || h.conv_c2 || h.conv_s1 > 1 || h.conv_s2 > 1 ||
        h.entity_ego || h.entity_max || h.entity_dim ||
        h.entity_embed || h.entity_heads || h.entity_self_attn)
        return fail("Drive requires an MLP without convolution or entity attention");
    if (h.obs_dim != inputs || h.action_type != MP_INFER_ACT_DISCRETE || h.action_branches != 1 ||
        h.branch_sizes[0] != actions || h.actor_out_dim != actions)
        return fail("Drive requires 32 observations and one discrete head with 24 actions");
    for (size_t i = 1; i < MP_INFER_MAX_BRANCHES; ++i)
        if (h.branch_sizes[i]) return fail("Unexpected additional .mpw action branch");

    const size_t bytes = size_t(length) - header, H = h.hidden_size;
    if (!H || h.num_layers > MP_INFER_MAX_LAYERS || h.loop_depth > MP_INFER_MAX_LOOP_DEPTH ||
        h.has_obs_rms > 1 || h.use_symlog > 1 || H > bytes / sizeof(float) / inputs ||
        h.num_layers > bytes / sizeof(float) / H / H)
        return fail("Invalid .mpw dimensions or incomplete weights");
    // Count encoder, blocks, actor and critic floats before allocating file memory.
    const size_t biases_and_gates = h.loop_depth > 1 ? 2 * h.loop_depth : 1;
    const size_t floats = h.has_obs_rms * 2 * inputs + H * (inputs + 1) +
                          h.num_layers * H * (H + biases_and_gates) + (actions + 1) * (H + 1);
    if (bytes % sizeof(float) || floats != bytes / sizeof(float)) return fail("Invalid .mpw weight count");
    std::unique_ptr<char[]> raw(new (std::nothrow) char[length]);
    if (!raw || std::fread(raw.get() + header, 1, bytes, f.get()) != bytes)
        return fail("Cannot read Drive policy weights");
    std::memcpy(raw.get(), &h, header);
    struct Model {
        MPInferNet net{};
        MPInferState state{};
        ~Model() { mp_infer_state_free(&state); mp_infer_free(&net); }
    } model;
    auto& net = model.net;
    if (!mp_infer_load_mpw_mem(raw.get(), size_t(length), &net))
        return fail("Invalid .mpw weight data");
    for (const float* p = net.blob; p <= net.b_critic; ++p)
        if (!std::isfinite(*p)) return fail("Nonfinite .mpw parameter");
    if (!mp_infer_state_init(&net, &model.state, 0)) return fail("Cannot allocate Drive inference state");
    MPInferOut result{};
    mp_infer_step(&net, &model.state, obs, 0, 1, &result);
    if (!std::isfinite(result.value)) return fail("Nonfinite Drive critic value");
    for (uint32_t i = 0; i < actions; ++i)
        if (!std::isfinite(result.head_out[i])) return fail("Nonfinite Drive policy logit");

    for (uint32_t i = 0; i < actions; ++i) out->push_back({i, result.head_out[i], false});
    std::sort(out->begin(), out->end(), [](const Proposal& a, const Proposal& b) {
        return a.logit == b.logit ? a.action < b.action : a.logit > b.logit;
    });
    out->resize(count);
    for (uint32_t i : {0u, 1u})
        if (std::none_of(out->begin(), out->end(), [i](const Proposal& p) { return p.action == i; }))
            out->push_back({i, result.head_out[i], true});
    if (err) err->clear();
    return true;
}

}  // namespace drive
