// Appended to a generated kernel, inside its namespace. Weights sit at the offsets given here.
struct Call { const Shape &s; const Mode &m; const Buffers &b; MpJitParams mp; EnvKernelParams ep; };

static EnvKernelParams env_params(const Shape &s) {
    EnvKernelParams ep{};
    ep.num_envs = s.B, ep.obs_dim = s.obs_dim, ep.obs_dim_pad = s.K, ep.actor_out_dim = s.O, ep.action_stride = 1;
    return ep;
}

static void body(void *argument, emu::Fiber &f) {
    Call &c = *static_cast<Call *>(argument);
    const Buffers &b = c.b;
    mp_jit_rollout_megakernel(b.states, (half *)b.obs, (half *)b.prev_obs, b.actions, b.logprobs, b.values, b.rewards, b.dones, b.prev_dones, b.masks,
                              b.prev_masks, b.last_value, (Pcg32 *)b.rngs, (EpisodeStatsBuf *)b.stats, (const half *)b.w16, b.w32, b.rms_mean, b.rms_inv,
                              b.h_state, b.h0, nullptr, nullptr, c.ep, c.mp, f.tgid, f.sgid, f.lid, f.lane);
}

void rollout(const Shape &s, const Mode &m, const Buffers &b, uint64_t order) {
    Call c{s, m, b, {}, env_params(s)};
    c.mp.B = s.B, c.mp.T = s.T, c.mp.obs_dim = s.obs_dim, c.mp.obs_dim_pad = s.K, c.mp.num_layers = s.L, c.mp.actor_out_dim = s.O;
    c.mp.h_layer_stride = s.B * 32, c.mp.copy_from_prev = m.copy_prev, c.mp.do_boot = m.boot, c.mp.zc_next = m.zero_copy, c.mp.lrn_use_rms = m.rms, c.mp.deterministic = m.deterministic;
    uint at = 0;
    c.mp.w_enc_off = at, at += 32 * s.K, c.mp.b_enc_off = at, at += 32;
    for (uint l = 0; l < s.L; ++l) c.mp.w_blk_off[l] = at, at += 96 * 32, c.mp.b_blk_off[l] = at, at += 96;
    c.mp.w_act_off = at, at += s.O * 32, c.mp.b_act_off = at, at += (s.O + 3) & ~3u, c.mp.w_crt_off = at, at += 32, c.mp.b_crt_off = at, at += 1;
    emu::dispatch((s.B + s.rows - 1) / s.rows, 4 * s.rows, order, body, &c);
}

void init(const Shape &s, const Buffers &b) {
    const EnvKernelParams ep = env_params(s);
    for (uint i = 0; i < s.B; ++i) mp_env_init((PufBreakoutState *)b.states, (half *)b.obs, ep, i);
}
